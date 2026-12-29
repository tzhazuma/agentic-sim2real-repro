# -*- coding: utf-8 -*-
"""F1-C clean reproducible SFT2 on 149 GPU2: position_ids fixed, reload-verified evaluation."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", "/data/tangzh/hf")
os.environ.setdefault("TMPDIR", "/data/tangzh/tmp")

import sys, json, time, math, copy, random, re
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from safetensors.torch import load_file, save_file

sys.path.insert(0, "/data/tangzh/f12_work")
sys.path.insert(0, "/data/tangzh/f12_models/scripts")
import p5_tokens as T
from train_p5_tok_148 import TokenDeltaAdapter, chat_prefix
import run_f1c as G  # reuse data generators & constants only (G.main not executed on import)

MODEL_DIR = G.MODEL_DIR
INIT_CKPT = G.INIT_CKPT
DATA_DIR = G.DATA_DIR
WORK = "/data/tangzh/f12_work/f1c2"
os.makedirs(WORK, exist_ok=True)
NUM_SYMS = G.NUM_SYMS


def build_prompt_ids(tok, user):
    ptxt = chat_prefix(tok, T.P5_SYSTEM_PROMPT, user)
    p = tok([ptxt], add_special_tokens=False)["input_ids"][0]
    if tok.bos_token_id is not None and (not p or p[0] != tok.bos_token_id):
        p = [tok.bos_token_id] + p
    return p


def set_gc(model, on):
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()


def run_cb(model, tok, prompt_ids_list, sym_ids, id2sym, stop_ids, max_new=28, temperature=None, generator=None):
    device = next(model.parameters()).device
    B = len(prompt_ids_list)
    maxlen = max(len(p) for p in prompt_ids_list)
    pad_id = int(tok.pad_token_id)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    att = torch.zeros((B, maxlen), dtype=torch.long)
    pos = torch.zeros((B, maxlen), dtype=torch.long)
    for i, p in enumerate(prompt_ids_list):
        input_ids[i, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
        att[i, maxlen - len(p):] = 1
        pos[i, maxlen - len(p):] = torch.arange(len(p), dtype=torch.long)
    input_ids = input_ids.to(device); att = att.to(device); pos = pos.to(device)
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        set_gc(model, False)
    model.eval()
    decs = [T.TokenDecoder() for _ in range(B)]
    done = [False] * B
    gens = [[] for _ in range(B)]
    sym_tensor = torch.tensor(sym_ids, dtype=torch.long, device=device)
    next_pos = (pos[:, -1:] + 1)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        for step in range(max_new):
            next_in = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
            for b in range(B):
                if done[b]:
                    continue
                sl = logits[b, sym_tensor].float()
                prev_state = decs[b].state
                legal = []
                for k, s in enumerate(T.SYMBOLS):
                    d2 = copy.deepcopy(decs[b])
                    try:
                        d2.feed(s)
                        if getattr(d2, "error", None):
                            continue
                        if prev_state == "START" and s != "<S>":
                            continue
                        legal.append(k)
                    except Exception:
                        continue
                if not legal:
                    tid = sym_ids[T.SYM2IDX["<E>"]]
                else:
                    sub = sl[legal]
                    if temperature is None:
                        chosen = legal[int(torch.argmax(sub).item())]
                    else:
                        probs = torch.softmax(sub / temperature, dim=-1)
                        idx = int(torch.multinomial(probs, 1, generator=generator).item())
                        chosen = legal[idx]
                    tid = sym_ids[chosen]
                decs[b].feed(id2sym[tid])
                gens[b].append(tid)
                next_in[b, 0] = tid
                if decs[b].done or tid in stop_ids:
                    done[b] = True
            if all(done):
                break
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            cur_pos = next_pos.clone()
            next_pos = next_pos + 1
            out = model(input_ids=next_in, attention_mask=att, position_ids=cur_pos, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
    if was_gc:
        set_gc(model, True)
    if was_training:
        model.train()
    syms_out = []
    for g in gens:
        ss = []
        for v in g:
            if v == stop_ids[0]:
                ss.append("<E>"); break
            if v in id2sym:
                ss.append(id2sym[v])
            else:
                break
        syms_out.append(ss)
    return syms_out, gens


def evaluate_set(model, tok, rows, sym_ids, tag, batch_size=8):
    t0 = time.time()
    id2sym = {tid: T.SYMBOLS[k] for k, tid in enumerate(sym_ids)}
    e2e_id = sym_ids[T.SYM2IDX["<E>"]]
    eot_id = int(tok.convert_tokens_to_ids("<|eot_id|>"))
    stop_ids = [e2e_id, eot_id, int(tok.eos_token_id)]
    res = []
    model.config.use_cache = True
    for s in range(0, len(rows), batch_size):
        batch = rows[s:s + batch_size]
        pids = [build_prompt_ids(tok, r["user"]) for r in batch]
        so, _ = run_cb(model, tok, pids, sym_ids, id2sym, stop_ids, max_new=28, temperature=None)
        for r, sy in zip(batch, so):
            m = T.eval_symbols(sy, r["dsl"])
            res.append(dict(id=r["id"], category=r["category"], instruction=r["instruction"],
                            n_tokens=len(sy), syntax_ok=m["syntax_ok"], semantic_ok=m["semantic_ok"],
                            exact_ok=m["exact_ok"], pred_dsl=m["dsl"], gt_dsl=r["dsl"], err=m["error"]))
    n = max(1, len(res))
    by_cat = {}
    for cat in sorted(set(r["category"] for r in res)):
        sub = [r for r in res if r["category"] == cat]
        by_cat[cat] = dict(n=len(sub), syntax=round(sum(x["syntax_ok"] for x in sub)/len(sub), 4),
                           semantic=round(sum(x["semantic_ok"] for x in sub)/len(sub), 4))
    summ = dict(tag=tag, n=len(res),
                syntax=round(sum(x["syntax_ok"] for x in res)/n, 5),
                semantic=round(sum(x["semantic_ok"] for x in res)/n, 5),
                exact=round(sum(x["exact_ok"] for x in res)/n, 5),
                tok_mean=round(float(np.mean([x["n_tokens"] for x in res])), 3),
                wall_s=round(time.time() - t0, 1), by_cat=by_cat,
                failures=[x for x in res if not x["semantic_ok"]][:25])
    print(f"[EVAL {tag}] {json.dumps({k: v for k, v in summ.items() if k != 'failures'})}", flush=True)
    return summ, res


def save_ckpt(model, deltas, out_dir, sym_ids):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    save_file({"embed_delta": deltas.embed_delta.detach().to(torch.bfloat16).cpu().contiguous(),
               "head_delta": deltas.head_delta.detach().to(torch.bfloat16).cpu().contiguous(),
               "sym_ids": torch.tensor(sym_ids, dtype=torch.long)}, os.path.join(out_dir, "p5_token_deltas.safetensors"))


def load_fresh(ckdir, sym_ids):
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, ckdir)
    model.config.use_cache = True
    d = load_file(os.path.join(ckdir, "p5_token_deltas.safetensors"))
    emb = model.get_input_embeddings().weight.data
    head = model.get_output_embeddings().weight.data
    with torch.no_grad():
        emb[sym_ids] += d["embed_delta"].to(emb.dtype).to(emb.device)
        head[sym_ids] += d["head_delta"].to(head.dtype).to(head.device)
    model.eval()
    return model


def main():
    t0 = time.time()
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    orig_test = [json.loads(l) for l in open(os.path.join(DATA_DIR, "test_p5.jsonl"), encoding="utf-8")]
    train_rows = [json.loads(l) for l in open(os.path.join(DATA_DIR, "train_p5.jsonl"), encoding="utf-8")]
    # exact same new_test file that scored 0.505 baseline -> load directly for paired comparison
    nt_path = "/data/tangzh/f12_work/f1c/new_test_200.jsonl"
    new_test = [json.loads(l) for l in open(nt_path, encoding="utf-8")]
    assert len(new_test) == 200
    nt_ins = set(r["instruction"] for r in new_test); nt_user = set(r["user"] for r in new_test)
    tr_ins = set(r["instruction"] for r in train_rows); tr_user = set(r["user"] for r in train_rows)
    ot_ins = set(r["instruction"] for r in orig_test)
    prot_ins = (tr_ins | ot_ins | nt_ins)
    forb_user = (tr_user | nt_user)

    pert = G._extract_pert_templates(train_rows)
    hard_all = G.gen_hard_sft(4200, seed=135001, pert_templates=pert, forbidden_ins=set(prot_ins))
    # balance relative & handoff equally (take 1400 of each)
    h_rel = [r for r in hard_all if r["category"] == "relative_single"][:1400]
    h_ho = [r for r in hard_all if r["category"] == "handoff"][:1400]
    sft_new = G.gen_pool_rows(900, seed=246001, pool=G.SFT_NEW_POOL, protected_ins=set(prot_ins), forbidden_users=set(forb_user), unique_ins=False)
    byc = {}
    for r in train_rows:
        byc.setdefault(r["category"], []).append(r)
    orig_bal = (random.Random(5).sample(byc["handoff"], 150) + random.Random(6).sample(byc["relative_single"], 150)
                + random.Random(7).sample(byc["inside_single"], 100) + random.Random(8).sample(byc["area_single"], 50)
                + random.Random(9).sample(byc["two_step"], 100))
    sft_rows = h_rel + h_ho + sft_new + orig_bal
    # ensure zero overlap of instruction/user with new_test and orig_test
    sft_rows = [r for r in sft_rows if r["instruction"] not in nt_ins and r["user"] not in nt_user and r["instruction"] not in ot_ins]
    random.Random(11).shuffle(sft_rows)
    print(f"SFT2 rows: {len(sft_rows)} (rel {len(h_rel)}, handoff {len(h_ho)}, sft_new {len(sft_new)}, orig_bal {len(orig_bal)})", flush=True)

    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, INIT_CKPT, is_trainable=True)
    model.config.use_cache = False
    d0 = load_file(os.path.join(INIT_CKPT, "p5_token_deltas.safetensors"))
    sym_ids = d0["sym_ids"].tolist()
    deltas = TokenDeltaAdapter(model, sym_ids)
    deltas.to("cuda")
    deltas.embed_delta.data.copy_(d0["embed_delta"].to(deltas.embed_delta.device))
    deltas.head_delta.data.copy_(d0["head_delta"].to(deltas.head_delta.device))

    num_tok_ids = set(sym_ids[T.SYM2IDX[s]] for s in NUM_SYMS)
    enc_cache = []
    for r in sft_rows:
        p = build_prompt_ids(tok, r["user"])
        l = [sym_ids[i] for i in r["token_ids"]]
        enc_cache.append((p, l))

    def sft_loss_batch(batch_enc):
        maxlen = max(len(p) + len(l) for p, l in batch_enc)
        pad_id = int(tok.pad_token_id)
        B = len(batch_enc)
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((B, maxlen), dtype=torch.long)
        pos = torch.zeros((B, maxlen), dtype=torch.long)
        lab = torch.full((B, maxlen), -100, dtype=torch.long)
        wgt = torch.ones((B, maxlen), dtype=torch.float32)
        for i, (p, l) in enumerate(batch_enc):
            seq = p + l
            off = maxlen - len(seq)
            ids[i, off:] = torch.tensor(seq, dtype=torch.long)
            att[i, off:] = 1
            pos[i, off:] = torch.arange(len(seq), dtype=torch.long)
            lab[i, off + len(p):] = torch.tensor(l, dtype=torch.long)
            for j, tid in enumerate(l):
                if tid in num_tok_ids:
                    wgt[i, off + len(p) + j] = 5.0
        ids = ids.to("cuda"); att = att.to("cuda"); pos = pos.to("cuda")
        lab = lab.to("cuda"); wgt = wgt.to("cuda")
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False)
        valid = (lab[:, 1:] != -100)
        first_pos = int(torch.argmax(valid.int(), dim=1).min().item())
        logits = out.logits[:, first_pos:-1, :].float()
        target = lab[:, 1 + first_pos:]
        w = wgt[:, 1 + first_pos:]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none", ignore_index=-100).view_as(target)
        m = (target != -100).float()
        return (ce * w * m).sum() / (w * m).sum()

    for p in deltas.parameters():
        p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad] + list(deltas.parameters())
    opt = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.01)
    epochs = 1
    bs = 2
    accum = 4
    steps_per_ep = math.ceil(len(enc_cache) / (bs * accum))
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=8e-6)

    set_gc(model, True)
    model.train(); model.config.use_cache = False
    gstep = 0
    loss_log = []
    opt.zero_grad(set_to_none=True)
    for ep in range(epochs):
        order = list(range(len(enc_cache)))
        random.Random(100 + ep).shuffle(order)
        micro = 0
        for i in range(0, len(order), bs):
            bidx = order[i:i + bs]
            loss = sft_loss_batch([enc_cache[j] for j in bidx])
            (loss / accum).backward()
            micro += 1
            if micro % accum == 0 or (i + bs) >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                loss_log.append(float(loss.item()))
                if gstep % 20 == 0:
                    print(f"[SFT2] step {gstep}/{total_steps} loss={np.mean(loss_log[-20:]):.4f} elapsed={time.time()-t0:.0f}s", flush=True)

    # save and verify reload equality via method B on both (evaluate in-memory BEFORE deleting then reload fresh)
    ck_dir = os.path.join(WORK, "ckpt_sft2")
    save_ckpt(model, deltas, ck_dir, sym_ids)
    # evaluate in-memory (hook-based, eval mode)
    in_o, _ = evaluate_set(model, tok, orig_test, sym_ids, "inmem_sft2_orig200")
    in_n, _ = evaluate_set(model, tok, new_test, sym_ids, "inmem_sft2_new200")
    del model, base, deltas
    torch.cuda.empty_cache()

    # fresh reloaded model via weight-add method B (identical to p6 reference loading)
    m_reload = load_fresh(ck_dir, sym_ids)
    r_o, r_rows_o = evaluate_set(m_reload, tok, orig_test, sym_ids, "reload_sft2_orig200")
    r_n, r_rows_n = evaluate_set(m_reload, tok, new_test, sym_ids, "reload_sft2_new200")

    out = dict(n_sft_rows=len(sft_rows), lr=6e-5, numeric_loss_weight=5.0,
               position_ids_fixed=True, epochs=1,
               in_memory=dict(orig200=in_o, new200=in_n),
               reload_methodB=dict(orig200=r_o, new200=r_n),
               reload_vs_inmem_sem_diff=dict(orig=round(r_o["semantic"] - in_o["semantic"], 5), new=round(r_n["semantic"] - in_n["semantic"], 5)),
               wall_s=round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(WORK, "f1c_sft2_results.json"), "w"), ensure_ascii=False, indent=2)
    print("SFT2 DONE", json.dumps({"in_o": in_o["semantic"], "in_n": in_n["semantic"], "r_o": r_o["semantic"], "r_n": r_n["semantic"], "r_tok_o": r_o["tok_mean"], "r_tok_n": r_n["tok_mean"]}), flush=True)


if __name__ == "__main__":
    main()
