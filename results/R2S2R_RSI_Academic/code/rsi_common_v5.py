# -*- coding: utf-8 -*-
"""Multi-backbone Atomic-Integer DSL training & inference library (transformers 5.x & 4.x compatible).

Supports Llama-3.1-8B, Qwen3.5-4B/9B, Gemma-4-E4B/12B, Qwen4 text models.
Uses adaptive bijection of 1025 distinct native single tokens -> 25 structural symbols + 1000 coords.
No vocab resizing, no hooks; adapters saved and cleanly reloaded.
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import json
import time
import math
import random
import gc
import itertools
from math import comb

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from peft import PeftModel, LoraConfig, get_peft_model

import atomic_dsl as A
import p5_tokens as T

SYS_ATOMIC = (
    "Dual-arm planner (L/R). Output compact plan tokens only: one block <S> <ARM> <OBJ> <G0> "
    "[<HANDOFF_R>|<HANDOFF_L>] <PLACE_IN> <CONT> or <PLACE_AT> (<ABS> <NUM> <NUM> | <OFFSET_FROM> <REF> <NUM> <NUM> | <AREA> <AREA_TOK>) per unit, then <E>. "
    "<HANDOFF_R>=L->R handoff, <HANDOFF_L>=R->L handoff. Default arm by object x sign (x<0 L else R) unless handoff. "
    "OFFSET_FROM dx<0 left of ref, dx>0 right, dx=0 dy<0 front(towards robot,-y), dy>0 back(+y). "
    "Each <NUM> is 1 integer token u with cm=(u-500)/10."
)

DEFAULT_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
]


def make_maps_general(tok):
    letters = [chr(ord("a") + i) for i in range(25)]
    sym_ids = []
    for ch in letters:
        ids = tok.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"letter {ch} not single token: {ids}")
        sym_ids.append(int(ids[0]))
    assert len(set(sym_ids)) == 25
    used = set(sym_ids)
    u_to_tid = {}
    for u in range(1000):
        ids = tok.encode(str(u), add_special_tokens=False)
        if len(ids) == 1 and int(ids[0]) not in used:
            u_to_tid[u] = int(ids[0])
            used.add(int(ids[0]))
    n_direct = len(u_to_tid)
    next_u = n_direct
    if next_u < 1000:
        alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
        for L in (2, 3, 4):
            for tup in itertools.product(alphabet, repeat=L):
                if next_u >= 1000:
                    break
                s = "".join(tup)
                ids = tok.encode(s, add_special_tokens=False)
                if len(ids) == 1 and int(ids[0]) not in used:
                    u_to_tid[next_u] = int(ids[0])
                    used.add(int(ids[0]))
                    next_u += 1
            if next_u >= 1000:
                break
    assert len(u_to_tid) == 1000, f"only got {len(u_to_tid)} single-token codes"
    assert len(used) == 1025
    tid_to_u = {int(v): int(k) for k, v in u_to_tid.items()}
    struct_s2t = {s: int(sym_ids[i]) for i, s in enumerate(A.STRUCT_SYMS)}
    struct_t2s = {int(sym_ids[i]): s for i, s in enumerate(A.STRUCT_SYMS)}
    m = dict(u_to_tid=u_to_tid, tid_to_u=tid_to_u, struct_s2t=struct_s2t, struct_t2s=struct_t2s)
    m["_meta"] = {"n_direct_digit_tokens": n_direct}
    return m


def maps_to_jsonable(m):
    return dict(u_to_tid={str(k): int(v) for k, v in m["u_to_tid"].items()},
                struct_s2t=dict(m["struct_s2t"]))


def maps_from_jsonable(d):
    u_to_tid = {int(k): int(v) for k, v in d["u_to_tid"].items()}
    tid_to_u = {int(v): int(k) for k, v in u_to_tid.items()}
    struct_s2t = {k: int(v) for k, v in d["struct_s2t"].items()}
    struct_t2s = {int(v): k for k, v in struct_s2t.items()}
    return dict(u_to_tid=u_to_tid, tid_to_u=tid_to_u, struct_s2t=struct_s2t, struct_t2s=struct_t2s)


def save_maps(m, path):
    json.dump(maps_to_jsonable(m), open(path, "w"))


def load_maps(path):
    return maps_from_jsonable(json.load(open(path)))


def load_tokenizer_v5(base_path):
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def build_prompt_ids_v5(tok, user, sys_prompt=SYS_ATOMIC):
    msgs_sys = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]
    msgs_usr = [{"role": "user", "content": sys_prompt + "\n" + user}]
    last_err = None
    for msgs in (msgs_sys, msgs_usr):
        try:
            out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            if len(ids) > 0 and isinstance(ids[0], list):
                ids = ids[0]
            ids = [int(x) for x in ids]
            if ids:
                return ids
        except Exception as e:
            last_err = e
    raise RuntimeError(f"chat template failed: {last_err}")


def set_gc(model, on):
    if on:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            model.gradient_checkpointing_enable()
    else:
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass


def load_text_lm_v5(base_path, device="cpu"):
    """Load pure text ForCausalLM even when checkpoint is a multimodal ConditionalGeneration wrapper.
    Streams only language-model weights via safetensors mmap (never materializes vision/audio towers)."""
    import glob
    from safetensors import safe_open
    from torch.nn.utils import skip_init
    cfg = AutoConfig.from_pretrained(base_path, local_files_only=True)
    if not hasattr(cfg, "text_config"):
        return AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    tc = cfg.text_config
    with torch.device("meta"):
        proto = AutoModelForCausalLM.from_config(tc)
    cls = type(proto)
    target_keys = set(proto.state_dict().keys())
    del proto
    sd = {}
    shard_files = sorted(glob.glob(os.path.join(base_path, "*.safetensors")))
    assert shard_files, f"no safetensors in {base_path}"
    prefixes = ("model.language_model.", "language_model.", "model.text_model.", "text_model.")
    for sf in shard_files:
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():
                if k.startswith("lm_head."):
                    nk = k
                else:
                    nk = None
                    for pre in prefixes:
                        if k.startswith(pre):
                            nk = "model." + k[len(pre):]
                            break
                    if nk is None and k in target_keys:
                        nk = k
                if nk is not None and nk in target_keys:
                    if not any(bad in k for bad in ("visual", "vision_tower", "audio_tower", "multi_modal_projector", "mm_projector")):
                        sd[nk] = f.get_tensor(k)
    missing = sorted(target_keys - set(sd.keys()))
    hard_missing = [m for m in missing if m != "lm_head.weight"]
    assert not hard_missing, f"missing text weights ({len(hard_missing)}): {hard_missing[:8]}"
    import unittest.mock as mock
    from contextlib import ExitStack
    patch_names = ["kaiming_uniform_", "kaiming_normal_", "normal_", "uniform_", "orthogonal_", "ones_", "zeros_", "constant_"]
    with ExitStack() as stack:
        for nm in patch_names:
            if hasattr(torch.nn.init, nm):
                stack.enter_context(mock.patch.object(torch.nn.init, nm, lambda *a, **k: None))
        model = cls(tc).to(torch.bfloat16)
    model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    model.config.use_cache = True
    return model.to(device)
    model.config.use_cache = True
    return model.to(device)


def load_base_v5(base_path, device="cuda"):
    return load_text_lm_v5(base_path, device=device)


def new_lora_model_v5(base_path, adapter_init_dir=None, target_modules=None, r=16, alpha=32, device="cuda"):
    base = load_text_lm_v5(base_path, device=device)
    if adapter_init_dir:
        model = PeftModel.from_pretrained(base, adapter_init_dir, is_trainable=True)
    else:
        tmods = target_modules or DEFAULT_LORA_TARGETS
        have = set()
        for n, mod in base.named_modules():
            if isinstance(mod, torch.nn.Linear):
                have.add(n.split(".")[-1])
        tmods = [t for t in tmods if t in have]
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=tmods)
        model = get_peft_model(base, cfg)
    model.config.use_cache = False
    return model


def save_adapter(model, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir, safe_serialization=True)


def lora_sft_train_v5(model, tok, rows, maps, lr=2e-4, epochs=1, bs=2, accum=4, numeric_w=2.0,
                      sample_weights=None, seed=42, log_every=25, max_steps=None, device="cuda"):
    num_tids = set(maps["tid_to_u"].keys())
    enc = []
    for r in rows:
        p = build_prompt_ids_v5(tok, r["user"])
        l = A.encode_dsl_atomic(r["dsl"], maps)
        enc.append((p, l))
    if sample_weights is None:
        sample_weights = [1.0] * len(rows)
    set_gc(model, True)
    model.train()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    assert params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_ep = math.ceil(len(enc) / (bs * accum))
    total_steps = max(1, steps_per_ep * epochs)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=max(lr * 0.1, 1e-6))
    pad_id = int(tok.pad_token_id)
    t0 = time.time()
    gstep = 0
    loss_log = []
    stop_flag = False
    num_ids_t = torch.tensor(sorted(num_tids), dtype=torch.long)
    for ep in range(epochs):
        if stop_flag:
            break
        order = list(range(len(enc)))
        random.Random(seed + ep * 1009).shuffle(order)
        micro = 0
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(order), bs):
            bidx = order[i:i + bs]
            B = len(bidx)
            maxp = max(len(enc[j][0]) for j in bidx)
            maxl = max(max(len(enc[j][1]) for j in bidx), 8)
            total_len = maxp + maxl
            ids = torch.full((B, total_len), pad_id, dtype=torch.long)
            att = torch.zeros((B, total_len), dtype=torch.long)
            lab = torch.full((B, total_len), -100, dtype=torch.long)
            rw = torch.ones((B,), dtype=torch.float32)
            for b, j in enumerate(bidx):
                p, l = enc[j]
                ids[b, :len(p)] = torch.tensor(p, dtype=torch.long)
                ids[b, len(p):len(p) + len(l)] = torch.tensor(l, dtype=torch.long)
                att[b, :len(p) + len(l)] = 1
                lab[b, len(p):len(p) + len(l)] = torch.tensor(l, dtype=torch.long)
                rw[b] = float(sample_weights[j])
            ids = ids.to(device); att = att.to(device); lab = lab.to(device); rw = rw.to(device)
            num_t = num_ids_t.to(device)
            out = model(input_ids=ids, attention_mask=att, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            target = lab[:, 1:]
            is_num = torch.isin(target, num_t)
            w = torch.where(is_num, torch.full_like(target, float(numeric_w), dtype=torch.float32), torch.ones_like(target, dtype=torch.float32))
            w = torch.where(target != -100, w, torch.zeros_like(w))
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none", ignore_index=-100).view_as(target)
            mask_f = (target != -100).float()
            per_row = (ce * w * mask_f).sum(dim=1) / (w * mask_f).sum(dim=1).clamp(min=1.0)
            loss = (per_row * rw).sum() / rw.sum()
            (loss / accum).backward()
            micro += 1
            if micro % accum == 0 or (i + bs) >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                loss_log.append(float(loss.item()))
                if gstep % log_every == 0:
                    print(f"[SFT] step {gstep}/{total_steps} loss={np.mean(loss_log[-log_every:]):.4f} elapsed={time.time()-t0:.0f}s", flush=True)
                if gstep >= total_steps:
                    stop_flag = True
                    break
    set_gc(model, False)
    model.eval()
    model.config.use_cache = True
    return dict(steps=gstep, loss_last50=round(float(np.mean(loss_log[-50:])), 5) if loss_log else None,
                wall_s=round(time.time() - t0, 1))


def _eot_ids(tok):
    out = set()
    for attr in ("eos_token_id",):
        v = getattr(tok, attr, None)
        if v is not None:
            out.add(int(v))
    for s in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>"):
        tid = tok.convert_tokens_to_ids(s)
        if tid is not None and not (tok.unk_token_id is not None and tid == tok.unk_token_id):
            out.add(int(tid))
    return out


@torch.no_grad()
def run_cb_v5(model, tok, prompt_ids_list, maps, max_new=40, batch_size=16, temperature=0.0, seed=0):
    device = next(model.parameters()).device
    e2e_id = maps["struct_s2t"]["<E>"]
    eot_set = _eot_ids(tok)
    out_rows = []
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        set_gc(model, False)
    model.eval()
    model.config.use_cache = True
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))
    pad_id = int(tok.pad_token_id)

    for s in range(0, len(prompt_ids_list), batch_size):
        batch = prompt_ids_list[s:s + batch_size]
        B = len(batch)
        maxlen = max(len(p) for p in batch)
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((B, maxlen), dtype=torch.long)
        for i, p in enumerate(batch):
            ids[i, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
            att[i, maxlen - len(p):] = 1
        ids = ids.to(device); att = att.to(device)
        grams = [A.AtomicGrammar(maps) for _ in range(B)]
        done = [False] * B
        gens = [[] for _ in range(B)]
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        for step in range(max_new):
            next_in = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
            for b in range(B):
                if done[b]:
                    continue
                legal = grams[b].legal_tids()
                tid = e2e_id
                if legal:
                    lt = torch.tensor(legal, dtype=torch.long, device=device)
                    sl = logits[b].index_select(0, lt).float()
                    if temperature and temperature > 0:
                        probs = F.softmax(sl / float(temperature), dim=-1).cpu()
                        idx_pick = int(torch.multinomial(probs, 1, generator=rng).item())
                        tid = legal[idx_pick]
                    else:
                        tid = legal[int(torch.argmax(sl).item())]
                if tid not in maps["tid_to_u"] and tid not in maps["struct_t2s"]:
                    tid = e2e_id
                if tid == e2e_id or tid in eot_set:
                    if e2e_id in grams[b].legal_tids():
                        grams[b].feed(e2e_id)
                        gens[b].append(e2e_id)
                    done[b] = True
                else:
                    grams[b].feed(tid)
                    gens[b].append(tid)
                    if grams[b].done:
                        done[b] = True
                next_in[b, 0] = gens[b][-1] if gens[b] else e2e_id
            if all(done):
                break
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = model(input_ids=next_in, attention_mask=att, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
        out_rows.extend(gens)
    if was_gc:
        set_gc(model, True)
    if was_training:
        model.train()
    return out_rows


def summarize_rows(rows_out):
    n = max(1, len(rows_out))
    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows_out)):
        sub = [r for r in rows_out if r["category"] == cat]
        by_cat[cat] = dict(n=len(sub), semantic=round(sum(x["semantic"] for x in sub) / len(sub), 4),
                           exact=round(sum(x["exact"] for x in sub) / len(sub), 4))
    return dict(n=len(rows_out),
                syntax=round(sum(r["syntax"] for r in rows_out) / n, 4),
                semantic=round(sum(r["semantic"] for r in rows_out) / n, 4),
                exact=round(sum(r["exact"] for r in rows_out) / n, 4),
                tok_mean=round(float(np.mean([r["n_tokens"] for r in rows_out])), 3) if rows_out else 0,
                by_cat=by_cat)


def eval_model_on_suite_v5(model, tok, suite_dict, maps, tag_prefix="eval", batch_size=16, save_preds=True):
    out = {}
    for sname, rows in suite_dict.items():
        t0 = time.time()
        pids = [build_prompt_ids_v5(tok, r["user"]) for r in rows]
        tids_list = run_cb_v5(model, tok, pids, maps, max_new=44, batch_size=batch_size, temperature=0.0)
        m_only = []
        pred_list = []
        for r, tids in zip(rows, tids_list):
            m = A.eval_atomic(tids, r["dsl"], maps)
            m_only.append(dict(id=r["id"], category=r["category"], syntax=bool(m["syntax_ok"]), semantic=bool(m["semantic_ok"]),
                               exact=bool(m["exact_ok"]), n_tokens=len(tids)))
            pred_list.append(dict(id=r["id"], category=r["category"], user=r["user"], instruction=r["instruction"], gt=r["dsl"],
                                  pred=m.get("dsl"), semantic=bool(m["semantic_ok"]), exact=bool(m["exact_ok"])))
        s = summarize_rows(m_only)
        s["raw_bool"] = [1 if r["semantic"] else 0 for r in m_only]
        s["wall_s"] = round(time.time() - t0, 1)
        if save_preds:
            s["preds"] = pred_list
        out[sname] = s
        print(f"[EVAL {tag_prefix} {sname}] sem={s['semantic']} exact={s['exact']} tok={s['tok_mean']} wall={s['wall_s']}s", flush=True)
    return out


def clean_reload_eval_v5(base_path, adapter_dir, suite_dict, maps, tok=None):
    tok = tok or load_tokenizer_v5(base_path)
    base = load_text_lm_v5(base_path, device="cuda")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval(); model.config.use_cache = True
    out = eval_model_on_suite_v5(model, tok, suite_dict, maps, tag_prefix="clean_reload")
    del model, base
    gc.collect(); torch.cuda.empty_cache()
    return out


def mcnemar_p(b, c):
    b = int(b); c = int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    ck = comb(n, k)
    num = sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck)
    return min(1.0, float(num) / float(2 ** n))


def compare_semantic(raw_a, raw_b):
    b = sum(1 for x, y in zip(raw_a, raw_b) if y == 1 and x == 0)
    c = sum(1 for x, y in zip(raw_a, raw_b) if x == 1 and y == 0)
    return dict(b_win=int(b), c_lose=int(c), n_pairs=len(raw_a), p=mcnemar_p(b, c))


# ---------------- DPO / preference optimization (v5) ----------------

def _batch_seq_logprobs_forward(model, prompt_list, target_list, pad_id):
    B = len(prompt_list)
    seqs = [list(p) + list(t) for p, t in zip(prompt_list, target_list)]
    maxl = max(len(s) for s in seqs)
    ids = torch.full((B, maxl), pad_id, dtype=torch.long)
    att = torch.zeros((B, maxl), dtype=torch.long)
    lab = torch.full((B, maxl), -100, dtype=torch.long)
    ntoks = []
    for i, (p, t) in enumerate(zip(prompt_list, target_list)):
        s = p + t
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
        ntoks.append(max(1, len(t)))
        if len(t) > 0:
            lab[i, len(p):len(p) + len(t)] = torch.tensor(t, dtype=torch.long)
    dev = next(model.parameters()).device
    ids = ids.to(dev); att = att.to(dev); lab = lab.to(dev)
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1, :]
    lab_s = lab[:, 1:]
    sums = torch.zeros(B, device=dev, dtype=torch.float32)
    for c0 in range(0, lab_s.shape[1], 64):
        lc = lab_s[:, c0:c0 + 64]
        cl = logits[:, c0:c0 + 64, :]
        idx_c = lc.clamp(min=0).unsqueeze(-1)
        lt = cl.gather(2, idx_c).squeeze(-1).float()
        lse = torch.logsumexp(cl.float(), dim=-1)
        mask = (lc != -100).float()
        sums = sums + ((lt - lse) * mask).sum(dim=1)
    nlls = -sums / torch.tensor(ntoks, device=sums.device, dtype=torch.float32)
    return sums, nlls


@torch.no_grad()
def precompute_ref_logps_v5(base_path, adapter_dir, pairs, maps, tok, batch_size=4):
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base = load_text_lm_v5(base_path, device="cuda")
    model = PeftModel.from_pretrained(base, adapter_dir) if adapter_dir else base
    model.eval(); model.config.use_cache = False
    pad_id = int(tok.pad_token_id)
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        pids = [build_prompt_ids_v5(tok, pr["user"]) for pr in chunk]
        c_tids = [A.encode_dsl_atomic(pr["gt"], maps) for pr in chunk]
        r_tids = [pr["pred_tids"] for pr in chunk]
        lp_c, _ = _batch_seq_logprobs_forward(model, pids, c_tids, pad_id)
        lp_r, _ = _batch_seq_logprobs_forward(model, pids, r_tids, pad_id)
        for pr, a, b in zip(chunk, lp_c.tolist(), lp_r.tolist()):
            pr["ref_lp_c"] = float(a)
            pr["ref_lp_r"] = float(b)
    del model, base
    gc.collect(); torch.cuda.empty_cache()
    return pairs


def dpo_train_v5(model, tok, pairs, maps, beta=0.1, lr=5e-5, epochs=1, bs=4, accum=2, seed=42, log_every=20, nll_coef=0.0, ref_pairs_none=False):
    t0 = time.time()
    set_gc(model, True)
    model.train()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    steps_per_ep = math.ceil(len(pairs) / (bs * accum))
    total_steps = max(1, steps_per_ep * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)
    pad_id = int(tok.pad_token_id)
    gstep = 0
    losses = []
    n_pref_correct = 0
    n_seen = 0
    stop = False
    for ep in range(epochs):
        if stop:
            break
        order = list(range(len(pairs)))
        random.Random(seed + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for i in range(0, len(order), bs):
            bidx = order[i:i + bs]
            sub = [pairs[j] for j in bidx]
            prompts = [build_prompt_ids_v5(tok, pr["user"]) for pr in sub]
            c_t = [A.encode_dsl_atomic(pr["gt"], maps) for pr in sub]
            r_t = [pr["pred_tids"] for pr in sub]
            lp_c, nll_c = _batch_seq_logprobs_forward(model, prompts, c_t, pad_id)
            lp_r, _ = _batch_seq_logprobs_forward(model, prompts, r_t, pad_id)
            if ref_pairs_none:
                # online reference-free DPO variant (SimPO-like margin on policy logps) or GRPO-style advantage:
                logit = beta * (lp_c - lp_r)
            else:
                ref_c = torch.tensor([pr["ref_lp_c"] for pr in sub], device=lp_c.device, dtype=torch.float32)
                ref_r = torch.tensor([pr["ref_lp_r"] for pr in sub], device=lp_c.device, dtype=torch.float32)
                logit = beta * ((lp_c - ref_c) - (lp_r - ref_r))
            loss = -F.logsigmoid(logit).mean()
            if nll_coef and nll_coef > 0:
                loss = loss + float(nll_coef) * nll_c.mean()
            (loss / accum).backward()
            micro += 1
            losses.append(float(loss.item()))
            n_pref_correct += int((logit.detach() > 0).sum().item())
            n_seen += len(sub)
            if micro % accum == 0 or (i + bs) >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % log_every == 0:
                    print(f"[DPO] step {gstep}/{total_steps} loss={np.mean(losses[-log_every:]):.4f} acc={n_pref_correct/max(1,n_seen):.3f} elapsed={time.time()-t0:.0f}s", flush=True)
                if gstep >= total_steps:
                    stop = True
                    break
    set_gc(model, False)
    model.eval()
    model.config.use_cache = True
    return dict(steps=gstep, loss_last=round(float(np.mean(losses[-50:])), 4), pref_acc=round(n_pref_correct / max(1, n_seen), 4),
                beta=beta, lr=lr, nll_coef=nll_coef, bs=bs, accum=accum, wall_s=round(time.time() - t0, 1))
