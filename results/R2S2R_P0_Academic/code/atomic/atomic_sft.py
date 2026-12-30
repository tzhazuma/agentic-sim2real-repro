# -*- coding: utf-8 -*-
"""Atomic-integer coordinate compact DSL SFT on 149 GPU2, LoRA-only with pre-baked deltas (zero runtime hooks)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", "/data/tangzh/hf")
os.environ.setdefault("TMPDIR", "/data/tangzh/tmp")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, json, time, math, copy, random, re, gc
sys.path.insert(0, "/data/tangzh/atomic_dsl_work")
sys.path.insert(0, "/data/tangzh/f12_work/peft_only")
sys.path.insert(0, "/data/tangzh/f12_work")
sys.path.insert(0, "/data/tangzh/f12_models/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from safetensors.torch import load_file

import p5_tokens as T
import dsl_parser as P
import atomic_dsl as A
import run_f1c as G
from train_p5_tok_148 import chat_prefix

WORK = "/data/tangzh/atomic_dsl_work"
os.makedirs(WORK, exist_ok=True)
INIT_CKPT = "/data/tangzh/f12_models/ckpt"
BRL_CKPT = "/data/tangzh/f12_work/f1c/ckpt_best_rl"
MODEL_DIR = G.MODEL_DIR
DATA_DIR = G.DATA_DIR

STRUCT_S2T = {}
MAPS = None


def build_prompt_ids(tok, user):
    ptxt = chat_prefix(tok, T.P5_SYSTEM_PROMPT, user)
    p = tok([ptxt], add_special_tokens=False)["input_ids"][0]
    if tok.bos_token_id is not None and (not p or p[0] != tok.bos_token_id):
        p = [tok.bos_token_id] + p
    return p


def bake_base_with_deltas(d_src_path):
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    d0 = load_file(d_src_path)
    sym_ids = d0["sym_ids"].tolist()
    with torch.no_grad():
        emb = base.get_input_embeddings().weight.data
        head = base.get_output_embeddings().weight.data
        emb[sym_ids] += d0["embed_delta"].to(emb.dtype).to(emb.device)
        head[sym_ids] += d0["head_delta"].to(head.dtype).to(head.device)
    return base, sym_ids


def load_model_clean(lora_ckpt_dir, sym_ids_for_deltas=None):
    d_src = sym_ids_for_deltas or os.path.join(lora_ckpt_dir, "p5_token_deltas.safetensors")
    if not os.path.exists(d_src):
        # our pure LoRA ckpt uses BRL baked deltas
        d_src = os.path.join(BRL_CKPT, "p5_token_deltas.safetensors")
    base, sym_ids = bake_base_with_deltas(d_src)
    model = PeftModel.from_pretrained(base, lora_ckpt_dir)
    model.eval()
    model.config.use_cache = True
    return model


def set_gc(model, on):
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()


def run_cb_atomic(model, tok, prompt_ids_list, maps, max_new=36, batch_size=8):
    device = next(model.parameters()).device
    e2e_id = maps["struct_s2t"]["<E>"]
    eot_id = int(tok.convert_tokens_to_ids("<|eot_id|>"))
    eos_id = int(tok.eos_token_id)
    stop_ids = set([e2e_id, eot_id, eos_id])
    u_tids_t = torch.tensor(list(maps["u_to_tid"].values()), dtype=torch.long, device=device)
    out_rows_tids = []
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        set_gc(model, False)
    model.eval()
    model.config.use_cache = True

    for s in range(0, len(prompt_ids_list), batch_size):
        batch = prompt_ids_list[s:s + batch_size]
        B = len(batch)
        maxlen = max(len(p) for p in batch)
        pad_id = int(tok.pad_token_id)
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((B, maxlen), dtype=torch.long)
        pos = torch.zeros((B, maxlen), dtype=torch.long)
        for i, p in enumerate(batch):
            ids[i, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
            att[i, maxlen - len(p):] = 1
            pos[i, maxlen - len(p):] = torch.arange(len(p), dtype=torch.long)
        ids = ids.to(device); att = att.to(device); pos = pos.to(device)
        grams = [A.AtomicGrammar(maps) for _ in range(B)]
        done = [False] * B
        gens = [[] for _ in range(B)]
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            next_pos = pos[:, -1:] + 1
            for step in range(max_new):
                next_in = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
                for b in range(B):
                    if done[b]:
                        continue
                    legal = grams[b].legal_tids()
                    if not legal:
                        tid = e2e_id
                    else:
                        lt = torch.tensor(legal, dtype=torch.long, device=device)
                        sl = logits[b].index_select(0, lt).float()
                        tid = int(legal[int(torch.argmax(sl).item())])
                    # if tid not in int ids map and not struct, fallback to <E>
                    if tid not in maps["tid_to_u"] and tid not in maps["struct_t2s"]:
                        tid = e2e_id
                    if tid == e2e_id or tid in (eot_id, eos_id):
                        # feed <E> through grammar only if <E> legal else force done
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
                cur_pos = next_pos.clone(); next_pos = next_pos + 1
                out = model(input_ids=next_in, attention_mask=att, position_ids=cur_pos, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
        out_rows_tids.extend(gens)
    if was_gc:
        set_gc(model, True)
    if was_training:
        model.train()
    return out_rows_tids


def run_cb_legacy(model, tok, prompt_ids_list, sym_ids, max_new=28):
    """Baseline evaluation identical to f1c_sft2.run_cb (decimal symbols + TokenDecoder)."""
    device = next(model.parameters()).device
    id2sym = {tid: T.SYMBOLS[k] for k, tid in enumerate(sym_ids)}
    e2e_id = sym_ids[T.SYM2IDX["<E>"]]
    eot_id = int(tok.convert_tokens_to_ids("<|eot_id|>"))
    stop_ids = [e2e_id, eot_id, int(tok.eos_token_id)]
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc: set_gc(model, False)
    model.eval()
    syms_all = []
    for s in range(0, len(prompt_ids_list), 8):
        batch = prompt_ids_list[s:s + 8]
        B = len(batch)
        maxlen = max(len(p) for p in batch)
        pad_id = int(tok.pad_token_id)
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((B, maxlen), dtype=torch.long)
        pos = torch.zeros((B, maxlen), dtype=torch.long)
        for i, p in enumerate(batch):
            ids[i, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
            att[i, maxlen - len(p):] = 1
            pos[i, maxlen - len(p):] = torch.arange(len(p), dtype=torch.long)
        ids = ids.cuda(); att = att.cuda(); pos = pos.cuda()
        decs = [T.TokenDecoder() for _ in range(B)]
        done = [False] * B
        gens = [[] for _ in range(B)]
        sym_tensor = torch.tensor(sym_ids, dtype=torch.long, device="cuda")
        next_pos = (pos[:, -1:] + 1)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            for step in range(max_new):
                next_in = torch.full((B, 1), pad_id, dtype=torch.long, device="cuda")
                for b in range(B):
                    if done[b]: continue
                    sl = logits[b, sym_tensor].float()
                    legal = []
                    for k, s in enumerate(T.SYMBOLS):
                        d2 = copy.deepcopy(decs[b])
                        try:
                            d2.feed(s)
                            if getattr(d2, "error", None): continue
                            if decs[b].state == "START" and s != "<S>": continue
                            legal.append(k)
                        except Exception:
                            continue
                    if not legal:
                        tid = e2e_id
                    else:
                        sub = sl[legal]
                        tid = sym_ids[legal[int(torch.argmax(sub).item())]]
                    decs[b].feed(id2sym[tid])
                    gens[b].append(tid)
                    next_in[b, 0] = tid
                    if decs[b].done or tid in stop_ids:
                        done[b] = True
                if all(done): break
                att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device="cuda")], dim=1)
                cur_pos = next_pos.clone(); next_pos = next_pos + 1
                out = model(input_ids=next_in, attention_mask=att, position_ids=cur_pos, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
        for g in gens:
            ss = []
            for v in g:
                if v == stop_ids[0]:
                    ss.append("<E>"); break
                if v in id2sym: ss.append(id2sym[v])
                else: break
            syms_all.append(ss)
    if was_gc: set_gc(model, True)
    if was_training: model.train()
    return syms_all


def summarize(rows):
    n = max(1, len(rows))
    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows)):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = dict(n=len(sub), syntax=round(sum(x["syntax"] for x in sub)/len(sub), 4), semantic=round(sum(x["semantic"] for x in sub)/len(sub), 4))
    return dict(n=len(rows), syntax=round(sum(r["syntax"] for r in rows)/n, 4),
                semantic=round(sum(r["semantic"] for r in rows)/n, 4),
                exact=round(sum(r["exact"] for r in rows)/n, 4),
                tok_mean=round(float(np.mean([r["n_tokens"] for r in rows])), 3), by_cat=by_cat)


def evaluate_atomic_model(model, tok, rows, maps, tag):
    t0 = time.time()
    tids_list = run_cb_atomic(model, tok, [build_prompt_ids(tok, r["user"]) for r in rows], maps, max_new=36)
    m_only, m_rule = [], []
    n_ch, n_fixed, n_broken = 0, 0, 0
    raw_examples = []
    for r, tids in zip(rows, tids_list):
        m1 = A.eval_atomic(tids, r["dsl"], maps)
        ctids, ch, _ = A.apply_numeric_rules(r["instruction"], tids, maps)
        m2 = A.eval_atomic(ctids, r["dsl"], maps)
        if ch:
            n_ch += 1
            if (not m1["semantic_ok"]) and m2["semantic_ok"]: n_fixed += 1
            if m1["semantic_ok"] and (not m2["semantic_ok"]): n_broken += 1
        m_only.append(dict(id=r["id"], category=r["category"], syntax=m1["syntax_ok"], semantic=m1["semantic_ok"], exact=m1["exact_ok"], n_tokens=len(tids), pred_dsl=m1["dsl"]))
        m_rule.append(dict(id=r["id"], category=r["category"], syntax=m2["syntax_ok"], semantic=m2["semantic_ok"], exact=m2["exact_ok"], n_tokens=len(tids), pred_dsl=m2["dsl"]))
        if len(raw_examples) < 12:
            raw_examples.append(dict(instruction=r["instruction"], gt=r["dsl"], pred=m1["dsl"], pred_rule=m2["dsl"]))
    return dict(model_only=summarize(m_only), with_rule=summarize(m_rule),
                rule_stats=dict(n_changed=n_ch, n_fixed=n_fixed, n_broken=n_broken),
                model_only_rows=m_only, with_rule_rows=m_rule, examples=raw_examples,
                wall_s=round(time.time() - t0, 1), tag=tag)


# Extra two-step training templates strictly disjoint from HELDOUT_POOL & SFT_NEW_POOL
EXTRA_TWO_SUB = [
    "请将 {o} 挪至 {ref} 左边 {d} 厘米处",
    "请将 {o} 挪至 {ref} 右边 {d} 厘米处",
    "把 {o} 移至 {ref} 右边 {d} 厘米的位置",
    "{o} 需要放到 {ref} 左边外侧 {d} 厘米处",
    "{o} 需要放到 {ref} 右边外侧 {d} 厘米处",
    "Make {o} sit {d} cm left of {ref}",
    "Make {o} sit {d} cm right of {ref}",
    "Position {o} at {d} cm on the left side of {ref}",
    "Position {o} at {d} cm on the right side of {ref}",
    "Shift {o} by {d} cm toward the left relative to {ref}",
    "Shift {o} by {d} cm toward the right relative to {ref}",
    "{o} 相对 {ref} 向右偏 {d} cm",
    "{o} 相对 {ref} 向左偏 {d} cm",
]
EXTRA_CONN = [
    "第一步：{p1}。第二步：{p2}。",
    "请先完成（{p1}），随后执行（{p2}）。",
    "Step one: {p1}. Step two: {p2}.",
    "操作顺序为 1) {p1}；2) {p2}。",
    "{p1}，完成后再{p2}。",
    "先 {p1}，再 {p2}，依次进行。",
]


def gen_extra_two(n, seed, forbidden_ins, forbidden_users, by_cat, protected_tpl_strs):
    rng = random.Random(seed)
    assert not (set(EXTRA_TWO_SUB) & set(protected_tpl_strs)), "template overlap with heldout!"
    out = []
    guard = 0
    while len(out) < n and guard < n * 40:
        guard += 1
        rtpl = rng.choice(by_cat["two_step"])
        keys = [k for k in rtpl["objects"].keys() if k in G.CLEAN_OBJ_NAME]
        if len(keys) < 2:
            continue
        o1, o2 = rng.sample(keys, 2)
        oa1 = rng.choice(G.CLEAN_OBJ_NAME[o1]); oa2 = rng.choice(G.CLEAN_OBJ_NAME[o2])

        def mk(o, oa):
            arm = "L" if rtpl["objects"][o][0] < 0 else "R"
            t = rng.choice(EXTRA_TWO_SUB)
            c = rng.choice(list(G.CLEAN_CONT_NAME.keys()))
            cn = rng.choice(G.CLEAN_CONT_NAME[c])
            side_left = ("左" in t) or ("left" in t)
            d = round(rng.uniform(3.4, 12.3), 1) if rng.random() < 0.75 else rng.randint(4, 12)
            phrase = t.format(o=oa, ref=cn, d=G.fmt_num(d))
            dx = -d if side_left else d
            line = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, OFFSET_FROM({c}, {G.fmt_num(dx)}, 0))"
            return phrase, line
        p1, l1 = mk(o1, oa1)
        p2, l2 = mk(o2, oa2)
        conn = rng.choice(EXTRA_CONN)
        instr = conn.format(p1=p1, p2=p2)
        if instr in forbidden_ins:
            continue
        dsl = l1 + "\n" + l2
        u = "\n".join(["Instruction: " + instr if ln.startswith("Instruction:") else ln for ln in rtpl["user"].split("\n")])
        if u in forbidden_users:
            continue
        forbidden_ins.add(instr); forbidden_users.add(u)
        syms = T.encode_dsl(dsl)
        out.append(dict(id=f"ext_{seed}_{len(out):05d}", category="two_step", instruction=instr, user=u, dsl=dsl, token_ids=[T.SYM2IDX[s] for s in syms]))
    return out


def build_sft_data():
    train_rows = [json.loads(l) for l in open(os.path.join(DATA_DIR, "train_p5.jsonl"), encoding="utf-8")]
    orig_test = [json.loads(l) for l in open(os.path.join(DATA_DIR, "test_p5.jsonl"), encoding="utf-8")]
    new_test = [json.loads(l) for l in open("/data/tangzh/f12_work/f1c/new_test_200.jsonl", encoding="utf-8")]
    nt_ins = set(r["instruction"] for r in new_test); nt_user = set(r["user"] for r in new_test)
    ot_ins = set(r["instruction"] for r in orig_test)
    tr_ins = set(r["instruction"] for r in train_rows)
    prot_ins = set(tr_ins | ot_ins | nt_ins)
    forb_user = set(nt_user)

    pert = G._extract_pert_templates(train_rows)
    hard = G.gen_hard_sft(4200, seed=315001, pert_templates=pert, forbidden_ins=set(prot_ins))
    h_rel = [r for r in hard if r["category"] == "relative_single"][:1300]
    h_ho = [r for r in hard if r["category"] == "handoff"][:1100]

    pool_sft = G.gen_pool_rows(1400, seed=315002, pool=G.SFT_NEW_POOL, protected_ins=set(prot_ins), forbidden_users=set(forb_user), unique_ins=False)

    by_cat = {}
    for r in train_rows:
        by_cat.setdefault(r["category"], []).append(r)
    protected_tpls = list(G.HELDOUT_POOL["two_sub"]) + list(G.SFT_NEW_POOL["two_sub"])
    ext_two = gen_extra_two(1200, 315003, set(prot_ins), set(forb_user), by_cat, protected_tpls)

    rng = random.Random(77)
    orig_bal = (rng.sample(by_cat["handoff"], 260) + rng.sample(by_cat["relative_single"], 260)
                + rng.sample(by_cat["two_step"], 320) + rng.sample(by_cat["inside_single"], 130)
                + rng.sample(by_cat["area_single"], 130))

    all_rows = h_rel + h_ho + pool_sft + ext_two + orig_bal
    # strict filter vs test sets
    clean = [r for r in all_rows if r["instruction"] not in nt_ins and r["instruction"] not in ot_ins
             and r["user"] not in nt_user and r["instruction"] not in tr_ins or False]
    # Note: orig_bal are from train_rows so their instruction IS in tr_ins -> allow train_rows overlap for orig_bal only,
    # keep clean logic explicit:
    clean = []
    for r in all_rows:
        if r["instruction"] in nt_ins or r["instruction"] in ot_ins or r["user"] in nt_user:
            continue
        clean.append(r)
    overlap_test_train_instr = len([r for r in clean if r["instruction"] in tr_ins and r not in orig_bal])
    rng.shuffle(clean)
    # label self-consistency check (on token_ids from r["dsl"] converted via encode_dsl_atomic later once maps built)
    stats = dict(total_rows=len(clean), by_cat={}, overlap_instruction_with_test=0, overlap_user_with_test=0,
                 extra_templates_n=len(EXTRA_TWO_SUB), extra_templates_overlap_heldout=len(set(EXTRA_TWO_SUB) & set(G.HELDOUT_POOL["two_sub"])))
    for r in clean:
        stats["by_cat"][r["category"]] = stats["by_cat"].get(r["category"], 0) + 1
    for r in clean:
        if r["instruction"] in (nt_ins | ot_ins): stats["overlap_instruction_with_test"] += 1
        if r["user"] in nt_user: stats["overlap_user_with_test"] += 1
    return clean, orig_test, new_test, stats


def main():
    global MAPS
    t0 = time.time()
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    # build maps using tokenizer (need sym_ids from BRL deltas)
    d_brl = load_file(os.path.join(BRL_CKPT, "p5_token_deltas.safetensors"))
    sym_ids_brl = d_brl["sym_ids"].tolist()
    MAPS = A.build_maps(tok, sym_ids_brl)
    maps = MAPS

    sft_rows, orig_test, new_test, dstats = build_sft_data()
    print("SFT data stats:", json.dumps(dstats, ensure_ascii=False), flush=True)

    # verify 100% label self-consistency with official evaluator
    for r in sft_rows:
        tids = A.encode_dsl_atomic(r["dsl"], maps)
        m = A.eval_atomic(tids, r["dsl"], maps)
        assert m["exact_ok"], (r["dsl"], m)
    print("Label self-consistency 100% verified on", len(sft_rows), "rows", flush=True)

    # Load baked base + BRL LoRA, LoRA-only SFT (NO runtime delta hooks!)
    base, _ = bake_base_with_deltas(os.path.join(BRL_CKPT, "p5_token_deltas.safetensors"))
    model = PeftModel.from_pretrained(base, BRL_CKPT, is_trainable=True)
    model.config.use_cache = False

    num_tids = set(maps["tid_to_u"].keys())
    enc_cache = []
    for r in sft_rows:
        p = build_prompt_ids(tok, r["user"])
        l = A.encode_dsl_atomic(r["dsl"], maps)
        enc_cache.append((p, l))

    m_params = [p for p in model.parameters() if p.requires_grad]
    assert len(m_params) == 448 and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad), "non-LoRA params trainable!"
    print("Trainable params count (pure LoRA):", len(m_params), flush=True)
    opt = torch.optim.AdamW(m_params, lr=4e-5, weight_decay=0.01)

    def sft_loss(batch_enc):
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
                if tid in num_tids:
                    wgt[i, off + len(p) + j] = 2.0
        ids = ids.cuda(); att = att.cuda(); pos = pos.cuda(); lab = lab.cuda(); wgt = wgt.cuda()
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits[:, :-1, :].float()
        target = lab[:, 1:]
        w = wgt[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none", ignore_index=-100).view_as(target)
        m = (target != -100).float()
        return (ce * w * m).sum() / (w * m).sum()

    set_gc(model, True)
    model.train()
    total_steps = math.ceil(len(enc_cache) / 8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-6)
    gstep = 0; loss_log = []
    opt.zero_grad(set_to_none=True)
    order = list(range(len(enc_cache)))
    random.Random(123).shuffle(order)
    micro = 0
    bs = 2; accum = 4
    for i in range(0, len(order), bs):
        bidx = order[i:i + bs]
        loss = sft_loss([enc_cache[j] for j in bidx])
        (loss / accum).backward()
        micro += 1
        if micro % accum == 0 or (i + bs) >= len(order):
            torch.nn.utils.clip_grad_norm_(m_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            gstep += 1; loss_log.append(float(loss.item()))
            if gstep % 25 == 0:
                print(f"[ATOMIC SFT] step {gstep}/{total_steps} loss={np.mean(loss_log[-25:]):.4f} elapsed={time.time()-t0:.0f}s", flush=True)

    ck_dir = os.path.join(WORK, "ckpt_atomic")
    model.save_pretrained(ck_dir, safe_serialization=True)
    in_mem = dict(orig200=evaluate_atomic_model(model, tok, orig_test, maps, "atomic_inmem_orig200"),
                  new200=evaluate_atomic_model(model, tok, new_test, maps, "atomic_inmem_new200"))
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()

    m_reload = load_model_clean(ck_dir, os.path.join(BRL_CKPT, "p5_token_deltas.safetensors"))
    reload_ev = dict(orig200=evaluate_atomic_model(m_reload, tok, orig_test, maps, "atomic_reload_orig200"),
                     new200=evaluate_atomic_model(m_reload, tok, new_test, maps, "atomic_reload_new200"))
    del m_reload
    gc.collect(); torch.cuda.empty_cache()

    # Baseline INIT clean reload on exact same prompts for paired McNemar rows
    base_i, sym_i = bake_base_with_deltas(os.path.join(INIT_CKPT, "p5_token_deltas.safetensors"))
    m_init = PeftModel.from_pretrained(base_i, INIT_CKPT)
    m_init.eval(); m_init.config.use_cache = True
    base_rows = {}
    for name, rows in (("orig200", orig_test), ("new200", new_test)):
        sy_list = run_cb_legacy(m_init, tok, [build_prompt_ids(tok, r["user"]) for r in rows], sym_i, max_new=28)
        brows = []
        for r, sy in zip(rows, sy_list):
            mm = T.eval_symbols(sy, r["dsl"])
            brows.append(dict(id=r["id"], syntax=bool(mm["syntax_ok"]), semantic=bool(mm["semantic_ok"]), exact=bool(mm["exact_ok"]), n_tokens=len(sy)))
        base_rows[name] = dict(summary=summarize(brows), rows=brows)
        print(f"[INIT BASELINE CLEAN {name}]", json.dumps(base_rows[name]["summary"], ensure_ascii=False), flush=True)

    # McNemar exact tests on reload model_only and with_rule vs INIT baseline
    from scipy.stats import binomtest
    def mcn(rows_b, rows_a):
        b = sum(1 for x, y in zip(rows_b, rows_a) if y and not x)  # placeholder replaced below
        pass
    mcn_out = {}
    for name in ("orig200", "new200"):
        for kind in ("model_only", "with_rule"):
            b_ok = [r["semantic"] for r in base_rows[name]["rows"]]
            a_ok = [r["semantic"] for r in reload_ev[name][kind + "_rows"]]
            assert len(b_ok) == len(a_ok) == 200
            win = sum(1 for x, y in zip(b_ok, a_ok) if (not x) and y)
            lose = sum(1 for x, y in zip(b_ok, a_ok) if x and (not y))
            p = float(binomtest(min(win, lose), win + lose, 0.5).pvalue) if (win + lose) > 0 else 1.0
            mcn_out[f"{name}__{kind}_vs_init"] = dict(new_win=win, new_lose=lose, p=p)

    out = dict(
        method="Atomic-integer coordinate tokens (u = round(10*v_cm) + 500 mapped to Llama native single BPE integer token 'u'), 25 structural tokens reused, official T.eval_symbols scoring. LoRA-only SFT on top of BRL LoRA + BRL deltas pre-baked into base weights (no runtime hooks).",
        bias=A.BIAS, n_int_tokens=len(maps["tid_to_u"]), n_struct_tokens=len(maps["struct_s2t"]),
        train_data_stats=dstats, lr=4e-5, numeric_loss_weight=2.0, epochs=1,
        in_memory=in_mem, reload_clean=reload_ev, baseline_init_clean_reload=base_rows, mcnemar_reload_vs_init=mcn_out,
        wall_s=round(time.time() - t0, 1),
    )
    json.dump(out, open(os.path.join(WORK, "atomic_dsl_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    r_o = reload_ev["orig200"]; r_n = reload_ev["new200"]
    print("ATOMIC DONE RELOAD: model_only orig sem=", r_o["model_only"]["semantic"], "new sem=", r_n["model_only"]["semantic"], "tok=", r_o["model_only"]["tok_mean"], r_n["model_only"]["tok_mean"],
          "| with_rule orig=", r_o["with_rule"]["semantic"], "new=", r_n["with_rule"]["semantic"], flush=True)
    print("MCN:", json.dumps(mcn_out), flush=True)


if __name__ == "__main__":
    main()
