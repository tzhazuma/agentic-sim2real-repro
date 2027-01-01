# -*- coding: utf-8 -*-
"""DiGPro (arXiv:2612.32044) vs LoRA-FT and 25% replay on sequential new-skill -> core continual stream.
Runs on 148 (GPU3 via CUDA_VISIBLE_DEVICES=3). 4-bit Llama SFT0 init, matched 2 stages x 400 rows (50 opt steps each).
Also evaluates post-hoc Llama rule contract on saved predictions (zero extra inference).
"""
import os, sys, json, time, random, gc, math, re
import numpy as np

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from math import comb

import atomic_dsl as A
import rsi_dsl_data as D
import rsi_common as R

BASE = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
ROOT = "/mnt/data/tzh_rsi_148"
OUT_JSON = os.path.join(ROOT, "digpro_results.json")
EXAMS = ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def free_mb():
    return int(torch.cuda.mem_get_info()[0] // (1024 * 1024))


def load_sft0_4bit_trainable():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    from peft import prepare_model_for_kbit_training
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    m = PeftModel.from_pretrained(base, f"{ROOT}/ckpt_sft0", is_trainable=True)
    return base, m


def clean_eval_4bit(ck_dir, suite, maps, tok):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    b = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    m = PeftModel.from_pretrained(b, ck_dir)
    m.eval(); m.config.use_cache = True
    ev = R.eval_model_on_suite(m, tok, suite, maps, tag_prefix="digpro_clean_reload")
    del m, b; gc.collect(); torch.cuda.empty_cache()
    return ev


class DiGProState:
    """Exact DiGPro (Algorithm 1 of 2612.32044) with CPU-resident ring buffer (zero extra GPU VRAM)."""

    def __init__(self, params, K=32, eta=0.95, W=10, enabled=True):
        self.K = K; self.eta = eta; self.W = W; self.enabled = enabled
        self.params = params
        self.d = sum(p.numel() for p in params)
        self.V = torch.zeros((K, self.d), dtype=torch.float32, device="cpu")
        self.cursor = 0; self.n = 0; self.t_in_stage = 0
        self.alphas = []; self.ks = []
        self.upd_sq = torch.zeros(self.d, dtype=torch.float32, device="cpu")
        self.theta_prev = torch.cat([p.detach().float().cpu().flatten() for p in params]).clone()

    def reset_stage(self):
        self.V.zero_(); self.cursor = 0; self.n = 0; self.t_in_stage = 0

    def before_step(self):
        if self.enabled:
            g = torch.cat([p.grad.detach().float().cpu().flatten() for p in self.params])
            g_orig = g.clone()
            if self.n >= 2 and self.t_in_stage >= self.W:
                Vn = self.V[:self.n]
                G = Vn @ Vn.T
                lam, Q = torch.linalg.eigh(G)
                lam = lam.clamp(min=0.0)
                order = torch.argsort(lam, descending=True)
                lam = lam[order]; Q = Q[:, order]
                pos = lam > (1e-6 * max(float(lam[0].item()), 1.0))
                lam = lam[pos]; Q = Q[:, pos]
                if lam.numel() > 0:
                    cum = torch.cumsum(lam, 0) / lam.sum().clamp_min(1e-12)
                    k = int(torch.searchsorted(cum, self.eta).item()) + 1
                    k = min(k, int(lam.numel()))
                    U_cols = (Vn.T @ Q[:, :k]) / torch.sqrt(lam[:k]).unsqueeze(0)
                    U_cols, _ = torch.linalg.qr(U_cols)
                    Ug = U_cols.T @ g
                    g_par = U_cols @ Ug
                    gn2 = float(g.pow(2).sum().item()) + 1e-24
                    alpha = min(1.0, max(0.0, float(g_par.pow(2).sum().item()) / gn2))
                    g = g - alpha * g_par
                    self.alphas.append(round(alpha, 5)); self.ks.append(k)
            vn = g_orig / g_orig.norm().clamp_min(1e-12)
            self.V[self.cursor].copy_(vn)
            self.cursor = (self.cursor + 1) % self.K
            self.n = min(self.n + 1, self.K)
            off = 0
            for p in self.params:
                num = p.numel()
                p.grad.copy_(g[off:off + num].view_as(p).to(p.grad.dtype).to(p.device))
                off += num
        self.t_in_stage += 1

    def after_step(self):
        th = torch.cat([p.detach().float().cpu().flatten() for p in self.params])
        dlt = th - self.theta_prev
        self.upd_sq += dlt.pow(2)
        self.theta_prev.copy_(th)

    def dispersion_stats(self):
        s = self.upd_sq
        tot = float(s.sum().item()) + 1e-30
        pr = float(s.sum().item()) ** 2 / max(1e-30, float(s.pow(2).sum().item()))
        topk = int(max(1, int(0.01 * s.numel())))
        top1e = float(torch.topk(s, topk).values.sum().item()) / tot
        return dict(participation_ratio=float(pr), participation_ratio_frac=float(pr / s.numel()), top1pct_update_energy_share=float(top1e))


def train_stage(model, tok, rows, maps, lr, bs, accum, numeric_w, seed, dig_state):
    num_tids = set(maps["tid_to_u"].keys())
    num_tids_list = sorted(num_tids)
    enc = []
    for r in rows:
        p = R.build_prompt_ids(tok, r["user"])
        l = A.encode_dsl_atomic(r["dsl"], maps)
        enc.append((p, l))

    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    R.set_gc(model, True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_ep = math.ceil(len(enc) / (bs * accum))
    epochs = 1
    total_steps = steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=max(lr * 0.1, 1e-6))

    dig_state.reset_stage()
    dig_state.params = params
    t0 = time.time()
    gstep = 0; loss_log = []
    order = list(range(len(enc)))
    random.Random(seed).shuffle(order)
    opt.zero_grad(set_to_none=True)
    micro = 0
    for i in range(0, len(order), bs):
        bidx = order[i:i + bs]
        B = len(bidx)
        maxp = max(len(enc[j][0]) for j in bidx)
        maxl = max(max(len(enc[j][1]) for j in bidx), 8)
        total_len = maxp + maxl
        ids = torch.full((B, total_len), int(tok.pad_token_id), dtype=torch.long)
        att = torch.zeros((B, total_len), dtype=torch.long)
        pos = torch.zeros((B, total_len), dtype=torch.long)
        lab = torch.full((B, total_len), -100, dtype=torch.long)
        for b, j in enumerate(bidx):
            p, l = enc[j]
            ids[b, :len(p)] = torch.tensor(p, dtype=torch.long)
            ids[b, len(p):len(p) + len(l)] = torch.tensor(l, dtype=torch.long)
            att[b, :len(p) + len(l)] = 1
            pos[b, :len(p) + len(l)] = torch.arange(len(p) + len(l), dtype=torch.long)
            lab[b, len(p):len(p) + len(l)] = torch.tensor(l, dtype=torch.long)
        ids = ids.cuda(); att = att.cuda(); pos = pos.cuda(); lab = lab.cuda()
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        target = lab[:, 1:]
        num_ids_t = torch.tensor(num_tids_list, dtype=torch.long, device=target.device)
        is_num = torch.isin(target, num_ids_t)
        w = torch.where(is_num, torch.full_like(target, float(numeric_w), dtype=torch.float32), torch.ones_like(target, dtype=torch.float32))
        w = torch.where(target != -100, w, torch.zeros_like(w))
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none", ignore_index=-100).view_as(target)
        mask_f = (target != -100).float()
        per_row = (ce * w * mask_f).sum(dim=1) / (w * mask_f).sum(dim=1).clamp(min=1.0)
        loss = per_row.mean()
        (loss / accum).backward()
        micro += 1
        if micro % accum == 0 or (i + bs) >= len(order):
            dig_state.before_step()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            dig_state.after_step()
            gstep += 1
            loss_log.append(float(loss.item()))
            if gstep % 10 == 0:
                log(f"[SFT] step {gstep}/{total_steps} loss={np.mean(loss_log[-10:]):.4f} mean_alpha={np.mean(dig_state.alphas[-10:]) if dig_state.alphas else 0:.3f} elapsed={time.time()-t0:.0f}s")
    R.set_gc(model, False)
    model.eval(); model.config.use_cache = True
    ds = dig_state.dispersion_stats()
    return dict(steps=gstep, loss_last50=round(float(np.mean(loss_log[-50:])), 5), wall_s=round(time.time() - t0, 1),
                alpha_mean=round(float(np.mean(dig_state.alphas)), 4) if dig_state.alphas else 0.0,
                k_mean=round(float(np.mean(dig_state.ks)), 2) if dig_state.ks else 0.0, **ds)


def _mc(a, b):
    w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = w + l
    if n == 0:
        return dict(w=w, l=l, p=1.0)
    k = min(w, l); ck = comb(n, k)
    pv = min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    return dict(w=w, l=l, p=pv)


def main():
    t_start = time.time()
    fm = free_mb()
    log("initial free MiB =", fm)
    assert fm >= 12000, f"Insufficient free GPU memory to start safely: {fm} MiB"

    suite = json.load(open(f"{ROOT}/fixed_exam_suite.json", encoding="utf-8"))
    exam_u = set(r["user"] for s in suite.values() for r in s)
    exam_ins = set(r["instruction"] for s in suite.values() for r in s)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)

    new_all = D.build_newskill_teaching(n_total=600, seed=20272101, exclude_instrs=list(exam_ins), exclude_users=list(exam_u))
    stage1_rows = list(new_all[:400])  # 200 rel_fb + 200 handoff_rl

    core_all = D.build_sft_core(n_total=5400, seed=20270110)
    core_clean = []
    seen_u = set()
    for r in core_all:
        if r["user"] in exam_u or r["instruction"] in exam_ins or r["user"] in seen_u:
            continue
        seen_u.add(r["user"]); core_clean.append(r)
        if len(core_clean) >= 800:
            break
    assert len(core_clean) == 800
    stage2_core400 = list(core_clean[:400])
    # Replay25: 300 core + 100 new-skill replay (25% replay of stage-1 pool), total 400 rows
    rng_rep = random.Random(20272199)
    stage2_rep = list(core_clean[:300]) + list(rng_rep.sample(stage1_rows, 100))
    rng_rep.shuffle(stage2_rep)

    out = dict(experiment="DiGPro (arXiv:2612.32044) gradient-space dispersion vs LoRA-FT and 25% replay in sequential new-skill -> core continual SFT",
               hyper=dict(lr=5e-5, bs=2, accum=4, numeric_w=2.0, K=32, eta=0.95, W=10),
               stage_sizes=[len(stage1_rows), 400], arms={})

    configs = [
        ("Seq-LoRA-FT", False, stage2_core400, 20272201, 20272202),
        ("Seq-DiGPro", True, stage2_core400, 20272201, 20272202),
        ("Seq-Replay25", False, stage2_rep, 20272201, 20272202),
    ]
    for name, use_dig, s2rows, s1seed, s2seed in configs:
        log(f"=== START ARM {name} ===")
        base, m = load_sft0_4bit_trainable()
        dig_state = DiGProState([p for p in m.parameters() if p.requires_grad], K=32, eta=0.95, W=10, enabled=use_dig)
        tr1 = train_stage(m, tok, stage1_rows, maps, lr=5e-5, bs=2, accum=4, numeric_w=2.0, seed=s1seed, dig_state=dig_state)
        tr2 = train_stage(m, tok, s2rows, maps, lr=5e-5, bs=2, accum=4, numeric_w=2.0, seed=s2seed, dig_state=dig_state)
        ck = f"{ROOT}/ckpt_digpro_{name}"
        os.makedirs(ck, exist_ok=True)
        R.save_adapter(m, ck)
        del m, base, dig_state; gc.collect(); torch.cuda.empty_cache()
        ev = clean_eval_4bit(ck, suite, maps, tok)
        out["arms"][name] = dict(train_s1=tr1, train_s2=tr2, eval=ev, ckpt=ck)
        json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"[{name}] A={ev['ExamA_CompNew']['semantic']:.4f} B={ev['ExamB_NewTpl']['semantic']:.4f} C={ev['ExamC_NewSkillTpl']['semantic']:.4f} | R->L={ev['ExamC_NewSkillTpl']['by_cat']['handoff_rl']['semantic']:.3f} fb={ev['ExamC_NewSkillTpl']['by_cat']['rel_fb']['semantic']:.3f} | disp={tr2['top1pct_update_energy_share']:.4f}")

    # Pairwise McNemar vs Seq-LoRA-FT and rule contract post-hoc on saved predictions
    base_ev = out["arms"]["Seq-LoRA-FT"]["eval"]
    src = open(f"{ROOT}/run_harness_rsi_4bit.py", encoding="utf-8").read()
    i0 = src.index("def apply_rule_contract(")
    i1 = src.index("def plan_to_tids(")
    ns = {"re": re}
    exec(src[i0:i1], ns)
    fn_rule = ns["apply_rule_contract_full"]

    out["pairwise_vs_loraft"] = {}
    out["rule_posthoc"] = {}
    for name in out["arms"]:
        ev = out["arms"][name]["eval"]
        out["pairwise_vs_loraft"][name] = {s: _mc(ev[s]["raw_bool"], base_ev[s]["raw_bool"]) for s in EXAMS}
        r_out = {}
        for s in EXAMS:
            ok = 0; n = len(ev[s]["preds"]); rw = []
            for p in ev[s]["preds"]:
                pd = p.get("pred") or ""
                rok = False
                if pd:
                    cd = fn_rule(pd, p["user"])
                    try:
                        import p5_tokens as PT
                        rok = bool(PT.eval_symbols(PT.encode_dsl(cd), p["gt"], tol=0.5)["semantic_ok"])
                    except Exception:
                        rok = False
                ok += int(rok); rw.append(1 if rok else 0)
            r_out[s] = dict(semantic=round(ok / n, 4), mc_vs_alone=_mc(rw, ev[s]["raw_bool"]))
        out["rule_posthoc"][name] = r_out
        log(f"[posthoc rule] {name}: " + " / ".join(f"{s}={r_out[s]['semantic']:.4f}" for s in EXAMS))

    out["total_wall_s"] = round(time.time() - t_start, 1)
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("DIGPRO_DONE total_wall_s=", out["total_wall_s"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc()
        sys.exit(1)
