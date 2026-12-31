# -*- coding: utf-8 -*-
"""RSI Round 2 (stability-plasticity / anti-forgetting) from clean SFT0 on Llama-3.1-8B.

Triggered by Round 1 finding: CorrSFT acquires new skills (ExamC 0->69.5%, handoff_rl 97%) but forgets
core handoff_lr (100%->0%); pure DPO without NLL collapses coordinate grounding to 0%.
Three mechanism arms (controlled, same SFT0 init, isolated Exam A/B/C with paired McNemar):
  1) CorrSFT-ReplayBal : lr=2e-5, 1:1 core replay balanced across 6 core categories (incl. handoff_lr).
  2) Anchor-CPD        : DPO(beta=0.1, nll_coef=1.0, lr=3e-5) on 1200 R1 pairs + 400 core coordinate-only anchor pairs
                         (rejected differs ONLY in numeric coordinate tokens, never in handoff/grammar tokens).
  3) GRPO-Hybrid       : on-policy GRPO with verifiable semantic reward on mixed-success groups (ICML26
                         Retaining by Doing 2510.18874; RaPO 2507.05386 RIF-style advantage filtering)
                         + ground-truth NLL fallback on all-zero groups + K3 KL-to-SFT0 anchor.
"""
import os, sys, json, time, math, random, copy, gc, re
WORK = "/home/fourdvlab/tzh_rsi_dsl"
sys.path.insert(0, WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
import numpy as np
import atomic_dsl as A
import rsi_common as R
import rsi_dsl_data as D
import rsi_dpo as DPO

t0_all = time.time()
OUTP = os.path.join(WORK, "rsi_round2_sp_results.json")


def corrupt_one_coord(dsl_str, rng):
    nums = list(re.finditer(r"-?\d+\.\d", dsl_str))
    if not nums:
        return dsl_str
    m = rng.choice(nums)
    old = float(m.group(0))
    delta = rng.choice([-2.5, -2.0, -1.5, -1.2, 1.2, 1.5, 2.0, 2.5])
    new = round(max(-48.0, min(48.0, old + delta)), 1)
    s = dsl_str[:m.start()] + f"{new:.1f}" + dsl_str[m.end():]
    return s


def differentiable_token_logprobs(model, prompts, targets, pad_id=128001):
    """Returns differentiable per-token logprobs tensor [B, T_max] and mask (0/1), padded by -100."""
    B = len(prompts)
    seqs = [list(p) + list(t) for p, t in zip(prompts, targets)]
    maxl = max(len(s) for s in seqs)
    ids = torch.full((B, maxl), pad_id, dtype=torch.long)
    att = torch.zeros((B, maxl), dtype=torch.long)
    lab = torch.full((B, maxl), -100, dtype=torch.long)
    for i, (p, t) in enumerate(zip(prompts, targets)):
        s = p + t
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
        if len(t) > 0:
            lab[i, len(p):len(p) + len(t)] = torch.tensor(t, dtype=torch.long)
    dev = next(model.parameters()).device
    ids = ids.to(dev); att = att.to(dev); lab = lab.to(dev)
    out = model(input_ids=ids, attention_mask=att, use_cache=False)
    logits = out.logits[:, :-1, :]
    lab_s = lab[:, 1:]
    T = lab_s.shape[1]
    lps = []
    masks = []
    for c0 in range(0, T, 64):
        lc = lab_s[:, c0:c0 + 64]
        cl = logits[:, c0:c0 + 64, :].float()
        mask = (lc != -100).float()
        idx_c = lc.clamp(min=0).unsqueeze(-1)
        lt = cl.gather(2, idx_c).squeeze(-1)
        lp = (lt - torch.logsumexp(cl, dim=-1)) * mask
        lps.append(lp)
        masks.append(mask)
    return torch.cat(lps, dim=1), torch.cat(masks, dim=1)


@torch.no_grad()
def reference_token_logprobs_no_grad(model, prompts, targets, pad_id=128001):
    with model.disable_adapter():
        with torch.no_grad():
            lps, masks = differentiable_token_logprobs(model, prompts, targets, pad_id)
            return lps.detach(), masks.detach()


def run_grpo_hybrid(m, tok, maps, n_outer=10, p_per_outer=24, G=6, lr=2e-5, beta_kl=0.05, fb_sft_coef=0.3, seed=777):
    t0 = time.time()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_outer * 6, eta_min=lr * 0.3)
    curve = []
    gstep = 0
    total_rollouts = 0
    core_r_hist, new_r_hist = [], []
    for it in range(n_outer):
        tp0 = time.time()
        # fresh prompts: half core, half new-skill (NEW_SKILL_SFT_TPL)
        prompts_rows = []
        for k in range(p_per_outer):
            if k % 2 == 0:
                cat = D.CORE_KINDS[(it * (p_per_outer // 2) + k // 2) % len(D.CORE_KINDS)]
                pr = D.make_row(rng, cat, D.POOL_CORE_SFT, "grpo_core")
            else:
                cat = D.NEW_KINDS[(it * (p_per_outer // 2) + k // 2) % len(D.NEW_KINDS)]
                pr = D.make_row(rng, cat, D.NEW_SKILL_SFT_TPL, "grpo_new")
            prompts_rows.append(pr)
        # rollout G samples per prompt
        flat_p = [p["user"] for p in prompts_rows for _ in range(G)]
        flat_gt = [p["dsl"] for p in prompts_rows for _ in range(G)]
        pids = [R.build_prompt_ids(tok, u) for u in flat_p]
        tids_all = R.run_cb_atomic(m, tok, pids, maps, max_new=44, batch_size=24, temperature=0.9, seed=seed + it * 100)
        total_rollouts += len(tids_all)
        rewards = [1.0 if A.eval_atomic(tids, gt, maps)["semantic_ok"] else 0.0 for tids, gt in zip(tids_all, flat_gt)]
        # build training items
        tr_items = []
        core_rs, new_rs = [], []
        n_inform_groups, n_zero_groups, n_allpass_groups = 0, 0, 0
        for gi, pr in enumerate(prompts_rows):
            sl = slice(gi * G, (gi + 1) * G)
            gr_r = rewards[sl]
            mu = sum(gr_r) / G
            is_new = pr["category"] in ("rel_fb", "handoff_rl")
            (new_rs if is_new else core_rs).extend(gr_r)
            if mu <= 1e-6:
                n_zero_groups += 1
                # zero-success group -> teacher ground-truth fallback SFT with KL anchor
                gt_t = A.encode_dsl_atomic(pr["dsl"], maps)
                tr_items.append((R.build_prompt_ids(tok, pr["user"]), gt_t, 0.0, fb_sft_coef, "sft_fb"))
            elif mu >= 1.0 - 1e-6:
                n_allpass_groups += 1  # skip all-correct groups (zero advantage, RIF filtering)
            else:
                n_inform_groups += 1
                var = sum((x - mu) ** 2 for x in gr_r) / G
                sd = math.sqrt(var)
                for j in range(G):
                    if rewards[gi * G + j] in (0.0, 1.0):
                        # keep all samples in mixed group with group-normalized advantage
                        adv = (rewards[gi * G + j] - mu) / (sd + 1e-6)
                        tr_items.append((pids[gi * G + j], tids_all[gi * G + j], adv, 0.0, "pg"))
        core_mu = float(np.mean(core_rs)) if core_rs else 0.0
        new_mu = float(np.mean(new_rs)) if new_rs else 0.0
        core_r_hist.append(round(core_mu, 4))
        new_r_hist.append(round(new_mu, 4))

        # gradient updates over collected items (2 inner passes)
        m.train(); m.config.use_cache = False
        R.set_gc(m, True)
        n_opt_steps_this = 0
        for inner_ep in range(2):
            order = list(range(len(tr_items)))
            random.Random(seed + it * 37 + inner_ep).shuffle(order)
            opt.zero_grad(set_to_none=True)
            micro = 0
            accum = 4
            bs = 4
            for i in range(0, len(order), bs):
                sub = [tr_items[j] for j in order[i:i + bs]]
                lp, msk = differentiable_token_logprobs(m, [s[0] for s in sub], [s[1] for s in sub])
                ref_lp, _ = reference_token_logprobs_no_grad(m, [s[0] for s in sub], [s[1] for s in sub])
                ntok = msk.sum(dim=1).clamp(min=1.0)
                adv_t = torch.tensor([float(s[2]) for s in sub], device=lp.device).unsqueeze(1)
                fb_w = torch.tensor([float(s[3]) for s in sub], device=lp.device).unsqueeze(1)
                pg_loss = -(adv_t * lp * msk).sum(dim=1) / ntok
                nll_loss = -(lp * msk).sum(dim=1) / ntok
                # K3 unbiased KL estimator exp(ref-cur) - (ref-cur) - 1 >= 0
                logr = (ref_lp - lp).clamp(-20.0, 20.0)
                kl_k3 = (torch.exp(logr) - logr - 1.0) * msk
                kl_per_seq = kl_k3.sum(dim=1) / ntok
                loss_per = pg_loss + beta_kl * kl_per_seq + fb_w * nll_loss
                # normalize by count of active rows
                active = ((torch.abs(adv_t.squeeze(1)) > 1e-8) | (fb_w.squeeze(1) > 0)).float().sum().clamp(min=1.0)
                loss = loss_per.sum() / active / accum
                loss.backward()
                micro += 1
                if micro % accum == 0 or (i + bs) >= len(order):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    gstep += 1
                    n_opt_steps_this += 1
        curve.append(dict(it=it, rollout_core_sr=round(core_mu, 4), rollout_new_sr=round(new_mu, 4),
                          n_inform_groups=n_inform_groups, n_zero_groups=n_zero_groups, n_allpass_groups=n_allpass_groups,
                          opt_steps=n_opt_steps_this, wall_s=round(time.time() - tp0, 1)))
        print(f"[GRPO it {it}] rollout core_sr={core_mu:.3f} new_sr={new_mu:.3f} inform={n_inform_groups} zero={n_zero_groups} allpass={n_allpass_groups} opt_steps={n_opt_steps_this} t={time.time()-tp0:.0f}s", flush=True)
        json.dump(curve, open(os.path.join(WORK, "grpo_curve_checkpoint.json"), "w"), indent=2)
    R.set_gc(m, False)
    m.eval(); m.config.use_cache = True
    return dict(steps=gstep, n_outer=n_outer, p_per_outer=p_per_outer, G=G, total_rollouts=total_rollouts,
                beta_kl=beta_kl, lr=lr, fb_sft_coef=fb_sft_coef, curve=curve, wall_s=round(time.time() - t0, 1))


def main():
    suite = json.load(open(os.path.join(WORK, "fixed_exam_suite.json"), encoding="utf-8"))
    sft_rows = json.load(open(os.path.join(WORK, "sft_core_rows.json"), encoding="utf-8"))
    pairs_r1 = json.load(open(os.path.join(WORK, "r1_fixed_pairs.json"), encoding="utf-8"))[:1200]
    sft0_res = json.load(open(os.path.join(WORK, "rsi_sft0_results.json"), encoding="utf-8"))["results"]
    sft0_dir = os.path.join(WORK, "ckpt_sft0")
    tok = R.load_tokenizer()
    maps = R.build_llama_maps(tok)

    out = dict(
        experiment="RSI Round 2 stability-plasticity / anti-forgetting controlled comparison from same clean SFT0 init",
        sft0_sem={k: sft0_res[k]["semantic"] for k in suite},
        arms={},
    )
    r1_path = os.path.join(WORK, "rsi_round1_results.json")
    r1_data = json.load(open(r1_path, encoding="utf-8")) if os.path.exists(r1_path) else {}
    if r1_data and "arms" in r1_data:
        out["r1_reference_sem"] = {an: ad["eval"] and {s: ad["eval"][s]["semantic"] for s in suite} for an, ad in r1_data["arms"].items() if isinstance(ad.get("eval"), dict)}

    def record(arm_name, tr_info, ck_dir):
        ev = R.clean_reload_eval(ck_dir, suite, maps, tok)
        mcn_vs_sft0 = {s: R.compare_semantic(ev[s]["raw_bool"], sft0_res[s]["raw_bool"]) for s in suite}
        mcn_vs_r1corr = {}
        if r1_data and "CorrSFT" in r1_data.get("arms", {}):
            r1c_ev = r1_data["arms"]["CorrSFT"]["eval"]
            mcn_vs_r1corr = {s: R.compare_semantic(ev[s]["raw_bool"], r1c_ev[s]["raw_bool"]) for s in suite}
        out["arms"][arm_name] = dict(train_info=tr_info, eval=ev, mcnemar_vs_sft0=mcn_vs_sft0, mcnemar_vs_r1_corrSFT=mcn_vs_r1corr)
        json.dump(out, open(OUTP, "w"), ensure_ascii=False, indent=2)
        print(f"[R2-SP RESULT] {arm_name}: " + ", ".join(f"{s}={ev[s]['semantic']}" for s in suite) + f" mcn_vs_sft0={mcn_vs_sft0}", flush=True)

    # Arm 1: CorrSFT-ReplayBal
    t1 = time.time()
    rng1 = random.Random(20270601)
    by_core_cat = {}
    for r in sft_rows:
        by_core_cat.setdefault(r["category"], []).append(r)
    rep_bal = []
    for cat in D.CORE_KINDS:
        pool_c = by_core_cat.get(cat, [])
        rep_bal.extend(rng1.sample(pool_c, min(200, len(pool_c))))
    # top up to 1200 from sft_rows if needed
    if len(rep_bal) < 1200:
        rep_bal += rng1.sample(sft_rows, min(len(sft_rows), 1200 - len(rep_bal)))
    rng1.shuffle(rep_bal)
    m1 = R.new_lora_model(adapter_init_dir=sft0_dir)
    tr1 = R.lora_sft_train(m1, tok, [dict(user=p["user"], dsl=p["gt"]) for p in pairs_r1] + rep_bal,
                           maps, lr=2e-5, epochs=1, bs=4, accum=4, numeric_w=2.0, seed=201)
    ck1 = os.path.join(WORK, "ckpt_r2_sft_replaybal")
    R.save_adapter(m1, ck1)
    del m1; gc.collect(); torch.cuda.empty_cache()
    record("CorrSFT-ReplayBal", tr1, ck1)

    # Arm 2: Anchor-CPD (nll_coef=1.0 + 400 core coordinate-only anchor pairs)
    rng2 = random.Random(20270602)
    handoff_pool = by_core_cat.get("handoff_lr", [])
    core_pool_rest = [r for c in D.CORE_KINDS if c != "handoff_lr" for r in by_core_cat.get(c, [])]
    sel_core = rng2.sample(handoff_pool, 100) + rng2.sample(core_pool_rest, 300)
    anchor_pairs = []
    for r in sel_core:
        bad_dsl = corrupt_one_coord(r["dsl"], rng2)
        try:
            bad_t = A.encode_dsl_atomic(bad_dsl, maps)
            gt_t = A.encode_dsl_atomic(r["dsl"], maps)
            if bad_t == gt_t:
                continue
        except Exception:
            continue
        anchor_pairs.append(dict(user=r["user"], gt=r["dsl"], pred_tids=bad_t, category=r["category"] + "_coordanchor"))
    comb_pairs = copy.deepcopy(pairs_r1) + anchor_pairs
    print(f"[Anchor-CPD] total pref pairs={len(comb_pairs)} (core coord anchor added={len(anchor_pairs)})", flush=True)
    comb_pairs = DPO.precompute_ref_logps(sft0_dir, comb_pairs, maps, batch_size=4)
    m2 = R.new_lora_model(adapter_init_dir=sft0_dir)
    tr2 = DPO.dpo_train(m2, tok, comb_pairs, maps, beta=0.1, lr=3e-5, epochs=1, bs=4, accum=2, seed=202, nll_coef=1.0)
    tr2["n_core_coord_anchor_pairs"] = len(anchor_pairs)
    ck2 = os.path.join(WORK, "ckpt_r2_anchor_cpd")
    R.save_adapter(m2, ck2)
    del m2; gc.collect(); torch.cuda.empty_cache()
    record("Anchor-CPD", tr2, ck2)

    # Arm 3: GRPO-Hybrid (on-policy verifiable RL + zero-success SFT fallback + KL anchor)
    m3 = R.new_lora_model(adapter_init_dir=sft0_dir)
    tr3 = run_grpo_hybrid(m3, tok, maps)
    ck3 = os.path.join(WORK, "ckpt_r2_grpo_hybrid")
    R.save_adapter(m3, ck3)
    del m3; gc.collect(); torch.cuda.empty_cache()
    record("GRPO-Hybrid", tr3, ck3)

    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(OUTP, "w"), ensure_ascii=False, indent=2)
    print("RSI_R2_SP_ALL_DONE wall_s=", out["total_wall_s"], flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
