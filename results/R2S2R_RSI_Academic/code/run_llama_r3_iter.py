# -*- coding: utf-8 -*-
"""RSI Sequential Round 3 (Iterative evolution from Round-2 best weights, testing marginal convergence).

1) Selects R2-SP starting weights by macro Playground validation SR (never using Exam for selection).
2) Rolls out that current model greedily on a FRESH Playground pool -> its own current failures as rejected.
3) Reference model for DPO = current starting model (Iterative DPO update, Tu et al. COLM2025 arXiv:2503.12854).
4) Three arms from same current init: Iter-AnchorCPD, Weakness-GRPO (curriculum reweighted toward weakest
   categories + zero-success teacher fallback), Iter-CorrSFT-Mix (fresh failures + medium 1:1 core replay).
"""
import os, sys, json, time, random, copy, gc, faulthandler
faulthandler.dump_traceback_later(180, repeat=True)
WORK = "/home/fourdvlab/tzh_rsi_dsl"
sys.path.insert(0, WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import numpy as np
import atomic_dsl as A
import rsi_common as R
import rsi_dsl_data as D
import rsi_dpo as DPO
from run_llama_r2_sp import corrupt_one_coord, differentiable_token_logprobs, reference_token_logprobs_no_grad, run_grpo_hybrid
import math
import torch.nn.functional as F

t0_all = time.time()


def gen_pg_rows(seed, n_core, n_new):
    rng = random.Random(seed)
    pool = []
    while len(pool) < n_core:
        k = D.CORE_KINDS[len(pool) % len(D.CORE_KINDS)]
        pool.append(D.make_row(rng, k, D.POOL_CORE_SFT, "r3_pg_core"))
    while len(pool) < n_core + n_new:
        k = D.NEW_KINDS[(len(pool) - n_core) % len(D.NEW_KINDS)]
        pool.append(D.make_row(rng, k, D.NEW_SKILL_SFT_TPL, "r3_pg_new"))
    return pool


def run_weakness_grpo(m, tok, maps, weak_weights, n_outer=10, p_per_outer=24, G=6, lr=2e-5, beta_kl=0.05, fb_sft_coef=0.3, seed=888):
    t0 = time.time()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_outer * 6, eta_min=lr * 0.3)
    curve = []
    gstep = 0
    total_rollouts = 0
    for it in range(n_outer):
        tp0 = time.time()
        prompts_rows = []
        for k in range(p_per_outer):
            u = rng.random()
            if u < 0.35:
                # sample from weakness-weighted core categories (adversarial curriculum on failure modes)
                cats = [c for c in D.CORE_KINDS]
                wts = [weak_weights.get(c, 1.0) for c in cats]
                cat = rng.choices(cats, weights=wts, k=1)[0]
                pr = D.make_row(rng, cat, D.POOL_CORE_SFT, "wgrpo_core")
            elif u < 0.85:
                cat = D.NEW_KINDS[k % 2]
                pr = D.make_row(rng, cat, D.NEW_SKILL_SFT_TPL, "wgrpo_new")
            else:
                # small mixture of held-out-style paraphrases (POOL_CORE_HELDOUT) for template generalization
                k2 = D.CORE_KINDS[(it + k) % len(D.CORE_KINDS)]
                # build via rel_lr/etc compatible generator: only categories present in POOL_CORE_HELDOUT
                k2 = k2 if k2 in D.POOL_CORE_HELDOUT else "inside"
                pr = D.make_row(rng, k2, D.POOL_CORE_HELDOUT, "wgrpo_heldtpl")
            prompts_rows.append(pr)
        flat_p = [p["user"] for p in prompts_rows for _ in range(G)]
        flat_gt = [p["dsl"] for p in prompts_rows for _ in range(G)]
        pids = [R.build_prompt_ids(tok, u) for u in flat_p]
        tids_all = R.run_cb_atomic(m, tok, pids, maps, max_new=44, batch_size=24, temperature=0.9, seed=seed + it * 100)
        total_rollouts += len(tids_all)
        rewards = [1.0 if A.eval_atomic(tids, gt, maps)["semantic_ok"] else 0.0 for tids, gt in zip(tids_all, flat_gt)]
        tr_items = []
        n_info, n_zero = 0, 0
        cat_sr_sum = {}
        for gi, pr in enumerate(prompts_rows):
            gr_r = rewards[gi * G:(gi + 1) * G]
            mu = sum(gr_r) / G
            c = pr["category"]
            st = cat_sr_sum.setdefault(c, [0.0, 0])
            st[0] += sum(gr_r); st[1] += G
            if mu <= 1e-6:
                n_zero += 1
                gt_t = A.encode_dsl_atomic(pr["dsl"], maps)
                tr_items.append((pids[gi * G], gt_t, 0.0, fb_sft_coef))
            elif mu >= 1.0 - 1e-6:
                pass
            else:
                n_info += 1
                sd = math.sqrt(sum((x - mu) ** 2 for x in gr_r) / G)
                for j in range(G):
                    adv = (gr_r[j] - mu) / (sd + 1e-6)
                    tr_items.append((pids[gi * G + j], tids_all[gi * G + j], adv, 0.0))
        curve.append(dict(it=it, rollout_sr=round(float(np.mean(rewards)), 4), n_info=n_info, n_zero=n_zero,
                          cat_sr={k: round(v[0] / v[1], 3) for k, v in cat_sr_sum.items()}, wall_s=round(time.time() - tp0, 1)))
        print(f"[W-GRPO it {it}] sr={np.mean(rewards):.3f} info={n_info} zero={n_zero} cat_sr={curve[-1]['cat_sr']}", flush=True)

        m.train(); m.config.use_cache = False
        R.set_gc(m, True)
        for inner_ep in range(2):
            order = list(range(len(tr_items)))
            random.Random(seed + it * 41 + inner_ep).shuffle(order)
            opt.zero_grad(set_to_none=True)
            micro = 0; accum = 4; bs = 4
            for i in range(0, len(order), bs):
                sub = [tr_items[j] for j in order[i:i + bs]]
                lp, msk = differentiable_token_logprobs(m, [s[0] for s in sub], [s[1] for s in sub])
                ref_lp, _ = reference_token_logprobs_no_grad(m, [s[0] for s in sub], [s[1] for s in sub])
                ntok = msk.sum(dim=1).clamp(min=1.0)
                adv_t = torch.tensor([float(s[2]) for s in sub], device=lp.device).unsqueeze(1)
                fb_w = torch.tensor([float(s[3]) for s in sub], device=lp.device).unsqueeze(1)
                pg_loss = -(adv_t * lp * msk).sum(dim=1) / ntok
                nll_loss = -(lp * msk).sum(dim=1) / ntok
                logr = (ref_lp - lp).clamp(-20.0, 20.0)
                kl_k3 = (torch.exp(logr) - logr - 1.0) * msk
                loss_per = pg_loss + beta_kl * (kl_k3.sum(dim=1) / ntok) + fb_w * nll_loss
                active = ((torch.abs(adv_t.squeeze(1)) > 1e-8) | (fb_w.squeeze(1) > 0)).float().sum().clamp(min=1.0)
                (loss_per.sum() / active / accum).backward()
                micro += 1
                if micro % accum == 0 or (i + bs) >= len(order):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    gstep += 1
    R.set_gc(m, False)
    m.eval(); m.config.use_cache = True
    return dict(steps=gstep, total_rollouts=total_rollouts, curve=curve, weak_weights=weak_weights, wall_s=round(time.time() - t0, 1))


def eval_pg_macro(model, tok, pg_val, maps):
    pids = [R.build_prompt_ids(tok, r["user"]) for r in pg_val]
    tids = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=16, temperature=0.0)
    by_c = {}
    raw = []
    for r, t in zip(pg_val, tids):
        m = A.eval_atomic(t, r["dsl"], maps)
        by_c.setdefault(r["category"], []).append(1 if m["semantic_ok"] else 0)
        raw.append(1 if m["semantic_ok"] else 0)
    bc = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_c.items())}
    return round(sum(bc.values()) / len(bc), 5), bc, raw


def main():
    suite = json.load(open(os.path.join(WORK, "fixed_exam_suite.json"), encoding="utf-8"))
    sft_rows = json.load(open(os.path.join(WORK, "sft_core_rows.json"), encoding="utf-8"))
    sft0_res = json.load(open(os.path.join(WORK, "rsi_sft0_results.json"), encoding="utf-8"))["results"]
    tok = R.load_tokenizer()
    maps = R.build_llama_maps(tok)

    pg_val = gen_pg_rows(20279901, n_core=120, n_new=80)
    exam_u = set(r["user"] for s in suite.values() for r in s)
    pg_val = [r for r in pg_val if r["user"] not in exam_u]

    # candidate R2-SP checkpoints + SFT0 for reference
    candidates = [
        ("SFT0", os.path.join(WORK, "ckpt_sft0")),
        ("R2_CorrSFT_ReplayBal", os.path.join(WORK, "ckpt_r2_sft_replaybal")),
        ("R2_AnchorCPD", os.path.join(WORK, "ckpt_r2_anchor_cpd")),
        ("R2_GRPO_Hybrid", os.path.join(WORK, "ckpt_r2_grpo_hybrid")),
        # also include R1 CorrSFT for completeness
        ("R1_CorrSFT", os.path.join(WORK, "ckpt_r1_sft")),
    ]
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    sel_scores = {}
    for cname, cdir in candidates:
        if not os.path.exists(cdir):
            continue
        base = AutoModelForCausalLM.from_pretrained(R.BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
        m = PeftModel.from_pretrained(base, cdir)
        m.eval(); m.config.use_cache = True
        mac, bc, _ = eval_pg_macro(m, tok, pg_val, maps)
        sel_scores[cname] = dict(pg_macro=mac, pg_by_cat=bc, dir=cdir)
        print(f"[Select R3 init] {cname} PG macro={mac} by_cat={bc}", flush=True)
        del m, base; gc.collect(); torch.cuda.empty_cache()

    best_cname = max(sel_scores.keys(), key=lambda k: sel_scores[k]["pg_macro"])
    init_dir = sel_scores[best_cname]["dir"]
    print(f"[R3] selected init={best_cname} ({init_dir}) by Playground validation macro SR", flush=True)

    # fresh Playground rollout pool with selected model (greedy) to collect CURRENT failures
    pg_pool = gen_play = gen_pg_rows(20270903, n_core=1400, n_new=1200)
    pg_pool = [r for r in pg_pool if r["user"] not in exam_u]
    base = AutoModelForCausalLM.from_pretrained(R.BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, init_dir)
    model.eval(); model.config.use_cache = True
    pids = [R.build_prompt_ids(tok, r["user"]) for r in pg_pool]
    tids_all = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=16, temperature=0.0)
    del model, base; gc.collect(); torch.cuda.empty_cache()

    fails = []
    cat_st = {}
    for r, tids in zip(pg_pool, tids_all):
        m = A.eval_atomic(tids, r["dsl"], maps)
        st = cat_st.setdefault(r["category"], [0, 0])
        st[1] += 1
        if not m["semantic_ok"]:
            st[0] += 1
            fails.append(dict(user=r["user"], instruction=r["instruction"], gt=r["dsl"], category=r["category"], pred_tids=tids))
    pg_init_sr = {k: round(1.0 - v[0] / v[1], 4) for k, v in cat_st.items()}
    print(f"[R3] current model Playground SR={pg_init_sr}, fails={len(fails)}", flush=True)

    rng_sel = random.Random(20270931)
    by_c = {}
    for f in fails:
        by_c.setdefault(f["category"], []).append(f)
    for k in by_c:
        rng_sel.shuffle(by_c[k])
    chosen = []
    # O(1) bounded round-robin with per-category caps, strictly finite for loop
    cats = sorted(by_c.keys())
    cnt_c = {c: 0 for c in cats}
    print(f'[R3] entering pair selection, cats={len(cats)} fails={len(fails)}', flush=True)
    for _pass in range(250):
        progressed = False
        for c in cats:
            if len(chosen) >= 1200:
                break
            if by_c[c]:
                chosen.append(by_c[c].pop())
                cnt_c[c] += 1
                progressed = True
        if len(chosen) >= 1200 or not progressed:
            break
    if len(chosen) < 1200:
        rest = [f for c in cats for f in by_c[c]]
        rng_sel.shuffle(rest)
        chosen.extend(rest[:1200 - len(chosen)])
    print(f'[R3] pair selection done: n={len(chosen)}', flush=True)
    # de-duplicate
    uq = {}
    for p in chosen:
        uq[p["user"]] = p
    chosen = list(uq.values())
    rng_sel.shuffle(chosen)

    # compute init reference logps for fresh pairs
    print(f"[R3] start precompute ref logps n={len(chosen)}", flush=True)
    pairs_ref = DPO.precompute_ref_logps(init_dir, copy.deepcopy(chosen), maps, batch_size=4)
    print("[R3] precompute ref logps done", flush=True)
    json.dump(pairs_ref, open(os.path.join(WORK, "r3_pairs.json"), "w"), ensure_ascii=False)

    out = dict(
        experiment="RSI Sequential Round 3: on-policy failure-driven evolution from Round-2 best (selected on Playground macro SR)",
        init_selected=best_cname, init_dir=init_dir, selection_scores=sel_scores,
        init_playground_sr_by_cat=pg_init_sr, n_selected_pairs=len(chosen), arms={},
    )
    r2sp_path = os.path.join(WORK, "rsi_round2_sp_results.json")
    r2sp = json.load(open(r2sp_path, encoding="utf-8"))["arms"] if os.path.exists(r2sp_path) else {}

    def clean_eval_and_record(aname, tr, ck):
        ev = R.clean_reload_eval(ck, suite, maps, tok)
        mcn_sft0 = {s: R.compare_semantic(ev[s]["raw_bool"], sft0_res[s]["raw_bool"]) for s in suite}
        out["arms"][aname] = dict(train_info=tr, eval=ev, mcnemar_vs_sft0=mcn_sft0)
        # also compare vs init model on Exam (clean reload init once for paired comparison)
        if "init_exam" not in out:
            out["init_exam"] = R.clean_reload_eval(init_dir, suite, maps, tok)
        mcn_init = {s: R.compare_semantic(ev[s]["raw_bool"], out["init_exam"][s]["raw_bool"]) for s in suite}
        out["arms"][aname]["mcnemar_vs_init"] = mcn_init
        out["arms"][aname]["pg_val_after"] = eval_pg_clean(ck)
        json.dump(out, open(os.path.join(WORK, "rsi_round3_results.json"), "w"), ensure_ascii=False, indent=2)
        print(f"[R3 RESULT] {aname}: " + ", ".join(f"{s}={ev[s]['semantic']}" for s in suite) + f" vs_init={mcn_init} pg_mac={out['arms'][aname]['pg_val_after']['macro']}", flush=True)

    def eval_pg_clean(ck):
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        b = AutoModelForCausalLM.from_pretrained(R.BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
        m = PeftModel.from_pretrained(b, ck)
        m.eval(); m.config.use_cache = True
        mac, bc, _ = eval_pg_macro(m, tok, pg_val, maps)
        del m, b; gc.collect(); torch.cuda.empty_cache()
        return dict(macro=mac, by_cat=bc)

    # Arm 1: reuse completed Arm 1 from backup if available (saves 10 min)
    bkp_path = os.path.join(WORK, "rsi_round3_arm1_backup.json")
    ck1 = os.path.join(WORK, "ckpt_r3_iter_anchor_cpd")
    if os.path.exists(bkp_path) and os.path.exists(ck1):
        bkp = json.load(open(bkp_path, encoding="utf-8"))
        out["arms"]["Iter-AnchorCPD"] = bkp["arms"]["Iter-AnchorCPD"]
        if "init_exam" in bkp:
            out["init_exam"] = bkp["init_exam"]
        print("[R3] Reused completed Arm 1 Iter-AnchorCPD from backup", flush=True)
        json.dump(out, open(os.path.join(WORK, "rsi_round3_results.json"), "w"), ensure_ascii=False, indent=2)
    else:
        # Arm 1: Iter-AnchorCPD (fresh failures + core coord anchors, ref=current init model)
        rng2 = random.Random(20270932)
        by_core = {}
        for r in sft_rows:
            by_core.setdefault(r["category"], []).append(r)
        sel_core = rng2.sample(by_core["handoff_lr"], 100) + rng2.sample([r for c in D.CORE_KINDS if c != "handoff_lr" for r in by_core[c]], 300)
        anc = []
        for r in sel_core:
            bd = corrupt_one_coord(r["dsl"], rng2)
            try:
                bt = A.encode_dsl_atomic(bd, maps)
                gt_t = A.encode_dsl_atomic(r["dsl"], maps)
                if bt != gt_t:
                    anc.append(dict(user=r["user"], gt=r["dsl"], pred_tids=bt, category=r["category"]))
            except Exception:
                pass
        comb = copy.deepcopy(pairs_ref) + anc
        # anc need ref logps computed too; compute in one batch for anc entries only via precompute
        anc_with_ref = DPO.precompute_ref_logps(init_dir, copy.deepcopy(anc), maps, batch_size=4)
        comb = copy.deepcopy(pairs_ref) + anc_with_ref
        m1 = R.new_lora_model(adapter_init_dir=init_dir)
        tr1 = DPO.dpo_train(m1, tok, comb, maps, beta=0.1, lr=2e-5, epochs=1, bs=4, accum=2, seed=301, nll_coef=1.0)
        tr1["n_pairs"] = len(comb)
        ck1 = os.path.join(WORK, "ckpt_r3_iter_anchor_cpd")
        R.save_adapter(m1, ck1)
        del m1; gc.collect(); torch.cuda.empty_cache()
        clean_eval_and_record("Iter-AnchorCPD", tr1, ck1)

    # Arm 2: Weakness-GRPO (curriculum reweighted toward weakest categories)
    weak_w = {}
    for c in D.CORE_KINDS:
        sr = pg_init_sr.get(c, 0.5)
        weak_w[c] = round(1.0 / max(0.08, sr), 3)
    m2 = R.new_lora_model(adapter_init_dir=init_dir)
    tr2 = run_weakness_grpo(m2, tok, maps, weak_w)
    ck2 = os.path.join(WORK, "ckpt_r3_weak_grpo")
    R.save_adapter(m2, ck2)
    del m2; gc.collect(); torch.cuda.empty_cache()
    clean_eval_and_record("Weakness-GRPO", tr2, ck2)

    # Arm 3: Iter-CorrSFT-Mix (fresh failures + medium core replay ratio)
    rep_core = random.Random(20270933).sample(sft_rows, len(chosen))
    m3 = R.new_lora_model(adapter_init_dir=init_dir)
    tr3 = R.lora_sft_train(m3, tok, [dict(user=p["user"], dsl=p["gt"]) for p in chosen] + rep_core,
                           maps, lr=3e-5, epochs=1, bs=4, accum=4, numeric_w=2.0, seed=303)
    tr3["n_replay"] = len(rep_core)
    ck3 = os.path.join(WORK, "ckpt_r3_corr_sft_mix")
    R.save_adapter(m3, ck3)
    del m3; gc.collect(); torch.cuda.empty_cache()
    clean_eval_and_record("Iter-CorrSFT-Mix", tr3, ck3)

    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(os.path.join(WORK, "rsi_round3_results.json"), "w"), ensure_ascii=False, indent=2)
    print("RSI_R3_ALL_DONE wall_s=", out["total_wall_s"], flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
