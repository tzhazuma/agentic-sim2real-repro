# -*- coding: utf-8 -*-
"""Run R3 Arm 2 (Weakness-GRPO) & Arm 3 (Iter-CorrSFT-Mix) directly from saved r3_pairs.json + Arm1 backup.

Avoids re-running prelude; uses pure dict/list construction (no deepcopy) and verified prompt pools.
"""
import os, sys, json, time, math, random, gc, faulthandler
WORK = "/home/fourdvlab/tzh_rsi_dsl"
sys.path.insert(0, WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
faulthandler.dump_traceback_later(180, repeat=True)

import torch
import numpy as np
import atomic_dsl as A
import rsi_common as R
import rsi_dsl_data as D
from run_llama_r2_sp import differentiable_token_logprobs, reference_token_logprobs_no_grad

t0_all = time.time()


def gen_weak_prompts(rng, weak_w, n_prompts=24):
    out = []
    cats = list(D.CORE_KINDS)
    wts = [weak_w.get(c, 1.0) for c in cats]
    held_keys = [k for k in ("inside", "rel_lr", "area", "abs_direct") if k in D.POOL_CORE_HELDOUT]
    for k in range(n_prompts):
        u = rng.random()
        if u < 0.40:
            cat = rng.choices(cats, weights=wts, k=1)[0]
            out.append(D.make_row(rng, cat, D.POOL_CORE_SFT, "wgrpo_core"))
        elif u < 0.85:
            cat = D.NEW_KINDS[k % 2]
            out.append(D.make_row(rng, cat, D.NEW_SKILL_SFT_TPL, "wgrpo_new"))
        else:
            k2 = held_keys[k % len(held_keys)]
            out.append(D.make_row(rng, k2, D.POOL_CORE_HELDOUT, "wgrpo_held"))
    return out


def run_weak_grpo(m, tok, maps, weak_w, n_outer=10, p_per_outer=24, G=6, lr=2e-5, beta_kl=0.05, fb_sft_coef=0.3, seed=888):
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
        prs = gen_weak_prompts(rng, weak_w, p_per_outer)
        flat_p = [p["user"] for p in prs for _ in range(G)]
        flat_gt = [p["dsl"] for p in prs for _ in range(G)]
        pids = [R.build_prompt_ids(tok, u) for u in flat_p]
        tids_all = R.run_cb_atomic(m, tok, pids, maps, max_new=44, batch_size=24, temperature=0.9, seed=seed + it * 100)
        total_rollouts += len(tids_all)
        rewards = [1.0 if A.eval_atomic(tids, gt, maps)["semantic_ok"] else 0.0 for tids, gt in zip(tids_all, flat_gt)]
        tr_items = []
        n_info, n_zero = 0, 0
        cat_sr = {}
        for gi, pr in enumerate(prs):
            gr_r = rewards[gi * G:(gi + 1) * G]
            mu = sum(gr_r) / G
            st = cat_sr.setdefault(pr["category"], [0.0, 0])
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
                          cat_sr={k: round(v[0] / v[1], 3) for k, v in cat_sr.items()}, wall_s=round(time.time() - tp0, 1)))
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
    return dict(steps=gstep, total_rollouts=total_rollouts, curve=curve, weak_weights=weak_w, wall_s=round(time.time() - t0, 1))


def main():
    suite = json.load(open(os.path.join(WORK, "fixed_exam_suite.json"), encoding="utf-8"))
    sft_rows = json.load(open(os.path.join(WORK, "sft_core_rows.json"), encoding="utf-8"))
    sft0_res = json.load(open(os.path.join(WORK, "rsi_sft0_results.json"), encoding="utf-8"))["results"]
    bkp = json.load(open(os.path.join(WORK, "rsi_round3_arm1_backup.json"), encoding="utf-8"))
    pairs_ref = json.load(open(os.path.join(WORK, "r3_pairs.json"), encoding="utf-8"))
    tok = R.load_tokenizer()
    maps = R.build_llama_maps(tok)
    init_dir = bkp["init_dir"]

    out = dict(
        experiment="RSI Sequential Round 3 from R2_AnchorCPD (Arm1 from verified completed run; Arms 2-3 clean rerun)",
        init_selected=bkp.get("init_selected", "R2_AnchorCPD"), init_dir=init_dir,
        selection_scores=bkp.get("selection_scores"), init_playground_sr_by_cat=bkp.get("init_playground_sr_by_cat"),
        init_exam=bkp.get("init_exam"),
        arms={"Iter-AnchorCPD": bkp["arms"]["Iter-AnchorCPD"]},
    )
    ie = out["init_exam"]

    pg_init_sr = out.get("init_playground_sr_by_cat") or {
        "inside": 0.5128, "rel_lr": 0.4744, "handoff_lr": 0.9657, "area": 0.4592,
        "abs_direct": 0.5236, "two_step": 0.2618, "rel_fb": 0.4917, "handoff_rl": 0.99,
    }

    def record(aname, tr, ck):
        ev = R.clean_reload_eval(ck, suite, maps, tok)
        mcn_sft0 = {s: R.compare_semantic(ev[s]["raw_bool"], sft0_res[s]["raw_bool"]) for s in suite}
        mcn_init = {s: R.compare_semantic(ev[s]["raw_bool"], ie[s]["raw_bool"]) for s in suite}
        out["arms"][aname] = dict(train_info=tr, eval=ev, mcnemar_vs_sft0=mcn_sft0, mcnemar_vs_init=mcn_init)
        json.dump(out, open(os.path.join(WORK, "rsi_round3_results.json"), "w"), ensure_ascii=False, indent=2)
        print(f"[R3 RESULT] {aname}: A={ev['ExamA_CompNew']['semantic']} B={ev['ExamB_NewTpl']['semantic']} C={ev['ExamC_NewSkillTpl']['semantic']} mcn_init={mcn_init}", flush=True)

    weak_w = {c: round(1.0 / max(0.08, pg_init_sr.get(c, 0.5)), 3) for c in D.CORE_KINDS}
    m2 = R.new_lora_model(adapter_init_dir=init_dir)
    tr2 = run_weak_grpo(m2, tok, maps, weak_w)
    ck2 = os.path.join(WORK, "ckpt_r3_weak_grpo")
    R.save_adapter(m2, ck2)
    del m2; gc.collect(); torch.cuda.empty_cache()
    record("Weakness-GRPO", tr2, ck2)

    rep_core = random.Random(20270933).sample(sft_rows, min(len(sft_rows), len(pairs_ref)))
    tr_pairs = []
    for p in pairs_ref:
        tr_pairs.append(dict(user=p["user"], dsl=p["gt"]))
    m3 = R.new_lora_model(adapter_init_dir=init_dir)
    tr3 = R.lora_sft_train(m3, tok, tr_pairs + rep_core, maps, lr=3e-5, epochs=1, bs=4, accum=4, numeric_w=2.0, seed=303)
    tr3["n_replay"] = len(rep_core)
    tr3["n_pairs"] = len(tr_pairs)
    ck3 = os.path.join(WORK, "ckpt_r3_corr_sft_mix")
    R.save_adapter(m3, ck3)
    del m3; gc.collect(); torch.cuda.empty_cache()
    record("Iter-CorrSFT-Mix", tr3, ck3)

    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(os.path.join(WORK, "rsi_round3_results.json"), "w"), ensure_ascii=False, indent=2)
    faulthandler.cancel_dump_traceback_later()
    print("RSI_R3_23_ALL_DONE wall_s=", out["total_wall_s"], flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
