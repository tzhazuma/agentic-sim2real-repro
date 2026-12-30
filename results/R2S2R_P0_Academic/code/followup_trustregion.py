# -*- coding: utf-8 -*-
"""Follow-up mechanism diagnostic after F-CORR C-State collapse: window filtering vs low-LR + L2-SP anchor."""
import os
import sys
import time
import json
import copy
from math import comb

sys.path.insert(0, "/home/fourdvlab/tzh_f_corr_v2")
import numpy as np
import torch

import corr_coevo as C
from nets import Actor, actor_to_numpy

OUT_DIR = "/home/fourdvlab/tzh_f_corr_v2"


def exact_two_sided_p(b, c):
    b = int(b); c = int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    ck = comb(n, k)
    num = sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck)
    return min(1.0, float(num) / float(2 ** n))


def train_l2sp(init_state_dict, obs, act, w, seed, epochs, lr, l2_lam, batch=512, ema=0.99, w0_ref=None, l2_tensors0=None):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    actor = Actor()
    actor.load_state_dict({k: v.detach().clone() if torch.is_tensor(v) else v for k, v in init_state_dict.items()})
    actor.train()
    shadow = {k: torch.zeros_like(v) for k, v in actor.named_parameters()}
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    ot = torch.from_numpy(obs.astype(np.float32))
    at = torch.from_numpy(act.astype(np.float32))
    wt = torch.from_numpy(w.astype(np.float32))
    batch = min(int(batch), len(ot))
    idx_diag = torch.randperm(len(ot))[:min(4096, len(ot))]
    with torch.no_grad():
        mu_b, _ = actor(ot[idx_diag])
        se = ((mu_b[:, :5] - at[idx_diag][:, :5]) ** 2).mean(dim=1)
        loss_before = float((se * wt[idx_diag]).sum() / wt[idx_diag].sum())
    step = 0
    for _ in range(epochs):
        perm = torch.randperm(len(ot))
        for s in range(0, len(ot) - batch + 1, batch):
            b = perm[s:s + batch]
            mu, _ = actor(ot[b])
            se = ((mu[:, :5] - at[b][:, :5]) ** 2).mean(dim=1)
            loss = (se * wt[b]).sum() / wt[b].sum()
            if l2_lam > 0 and l2_tensors0 is not None:
                reg = sum(((p - l2_tensors0[name]) ** 2).sum() for name, p in actor.named_parameters() if name in l2_tensors0)
                loss = loss + l2_lam * reg
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in actor.named_parameters():
                    shadow[k].mul_(ema).add_(v.detach(), alpha=1.0 - ema)
            step += 1
    bc = 1.0 - ema ** max(1, step)
    model_ema = copy.deepcopy(actor).eval()
    with torch.no_grad():
        for k, v in model_ema.named_parameters():
            v.copy_(shadow[k] / bc)
    w_np = actor_to_numpy(model_ema)
    p_l2 = float(np.sqrt(sum(float(((w_np[k] - w0_ref[k]) ** 2).sum()) for k in ("W1", "b1", "W2", "b2", "Wmu", "bmu"))))
    return w_np, dict(steps=step, loss_before=round(loss_before, 6), param_l2_diff_from_pi0=round(p_l2, 4))


def summarize_sets(res, fixed, spans, suite_sets, levels):
    out = {}
    raw = {}
    for sname in suite_sets:
        st, en = spans[sname]
        succ = [1 if res[st + i][0] else 0 for i in range(len(fixed[sname]))]
        raw[sname] = succ
        out[sname] = round(sum(succ) / max(1, len(succ)), 4)
    lad = sum(out[str(x)] for x in levels) / len(levels)
    crit_sets = [str(x) for x in levels if 0.2 <= out[str(x)] <= 0.8] or [str(x) for x in levels]
    crit = sum(out[k] for k in crit_sets) / len(crit_sets)
    main_sets = [str(x) for x in levels] + ["PhysHard", "PhysStress"]
    mp_succ = sum(sum(raw[k]) for k in main_sets)
    mp_n = sum(len(raw[k]) for k in main_sets)
    return dict(lad=round(lad, 4), crit=round(crit, 4), held=out["HeldoutExam"], play=out["PlaygroundEval"],
                lvl1=out["1.0"], main_pooled_sr=round(mp_succ / mp_n, 4)), raw


def mcnemar_pair(raw_a_sd, raw_b_sd, sets):
    tot_b = tot_c = 0
    for sd in ("0", "1"):
        for k in sets:
            a_l = raw_a_sd[sd][k]; b_l = raw_b_sd[sd][k]
            tot_b += sum(1 for x, y in zip(a_l, b_l) if x and not y)
            tot_c += sum(1 for x, y in zip(a_l, b_l) if (not x) and y)
    n = sum(len(raw_a_sd["0"][k]) + len(raw_a_sd["1"][k]) for k in sets)
    return dict(b=int(tot_b), c=int(tot_c), p=exact_two_sided_p(tot_b, tot_c), n_pairs=int(n))


def main():
    t_start = time.time()
    fixed = C.make_fixed_sets(n_per=C.CFG["n_per_level"], n_hard=C.CFG["n_physhard"], n_stress=C.CFG["n_physstress"])
    fixed["HeldoutExam"] = C.make_heldout_exam(C.HELDOUT_EXAM)
    fixed["PlaygroundEval"] = C.make_playground_eval(C.PLAY_EVAL)
    flat, spans = C.build_suite_items(fixed)
    C.spans_of = spans
    suite_sets = [str(x) for x in C.LEVELS] + ["PhysHard", "PhysStress", "HeldoutExam", "PlaygroundEval"]
    main_sets = [str(x) for x in C.LEVELS] + ["PhysHard", "PhysStress"]

    a0, _, _ = C.load_actor(C.PI0, map_location="cpu")
    w0 = C.actor_to_numpy(a0)
    pi0_state = {k: v.detach().clone() for k, v in a0.state_dict().items()}
    w0_ref = {k: np.array(w0[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2", "Wmu", "bmu")}
    l2_tensors0 = {k: v.detach().clone() for k, v in a0.state_dict().items()}

    res0 = C.eval_many([w0], flat, workers=16)[0]
    b0_sum, b0_raw_single = summarize_sets(res0, fixed, spans, suite_sets, C.LEVELS)
    b0_raw_sd = {"0": b0_raw_single, "1": b0_raw_single}
    print("B0 summary:", b0_sum, flush=True)

    rng = np.random.default_rng(799001)
    base_items = [C._sample_playground(rng) for _ in range(520)]
    eps_all = C.student_rollout_batch(w0, base_items, workers=16, chunk_size=4, ep_id0=700000)
    fails_all, succs_all = [], []
    for e in eps_all:
        if e["ok"]:
            succs_all.append(e)
        else:
            e["feat"] = C.extract_features(e)
            e["_attr"] = C.rule_attribution(e, e["feat"])
            fails_all.append(e)
    print(f"Shared rollout pool: {len(eps_all)} episodes, fails={len(fails_all)}, succs={len(succs_all)}", flush=True)

    z = np.load(C.BASE_DATA)
    n_rep = C.CFG["n_replay"]
    r_idx = np.random.default_rng(C.CFG["replay_rng_seed"]).choice(len(z["obs"]), size=n_rep, replace=False)
    r_obs = z["obs"][r_idx].astype(np.float32)
    r_act = z["act"][r_idx].astype(np.float32)

    tobs, tact, _tmeta = C.collect_teacher(lambda rg: C._sample_playground(rg), 6000, 798001, workers=16)
    print(f"On-policy teacher pool for hybrid: {len(tobs)} transitions", flush=True)

    N = 8000

    def fail_window_indices():
        widx = []
        for ei, e in enumerate(fails_all):
            t0w, t1w = e["_attr"]["critical_phase_window"]
            lo = max(0, int(t0w) - 4); hi = min(e["nst"] - 1, int(t1w))
            for t in range(lo, hi + 1):
                widx.append((ei, t))
        return widx

    widx_cache = fail_window_indices()

    def make_mix(seed_rng, mode):
        rs = np.random.default_rng(seed_rng)
        obs_l, act_l, w_l = [], [], []
        if mode in ("R0_AllFail_w25_lr2e4", "R2_TrustRegion"):
            nf = int(N * 0.75); ns = N - nf
            fidx = [(ei, t) for ei, e in enumerate(fails_all) for t in range(e["nst"])]
            sidx = [(ei, t) for ei, e in enumerate(succs_all) for t in range(e["nst"])]
            sf = [fidx[i] for i in rs.choice(len(fidx), size=nf, replace=True)]
            ss = [sidx[i] for i in rs.choice(len(sidx), size=ns, replace=True)]
            for ei, t in sf:
                e = fails_all[ei]
                t0w, t1w = e["_attr"]["critical_phase_window"]
                obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t]); w_l.append(2.5 if (t0w <= t <= t1w) else 1.0)
            for ei, t in ss:
                e = succs_all[ei]
                obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t]); w_l.append(1.0)
        elif mode in ("R1_WindowFilterOnly", "R3_Combined"):
            nf = int(N * 0.75); ns = N - nf
            sidx = [(ei, t) for ei, e in enumerate(succs_all) for t in range(e["nst"])]
            sf = [widx_cache[i] for i in rs.choice(len(widx_cache), size=nf, replace=True)]
            ss = [sidx[i] for i in rs.choice(len(sidx), size=ns, replace=True)]
            for ei, t in sf:
                e = fails_all[ei]
                obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t]); w_l.append(1.0)
            for ei, t in ss:
                e = succs_all[ei]
                obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t]); w_l.append(1.0)
        elif mode == "R4_DAggerHybrid":
            nh = N // 2; nf = N - nh
            tsel = rs.choice(len(tobs), size=nh, replace=False)
            for ti in tsel:
                obs_l.append(tobs[ti]); act_l.append(tact[ti]); w_l.append(1.0)
            fs = [widx_cache[i] for i in rs.choice(len(widx_cache), size=nf, replace=True)]
            for ei, t in fs:
                e = fails_all[ei]
                obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t]); w_l.append(1.0)
        return (np.asarray(obs_l, np.float32), np.asarray(act_l, np.float32), np.asarray(w_l, np.float32))

    VARIANTS = [
        ("R0_AllFail_w25_lr2e4", "R0_AllFail_w25_lr2e4", 2e-4, 25, 0.0),
        ("R1_WindowFilterOnly", "R1_WindowFilterOnly", 2e-4, 25, 0.0),
        ("R2_TrustRegion", "R2_TrustRegion", 5e-5, 12, 0.01),
        ("R3_Combined", "R3_Combined", 5e-5, 12, 0.01),
        ("R4_DAggerHybrid", "R4_DAggerHybrid", 5e-5, 12, 0.01),
    ]

    results = {"b0": b0_sum, "pool": {"n_episodes": len(eps_all), "n_fail": len(fails_all), "n_succ": len(succs_all)},
               "budget_N_new": N, "n_replay": n_rep, "variants": {}, "mcnemar_vs_B0": {}, "mcnemar_vs_R0": {}}
    raw_all_sd = {}

    for vname, mode, lr, ep, l2lam in VARIANTS:
        tv0 = time.time()
        seeds_data = {}
        seeds_raw = {}
        drifts = []
        for sd in (0, 1):
            ob, ac, wt = make_mix(810000 + sd * 100, mode)
            obs_tr = np.concatenate([r_obs, ob]); act_tr = np.concatenate([r_act, ac])
            w_tr = np.concatenate([np.ones(n_rep, np.float32), wt])
            w_np, diag = train_l2sp(pi0_state, obs_tr, act_tr, w_tr, seed=2000 + sd, epochs=ep, lr=lr, l2_lam=l2lam,
                                    w0_ref=w0_ref, l2_tensors0=l2_tensors0)
            drifts.append(diag["param_l2_diff_from_pi0"])
            r = C.eval_many([w_np], flat, workers=16)[0]
            s, raw = summarize_sets(r, fixed, spans, suite_sets, C.LEVELS)
            seeds_data[str(sd)] = s
            seeds_raw[str(sd)] = raw
        raw_all_sd[vname] = seeds_raw
        summary_avg = {m: round(float(np.mean([seeds_data["0"][m], seeds_data["1"][m]])), 4)
                       for m in ("lad", "crit", "held", "play", "lvl1", "main_pooled_sr")}
        mcn_b0 = {"main": mcnemar_pair(seeds_raw, b0_raw_sd, main_sets), "heldout": mcnemar_pair(seeds_raw, b0_raw_sd, ["HeldoutExam"])}
        rec_v = dict(lr=lr, epochs=ep, l2_lam=l2lam, mean=summary_avg, per_seed=seeds_data,
                     mean_param_l2=round(float(np.mean(drifts)), 4), mcnemar_vs_B0=mcn_b0, wall_s=round(time.time() - tv0, 1))
        results["variants"][vname] = rec_v
        results["mcnemar_vs_B0"][vname] = mcn_b0
        if "R0_AllFail_w25_lr2e4" in raw_all_sd:
            r0_raw = raw_all_sd["R0_AllFail_w25_lr2e4"]
            results["mcnemar_vs_R0"][vname] = {
                "main": mcnemar_pair(seeds_raw, r0_raw, main_sets),
                "heldout": mcnemar_pair(seeds_raw, r0_raw, ["HeldoutExam"]),
            }
        results_clean = {k: v for k, v in results.items()}
        json.dump(results_clean, open(os.path.join(OUT_DIR, "followup_trustregion.json"), "w", encoding="utf-8"), indent=2)
        print(f"[{vname}] mean={summary_avg} L2={rec_v['mean_param_l2']} mcn_vs_B0={mcn_b0['main']} wall={rec_v['wall_s']}s", flush=True)

    results["total_wall_s"] = round(time.time() - t_start, 1)
    json.dump(results, open(os.path.join(OUT_DIR, "followup_trustregion.json"), "w", encoding="utf-8"), indent=2)
    print("FOLLOWUP_DONE wall_s=", results["total_wall_s"], flush=True)


if __name__ == "__main__":
    main()
