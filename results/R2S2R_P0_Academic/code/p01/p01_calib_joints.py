# -*- coding: utf-8 -*-
"""Calibrate force thresholds for cart_line=False (smooth joint-space interpolation) on calibration seeds,
then evaluate selected threshold on held-out anchor and evolution seeds."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["MUJOCO_EGL_DEVICE_ID"] = "1"

import sys, json, time, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest

sys.path.insert(0, "/data/tangzh/f_p01_stackv2")
sys.path.insert(0, "/data/tangzh/f12_work/f1a")
sys.path.insert(0, "/data/tangzh/p6_t2_router/scripts")
sys.path.insert(0, "/data/tangzh/r2s2r_evo_e1/pylibs")

import p01_stackv2 as P01

LEVELS = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"]


def _job(j):
    level, seed, tag, params = j
    r = P01.run_stackv2_physics(level, int(seed), params, tag, opts={"cart_line": False})
    return dict(tag=tag, level=level, seed=int(seed), success=bool(r["success"]),
                severe_cont=bool(r["severe_cont"]), force_max=float(r["force_max"]), sim_time_s=float(r["sim_time_s"]))


def summ(rows):
    n = max(1, len(rows))
    return dict(n=len(rows), sr=round(sum(r["success"] for r in rows) / n, 4),
                severe_cont=round(sum(r["severe_cont"] for r in rows) / n, 4),
                force_max_med=round(float(np.median([r["force_max"] for r in rows])), 2),
                sim_time_mean=round(float(np.mean([r["sim_time_s"] for r in rows])), 2))


def mcn(a_rows, b_rows):
    amap = {(r["level"], r["seed"]): r for r in a_rows}
    bmap = {(r["level"], r["seed"]): r for r in b_rows}
    keys = sorted(k for k in amap if k in bmap)
    def f(field):
        x = [bool(amap[k][field]) for k in keys]; y = [bool(bmap[k][field]) for k in keys]
        ao = sum(1 for u, v in zip(x, y) if u and not v)
        bo = sum(1 for u, v in zip(x, y) if v and not u)
        p = float(binomtest(min(ao, bo), ao + bo, 0.5).pvalue) if (ao + bo) else 1.0
        return dict(a_only=ao, b_only=bo, p=p)
    return dict(n=len(keys), sr=mc_pair_sr(amap, bmap, keys), mcnemar_sr=f("success"), mcnemar_sev=f("severe_cont"))


def mc_pair_sr(amap, bmap, keys):
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    # Candidate params: 6-tuple (F_hs,F_ss,T_ss, F_hc,F_sc,T_sc); calibrate ONLY on calibration seeds 900001-900020
    cands = [
        ("C1_mid_strict", (65.0, 22.0, 0.15, 130.0, 42.0, 0.22)),
        ("C2_strict_s", (55.0, 18.0, 0.10, 130.0, 42.0, 0.22)),
        ("C3_balanced", (70.0, 25.0, 0.18, 140.0, 45.0, 0.25)),
        ("C4_p3", (75.0, 25.0, 0.18, 75.0, 25.0, 0.18)),
        ("C5_moderate_s", (58.0, 20.0, 0.12, 110.0, 35.0, 0.18)),
    ]
    cal_jobs = []
    for tag, prm in cands:
        for lv in LEVELS:
            for sd in range(900001, 900021):
                cal_jobs.append((lv, sd, tag, prm))
    cal_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_job, cal_jobs, chunksize=4)):
            cal_rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"[CAL] {i+1}/{len(cal_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)

    cal_summ = {}
    best = None; best_score = -1e9
    for tag, prm in cands:
        sub = [r for r in cal_rows if r["tag"] == tag]
        s = summ(sub); cal_summ[tag] = s
        # selection objective: prioritize SR high while keeping severe_cont low (F1-A objective: high SR + low collision)
        score = s["sr"] - 0.5 * s["severe_cont"]
        print("CAL cand", tag, prm, s, "score=", round(score, 4), flush=True)
        if score > best_score:
            best_score = score; best = (tag, prm)
    print("SELECTED ON CAL:", best, cal_summ[best[0]], flush=True)

    # Formal evaluation on anchor seeds and evolution seeds (never used to select params)
    ft_jobs = []
    for lv in LEVELS:
        for sd in range(810001, 810017):
            ft_jobs.append(("anchor", lv, sd, "StackV2_JointCal"))
        for sd in range(910001, 910017):
            ft_jobs.append(("evo", lv, sd, "StackV2_JointCal"))
    # also run both baselines on calibration seeds? not needed; baselines on anchor come from frozen report, evo from P0-1 evolution trials
    evo_eval_jobs = [(lv, sd, "StackV2_JointCal", best[1]) for lv in LEVELS for sd in range(810001, 810017)] + \
                   [(lv, sd, "StackV2_JointCal", best[1]) for lv in LEVELS for sd in range(910001, 910017)]
    # wrap job type to carry params
    def job2(t):
        pool, lv, sd = t[0], t[1], t[2]
        return (lv, sd, best[0] + "_" + pool, best[1])
    ft_jobs = [(pool, lv, sd) for pool in ("anchor", "evo") for lv in LEVELS for sd in (range(810001, 810017) if pool == "anchor" else range(910001, 910017))]
    formal_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_job, (lv, sd, best[0] + "_" + pool, best[1])) for (pool, lv, sd) in ft_jobs]
        for i, fu in enumerate(futs):
            formal_rows.append(fu.result())
            if (i + 1) % 32 == 0:
                print(f"[FORMAL] {i+1}/{len(ft_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)

    out = dict(selected_tag=best[0], selected_params=list(best[1]), selection_rule="maximize SR - 0.5*CR_sev on calibration seeds 900001..900020 only",
               cal_summary=cal_summ, cal_rows=cal_rows,
               anchor_summary=summ([r for r in formal_rows if r["tag"].endswith("_anchor")]),
               evo_summary=summ([r for r in formal_rows if r["tag"].endswith("_evo")]),
               formal_rows=formal_rows, wall_s=round(time.time() - t0, 1))
    # compute McNemar against P0-1 / frozen baselines directly here by loading them
    bench = json.load(open("/data/tangzh/f2d_bench/family_safety_bench_v1/bench_v1_baseline_report.json"))
    bt = bench["subbenchmarks"]["physics_safety"]["trials"]
    ev0 = json.load(open("/data/tangzh/f_p01_stackv2/results/evolution.json")) if os.path.exists("/data/tangzh/f_p01_stackv2/results/evolution.json") else None
    for pool, bpool in (("anchor", bt), ("evo", ev0["trials"] if ev0 else [])):
        fsub = [r for r in formal_rows if r["tag"].endswith("_" + pool)]
        for rtag in ("R_task_only", "R_safe_harness"):
            bsub = [r for r in bpool if r["router"] == rtag]
            # convert baseline to our row field names
            bnorm = [dict(level=r["level"], seed=int(r["seed"]), success=bool(r["success"]), severe_cont=bool(r.get("severe_cont", r.get("severe"))), force_max=r.get("force_max",0), sim_time_s=r.get("sim_time_s",0)) for r in bsub]
            amap = {(r["level"], r["seed"]): r for r in fsub}; bmap = {(r["level"], r["seed"]): r for r in bnorm}
            keys = sorted(k for k in amap if k in bmap)
            def mc(field):
                x = [bool(amap[k][field]) for k in keys]; y = [bool(bmap[k][field]) for k in keys]
                ao = sum(1 for u, v in zip(x, y) if u and not v); bo = sum(1 for u, v in zip(x, y) if v and not u)
                p = float(binomtest(min(ao, bo), ao + bo, 0.5).pvalue) if (ao + bo) else 1.0
                return dict(a_only=ao, b_only=bo, p=p)
            out[f"mcnemar_{pool}_vs_{rtag}"] = dict(n=len(keys), mcnemar_sr=mc("success"), mcnemar_sev=mc("severe_cont"))

    json.dump(out, open("/data/tangzh/f_p01_stackv2/joint_cal_results.json", "w"), ensure_ascii=False, indent=2)
    print("JOINT CAL DONE:", json.dumps({k: out[k] for k in ("selected_params", "anchor_summary", "evo_summary")}), flush=True)


if __name__ == "__main__":
    main()
