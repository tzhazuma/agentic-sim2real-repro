# -*- coding: utf-8 -*-
"""Statistical analysis of P5 physics-occlusion benchmark results."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import binomtest, wilcoxon, friedmanchisquare
import p5_scene as S
import p5_bench as B

RES = os.path.join(S.OUT_DIR, "physics_occlusion_results.json")
SUM = os.path.join(S.OUT_DIR, "scripts", "p5_summary.json")
LEVEL_ORDER = list(B.LEVELS.keys())
METHODS = list(B.METHODS)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fail_type(r, cfg):
    if r["success"]:
        return "success"
    coll_steps = r["coll"]["steps"]
    blk = r["blk_final"]; bas = r["bas_final"]
    in_basket = (abs(blk[0] - bas[0]) < 0.135 and abs(blk[1] - bas[1]) < 0.155 and 0.0 < blk[2] < 0.085)
    grasped = r.get("grasped_proprio", None)
    if grasped is None:  # OpenLoop: infer from block displacement
        grasped = math.hypot(blk[0] - cfg["bx"], blk[1] - cfg["by"]) >= 0.035
    if not grasped:
        return "grasp_miss_blocked" if coll_steps > 50 else "grasp_miss"
    if not in_basket:
        return "collision_knocked_block" if coll_steps > 50 else "drop_missed"
    return "basket_condition"


def phases(r):
    pre = carry = 0
    for ep in r["coll"].get("episodes", []):
        g = ep.get("grip", 0.035); bz = ep.get("blk", [0, 0, 0])[2]
        if 0.012 < g < 0.030 and bz >= 0.08:
            carry += 1
        elif g > 0.030 and bz < 0.07:
            pre += 1
    return pre, carry


def main():
    D = json.load(open(RES, encoding="utf-8"))
    cfgs, results = D["configs"], D["results"]
    summary = {}
    for level in LEVEL_ORDER:
        ls = {}
        for method in METHODS:
            rs = [r for r in results if r["level"] == level and r["method"] == method]
            n = len(rs)
            if n == 0:
                continue
            succ = [bool(r["success"]) for r in rs]
            coll = [r["coll"]["steps"] > 0 for r in rs]
            occ_c = [r["coll"]["occ_steps"] > 0 for r in rs]
            clut_c = [r["coll"]["clutter_steps"] > 0 for r in rs]
            heavy = [r["coll"]["steps"] >= 250 for r in rs]  # >= 0.5 s sim of contact
            steps = np.array([r["coll"]["steps"] for r in rs], dtype=float)
            ftypes = [fail_type(r, cfgs[f"{level}|{r['seed']}"]) for r in rs]
            from collections import Counter
            fc = Counter(ftypes)
            ls[method] = dict(
                n=n, n_success=int(sum(succ)), success_rate=float(np.mean(succ)),
                success_ci=list(wilson(sum(succ), n)),
                n_collided=int(sum(coll)), collision_rate=float(np.mean(coll)),
                collision_ci=list(wilson(sum(coll), n)),
                occ_collision_rate=float(np.mean(occ_c)),
                clutter_collision_rate=float(np.mean(clut_c)),
                heavy_collision_rate=float(np.mean(heavy)),
                coll_steps_mean=float(steps.mean()), coll_steps_median=float(np.median(steps)),
                occ_steps_mean=float(np.mean([r["coll"]["occ_steps"] for r in rs])),
                clutter_steps_mean=float(np.mean([r["coll"]["clutter_steps"] for r in rs])),
                coll_steps_max=float(steps.max()),
                coll_events_mean=float(np.mean([r["coll"]["events"] for r in rs])),
                impulse_max_mean=float(np.mean([r["coll"]["impulse_max"] for r in rs])),
                force_max_mean=float(np.mean([r["coll"]["force_max"] for r in rs])),
                force_max_p50=float(np.median([r["coll"]["force_max"] for r in rs])),
                force_max_p90=float(np.percentile([r["coll"]["force_max"] for r in rs], 90)),
                impulse_max_p50=float(np.median([r["coll"]["impulse_max"] for r in rs])),
                impulse_max_p90=float(np.percentile([r["coll"]["impulse_max"] for r in rs], 90)),
                severe_rate=float(np.mean([(r["coll"]["steps"] >= 250 and r["coll"]["force_max"] >= 50.0) for r in rs])),
                strong_force_rate=float(np.mean([r["coll"]["force_max"] >= 60.0 for r in rs])),
                pre_grasp_collision_rate=float(np.mean([phases(r)[0] > 0 for r in rs])),
                carry_collision_rate=float(np.mean([phases(r)[1] > 0 for r in rs])),
                n_retries_mean=float(np.mean([r.get("n_retries", 0) for r in rs])),
                n_retries_total=int(sum(r.get("n_retries", 0) for r in rs)),
                grasp_fail_trials=int(sum(1 for r in rs if not (r.get("grasped_proprio", True)))),
                scan_triggered_rate=float(np.mean([bool(r.get("scan_triggered", False)) for r in rs])),
                top_area_ratio_mean=float(np.mean([r.get("top_area_ratio", np.nan) for r in rs])) if method == "WristServo_highClear" else None,
                sim_time_mean=float(np.mean([r["sim_time_s"] for r in rs])),
                wall_time_mean=float(np.mean([r["wall_time_s"] for r in rs])),
                fail_types=dict(fc),
            )
        # paired tests (same seeds)
        tests = {}
        def outcome(method, key):
            rs = {r["seed"]: r for r in results if r["level"] == level and r["method"] == method}
            if key == "success":
                return {s: bool(r["success"]) for s, r in rs.items()}
            if key == "collided":
                return {s: r["coll"]["steps"] > 0 for s, r in rs.items()}
            if key == "coll_steps":
                return {s: r["coll"]["steps"] for s, r in rs.items()}
            if key == "sim_time":
                return {s: r["sim_time_s"] for s, r in rs.items()}
            if key == "force_max":
                return {s: r["coll"]["force_max"] for s, r in rs.items()}
            if key == "impulse_max":
                return {s: r["coll"]["impulse_max"] for s, r in rs.items()}
        for a, b in [("OpenLoop_IK", "WristServo_std"), ("WristServo_std", "WristServo_highClear"),
                     ("OpenLoop_IK", "WristServo_highClear")]:
            for key in ("success", "collided"):
                oa, ob = outcome(a, key), outcome(b, key)
                seeds = sorted(set(oa) & set(ob))
                nb = sum(1 for s in seeds if oa[s] and not ob[s])
                nc = sum(1 for s in seeds if (not oa[s]) and ob[s])
                p = 1.0 if (nb + nc) == 0 else float(binomtest(nb, nb + nc, 0.5, alternative="two-sided").pvalue)
                tests[f"{a}_vs_{b}|{key}"] = dict(a_only=nb, b_only=nc, n_discordant=nb + nc, p_value=p)
            # paired Wilcoxon on collision steps and sim time
            for key in ("coll_steps", "force_max", "impulse_max", "sim_time"):
                oa, ob = outcome(a, key), outcome(b, key)
                seeds = sorted(set(oa) & set(ob))
                xa = np.array([oa[s] for s in seeds], float); xb = np.array([ob[s] for s in seeds], float)
                if np.allclose(xa - xb, 0):
                    tests[f"{a}_vs_{b}|{key}"] = dict(stat=0.0, p_value=1.0)
                else:
                    try:
                        st = wilcoxon(xa, xb, zero_method="wilcox")
                        tests[f"{a}_vs_{b}|{key}"] = dict(stat=float(st.statistic), p_value=float(st.pvalue))
                    except Exception as e:
                        tests[f"{a}_vs_{b}|{key}"] = dict(stat=None, p_value=None, err=str(e))
        # Friedman across 3 methods per level on coll_steps / success
        seeds = sorted(set.intersection(*[set(r["seed"] for r in results if r["level"] == level and r["method"] == m) for m in METHODS]))
        if seeds:
            mat_s = np.array([[float(next(r["success"] for r in results if r["level"] == level and r["method"] == m and r["seed"] == s)) for s in seeds] for m in METHODS])
            mat_c = np.array([[float(next(r["coll"]["steps"] for r in results if r["level"] == level and r["method"] == m and r["seed"] == s)) for s in seeds] for m in METHODS])
            try:
                fs = friedmanchisquare(*mat_s)
                tests["friedman_success"] = dict(stat=float(fs.statistic), p_value=float(fs.pvalue))
            except Exception as e:
                tests["friedman_success"] = dict(err=str(e))
            try:
                fc = friedmanchisquare(*mat_c)
                tests["friedman_coll_steps"] = dict(stat=float(fc.statistic), p_value=float(fc.pvalue))
            except Exception as e:
                tests["friedman_coll_steps"] = dict(err=str(e))
        # pairwise chi2 for success across methods? McNemar above suffices
        summary[level] = dict(methods=ls, tests=tests)

    # geometry summary of levels
    geo = {}
    for level in LEVEL_ORDER:
        hs, covs, gaps, cl_n, mus, ms = [], [], [], [], [], []
        for key, cfg in cfgs.items():
            if cfg["level"] != level:
                continue
            if cfg["occluder"]:
                hs.append(cfg["occluder"]["H"]); covs.append(cfg["occluder"]["coverage_est"]); gaps.append(cfg["occluder"]["gap"])
            cl_n.append(len(cfg["clutter"])); mus.append(cfg["mu_scale"]); ms.append(cfg["mass_scale"])
        geo[level] = dict(
            n=len(cl_n),
            occluder_height=[float(np.min(hs)), float(np.max(hs))] if hs else None,
            occluder_cov_est=[float(np.min(covs)), float(np.max(covs))] if covs else None,
            occluder_gap=float(gaps[0]) if gaps else None,
            clutter_count_mean=float(np.mean(cl_n)), clutter_count_max=int(np.max(cl_n)),
            mu_scale=[float(np.min(mus)), float(np.max(mus))],
            mass_scale=[float(np.min(ms)), float(np.max(ms))],
            bias_mag=[float(np.min([np.hypot(*cfgs[k]["bias"]) for k in cfgs if cfgs[k]["level"] == level])),
                      float(np.max([np.hypot(*cfgs[k]["bias"]) for k in cfgs if cfgs[k]["level"] == level]))],
            noise=8.0 if level != "L0_clean" else 0.0,
        )
    out = dict(levels=geo, summary=summary)
    json.dump(out, open(SUM, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # console tables
    print("=== GEOMETRY ===")
    for lv in LEVEL_ORDER:
        print(lv, {k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in geo[lv].items()})
    print("\n=== SUCCESS / COLLISION ===")
    for lv in LEVEL_ORDER:
        print(lv)
        for m in METHODS:
            s = summary[lv]["methods"][m]
            print(f"  {m:22s} succ {s['n_success']:2d}/{s['n']} ({s['success_rate']*100:5.1f}%)  "
                  f"coll {s['n_collided']:2d}/{s['n']} ({s['collision_rate']*100:5.1f}%) [occ {s['occ_collision_rate']*100:4.1f}% clut {s['clutter_collision_rate']*100:4.1f}%] "
                  f"steps_mean {s['coll_steps_mean']:7.1f} med {s['coll_steps_median']:6.1f} ev {s['coll_events_mean']:4.1f} "
                  f"Fmax {s['force_max_mean']:5.1f} retries {s['n_retries_total']:2d} sim {s['sim_time_mean']:5.2f}s fails {s['fail_types']}")
    print("\n=== TESTS (selected) ===")
    for lv in LEVEL_ORDER:
        for k, v in summary[lv]["tests"].items():
            if "p_value" in v:
                print(f"{lv:22s} {k:52s} p={v['p_value']:.4g} {({kk: vv for kk, vv in v.items() if kk not in ('p_value','stat')})}")
    print("SAVED", SUM)


if __name__ == "__main__":
    main()
