# -*- coding: utf-8 -*-
import json, numpy as np
from scipy import stats

d = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\dagger_evo_results_remote.json", encoding="utf-8"))
S = d["seeds"]
pi0 = {k: d["meta"]["pi0_eval"][k]["success_rate"] for k in ("E_mid", "E_hard", "E_ood")}
res = {"pi0": pi0, "rounds": {}, "paired_E_vs_U": {}, "paired_E_vs_pi0": {}, "paired_U_vs_pi0": {}, "expert_ceiling": d["meta"].get("expert_ceiling")}

for r in ("1", "2", "3"):
    res["rounds"][r] = {}
    for grp in ("U", "E"):
        res["rounds"][r][grp] = {}
        for sset in ("E_mid", "E_hard", "E_ood"):
            arr = [S[s][grp]["rounds"][r]["eval"][sset]["success_rate"] for s in sorted(S.keys(), key=int)]
            res["rounds"][r][grp][sset] = {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=1)), 4),
                                           "min": round(min(arr), 4), "max": round(max(arr), 4), "per_seed": arr}
    for sset in ("E_mid", "E_hard", "E_ood"):
        u = np.array(res["rounds"][r]["U"][sset]["per_seed"])
        e = np.array(res["rounds"][r]["E"][sset]["per_seed"])
        for name, a, b in (("E_vs_U", e, u), ("E_vs_pi0", e, np.full(5, pi0[sset])), ("U_vs_pi0", u, np.full(5, pi0[sset]))):
            t, p = stats.ttest_1samp(a - b, 0.0)
            try:
                w, wp = stats.wilcoxon(a - b)
            except Exception:
                w, wp = None, None
            key = f"{name}"
            res.setdefault("paired_tests", {}).setdefault(r, {}).setdefault(sset, {})[key] = {
                "mean_diff": round(float(np.mean(a - b)), 4), "t": round(float(t), 3), "p_t": round(float(p), 6),
                "p_wilcoxon": round(float(wp), 6) if wp is not None else None, "all_seeds_pos": bool(np.all(a - b > 0)),
            }

# difficulty frontier from diff_curve: highest diff level with success >= 0.90 (round 3, 5 seeds)
diff_front = {"U": [], "E": []}
for s in sorted(S.keys(), key=int):
    for grp in ("U", "E"):
        dc = S[s][grp]["rounds"]["3"]["eval_diff_curve"]
        lv = sorted([float(k.split("_")[1]) for k in dc.keys() if k.startswith("diff_")])
        ok_lv = []
        for x in lv:
            sr = dc[f"diff_{x:.2f}"]["success_rate"]
            ok_lv.append((x, sr))
        # find interpolated highest difficulty where success crosses 0.90
        cross = lv[-1]
        for i in range(1, len(ok_lv)):
            if ok_lv[i][1] < 0.90:
                x0, y0 = ok_lv[i-1]; x1, y1 = ok_lv[i]
                cross = x0 + (0.90 - y0) / (y1 - y0) * (x1 - x0) if y0 != y1 else x0
                break
        else:
            cross = lv[-1] + 0.25
        diff_front[grp].append(round(float(cross), 4))
res["difficulty_90pct_frontier_r3"] = {g: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4), "per_seed": v} for g, v in diff_front.items()}
t, p = stats.ttest_rel(diff_front["E"], diff_front["U"])
res["difficulty_90pct_frontier_paired_p"] = round(float(p), 6)

# representative median seed by average r3 E_hard across groups
score_by_seed = [(s, 0.5 * (res["rounds"]["3"]["E"]["E_hard"]["per_seed"][int(s)] + res["rounds"]["3"]["U"]["E_hard"]["per_seed"][int(s)])) for s in S.keys()]
ordered = sorted(score_by_seed, key=lambda x: x[1])
res["representative_median_seed"] = ordered[len(ordered)//2][0]

json.dump(res, open(r"C:\Users\tzh03\piper_hier_bridge\e1_gt_5seed_summary.json", "w"), indent=2, ensure_ascii=False)
print("pi0:", pi0)
for r in ("1", "2", "3"):
    for sset in ("E_mid", "E_hard", "E_ood"):
        u = res["rounds"][r]["U"][sset]; e = res["rounds"][r]["E"][sset]
        t_uv = res["paired_tests"][r][sset]
        print(f"r{r} {sset}: U={u['mean']*100:.2f}±{u['std']*100:.2f}% E={e['mean']*100:.2f}±{e['std']*100:.2f}% | E-U diff={t_uv['E_vs_U']['mean_diff']*100:+.2f}pp p={t_uv['E_vs_U']['p_t']:.4g} | E-pi0 p={t_uv['E_vs_pi0']['p_t']:.3g}")
print("difficulty 90% frontier:", res["difficulty_90pct_frontier_r3"], "paired p=", res["difficulty_90pct_frontier_paired_p"])
print("representative median seed:", res["representative_median_seed"])
