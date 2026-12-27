# -*- coding: utf-8 -*-
"""Final consolidated 5-seed strict-vision statistics (pooled paired McNemar + per-seed t-tests)."""
import os, json
import numpy as np
from scipy import stats

BR = r"C:\Users\tzh03\piper_hier_bridge"


def load_matrix():
    vm = {}
    for fn in ("vision_all_ckpts_matrix.json", "vision_obsft_matrix.json", "vision_evo_seeds_matrix.json"):
        p = os.path.join(BR, fn)
        if os.path.exists(p):
            sub = json.load(open(p, encoding="utf-8")).get("results_by_ckpt", {})
            for k, v in sub.items():
                dst = vm.setdefault(k, {})
                for kk, vv in v.items():
                    dst[kk] = vv
    return vm


def mc(a, b):
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    c01 = sum(1 for x, y in zip(a, b) if not x and y)
    p = float(stats.binomtest(min(b10, c01), b10 + c01, 0.5).pvalue) if (b10 + c01) else 1.0
    return {"n": len(a), "first_only": b10, "second_only": c01, "p": round(p, 6)}


def main():
    vm = load_matrix()
    out = {}
    if "bc_init" not in vm:
        raise RuntimeError("bc_init missing")
    # evolved 5-seed stats on E_hard[:120] and E_ood[:80]
    for k, label in (("E_hard|vision_clean", "E_hard"), ("E_ood|vision_clean", "E_ood")):
        n = 120 if k.startswith("E_hard") else 80
        bc_trials = vm["bc_init"][k]["trials"][:n]
        bc_sr = sum(bc_trials) / n
        grp = {}
        for g in ("U", "E"):
            rates, pool_v, pool_b = [], [], []
            per_seed_t = []
            for s in range(5):
                kk = f"seed{s}_{g}_r3"
                if kk in vm and k in vm[kk] and vm[kk][k]["n"] == n:
                    vt = vm[kk][k]["trials"]
                    rates.append(sum(vt) / n)
                    pool_v.extend(vt); pool_b.extend(bc_trials)
                    per_seed_t.append(mc(vt, bc_trials))
            grp[g] = {
                "n_seeds": len(rates),
                "mean": round(float(np.mean(rates)), 4) if rates else None,
                "std": round(float(np.std(rates, ddof=1)), 4) if len(rates) > 1 else 0.0,
                "per_seed": [round(x, 4) for x in rates],
                "pooled_mcnemar_vs_bc_init": mc(pool_v, pool_b) if pool_v else None,
                "pooled_mc_note": "b_first_only = 本组成功而bc_init失败，c_second_only = bc_init成功而本组失败",
                "pooled_mc_swapped_direction": "pooled_mcnemar_vs_bc_init 中 first=本组, second=bc_init",
            }
        # fix interpretability: build explicit dict counts for group_only vs bc_only
        for g in ("U", "E"):
            pool_v = []; pool_b = []
            for s in range(5):
                kk = f"seed{s}_{g}_r3"
                if kk in vm and k in vm[kk] and vm[kk][k]["n"] == n:
                    pool_v.extend(vm[kk][k]["trials"]); pool_b.extend(bc_trials)
            if pool_v:
                b_only = sum(1 for x, y in zip(pool_v, pool_b) if x and not y)
                c_only = sum(1 for x, y in zip(pool_v, pool_b) if not x and y)
                p = float(stats.binomtest(min(b_only, c_only), b_only + c_only, 0.5).pvalue) if (b_only + c_only) else 1.0
                grp[g]["pooled_mcnemar_vs_bc_init"] = {"group_only_ok": b_only, "bc_init_only_ok": c_only, "p": round(p, 6)}
        # paired E vs U across seeds and pooled
        ev = [vm[f"seed{s}_E_r3"][k]["success_rate"] for s in range(5) if f"seed{s}_E_r3" in vm and k in vm[f"seed{s}_E_r3"] and vm[f"seed{s}_E_r3"][k]["n"] == n]
        uv = [vm[f"seed{s}_U_r3"][k]["success_rate"] for s in range(5) if f"seed{s}_U_r3" in vm and k in vm[f"seed{s}_U_r3"] and vm[f"seed{s}_U_r3"][k]["n"] == n]
        pe = pu = {}
        if len(ev) == 5 and len(uv) == 5:
            t, p = stats.ttest_rel(ev, uv)
            pe = {"E_mean": round(float(np.mean(ev)), 4), "U_mean": round(float(np.mean(uv)), 4), "mean_diff": round(float(np.mean(np.array(ev)-np.array(uv))), 4), "p_t": round(float(p), 6)}
        out[label] = {"bc_init_sr": round(bc_sr, 4), "bc_init_n": n, "groups": grp, "E_vs_U_paired_t": pe}

    # obs noise FT vs bc_init exact subsets
    obs = {}
    for lbl in sorted(k for k in vm if "noiseFT" in k):
        if "E_hard|vision_clean" not in vm[lbl] or "E_ood|vision_clean" not in vm[lbl]:
            continue
        row = {}
        for sname, k, n in (("E_mid", "E_mid|vision_clean", 150), ("E_hard", "E_hard|vision_clean", 120), ("E_ood", "E_ood|vision_clean", 80)):
            if k in vm[lbl] and vm[lbl][k]["n"] == n:
                vt = vm[lbl][k]["trials"]; bt = vm["bc_init"][k]["trials"][:n]
                row[sname] = {"sr": vm[lbl][k]["success_rate"], "bc_sr": round(sum(bt)/n, 4), "mcnemar": mc(vt, bt)}
                # rename fields for clarity: first=v trial only, second=bc only
                row[sname]["mcnemar"] = {"variant_only_ok": sum(1 for x, y in zip(vt, bt) if x and not y),
                                          "bc_only_ok": sum(1 for x, y in zip(vt, bt) if not x and y),
                                          "p": row[sname]["mcnemar"]["p"]}
        obs[lbl] = row
    out["obs_noise_ft"] = obs
    outp = os.path.join(BR, "final_vision_summary.json")
    json.dump(out, open(outp, "w"), indent=2, ensure_ascii=False)
    print("saved", outp)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
