# -*- coding: utf-8 -*-
import os, json
from scipy import stats

BR = r"C:\Users\tzh03\piper_hier_bridge"
files = {
    "bc_init": "hybrid_eval_bc_init.json",
    "U_r3": "hybrid_eval_seed0_U_r3.json",
    "E_r3": "hybrid_eval_seed0_E_r3.json",
    "obsft": "hybrid_eval_best_obsft.json",
}
D = {k: json.load(open(os.path.join(BR, fn), encoding="utf-8")) for k, fn in files.items()}


def mc(first, second):
    b10 = sum(1 for x, y in zip(first, second) if x and not y)
    c01 = sum(1 for x, y in zip(first, second) if not x and y)
    p = float(stats.binomtest(min(b10, c01), b10 + c01, 0.5).pvalue) if (b10 + c01) else 1.0
    return {"n": len(first), "first_only": b10, "second_only": c01, "p": round(p, 6)}


def get_ok(d, key, cfg, lo, hi):
    pt = {x[0]: x for x in d["per_task"]}
    ids = sorted(pt.keys())[lo:hi]
    out = []
    for tid in ids:
        r = pt[tid][2][key][cfg]
        out.append(bool(r.get("ok", r.get("final_phys"))))
    return out


out = {}
for other in ("U_r3", "E_r3", "obsft"):
    res = {}
    for cond in ("clean", "bias2cm_glare"):
        key = "oracle|" + cond
        for cfg, keyname in (("P_policy_only", "policy_only_all60"), ("H_router_hybrid", "hybrid_router_all60"), ("H_all_policy_first_hybrid", "hybrid_all_all60")):
            a = get_ok(D[other], key, cfg, 0, 60)
            b = get_ok(D["bc_init"], key, cfg, 0, 60)
            res[f"{cond}|{keyname}"] = {"other_sr": round(sum(a) / 60, 4), "bc_sr": round(sum(b) / 60, 4),
                                        "other_only_ok_vs_bc_only_ok": mc(a, b)}
        a = get_ok(D[other], key, "P_policy_only", 0, 30)
        b = get_ok(D["bc_init"], key, "P_policy_only", 0, 30)
        res[f"{cond}|policy_only_PLACE_IN_30"] = {"other_sr": round(sum(a) / 30, 4), "bc_sr": round(sum(b) / 30, 4),
                                                  "other_only_ok_vs_bc_only_ok": mc(a, b)}
    out[f"{other}_vs_bc_init"] = res

for cond in ("clean", "bias2cm_glare"):
    key = f"oracle|{cond}"
    a = get_ok(D["E_r3"], key, "P_policy_only", 0, 30)
    b = get_ok(D["U_r3"], key, "P_policy_only", 0, 30)
    out[f"E_vs_U_PLACE_IN_{cond}"] = {"E_sr": round(sum(a) / 30, 4), "U_sr": round(sum(b) / 30, 4), "E_vs_U": mc(a, b)}

outp = os.path.join(BR, "hybrid_paired_stats.json")
json.dump(out, open(outp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved", outp)
for k, v in out.items():
    print(k, v)
