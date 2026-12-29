# -*- coding: utf-8 -*-
"""Focused phase-3 local refinement around best cloth configs to push IoU >= 0.6 with generalization check."""
import os, sys, json, time, random, math
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import run_cloth_search as R
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

def main():
    prev = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_search_final.json", encoding="utf-8"))
    # candidates to refine: top by IoU and top by score
    best_iou_cfgs = [e for e in prev["results"] if e["name"] in ("p2_003", "p1_042", "p2_002")]
    base_cfgs = []
    # load full cfg from prev results
    for name in ("p2_003", "p2_002", "p1_042"):
        e = next(x for x in prev["results"] if x["name"] == name)
        base_cfgs.append(e["cfg"])

    rng = random.Random(998877)
    jobs = []
    extra_bounds = {"grip_inner_closed": (0.0, 0.0022), "t_arc": (5.5, 8.5), "t_close": (0.5, 1.1)}

    def local_perturb(bc, name, sc=0.2):
        c = dict(bc)
        c["name"] = name
        def cl(v, lo, hi): return max(lo, min(hi, v))
        for k in ("grasp_y", "place_z", "peak_h", "slide_y", "radius", "damping", "cloth_friction", "pad_friction", "mass", "z_grasp"):
            lo, hi = R.BOUNDS[k]
            sd = (hi - lo) * sc * 0.6
            c[k] = round(cl(float(bc[k]) + rng.gauss(0, sd), lo, hi), 4)
        c["grasp_x"] = [round(cl(bc["grasp_x"][0] + rng.gauss(0, 0.004), 0.025, 0.095), 4),
                        round(cl(bc["grasp_x"][1] + rng.gauss(0, 0.004), 0.16, 0.22), 4)]
        c["tilt_deg"] = [round(cl(bc["tilt_deg"][0] + rng.gauss(0, 2.5), 18, 48), 1),
                         round(cl(bc["tilt_deg"][1] + rng.gauss(0, 2.5), 10, 38), 1)]
        c["grip_inner_closed"] = round(cl(bc.get("grip_inner_closed", 0.0) + rng.gauss(0, 0.0006), 0.0, 0.0022), 5)
        c["t_arc"] = round(cl(bc.get("t_arc", 6.5) + rng.gauss(0, 0.5), 5.5, 8.5), 3)
        return c

    for i in range(42):
        jobs.append(local_perturb(base_cfgs[i % 3], f"p3_{i:03d}", sc=0.25 if i < 28 else 0.12))

    out_list = []
    with ProcessPoolExecutor(max_workers=3, initializer=R.init_worker) as ex:
        futs = [ex.submit(R.run_cfg, c) for c in jobs]
        for i, fu in enumerate(as_completed(futs)):
            out_list.append(fu.result())
            if (i + 1) % 7 == 0 or i == 0:
                allr = [x for x in (prev["results"] + out_list) if x.get("ok")]
                top = sorted(allr, key=lambda x: -x["iou"])[:3]
                print(f"[P3 {i+1}/42] best ious={[round(x['iou'],4) for x in top]}", flush=True)

    # generalization of best new config vs previous best (p2_002 had 0.5502 mean)
    top_all = sorted([x for x in (prev["results"] + out_list) if x.get("ok")], key=lambda x: -x["iou"])[:2]
    # also pick best composite among high-iou (>0.5) with good h_ratio
    scored = sorted([x for x in (prev["results"] + out_list) if x.get("ok") and x["iou"] >= 0.5], key=lambda x: -x["score"])[:1]
    chosen = top_all + scored
    gen_jobs = []
    shifts = [(0.006, 0.004), (-0.006, 0.004), (0.006, -0.004), (-0.006, -0.004), (0.0, 0.006), (0.0, -0.006)]
    for ci, e in enumerate(chosen[:3]):
        bc = e["cfg"]
        for si, (dx, dy) in enumerate(shifts):
            c = dict(bc)
            c["cloth_pos"] = [bc["cloth_pos"][0] + dx, bc["cloth_pos"][1] + dy, bc["cloth_pos"][2]]
            c["grasp_x"] = [bc["grasp_x"][0] + dx, bc["grasp_x"][1] + dx]
            c["grasp_y"] = bc["grasp_y"] + dy
            c["name"] = f"p3gen_{ci}_{si}"
            gen_jobs.append(c)
    gen_res = []
    with ProcessPoolExecutor(max_workers=3, initializer=R.init_worker) as ex:
        for r in ex.map(R.run_cfg, gen_jobs):
            gen_res.append(r)

    gen_sum = []
    for ci, e in enumerate(chosen[:3]):
        sub = [g["iou"] for g in gen_res if g["name"].startswith(f"p3gen_{ci}_") and g["ok"]]
        gen_sum.append(dict(config_name=e["cfg"]["name"], base_iou=e["iou"], perturbed_ious=[round(x,4) for x in sub],
                            perturbed_mean_iou=round(float(np.mean(sub)), 4) if sub else None))

    final_best = max([x for x in (prev["results"] + out_list) if x.get("ok")], key=lambda x: x["iou"])
    summary = dict(
        new_best_iou=round(final_best["iou"], 4), target_0p6_reached=bool(final_best["iou"] >= 0.6),
        best_h_ratio=final_best.get("h_ratio"), best_w_ratio=final_best.get("w_ratio"), best_cent_err_px=final_best.get("cent_err_px"),
        best_cfg=final_best["cfg"], best_cfg_name=final_best["name"],
        generalization=gen_sum,
        combined_top10=[{"name": x["name"], "iou": round(x["iou"], 4), "h_ratio": x.get("h_ratio"), "score": x.get("score")}
                        for x in sorted([x for x in (prev["results"] + out_list) if x.get("ok")], key=lambda z: -z["iou"])[:10]],
    )
    json.dump(summary, open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_refine_summary.json", "w"), ensure_ascii=False, indent=1)
    json.dump(final_best["cfg"], open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\best_cloth_config_final.json", "w"), indent=2)
    print("P3 REFINE DONE", json.dumps(summary, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
