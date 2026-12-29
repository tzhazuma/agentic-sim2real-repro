import os, sys, json, random
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import run_cloth_search as R
from concurrent.futures import ProcessPoolExecutor, as_completed

def main():
    rng = random.Random(777123)
    prev = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_search_final.json", encoding="utf-8"))
    prev3 = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_refine_summary.json", encoding="utf-8"))
    bases = [prev3["best_cfg"]]
    e31 = next(x["cfg"] for x in prev["results"] if x["name"] == "p3_031") if any(x["name"]=="p3_031" for x in prev["results"]) else bases[0]
    # load p3_031 full cfg from refine script? not saved full cfg for p3_031 in summary - use best_cfg and score best from prev
    bscore = prev["search_best_score_entry"]["cfg"]
    bases = [prev3["best_cfg"], bscore]

    def micro(bc, name, sc):
        c = dict(bc)
        c["name"] = name
        def cl(v, lo, hi): return max(lo, min(hi, v))
        c["grasp_y"] = round(cl(bc["grasp_y"] + rng.gauss(0, 0.004*sc), -0.06, -0.002), 5)
        c["place_z"] = round(cl(bc["place_z"] + rng.gauss(0, 0.006*sc), 0.028, 0.1), 5)
        c["peak_h"] = round(cl(bc["peak_h"] + rng.gauss(0, 0.01*sc), 0.09, 0.24), 5)
        c["slide_y"] = round(cl(bc["slide_y"] + rng.gauss(0, 0.008*sc), -0.05, 0.07), 5)
        c["z_grasp"] = round(cl(bc["z_grasp"] + rng.gauss(0, 0.0015*sc), 0.027, 0.042), 5)
        c["grasp_x"] = [round(cl(bc["grasp_x"][0] + rng.gauss(0, 0.004*sc), 0.02, 0.1), 5), round(cl(bc["grasp_x"][1] + rng.gauss(0, 0.004*sc), 0.155, 0.225), 5)]
        c["cloth_friction"] = round(cl(bc["cloth_friction"] + rng.gauss(0, 0.15*sc), 1.0, 3.2), 4)
        c["damping"] = round(cl(bc["damping"] + rng.gauss(0, 0.004*sc), 0.003, 0.06), 5)
        return c

    jobs = [micro(bases[i % 2], f"p4_{i:03d}", 1.0 if i < 20 else 0.5) for i in range(32)]
    out = []
    with ProcessPoolExecutor(max_workers=3, initializer=R.init_worker) as ex:
        futs = [ex.submit(R.run_cfg, c) for c in jobs]
        for i, fu in enumerate(as_completed(futs)):
            out.append(fu.result())
            if (i+1) % 8 == 0:
                print(f"[P4 {i+1}/32] best iou in P4={max(x['iou'] for x in out):.4f}", flush=True)
    best_p4 = max(out, key=lambda x: x["iou"])
    best_overall = max(out + prev["results"] + [prev3], key=lambda x: x.get("iou", 0) if isinstance(x, dict) and "iou" in x else x["new_best_iou"])
    # generalization of best_p4
    gen_jobs = []
    for si, (dx, dy) in enumerate([(0.006,0.004),(-0.006,0.004),(0.006,-0.004),(-0.006,-0.004),(0,0.006),(0,-0.006)]):
        bc = best_p4["cfg"]; c = dict(bc)
        c["cloth_pos"] = [bc["cloth_pos"][0]+dx, bc["cloth_pos"][1]+dy, bc["cloth_pos"][2]]
        c["grasp_x"] = [bc["grasp_x"][0]+dx, bc["grasp_x"][1]+dx]
        c["grasp_y"] = bc["grasp_y"] + dy
        c["name"] = f"p4gen_{si}"
        gen_jobs.append(c)
    with ProcessPoolExecutor(max_workers=3, initializer=R.init_worker) as ex:
        gr = list(ex.map(R.run_cfg, gen_jobs))
    ious = [x["iou"] for x in gr if x["ok"]]
    summary = dict(
        p4_best_iou=round(best_p4["iou"], 4), p4_h_ratio=best_p4.get("h_ratio"), p4_w_ratio=best_p4.get("w_ratio"), p4_cent_err=best_p4.get("cent_err_px"),
        target_0p6_reached=bool(best_p4["iou"] >= 0.6), best_cfg=best_p4["cfg"], best_name=best_p4["name"],
        perturbed_ious=[round(v,4) for v in ious], perturbed_mean_iou=round(sum(ious)/max(1,len(ious)), 4),
        historical_best=0.3752,
    )
    json.dump(summary, open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_p4_summary.json", "w"), ensure_ascii=False, indent=1)
    print("P4 DONE", json.dumps({k:v for k,v in summary.items() if k!="best_cfg"}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
