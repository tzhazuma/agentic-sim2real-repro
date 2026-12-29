# -*- coding: utf-8 -*-
"""F2-Cb cloth parameter automatic correction (pure MuJoCo physics, render=False, zero OpenGL)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json, time, math, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

P1B = r"C:\Users\tzh03\Downloads\复现结果\P1B_布料柔性仿真"
sys.path.insert(0, os.path.join(P1B, "scripts"))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")

WORK = r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth"
os.makedirs(WORK, exist_ok=True)

REAL_S3_IOU_KEY = "sim_folded_vs_real_s3"


def init_worker():
    import towel_fold_sim as T
    orig_sx = T.scene_xml
    mesh_abs = os.path.join(P1B, "meshes").replace("\\", "/")
    def patched_sx(cfg):
        return orig_sx(cfg).replace("../meshes", mesh_abs).replace("../piper_extract_local", r"C:/Users/tzh03/piper_extract_local")
    T.scene_xml = patched_sx
    T.SCENE_DIR = os.path.join(WORK, "scenes")
    T.RUN_DIR = os.path.join(WORK, "runs")
    T.IMAGE_DIR = os.path.join(WORK, "images")
    os.makedirs(T.SCENE_DIR, exist_ok=True)
    os.makedirs(T.RUN_DIR, exist_ok=True)
    os.makedirs(T.IMAGE_DIR, exist_ok=True)


def run_cfg(cfg):
    import towel_fold_sim as T
    t0 = time.time()
    try:
        m, _, _ = T.run_episode(cfg, verbose=False, save_frames=False, render=False)
        iou = float(m["iou"][REAL_S3_IOU_KEY])
        hr = float(m["ratios"]["height_ratio_sim"])
        wr = float(m["ratios"]["width_ratio_sim"])
        # centroid distance from folded bbox vs real s3 centroid [416.6, 149.4]
        bb = m["folded"]["bbox_px_projected"]
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        cent_err = float(math.hypot(cx - 416.6, cy - 149.4))
        score = iou - 0.5 * abs(hr - 0.4388) - 0.3 * abs(wr - 0.863) - 0.003 * cent_err
        return dict(name=cfg["name"], ok=True, iou=iou, h_ratio=hr, w_ratio=wr, cent_err_px=round(cent_err, 1),
                    score=round(score, 4), wall_s=round(time.time() - t0, 1), cfg=cfg)
    except Exception as ex:
        return dict(name=cfg["name"], ok=False, iou=0.0, score=-1.0, error=repr(ex)[:200],
                    wall_s=round(time.time() - t0, 1), cfg=cfg)


BOUNDS = {
    "grasp_y": (-0.055, -0.005),
    "place_z": (0.032, 0.09),
    "peak_h": (0.10, 0.22),
    "slide_y": (-0.04, 0.06),
    "tiltL": (20.0, 45.0),
    "tiltR": (12.0, 35.0),
    "radius": (0.002, 0.005),
    "young_log": (math.log10(4e3), math.log10(8e4)),
    "damping": (0.005, 0.05),
    "cloth_friction": (1.0, 3.0),
    "pad_friction": (2.0, 5.0),
    "mass": (0.08, 0.2),
    "z_grasp": (0.029, 0.04),
}


def sample_cfg(name, rng):
    cfg = T_default_config()
    gy = rng.uniform(*BOUNDS["grasp_y"])
    cfg["grasp_y"] = round(gy, 4)
    gxL = round(rng.uniform(0.03, 0.085), 4)
    gxR = round(rng.uniform(0.165, 0.215), 4)
    cfg["grasp_x"] = [gxL, gxR]
    cfg["place_z"] = round(rng.uniform(*BOUNDS["place_z"]), 4)
    cfg["peak_h"] = round(rng.uniform(*BOUNDS["peak_h"]), 4)
    cfg["slide_y"] = round(rng.uniform(*BOUNDS["slide_y"]), 4)
    cfg["tilt_deg"] = [round(rng.uniform(*BOUNDS["tiltL"]), 1), round(rng.uniform(*BOUNDS["tiltR"]), 1)]
    psi_mag = rng.choice([70.0, 90.0, 110.0])
    cfg["psi_deg"] = [psi_mag, -psi_mag]
    cfg["radius"] = round(rng.uniform(*BOUNDS["radius"]), 4)
    cfg["young"] = float(10 ** rng.uniform(*BOUNDS["young_log"]))
    cfg["damping"] = round(rng.uniform(*BOUNDS["damping"]), 4)
    cfg["cloth_friction"] = round(rng.uniform(*BOUNDS["cloth_friction"]), 3)
    cfg["pad_friction"] = round(rng.uniform(*BOUNDS["pad_friction"]), 3)
    cfg["mass"] = round(rng.uniform(*BOUNDS["mass"]), 4)
    cfg["z_grasp"] = round(rng.uniform(*BOUNDS["z_grasp"]), 4)
    cfg["name"] = name
    return cfg


def T_default_config():
    import towel_fold_sim as T
    return T.default_config()


def perturb_cfg(base_cfg, name, rng, scale=0.25):
    cfg = dict(base_cfg)
    cfg["name"] = name
    def clipv(v, lo, hi):
        return max(lo, min(hi, v))
    for k in ("grasp_y", "place_z", "peak_h", "slide_y", "radius", "damping", "cloth_friction", "pad_friction", "mass", "z_grasp"):
        lo, hi = BOUNDS[k]
        sd = (hi - lo) * scale
        cfg[k] = round(clipv(float(base_cfg[k]) + rng.gauss(0, sd), lo, hi), 4)
    cfg["tilt_deg"] = [round(clipv(base_cfg["tilt_deg"][0] + rng.gauss(0, 4*scale), 15, 50), 1),
                       round(clipv(base_cfg["tilt_deg"][1] + rng.gauss(0, 4*scale), 10, 40), 1)]
    cfg["young"] = float(10 ** clipv(math.log10(base_cfg["young"]) + rng.gauss(0, 0.15*scale/0.25), 3.5, 5.2))
    return cfg


def main():
    t0 = time.time()
    rng = random.Random(20261229)
    results = []

    # baseline reference run (default config) for sanity anchor
    init_worker()
    base_res = run_cfg(dict(T_default_config(), name="ref_default"))
    print("REF default:", {k: base_res.get(k) for k in ("ok", "iou", "h_ratio", "score", "wall_s", "error")}, flush=True)
    results.append(base_res)

    # Phase 1: 48 global random samples with 3 pure-CPU workers
    jobs = [sample_cfg(f"p1_{i:03d}", rng) for i in range(48)]
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker) as ex:
        futs = [ex.submit(run_cfg, c) for c in jobs]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result()
            results.append(r)
            if (i + 1) % 6 == 0 or i == 0:
                top = sorted([x for x in results if x["ok"]], key=lambda x: -x["score"])[:3]
                print(f"[P1 {i+1}/48] elapsed={time.time()-t0:.0f}s top iou={[round(x['iou'],3) for x in top]} scores={[x['score'] for x in top]}", flush=True)
                json.dump({"partial": True, "results": results}, open(os.path.join(WORK, "cloth_search_results.json"), "w"), ensure_ascii=False, indent=1)

    # Phase 2: local refinement around top 5 (32 samples)
    ok_sorted = sorted([x for x in results if x["ok"]], key=lambda x: -x["score"])
    top5 = [x["cfg"] for x in ok_sorted[:5]]
    jobs2 = []
    for i in range(32):
        base_c = top5[i % len(top5)]
        jobs2.append(perturb_cfg(base_c, f"p2_{i:03d}", rng, scale=0.25 if i < 20 else 0.12))
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker) as ex:
        futs = [ex.submit(run_cfg, c) for c in jobs2]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result()
            results.append(r)
            if (i + 1) % 8 == 0 or i == 0:
                top = sorted([x for x in results if x["ok"]], key=lambda x: -x["score"])[:3]
                print(f"[P2 {i+1}/32] elapsed={time.time()-t0:.0f}s best iou={top[0]['iou']} score={top[0]['score']} h_ratio={top[0]['h_ratio']}", flush=True)
                json.dump({"partial": True, "results": results}, open(os.path.join(WORK, "cloth_search_results.json"), "w"), ensure_ascii=False, indent=1)

    ok_sorted = sorted([x for x in results if x["ok"]], key=lambda x: -x["score"])
    best_by_iou = sorted([x for x in results if x["ok"]], key=lambda x: -x["iou"])[:3]
    # generalization on unseen initial cloth position perturbations for best-by-score and best-by-iou
    gen_jobs = []
    shifts = [(0.006, 0.004), (-0.006, 0.004), (0.006, -0.004), (-0.006, -0.004)]
    chosen = []
    seen_names = set()
    for x in ok_sorted[:2] + best_by_iou[:2]:
        if x["name"] not in seen_names:
            seen_names.add(x["name"]); chosen.append(x["cfg"])
    for ci, bc in enumerate(chosen[:3]):
        for si, (dx, dy) in enumerate(shifts):
            c = dict(bc)
            c["cloth_pos"] = [bc["cloth_pos"][0] + dx, bc["cloth_pos"][1] + dy, bc["cloth_pos"][2]]
            c["grasp_x"] = [bc["grasp_x"][0] + dx, bc["grasp_x"][1] + dx]
            c["grasp_y"] = bc["grasp_y"] + dy
            c["name"] = f"gen_{ci}_{si}"
            gen_jobs.append(c)
    gen_res = []
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker) as ex:
        futs = [ex.submit(run_cfg, c) for c in gen_jobs]
        for fu in as_completed(futs):
            r = fu.result()
            gen_res.append(r)

    # summarize per chosen config generalization
    gen_summary = []
    for ci, bc in enumerate(chosen[:3]):
        sub = [g for g in gen_res if g["name"].startswith(f"gen_{ci}_")]
        sub_ok = [g["iou"] for g in sub if g["ok"]]
        base_iou = [x for x in results if x["name"] == bc["name"]][0]["iou"]
        gen_summary.append(dict(config_name=bc["name"], base_iou=base_iou,
                                perturbed_ious=[round(v, 4) for v in sub_ok],
                                perturbed_mean_iou=round(float(np.mean(sub_ok)), 4) if sub_ok else None))

    out = dict(
        n_runs=len(results) + len(gen_res),
        historical_best_iou=0.3752,
        search_best_iou=round(best_by_iou[0]["iou"], 4),
        search_best_iou_cfg=best_by_iou[0]["cfg"],
        search_best_score_entry={k: ok_sorted[0][k] for k in ("name", "iou", "h_ratio", "w_ratio", "cent_err_px", "score", "cfg")},
        target_iou_0p6_achieved_on_base=bool(best_by_iou[0]["iou"] >= 0.6),
        generalization_summary=gen_summary,
        top10_by_iou=[{k: x[k] for k in ("name", "iou", "h_ratio", "w_ratio", "cent_err_px", "score")} for x in sorted([r for r in results if r["ok"]], key=lambda z: -z["iou"])[:10]],
        results=results, gen_results=gen_res, wall_s=round(time.time() - t0, 1),
    )
    json.dump(out, open(os.path.join(WORK, "cloth_search_final.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(best_by_iou[0]["cfg"], open(os.path.join(WORK, "best_cloth_config.json"), "w"), indent=2)
    print("CLOTH SEARCH DONE", json.dumps({k: v for k, v in out.items() if k not in ("results", "gen_results", "search_best_iou_cfg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
