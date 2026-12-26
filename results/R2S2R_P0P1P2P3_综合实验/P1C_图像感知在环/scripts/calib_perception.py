# -*- coding: utf-8 -*-
"""Perception self-check + calibration on real MuJoCo renders.

Outputs figs/calib_*.png and data (JSON) printed / written to data/calib_perception.json.
"""
import sys, os, math, json, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image, ImageDraw
from ik_controller import DualPiperIK
import p1c_env as env
import perception_p1c as perc

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环"
FIG = os.path.join(ROOT, "figs"); DATA = os.path.join(ROOT, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DATA, exist_ok=True)

XML = env.build_derived_xml()
N_CAL = 30
NOISE_STD = 8.0
PATCH_RANGE = (50, 84)
OFFSET_PX = 32.0


def draw_boxes(im, det, cam_pos, cam_R, fovy, truth_xy=None, ztop=None):
    pil = Image.fromarray(im).convert("RGB")
    dr = ImageDraw.Draw(pil)
    colors = {"yellow": (0, 255, 255), "orange": (255, 0, 255), "basket": (0, 255, 0)}
    for k, col in colors.items():
        d = det.get(k)
        if d is None:
            continue
        x0, y0, x1, y1 = d["bbox"]
        dr.rectangle([x0, y0, x1 - 1, y1 - 1], outline=col, width=2)
        dr.line([d["u"] - 8, d["v"], d["u"] + 8, d["v"]], fill=col, width=2)
        dr.line([d["u"], d["v"] - 8, d["u"], d["v"] + 8], fill=col, width=2)
    if truth_xy:
        for kind, (tx, ty) in truth_xy.items():
            z = ztop[kind] if ztop else 0.0
            u, v, _ = perc.project_point(cam_pos, cam_R, fovy, [tx, ty, z])
            dr.line([u - 10, v - 10, u + 10, v + 10], fill=(255, 255, 255), width=2)
            dr.line([u - 10, v + 10, u + 10, v - 10], fill=(255, 255, 255), width=2)
    return pil


def main():
    t0 = time.time()
    m = env.make_model(XML); d = mujoco.MjData(m); ik = DualPiperIK(m, d)
    rp = env.RendererPool(m)
    cam_pos, cam_quat, fovy = perc.topcam_pose(m)
    cam_R = np.eye(3)

    rows = {k: [] for k in ["topcam_clean_yellow", "topcam_clean_orange", "topcam_clean_basket",
                            "topcam_dist_yellow", "topcam_dist_orange", "topcam_dist_basket",
                            "wrist_clean_yellow", "wrist_clean_orange",
                            "wrist_dist_yellow", "wrist_dist_orange"]}
    # extra variants for wrist method selection
    variants = {k: [] for k in ["centroid_top", "centroid_mid", "bbox_top", "bbox_mid"]}
    miss = {"topcam_clean": 0, "topcam_dist": 0, "wrist_clean": 0, "wrist_dist": 0}

    for si in range(N_CAL):
        seed = 7000 + si
        env.reset_episode(m, d, ik, seed, rng=np.random.default_rng(seed))
        ty = ik.body_pos("yellow_block").copy(); to = ik.body_pos("orange_block").copy(); tb = ik.body_pos("white_basket").copy()
        truth = {"yellow": (float(ty[0]), float(ty[1])), "orange": (float(to[0]), float(to[1]))}
        im_clean = rp.render(d, "topcam")
        det_c = perc.detect_topcam(im_clean, denoise=False)

        rng_d = np.random.default_rng(9000 + si)
        specs = perc.topcam_patch_specs(rng_d, cam_pos, cam_R, fovy, size_range=PATCH_RANGE, offset_px=OFFSET_PX)
        im_dist = perc.apply_disturbance(im_clean, rng_d, noise_std=NOISE_STD, patch_specs=specs)
        det_d = perc.detect_topcam(im_dist, denoise=True)

        if si == 0:
            p1 = draw_boxes(im_clean, det_c, cam_pos, cam_R, fovy, truth, perc.Z_TOP)
            p1.save(os.path.join(FIG, "example_topcam_clean_boxes.png"))
            p2 = draw_boxes(im_dist, det_d, cam_pos, cam_R, fovy, truth, perc.Z_TOP)
            p2.save(os.path.join(FIG, "example_topcam_disturbed_boxes.png"))

        def rec_top(tag, det, im=None):
            for kind, key in (("yellow", "yellow"), ("orange", "orange")):
                dd = det.get(key)
                if dd is None:
                    miss[tag] += 1
                    continue
                gt_u, gt_v, _ = perc.project_point(cam_pos, cam_R, fovy, [truth[kind][0], truth[kind][1], perc.Z_TOP[kind]])
                pw = perc.unproject_pixel(cam_pos, cam_R, fovy, dd["u"], dd["v"], perc.Z_TOP[kind])
                rows[f"{tag}_{kind}"].append(dict(
                    px_err=float(math.hypot(dd["u"] - gt_u, dd["v"] - gt_v)),
                    err_mm=float(1000 * math.hypot(pw[0] - truth[kind][0], pw[1] - truth[kind][1])),
                    area=dd["area"], mode=dd["mode"]))
            dd = det.get("basket")
            if dd is None:
                miss[tag] += 1
                return
            gt_u, gt_v, _ = perc.project_point(cam_pos, cam_R, fovy, [tb[0], tb[1], perc.BASKET_FLOOR_Z])
            # basket bbox centre used as the perceived centre
            pw = perc.unproject_pixel(cam_pos, cam_R, fovy, dd["bbox_u"], dd["bbox_v"], perc.BASKET_FLOOR_Z)
            rows[f"{tag}_basket"].append(dict(
                px_err=float(math.hypot(dd["bbox_u"] - gt_u, dd["bbox_v"] - gt_v)),
                err_mm=float(1000 * math.hypot(pw[0] - tb[0], pw[1] - tb[1])), area=dd["area"]))

        rec_top("topcam_clean", det_c)
        rec_top("topcam_dist", det_d)

        # estimate world XY from detections (strategy view)
        def est_from(det):
            out = {}
            for kind, key, zt in (("yellow", "yellow", perc.YELLOW_TOP_Z), ("orange", "orange", perc.ORANGE_TOP_Z)):
                if det.get(key) is None:
                    out[kind] = perc.NOMINAL_BLOCK_XY[kind]
                else:
                    pw = perc.unproject_pixel(cam_pos, cam_R, fovy, det[key]["u"], det[key]["v"], zt)
                    out[kind] = (float(pw[0]), float(pw[1]))
            dk = det.get("basket")
            if dk is None:
                out["basket"] = (0.0708, 0.0104)
            else:
                pw = perc.unproject_pixel(cam_pos, cam_R, fovy, dk["bbox_u"], dk["bbox_v"], perc.BASKET_FLOOR_Z)
                out["basket"] = (float(pw[0]), float(pw[1]))
            return out
        est_c = est_from(det_c); est_d = est_from(det_d)

        # wrist hover: for each condition, move to hover at the *estimated* xy (C protocol)
        for cond, est, dist in (("clean", est_c, False), ("dist", est_d, True)):
            for side, kind, bname in (("L", "yellow", "yellow_block"), ("R", "orange", "orange_block")):
                env.reset_episode(m, d, ik, seed, rng=np.random.default_rng(seed))
                px, py = est[kind]
                ik.move_to(side, [px, py, env.HOVER_Z], jaw_angle_deg=0.0, grip_open=1.0)
                cname = f"{side}_wristcam"
                imw = rp.render(d, cname)
                cpos, cR, cfov = env.cam_pose(m, d, cname)
                if dist:
                    rng_w = np.random.default_rng(9500 + si * 2 + (0 if side == "L" else 1))
                    wspec = perc.random_patch_specs(rng_w, n=2, size_range=PATCH_RANGE)
                    imw = perc.apply_disturbance(imw, rng_w, noise_std=NOISE_STD, patch_specs=wspec)
                # variants
                for vname, method, zkey in (("centroid_top", "centroid", "top"), ("centroid_mid", "centroid", "mid"),
                                            ("bbox_top", "bbox", "top"), ("bbox_mid", "bbox", "mid")):
                    zp = perc.Z_TOP[kind] if zkey == "top" else perc.Z_MID[kind]
                    res = perc.detect_wrist(imw, kind, cpos, cR, cfov, est[kind], denoise=True,
                                            method=method, z_plane=zp)
                    if not res["found"]:
                        continue
                    tx, ty = truth[kind]
                    variants[vname].append(1000.0 * math.hypot(res["world"][0] - tx, res["world"][1] - ty))
                res = perc.detect_wrist(imw, kind, cpos, cR, cfov, est[kind], denoise=True,
                                        method="bbox", z_plane=perc.Z_TOP[kind])
                tag = f"wrist_{cond}_{kind}"
                if not res["found"]:
                    miss[f"wrist_{cond}"] += 1
                    continue
                tx, ty = truth[kind]
                gt_u, gt_v, _ = perc.project_point(cpos, cR, cfov, [tx, ty, perc.Z_TOP[kind]])
                rows[tag].append(dict(
                    px_err=float(math.hypot(res["u"] - gt_u, res["v"] - gt_v)),
                    err_mm=float(1000 * math.hypot(res["world"][0] - tx, res["world"][1] - ty)),
                    area=res["area"]))
                if si == 0 and kind == "yellow":
                    im_save = draw_boxes(imw, {"yellow": dict(bbox=res["bbox"], u=res["u"], v=res["v"])},
                                         cpos, cR, cfov, {"yellow": truth["yellow"]}, perc.Z_TOP)
                    im_save.save(os.path.join(FIG, f"example_wrist_{('disturbed' if cond == 'dist' else 'clean')}_boxes.png"))
        if si == 0:
            Image.fromarray(im_clean).save(os.path.join(FIG, "example_topcam_clean_raw.png"))
            Image.fromarray(im_dist).save(os.path.join(FIG, "example_topcam_disturbed_raw.png"))

    rp.close()

    def stats(vals):
        a = np.asarray([v for v in vals if v is not None], dtype=float)
        if a.size == 0:
            return None
        return dict(n=int(a.size), mean=round(float(a.mean()), 3), median=round(float(np.median(a)), 3),
                    p95=round(float(np.percentile(a, 95)), 3), std=round(float(a.std()), 3),
                    max=round(float(a.max()), 3))

    summary = {}
    for k, rr in rows.items():
        if not rr:
            continue
        summary[k] = dict(
            px_err=stats([r["px_err"] for r in rr]),
            err_mm=stats([r["err_mm"] for r in rr]),
            area_median=float(np.median([r["area"] for r in rr])))
    var_summary = {k: stats(v) for k, v in variants.items()}
    out = dict(n_cal=N_CAL, noise_std=NOISE_STD, patch_range_px=list(PATCH_RANGE),
               miss=miss, summary=summary, wrist_variants_mm=var_summary,
               wall_time_s=round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(DATA, "calib_perception.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
