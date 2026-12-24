# -*- coding: utf-8 -*-
"""Quantitative 3-way cross-validation: Kimi (manual visual) vs Gemini (agy) vs DINO+SAM3."""
import json, os
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE = r"C:\Users\tzh03\lab_modeling_work"
OUT = r"C:\Users\tzh03\Downloads\复现结果\实验室场景建模"
os.makedirs(os.path.join(OUT, "cross_validation"), exist_ok=True)

kimi = json.load(open(os.path.join(BASE, "kimi_scene_model.json"), encoding="utf-8"))["per_image"]
gem = json.load(open(os.path.join(OUT, "gemini_models.json"), encoding="utf-8"))["per_image"]
det = json.load(open(os.path.join(OUT, "dino_sam_summary.json"), encoding="utf-8"))["results"]

def iou_box(a, b):
    # both in 0-1000
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(ua, 1e-6)

def match_boxes(list_a, list_b, thr=0.3):
    """list items have bbox_1000 (or computed from bbox). Returns matched pairs (idx_a, idx_b, iou, center_err_px_1920)."""
    if not list_a or not list_b:
        return [], []
    C = np.ones((len(list_a), len(list_b)))
    for i, a in enumerate(list_a):
        for j, b in enumerate(list_b):
            C[i, j] = -iou_box(a["bbox_1000"], b["bbox_1000"])
    ri, ci = linear_sum_assignment(C)
    pairs = []
    used_a, used_b = set(), set()
    for i, j in zip(ri, ci):
        iou = -C[i, j]
        if iou >= thr:
            a, b = list_a[i], list_b[j]
            ca = a.get("center_1000") or [(a["bbox_1000"][0]+a["bbox_1000"][2])/2, (a["bbox_1000"][1]+a["bbox_1000"][3])/2]
            cb = b.get("center_1000") or [(b["bbox_1000"][0]+b["bbox_1000"][2])/2, (b["bbox_1000"][1]+b["bbox_1000"][3])/2]
            # convert 1000-normalized to 1920x1080 px
            dpx = np.hypot((ca[0]-cb[0])*1.92, (ca[1]-cb[1])*1.08)
            pairs.append((i, j, iou, dpx))
            used_a.add(i); used_b.add(j)
    unmatched_a = [i for i in range(len(list_a)) if i not in used_a]
    unmatched_b = [j for j in range(len(list_b)) if j not in used_b]
    return pairs, (unmatched_a, unmatched_b)

def det_to_list(d_key):
    feats = det.get(d_key, {}).get("features_with_pixel_coords", {})
    out = []
    for k, f in feats.items():
        x1, y1, x2, y2 = f["bbox"]
        # convert to 0-1000 assuming 1920x1080 photos (all det keys used below are photos 1920x1080)
        out.append({
            "id": k, "bbox_1000": [x1/1.92, y1/1.08, x2/1.92, y2/1.08],
            "center_1000": [f["u"]/1.92, f["v"]/1.08], "score": f["score"]
        })
    return out

summary = {"kimi_vs_gemini_medium": {}, "kimi_vs_dino_sam": {}, "gemini_low_vs_medium": {}}

for key in ["p110", "p092", "p099", "p127", "p167"]:
    ko = kimi[key]["objects"]
    go = gem.get("gemini-helium-medium", {}).get(key, {}).get("objects", [])
    pairs, (ua, ub) = match_boxes(ko, go, thr=0.3)
    summary["kimi_vs_gemini_medium"][key] = {
        "kimi_n": len(ko), "gemini_n": len(go), "matched_iou03": len(pairs),
        "matched_iou05": sum(1 for p in pairs if p[2] >= 0.5),
        "mean_matched_iou": round(float(np.mean([p[2] for p in pairs])), 3) if pairs else None,
        "mean_center_err_px": round(float(np.mean([p[3] for p in pairs])), 1) if pairs else None,
        "kimi_only_ids": [ko[i]["id"] for i in ua],
        "gemini_only_ids": [go[j]["id"] for j in ub],
    }

    do = det_to_list(key)
    pd, (uda, udb) = match_boxes(ko, do, thr=0.3)
    # compute precision-like match of DINO boxes to Kimi's objects
    summary["kimi_vs_dino_sam"][key] = {
        "kimi_n": len(ko), "dino_n": len(do), "dino_matched_iou03": len(pd),
        "dino_matched_iou05": sum(1 for p in pd if p[2] >= 0.5),
        "mean_matched_iou": round(float(np.mean([p[2] for p in pd])), 3) if pd else None,
        "mean_center_err_px": round(float(np.mean([p[3] for p in pd])), 1) if pd else None,
        "dino_box_ids": [d["id"] for d in do],
        "matched_id_pairs": [(ko[i]["id"], do[j]["id"]) for i, j, _, _ in pd],
    }

for key in ["p110", "p099", "p167"]:
    gl = gem.get("gemini-helium-low", {}).get(key, {}).get("objects", [])
    gm = gem.get("gemini-helium-medium", {}).get(key, {}).get("objects", [])
    pairs, _ = match_boxes(gl, gm, thr=0.3)
    summary["gemini_low_vs_medium"][key] = {
        "low_n": len(gl), "medium_n": len(gm), "matched_iou03": len(pairs),
        "mean_matched_iou": round(float(np.mean([p[2] for p in pairs])), 3) if pairs else None,
        "mean_center_err_px": round(float(np.mean([p[3] for p in pairs])), 1) if pairs else None,
    }

# robot arm cross-check on p167
ka = kimi["p167"]["robot_arms"]
ga = gem["gemini-helium-medium"]["p167"].get("robot_arms", [])
summary["p167_arm_counts"] = {"kimi": len(ka), "gemini_medium": len(ga), "gemini_low": len(gem.get("gemini-helium-low", {}).get("p167", {}).get("robot_arms", [])), "kimi_arm_wristcam": [a["label"] for a in ka if a.get("has_wrist_camera")]}

# Metric tabletop position comparison on p110 using calibrated ArUco homography & PnP rays at object heights
cam_pnp = json.load(open(os.path.join(BASE, "cam_pnp.json"), encoding="utf-8"))
d = cam_pnp["p110"]
K = np.array([[d["f_px"],0,d["cx"]],[0,d["f_px"],d["cy"]],[0,0,1.0]])
R = np.array(d["R_board_to_cam"]); t = np.array(d["t_board_to_cam_mm"])
C = -R.T @ t
def pixel_to_board_xy(u, v, h_mm):
    dc = np.linalg.inv(K) @ np.array([u, v, 1.0])
    db = R.T @ dc; db /= np.linalg.norm(db)
    s = (-h_mm - C[2]) / db[2]
    P = C + s * db
    return P[:2] / 10.0  # mm -> cm

# Compare positions for key objects identified by me (using color/shape match labels across models)
# For each Kimi object, find best IoU Gemini object and compute board-plane position difference (cm) with each at its height
pos_comp = []
ko110 = kimi["p110"]["objects"]
go110 = gem["gemini-helium-medium"]["p110"]["objects"]
pairs, _ = match_boxes(ko110, go110, thr=0.2)
for i, j, iou, dpx in pairs:
    k = ko110[i]; g = go110[j]
    h_mm = k["size_est_cm"][2] * 10.0 * 0.5  # half height in mm
    kp = pixel_to_board_xy(k["center_1000"][0]*1.92, k["center_1000"][1]*1.08, h_mm)
    gp = pixel_to_board_xy(g["center_1000"][0]*1.92, g["center_1000"][1]*1.08, h_mm)
    pos_comp.append({
        "kimi_id": k["id"], "gemini_id": g.get("id"), "iou": round(iou, 3),
        "pos_diff_cm_at_est_height": round(float(np.linalg.norm(kp - gp)), 2),
        "kimi_xy_cm": np.round(kp, 1).tolist(), "gemini_xy_cm": np.round(gp, 1).tolist(),
    })
summary["p110_table_plane_position_diff_cm"] = pos_comp
summary["p110_mean_position_diff_cm"] = round(float(np.mean([p["pos_diff_cm_at_est_height"] for p in pos_comp])), 2) if pos_comp else None

json.dump(summary, open(os.path.join(OUT, "cross_validation", "cross_validation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(summary["kimi_vs_gemini_medium"], ensure_ascii=False, indent=1))
print("DINO vs Kimi:", json.dumps(summary["kimi_vs_dino_sam"], ensure_ascii=False, indent=1))
print("p110 mean pos diff cm:", summary["p110_mean_position_diff_cm"])
print("arm counts:", summary["p167_arm_counts"])
