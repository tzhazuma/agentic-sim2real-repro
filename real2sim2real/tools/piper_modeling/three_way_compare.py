# -*- coding: utf-8 -*-
import json, os
import numpy as np

out = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模"
sam = json.load(open(r"C:\Users\tzh03\piper_det_out\perception_summary.json", encoding="utf-8"))["tasks"]
col = json.load(open(os.path.join(out, "color_seg_tracking_v2.json"), encoding="utf-8"))
gem = json.load(open(os.path.join(out, "gemini_piper_models.json"), encoding="utf-8"))

# canonical object names per task and aliases in gemini/color
canon = {
    "fold_the_towel": ["blue_towel"],
    "fold_tshirt": ["grey_tshirt"],
    "hand_blue_box": ["blue_box"],
    "move_basket_together": ["yellow_basket"],
    "put_block_in_bag": ["white_bag", "blue_block"],
    "put_block_in_box": ["orange_box", "red_block"],
    "put_block_inside_basket": ["white_basket", "yellow_block", "orange_block"],
    "put_bread_inside_the_basket_new": ["yellow_basket", "bread"],
}
aliases = {
    "wicker_basket": "yellow_basket", "grey_tshirt": "grey_tshirt",
}
# exclude non-target distractors from gemini matching (white_cable)
ignore_ids = {"white_cable"}

def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    a1 = max(0, b1[2]-b1[0]) * max(0, b1[3]-b1[1])
    a2 = max(0, b2[2]-b2[0]) * max(0, b2[3]-b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0

def center(b):
    return [(b[0]+b[2])/2, (b[1]+b[3])/2]

def to_px(bb1000):
    x1, y1, x2, y2 = bb1000
    return [x1/1000*640, y1/1000*480, x2/1000*640, y2/1000*480]

results = {"per_object_s0": [], "summary": {}}
for t, objs in canon.items():
    key = col[t]["key"]
    g_objs = [o for o in gem["medium"][key+"_s0"]["objects"] if o["id"] not in ignore_ids]
    gl_objs = [o for o in gem["low"][key+"_s0"]["objects"] if o["id"] not in ignore_ids]
    for cname in objs:
        sb = sam[t]["tracks"].get(cname, {}).get("s0")
        if sb is None:
            continue
        sbbox = sb["bbox"]
        # color match
        cb = col[t]["frames"]["s0"].get(cname)
        cbbox = cb["bbox"] if cb else None
        # gemini match by alias or max IoU
        def best_gem(glist):
            best = None; best_iou = -1
            for go in glist:
                cn = aliases.get(go["id"], go["id"])
                gb = to_px(go["bbox_1000"])
                i = iou(gb, sbbox) + (0.05 if cn == cname else 0.0)
                if (cn == cname or iou(gb, sbbox) >= 0.3) and i > best_iou:
                    best_iou = i; best = (go, gb)
            return best
        gm_b = best_gem(g_objs)
        gl_b = best_gem(gl_objs)
        row = {"task": t, "key": key, "obj": cname, "sam3_bbox": [round(v,1) for v in sbbox],
               "sam3_center": [round(sb["u"],1), round(sb["v"],1)]}
        if cbbox:
            row["color_iou"] = round(iou(cbbox, sbbox), 3)
            cc = center(cbbox)
            row["color_center_err_px"] = round(float(np.hypot(cc[0]-sb["u"], cc[1]-sb["v"])), 1)
        else:
            row["color_iou"] = 0.0
            row["color_center_err_px"] = None
        for label, gb_pair in [("gem_med", gm_b), ("gem_low", gl_b)]:
            if gb_pair:
                go, gb = gb_pair
                gc = center(gb)
                row[label+"_bbox"] = [round(v,1) for v in gb]
                row[label+"_id"] = go["id"]
                row[label+"_role"] = go.get("role")
                row[label+"_size_cm"] = go.get("size_est_cm")
                row[label+"_iou"] = round(iou(gb, sbbox), 3)
                row[label+"_center_err_px"] = round(float(np.hypot(gc[0]-sb["u"], gc[1]-sb["v"])), 1)
            else:
                row[label+"_iou"] = 0.0
                row[label+"_center_err_px"] = None
        results["per_object_s0"].append(row)

for method, prefix in [("color", "color"), ("gem_medium", "gem_med"), ("gem_low", "gem_low")]:
    ious = [r[prefix+"_iou"] for r in results["per_object_s0"]]
    errs = [r[prefix+"_center_err_px"] for r in results["per_object_s0"] if r[prefix+"_center_err_px"] is not None]
    results["summary"][method] = {
        "n": len(ious), "mean_iou": round(float(np.mean(ious)), 3), "median_iou": round(float(np.median(ious)), 3),
        "frac_iou_ge_0.5": round(sum(1 for v in ious if v >= 0.5)/len(ious), 3),
        "mean_center_err_px": round(float(np.mean(errs)), 1) if errs else None,
        "median_center_err_px": round(float(np.median(errs)), 1) if errs else None,
        "mean_center_err_mm_at_1mm_per_px": round(float(np.mean(errs)), 1) if errs else None,
    }

# trajectories & displacement cross check between color and SAM3
disp = []
for t in canon:
    for cname, sb in sam[t]["all_displacements"].items():
        cd = col[t]["displacement"].get(cname, {})
        entry = {"task": t, "obj": cname,
                 "sam3_s0_uv": sb["s0"], "sam3_s3_uv": sb["s3"],
                 "sam3_dx_px": sb["dx_px"], "sam3_dy_px": sb["dy_px"], "sam3_dist_px": sb["dist_px"],
                 "sam3_dir": sb["direction"]}
        if "dx_px" in cd:
            entry["color_dx_px"] = cd["dx_px"]
            entry["color_dy_px"] = cd["dy_px"]
            entry["color_dist_px"] = cd["dxy_px"]
            entry["delta_dist_px"] = round(abs(cd["dxy_px"] - sb["dist_px"]), 1)
        disp.append(entry)
results["displacement_compare"] = disp
# tracks area shrink for folding
fold_stats = {}
for t in ("fold_the_towel", "fold_tshirt"):
    tr = sam[t]["tracks"][list(sam[t]["tracks"].keys())[0]]
    a0 = tr["s0"]["area"]; a3 = tr["s3"]["area"]
    fold_stats[t] = {"area_s0": a0, "area_s3": a3, "area_ratio_s3_s0": round(a3/a0, 3),
                     "bbox_s0": tr["s0"]["bbox"], "bbox_s3": tr["s3"]["bbox"]}
results["fold_shrink"] = fold_stats

json.dump(results, open(os.path.join(out, "three_way_perception_comparison.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("SUMMARY:", json.dumps(results["summary"], indent=2, ensure_ascii=False))
for r in results["per_object_s0"]:
    print(r["key"], r["obj"], "colorIoU=", r["color_iou"], "gemMedIoU=", r["gem_med_iou"], "gemMedErr=", r["gem_med_center_err_px"], "gemLowIoU=", r["gem_low_iou"], "gemLowErr=", r["gem_low_center_err_px"], "sizeCM=", r.get("gem_med_size_cm"))
print("DISP:")
for d in disp:
    print(d["task"], d["obj"], "sam3 d=(%.1f,%.1f) dist=%.1f" % (d["sam3_dx_px"], d["sam3_dy_px"], d["sam3_dist_px"]), "color dist=", d.get("color_dist_px"))
print("FOLD:", fold_stats)
