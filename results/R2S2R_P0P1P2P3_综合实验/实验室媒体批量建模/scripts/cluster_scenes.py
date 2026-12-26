# -*- coding: utf-8 -*-
"""Cluster 101 recognized frames into semantic scene clusters and pick representative frames.
Features: weighted TF-IDF over scene_type, view_type, table_surface, arms count, keywords,
object (color, category) tokens incl. held emphasis, and Chinese summary bigrams.
Clustering: cosine distance + average-linkage agglomerative; k selected by silhouette in [8, 13].
"""
import os, sys, json, re, math
import numpy as np
from collections import Counter, defaultdict
from scipy import ndimage
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模"
ALL_JSON = os.path.join(OUT_DIR, "all_annotations.json")
PHOTO_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
FRAME_DIR = os.path.join(OUT_DIR, "frames")

WEIGHTS = dict(scene_w=4.5, view_w=2.2, held_w=4.0, kw_w=1.4, obj_w=0.9, zh_w=0.2, arm_w=0.4, surface_w=0.5)
GENERIC_KW = {"green_mat", "tabletop", "tabletop_layout", "held_in_hand", "handheld_closeup",
              "lab_panorama", "oblique", "closeup", "top_down", "oblique_view", "green_table",
              "robot_arm", "tabletop_objects", "lab_table"}


def cat_of(o):
    t = (str(o.get("id", "")).lower() + " " + str(o.get("shape_zh", "")).lower())
    if any(k in t for k in ["cup", "杯"]):
        return "cup"
    if any(k in t for k in ["bracket", "mount", "stand", "夹", "支架", "座"]):
        return "bracket"
    if any(k in t for k in ["screw", "bolt", "螺栓", "螺丝"]):
        return "screw"
    if any(k in t for k in ["cloth", "布", "毛巾"]):
        return "cloth"
    if any(k in t for k in ["bag", "袋", "包装"]):
        return "bag"
    if any(k in t for k in ["bin", "box", "basket", "container", "收纳盒", "盒", "篮", "箱", "桶", "碗"]):
        return "container"
    if any(k in t for k in ["block", "lego", "brick", "积木"]):
        return "block"
    if any(k in t for k in ["strip", "bar", "tool", "handle", "hook", "stick", "条", "杆", "棒", "工具", "柄"]):
        return "bar_tool"
    if any(k in t for k in ["ring", "band", "mesh", "环", "圈", "网"]):
        return "ring_mesh"
    if any(k in t for k in ["disc", "disk", "bowl", "plate", "盘", "饼"]):
        return "disc"
    if any(k in t for k in ["ball", "球"]):
        return "ball"
    if any(k in t for k in ["tray", "托盘"]):
        return "tray"
    return "other"


def norm_color(c):
    c = str(c or "").lower().replace("-", "_").replace(" ", "_")
    for key, val in [("light_blue", "lightblue"), ("lightblue", "lightblue"), ("lt_blue", "lightblue"),
                     ("yellow", "yellow"), ("blue", "blue"), ("red", "red"), ("orange", "orange"),
                     ("black", "black"), ("white", "white"), ("grey", "grey"), ("gray", "grey"),
                     ("green", "green"), ("pink", "pink"), ("purple", "purple")]:
        if key in c:
            return val
    return c or "unknown"


def is_held_object(o):
    return bool(o.get("held")) or o.get("role") == "held_object"


def effective_scene_type(p):
    """VLM scene_type with one deterministic correction: low-angle wide shots with >=2 robot arms
    (pitch<=35 deg and robot_arm keyword) belong to the lab_panorama / workstation group."""
    st = str(p.get("scene_type", "?")).lower()
    try:
        arms = int((p.get("arms_visible") or {}).get("count", 0))
    except Exception:
        arms = 0
    try:
        pitch = float((p.get("view_angle") or {}).get("pitch_deg") or 0)
    except Exception:
        pitch = 0.0
    kws = {str(k).lower() for k in (p.get("keywords") or [])}
    summ = str(p.get("scene_summary_zh", ""))
    is_handheld = ("held_in_hand" in kws) or ("手持" in summ) or str(p.get("scene_type")) == "handheld_closeup"
    if (st != "lab_panorama" and not is_handheld and arms >= 2 and pitch <= 35
            and ("robot_arm" in kws or "dual_arm" in kws)):
        return "lab_panorama"
    return st


def build_matrix(valid):
    meta = []
    for a in valid:
        p = a["recognition"]
        w = defaultdict(float)
        def add(t, v):
            w[t] += v
        eff_st = effective_scene_type(p)
        add("st_" + eff_st, WEIGHTS["scene_w"])
        add("vt_" + str((p.get("view_angle") or {}).get("type", "?")).lower(), WEIGHTS["view_w"])
        add("sf_" + str(p.get("table_surface", "?")).lower(), WEIGHTS["surface_w"])
        try:
            arms = int((p.get("arms_visible") or {}).get("count", 0))
        except Exception:
            arms = 0
        add(f"arms_{min(arms, 3)}", WEIGHTS["arm_w"])
        for k in p.get("keywords") or []:
            k = re.sub(r"[^a-z0-9_]+", "_", str(k).lower()).strip("_")
            if k and k not in GENERIC_KW:
                add("kw_" + k, WEIGHTS["kw_w"])
        objs = p.get("objects") or []
        for oi, o in enumerate(objs):
            col = norm_color(o.get("color_en"))
            cat = cat_of(o)
            if is_held_object(o):
                add(f"held_{col}_{cat}", WEIGHTS["held_w"])
                add(f"heldcol_{col}", 0.8)
            else:
                add(f"obj_{col}_{cat}", WEIGHTS["obj_w"])
            if o.get("role") == "goal_container":
                add(f"goal_{col}_{cat}", 0.5)
        zh = re.sub(r"[^\u4e00-\u9fff]+", " ", str(p.get("scene_summary_zh", "")))
        for seg in zh.split():
            for j in range(len(seg) - 1):
                add("zh_" + seg[j:j + 2], WEIGHTS["zh_w"])
        meta.append({"weights": w, "arms": arms,
                     "held_cats": sorted({f"{norm_color(o.get('color_en'))}_{cat_of(o)}" for o in objs if is_held_object(o)}),
                     "view": str((p.get("view_angle") or {}).get("type", "?")).lower(),
                     "scene_type": eff_st, "vlm_scene_type": str(p.get("scene_type", "?")).lower()})
    vocab = sorted({t for m in meta for t in m["weights"]})
    tok2id = {t: i for i, t in enumerate(vocab)}
    N = len(meta)
    df = np.zeros(len(vocab))
    for m in meta:
        for t in m["weights"]:
            df[tok2id[t]] += 1
    idf = np.log((1 + N) / (1 + df)) + 1.0
    X = np.zeros((N, len(vocab)))
    for r, m in enumerate(meta):
        for t, v in m["weights"].items():
            X[r, tok2id[t]] = v * idf[tok2id[t]]
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return X, meta


def compute_sharpness(valid):
    cache_path = os.path.join(OUT_DIR, "scripts", "_sharpness.json")
    if os.path.exists(cache_path):
        return json.load(open(cache_path, encoding="utf-8"))
    res = {}
    for a in valid:
        if a["media_type"] == "photo":
            path = os.path.join(PHOTO_DIR, a["input_file"])
        else:
            path = os.path.join(FRAME_DIR, a["input_file"])
        im = Image.open(path).convert("L")
        w, h = im.size
        im = im.resize((512, int(512 * h / w)), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        lap = ndimage.laplace(arr)
        res[a["key"]] = float(np.var(lap) * 1e3)
    json.dump(res, open(cache_path, "w", encoding="utf-8"), indent=2)
    return res


def frame_quality(a, sharp_norm, dom_scene, dom_view):
    """Higher is better: clarity / canonical angle / composition."""
    p = a["recognition"]
    objs = p.get("objects") or []
    held = [o for o in objs if is_held_object(o)]
    nonheld = [o for o in objs if not is_held_object(o)]
    s = 0.0
    vt = str((p.get("view_angle") or {}).get("type", "?")).lower()
    st = str(p.get("scene_type", "?")).lower()
    pitch = float((p.get("view_angle") or {}).get("pitch_deg") or 0)
    if st == dom_scene:
        s += 0.25
    if vt == dom_view:
        s += 0.20
    if dom_scene == "tabletop_layout":
        if vt == "top_down":
            s += 0.34
        elif vt == "oblique":
            s += 0.08
        s += 0.10 * min(len(nonheld), 8) / 8.0
        s -= 0.12 * len(held)
        arms_n = int((p.get("arms_visible") or {}).get("count") or 0)
        s -= 0.04 * min(arms_n, 2)
        conf = [o.get("pos_confidence", "low") for o in nonheld]
        if conf:
            s += 0.15 * sum(1 for c in conf if c in ("high", "medium")) / len(conf)
    elif dom_scene == "lab_panorama":
        if vt == "panorama":
            s += 0.15
        s += 0.06 * min(int((p.get("arms_visible") or {}).get("count") or 0), 4)
        s += 0.05 * min(len(nonheld), 8) / 8.0
    elif dom_scene in ("handheld_closeup", "arm_closeup"):
        if held:
            s += 0.15
            bb = held[0].get("bbox_1000") or [500, 500, 500, 500]
            cx = (bb[0] + bb[2]) / 2000.0
            cy = (bb[1] + bb[3]) / 2000.0
            d = math.hypot(cx - 0.5, cy - 0.5)
            s += 0.12 * max(0.0, 1 - d / 0.45)
    if 2 <= pitch <= 88:
        s += 0.05
    s += 0.10 * sharp_norm
    return s


def main():
    anns = json.load(open(ALL_JSON, encoding="utf-8"))
    valid = [a for a in anns if a.get("parse_ok") and a.get("recognition")]
    sharp = compute_sharpness(valid)
    X, meta = build_matrix(valid)
    N = len(valid)

    scan = {}
    labs = {}
    for k in range(6, 16):
        lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X)
        labs[k] = lab
        scan[k] = round(float(silhouette_score(X, lab, metric="cosine")), 4)
    cand_ks = list(range(8, 14))
    best_k = max(cand_ks, key=lambda k: scan[k])
    lab = labs[best_k]
    sil = scan[best_k]
    print("silhouette scan:", scan, "-> best_k =", best_k)

    groups = defaultdict(list)
    for i, l in enumerate(lab):
        groups[int(l)].append(i)
    order = sorted(groups, key=lambda c: (-len(groups[c]), min(valid[i]["key"] for i in groups[c])))

    # sharpness z-score within cluster
    clusters = []
    for ci, c in enumerate(order):
        idxs = groups[c]
        items = [valid[i] for i in idxs]
        n = len(items)
        sh = np.array([sharp.get(it["key"], 0.0) for it in items])
        sh_norm = (sh - sh.mean()) / (sh.std() + 1e-6)
        sub = X[idxs]
        sim = sub @ sub.T
        avg_sim = sim.mean(axis=1)
        stc = Counter(meta[idxs[j]]["scene_type"] for j in range(len(items)))
        vtc = Counter(str((it["recognition"].get("view_angle") or {}).get("type", "?")).lower() for it in items)
        dom_scene = stc.most_common(1)[0][0]
        dom_view = vtc.most_common(1)[0][0]
        scores = []
        for j, it in enumerate(items):
            q = frame_quality(it, float(sh_norm[j]), dom_scene, dom_view)
            total = 0.55 * q + 0.45 * float(avg_sim[j])
            scores.append(total)
        rank = np.argsort(-np.array(scores))
        primary = int(rank[0])

        def held_sig(item):
            p = item["recognition"]
            hs = sorted({f"{norm_color(o.get('color_en'))}_{cat_of(o)}" for o in (p.get("objects") or []) if is_held_object(o)})
            return tuple(hs) if hs else ("none",)

        def view_sig(item):
            return str((item["recognition"].get("view_angle") or {}).get("type", "?")).lower()

        secondary = None
        if n >= 5:
            prim_item = items[primary]
            # prefer a member with a different view type or different held-object category
            alt = None
            for j in rank[1:]:
                j = int(j)
                it = items[j]
                if view_sig(it) != view_sig(prim_item) or held_sig(it) != held_sig(prim_item):
                    if scores[j] >= 0.55 * scores[primary]:
                        alt = j
                        break
            if alt is None:
                # panorama/other large clusters: allow second best if cluster large and cosine sim to primary < 0.97
                if n >= 10:
                    for j in rank[1:]:
                        j = int(j)
                        if sim[primary, j] < 0.97:
                            alt = j
                            break
            if alt is None and n >= 10:
                alt = int(rank[1])
            secondary = alt

        def item_brief(j):
            it = items[j]
            p = it["recognition"]
            return {
                "key": it["key"], "input_file": it["input_file"], "media_type": it["media_type"],
                "scene_type": meta[valid.index(it)]["scene_type"], "vlm_scene_type": p.get("scene_type"), "view_type": view_sig(it),
                "pitch_deg": (p.get("view_angle") or {}).get("pitch_deg"),
                "held_objects": list(held_sig(it)),
                "n_objects": len(p.get("objects") or []),
                "quality_score": round(float(scores[j]), 4),
                "centroid_avg_cos_sim": round(float(avg_sim[j]), 4),
                "sharpness": round(float(sharp.get(it["key"], 0.0)), 4),
            }

        held_counter = Counter()
        obj_counter = Counter()
        kws = Counter()
        for it in items:
            p = it["recognition"]
            for o in p.get("objects") or []:
                tok = f"{norm_color(o.get('color_en'))}_{cat_of(o)}"
                (held_counter if is_held_object(o) else obj_counter)[tok] += 1
            for k in p.get("keywords") or []:
                kws[str(k).lower()] += 1

        reps = [item_brief(primary)]
        if secondary is not None:
            reps.append(item_brief(secondary))
        clusters.append({
            "cluster_id": f"C{ci+1:02d}",
            "size": n,
            "dominant_scene_type": dom_scene,
            "effective_scene_type_corrections": [
                it["key"] for it in items
                if meta[valid.index(it)]["scene_type"] != meta[valid.index(it)]["vlm_scene_type"]
            ],
            "dominant_view_type": dom_view,
            "summary": {
                "scene_types": dict(stc.most_common()),
                "view_types": dict(vtc.most_common()),
                "held_objects": dict(held_counter.most_common(6)),
                "table_objects": dict(obj_counter.most_common(8)),
                "top_keywords": dict(kws.most_common(10)),
            },
            "members": [
                {"key": it["key"], "input_file": it["input_file"], "media_type": it["media_type"],
                 "scene_type": meta[valid.index(it)]["vlm_scene_type"],
                 "effective_scene_type": meta[valid.index(it)]["scene_type"],
                 "view_type": view_sig(it), "summary_zh": it["recognition"].get("scene_summary_zh"),
                 "held": list(held_sig(it)) if held_sig(it) != ("none",) else []}
                for it in sorted(items, key=lambda x: x["key"])
            ],
            "members_keys": [it["key"] for it in sorted(items, key=lambda x: x["key"])],
            "representatives": reps,
            "ranked_members": [item_brief(int(j)) for j in rank],
        })

    out = {
        "method": "weighted TF-IDF (scene_type/view_type/table_surface/arms/keywords/object color+category with held emphasis/zh summary bigrams) -> row L2 norm -> cosine distance -> average-linkage agglomerative; k chosen by max silhouette over k=8..13; representative selection combines cluster-centroid similarity, per-frame quality heuristics (view canonicality, object count, pos confidence, composition) and measured image sharpness (Laplacian variance).",
        "weights": WEIGHTS,
        "n_items": N,
        "k_selected": best_k,
        "silhouette": round(float(sil), 4),
        "k_silhouette_scan": {str(k): scan[k] for k in sorted(scan)},
        "clusters": clusters,
    }
    json.dump(out, open(os.path.join(OUT_DIR, "clusters_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for c in clusters:
        print(f"\n=== {c['cluster_id']} n={c['size']} dom_scene={c['dominant_scene_type']} dom_view={c['dominant_view_type']} ===")
        reps = ", ".join(f"{r['key']}[{r['view_type']},{r['held_objects']},q={r['quality_score']}]" for r in c["representatives"])
        print("  reps:", reps)
        print("  summary:", json.dumps(c["summary"], ensure_ascii=False))
        print("  keys:", ",".join(c["members_keys"]))


if __name__ == "__main__":
    main()
