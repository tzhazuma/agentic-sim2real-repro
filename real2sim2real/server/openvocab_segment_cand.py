"""SAM3 segmentation for unique candidate boxes (runs in sam3 venv)."""
from __future__ import annotations

import argparse
import json
import sys


def _iou(a, b):
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / max(ua, 1e-6)


def _get(res, key):
    return res.get(key) if isinstance(res, dict) else getattr(res, key, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.bundle)
    import numpy as np
    from PIL import Image

    import tools

    img = np.array(Image.open(args.image).convert("RGB"))
    data = json.load(open(args.cands, encoding="utf-8"))

    uniq = []  # (key, box)
    for name, d in data["candidates"].items():
        for c in d.get("boxes", []):
            if not any(_iou(c["box"], b) > 0.95 for _, b in uniq):
                uniq.append((len(uniq), c["box"]))

    feats_by_key = {}
    for key, box in uniq:
        try:
            res = tools.segment_box(img, box)
            masks = np.asarray(_get(res, "masks"))
            scores = _get(res, "scores")
            scores = np.asarray(scores) if scores is not None else np.zeros(len(masks))
            if masks.size == 0:
                feats_by_key[key] = {"error": "no mask"}
                continue
            best = int(np.argmax(scores)) if scores.size else 0
            m = masks[best].astype(bool)
            ys, xs = np.where(m)
            area = float(m.sum())
            mean_rgb = [float(v) for v in img[m].reshape(-1, 3).mean(axis=0)]
            feats_by_key[key] = {
                "u": float(xs.mean()), "v": float(ys.mean()), "area": area,
                "sqrt_area": float(area ** 0.5), "mean_rgb": mean_rgb,
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "mask_score": float(scores[best]) if scores.size else 0.0, "box": box,
            }
        except Exception as e:  # noqa: BLE001
            feats_by_key[key] = {"error": repr(e)}

    # map box back to candidates by IoU > 0.95
    out = {"candidates": {}, "unique_count": len(uniq)}
    for name, d in data["candidates"].items():
        lst = []
        for c in d.get("boxes", []):
            matched = None
            for key, b in uniq:
                if _iou(c["box"], b) > 0.95:
                    matched = feats_by_key[key]
                    break
            item = {"box": c["box"], "dino_score": c["score"], "label": c["label"]}
            if matched and "error" not in matched:
                item.update(matched)
            else:
                item["seg_error"] = (matched or {}).get("error", "unmatched")
            lst.append(item)
        out["candidates"][name] = {"prompt_text": d.get("prompt_text", ""), "boxes": lst}
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    print("segment_cand ->", args.out, "unique boxes:", len(uniq))


if __name__ == "__main__":
    main()
