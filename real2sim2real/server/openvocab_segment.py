"""SAM3 box-prompted segmentation (runs inside the open-robot-skills sam3 venv).

Usage:
  python openvocab_segment.py --bundle <bundle_dir> --image img.png \
      --boxes detections.json --out features.json [--mask-dir masks/]

Reads the Grounding DINO output (per-name best box) and writes per-object
features compatible with r2s2r.perception.detect_color_blobs:
  {name: {"u","v","area","sqrt_area","bbox","score"}}
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _get(res, key):
    if isinstance(res, dict):
        return res.get(key)
    return getattr(res, key, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask-dir", default="")
    args = ap.parse_args()

    sys.path.insert(0, args.bundle)
    import numpy as np
    from PIL import Image

    import tools

    img = np.array(Image.open(args.image).convert("RGB"))
    dets = json.load(open(args.boxes, encoding="utf-8"))["detections"]

    out = {}
    if args.mask_dir:
        os.makedirs(args.mask_dir, exist_ok=True)
    for name, d in dets.items():
        box = d.get("box")
        if not box:
            out[name] = {"error": "no box"}
            continue
        try:
            res = tools.segment_box(img, box)
            masks = _get(res, "masks")
            scores = _get(res, "scores")
            masks = np.asarray(masks)
            scores = np.asarray(scores) if scores is not None else np.zeros(len(masks))
            if masks.size == 0:
                out[name] = {"error": "no mask"}
                continue
            best = int(np.argmax(scores)) if scores.size else 0
            m = masks[best].astype(bool)
            ys, xs = np.where(m)
            area = float(m.sum())
            mean_rgb = [float(v) for v in img[m].reshape(-1, 3).mean(axis=0)]
            feat = {
                "u": float(xs.mean()), "v": float(ys.mean()), "area": area,
                "sqrt_area": float(area ** 0.5),
                "mean_rgb": mean_rgb,
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "score": float(scores[best]) if scores.size else 0.0,
                "box": box,
            }
            out[name] = feat
            if args.mask_dir:
                Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(args.mask_dir, f"{name}.png"))
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": repr(e)}
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    print("segment ->", args.out)


if __name__ == "__main__":
    main()
