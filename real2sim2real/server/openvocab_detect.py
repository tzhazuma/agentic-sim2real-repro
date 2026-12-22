"""Grounding DINO detection (runs inside the open-robot-skills grounding-dino venv).

Usage:
  python openvocab_detect.py --bundle <bundle_dir> --image img.png \
      --prompts prompts.json --out detections.json [--box-threshold 0.2]
prompts.json: [{"name": "red_cube", "text": "red cube."}, ...]
Output: {"detections": {name: {"box": {x1,y1,x2,y2}, "score": float, "label": str,
                               "all": [{"box":..., "score":...}, ...]}}}
"""
from __future__ import annotations

import argparse
import json
import sys


def _box_to_dict(b):
    if isinstance(b, dict):
        return {k: float(b[k]) for k in ("x1", "y1", "x2", "y2") if k in b}
    return {"x1": float(b.x1), "y1": float(b.y1), "x2": float(b.x2), "y2": float(b.y2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box-threshold", type=float, default=0.12)
    ap.add_argument("--text-threshold", type=float, default=0.12)
    ap.add_argument("--min-side", type=int, default=800,
                    help="upscale the image so its longest side reaches this many pixels before detection")
    args = ap.parse_args()

    sys.path.insert(0, args.bundle)
    import numpy as np
    from PIL import Image

    import tools  # the bundle's tool module (detect is a plain function)

    pil = Image.open(args.image).convert("RGB")
    w0, h0 = pil.size
    scale = max(1.0, float(args.min_side) / float(max(w0, h0)))
    if scale > 1.0:
        pil = pil.resize((int(round(w0 * scale)), int(round(h0 * scale))), Image.LANCZOS)
    img = np.array(pil)
    prompts = json.load(open(args.prompts, encoding="utf-8"))

    out = {"detections": {}}
    for p in prompts:
        name, text = p["name"], p["text"]
        try:
            res = tools.detect(img, text, args.box_threshold, args.text_threshold)
            dets = res.get("detections", []) if isinstance(res, dict) else []
        except Exception as e:  # noqa: BLE001
            out["detections"][name] = {"error": repr(e)}
            continue
        allb = []
        for d in dets:
            try:
                b = _box_to_dict(d["box"])
                b = {k: v / scale for k, v in b.items()}  # back to original pixel coords
                allb.append({"box": b, "score": float(d["score"]), "label": str(d.get("label", ""))})
            except Exception:  # noqa: BLE001
                continue
        allb.sort(key=lambda x: -x["score"])
        if allb:
            best = allb[0]
            out["detections"][name] = {"box": best["box"], "score": best["score"], "label": best["label"], "all": allb[:5]}
        else:
            out["detections"][name] = {"box": None, "score": 0.0, "label": "", "all": []}
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    print("detect ->", args.out)


if __name__ == "__main__":
    main()
