#!/usr/bin/env python3
"""MuJoCo RGB -> 2D grounding with programmatic color baseline vs a local VLM.

This is a fallback / lightweight instantiation of the mini -> MuJoCo migration:
- real MuJoCo rendered RGB frames (off-screen, 320x240)
- exact ground-truth object centroids from MuJoCo segmentation masks
- classic programmatic color-blob grounding baseline
- Qwen3-VL-4B served on the 148 host (OpenAI-compatible endpoint) via HTTP

Run:
  python mj_grounding.py --out results.json --overlays_dir overlays \
      --vlm-base-url http://10.19.138.148:8000/v1 --vlm-model qwen3-vl-4b-instruct
"""
import argparse
import base64
import io
import json
import math
import os
import re
import time
import urllib.request

import mujoco
import numpy as np
from PIL import Image, ImageDraw

W, H = 320, 240
COLORS = {
    "red_cube": ((230, 40, 40), "red cube"),
    "green_sphere": ((40, 200, 60), "green sphere"),
    "blue_cylinder": ((40, 80, 230), "blue cylinder"),
}


def make_xml(positions):
    red, green, blue = positions
    return f'''<mujoco>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0 0 2" diffuse="0.9 0.9 0.9"/>
    <geom name="table" type="plane" size="0.5 0.5 0.05" rgba="0.82 0.82 0.84 1"/>
    <body name="red_body" pos="{red[0]:.3f} {red[1]:.3f} 0.045">
      <geom name="red_cube" type="box" size="0.04 0.04 0.04" rgba="0.90 0.16 0.16 1"/>
    </body>
    <body name="green_body" pos="{green[0]:.3f} {green[1]:.3f} 0.045">
      <geom name="green_sphere" type="sphere" size="0.04" rgba="0.16 0.78 0.24 1"/>
    </body>
    <body name="blue_body" pos="{blue[0]:.3f} {blue[1]:.3f} 0.045">
      <geom name="blue_cylinder" type="cylinder" size="0.04 0.035" rgba="0.16 0.31 0.90 1"/>
    </body>
  </worldbody>
</mujoco>'''


def sample_positions(rng):
    pts = []
    for _ in range(1000):
        p = np.array([rng.uniform(-0.20, 0.20), rng.uniform(-0.15, 0.15)])
        if all(np.linalg.norm(p - q) > 0.11 for q in pts):
            pts.append(p)
            if len(pts) == 3:
                return pts
    return [np.array([-0.1, 0.0]), np.array([0.1, 0.0]), np.array([0.0, 0.1])]


def gt_centroids(model, seg, geom_names):
    out = {}
    for name in geom_names:
        gid = model.geom(name).id
        mask = seg[:, :, 0] == gid
        ys, xs = np.nonzero(mask)
        if len(xs) > 0:
            out[name] = (float(xs.mean()), float(ys.mean()), int(len(xs)))
    return out


def color_detector(rgb, color, tol=85):
    c = np.array(color, dtype=int)
    d = np.abs(rgb.astype(int) - c)
    mask = np.all(d <= tol, axis=-1)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


class VLMAgent:
    def __init__(self, base_url, model, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.parse_errors = 0

    def ground(self, rgb_img, target_phrase):
        buf = io.BytesIO()
        rgb_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        prompt = (f"This is a {W}x{H} robot-camera screenshot. Locate the center of the "
                  f"{target_phrase} on the table. Return ONLY JSON with normalized "
                  f"0-1000 coordinates like {{\"x\": 500, \"y\": 500}}.")
        payload = {
            "model": self.model, "temperature": 0, "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            ]}],
        }
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with self.opener.open(req, timeout=self.timeout) as r:
                obj = json.loads(r.read().decode())
            text = obj["choices"][0]["message"]["content"]
        except Exception:
            self.parse_errors += 1
            return None, time.perf_counter() - t0, "request_error"
        dt = time.perf_counter() - t0
        x = y = None
        m = re.search(r'\{[^{}]*"x"[^{}]*"y"[^{}]*\}', text, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                x, y = float(d["x"]), float(d["y"])
            except Exception:
                pass
        if x is None:
            m2 = re.search(r'(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)', text)
            if m2:
                x, y = float(m2.group(1)), float(m2.group(2))
        if x is None or y is None:
            self.parse_errors += 1
            return None, dt, text
        if max(x, y) <= 1000.0:
            x, y = x * W / 1000.0, y * H / 1000.0
        x = min(max(x, 0.0), W - 1.0)
        y = min(max(y, 0.0), H - 1.0)
        return (x, y), dt, text


def summarize(rows, key):
    hits = [bool(r.get(key + "_hit")) for r in rows]
    errs = [r[key + "_err"] for r in rows if r.get(key + "_err") is not None]
    return {
        "n": len(rows),
        "hit_rate": float(np.mean(hits)) if hits else None,
        "mean_err_px": float(np.mean(errs)) if errs else None,
        "median_err_px": float(np.median(errs)) if errs else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mujoco_grounding.json")
    ap.add_argument("--overlays_dir", default="")
    ap.add_argument("--scenes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--vlm-base-url", default=os.environ.get("VLM_BASE_URL", "http://10.19.138.148:8000/v1"))
    ap.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "qwen3-vl-4b-instruct"))
    ap.add_argument("--hit-px", type=float, default=18.0)
    ap.add_argument("--no-vlm", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    agent = VLMAgent(args.vlm_base_url, args.vlm_model)
    geom_names = list(COLORS.keys())
    rows = []
    sample_overlays = 0
    os.makedirs(args.overlays_dir, exist_ok=True) if args.overlays_dir else None
    t_start = time.time()

    for scene_i in range(args.scenes):
        positions = sample_positions(rng)
        model = mujoco.MjModel.from_xml_string(make_xml(positions))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        r_rgb = mujoco.Renderer(model, height=H, width=W)
        r_seg = mujoco.Renderer(model, height=H, width=W)
        r_seg.enable_segmentation_rendering()
        for view in ("default", "perturb"):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.0, 0.0, 0.045]
            if view == "default":
                cam.azimuth = 90.0 + rng.normal(0, 2.0)
                cam.elevation = -32.0 + rng.normal(0, 1.5)
                cam.distance = 1.10
            else:
                cam.azimuth = 90.0 + rng.uniform(-30.0, 30.0)
                cam.elevation = -32.0 + rng.uniform(-12.0, 10.0)
                cam.distance = rng.uniform(0.95, 1.35)
            r_rgb.update_scene(data, camera=cam)
            rgb = r_rgb.render().copy()
            r_seg.update_scene(data, camera=cam)
            seg = r_seg.render().copy()
            gts = gt_centroids(model, seg, geom_names)
            img = Image.fromarray(rgb)
            # two targets per view (rotate through colors)
            targets = [geom_names[(scene_i + j) % 3] for j in range(2)]
            for gname in targets:
                if gname not in gts:
                    continue
                gt_x, gt_y, area = gts[gname]
                color, phrase = COLORS[gname]
                cb = color_detector(rgb, color)
                row = {
                    "scene": scene_i, "view": view, "target": gname,
                    "gt_xy": [round(gt_x, 2), round(gt_y, 2)], "gt_area_px": area,
                    "hit_px": args.hit_px,
                }
                for k, pred in (("color", cb),):
                    if pred is None:
                        row[k + "_xy"] = None; row[k + "_err"] = None; row[k + "_hit"] = False
                    else:
                        err = math.hypot(pred[0] - gt_x, pred[1] - gt_y)
                        row[k + "_xy"] = [round(pred[0], 2), round(pred[1], 2)]
                        row[k + "_err"] = round(err, 2)
                        row[k + "_hit"] = bool(err <= args.hit_px)
                if not args.no_vlm:
                    pred, lat, raw = agent.ground(img, phrase)
                    row["vlm_latency_s"] = round(lat, 3)
                    if pred is None:
                        row["vlm_xy"] = None; row["vlm_err"] = None; row["vlm_hit"] = False
                        row["vlm_raw"] = str(raw)[:200]
                    else:
                        err = math.hypot(pred[0] - gt_x, pred[1] - gt_y)
                        row["vlm_xy"] = [round(pred[0], 2), round(pred[1], 2)]
                        row["vlm_err"] = round(err, 2)
                        row["vlm_hit"] = bool(err <= args.hit_px)
                        row["vlm_raw"] = str(raw)[:200]
                    if args.overlays_dir and sample_overlays < 4:
                        im = img.copy(); d = ImageDraw.Draw(im)
                        d.ellipse([gt_x - 8, gt_y - 8, gt_x + 8, gt_y + 8], outline=(0, 255, 0), width=2)
                        if pred is not None:
                            d.line([(pred[0] - 8, pred[1]), (pred[0] + 8, pred[1])], fill=(255, 0, 255), width=2)
                            d.line([(pred[0], pred[1] - 8), (pred[0], pred[1] + 8)], fill=(255, 0, 255), width=2)
                        im.save(os.path.join(args.overlays_dir, f"overlay_{sample_overlays:02d}.png"))
                        sample_overlays += 1
                rows.append(row)
                print(scene_i, view, gname, "gt", row["gt_xy"], "color_err", row.get("color_err"),
                      "vlm_err", row.get("vlm_err"), "vlm_hit", row.get("vlm_hit"), flush=True)
        r_rgb.close(); r_seg.close()

    summary = {
        "config": vars(args),
        "hit_threshold_px": args.hit_px,
        "queries": len(rows),
        "color_baseline": summarize(rows, "color"),
        "vlm": summarize(rows, "vlm") if not args.no_vlm else None,
        "vlm_latency_s": {
            "mean": float(np.mean([r["vlm_latency_s"] for r in rows if "vlm_latency_s" in r])) if not args.no_vlm else None,
            "p50": float(np.median([r["vlm_latency_s"] for r in rows if "vlm_latency_s" in r])) if not args.no_vlm else None,
            "p95": float(np.percentile([r["vlm_latency_s"] for r in rows if "vlm_latency_s" in r], 95)) if not args.no_vlm else None,
        },
        "vlm_parse_errors": agent.parse_errors,
        "by_view": {},
        "by_target": {},
        "wall_time_s": float(time.time() - t_start),
        "rows": rows,
    }
    for v in ("default", "perturb"):
        sub = [r for r in rows if r["view"] == v]
        summary["by_view"][v] = {
            "n": len(sub),
            "color_hit_rate": float(np.mean([r["color_hit"] for r in sub])),
            "vlm_hit_rate": float(np.mean([r["vlm_hit"] for r in sub])) if not args.no_vlm else None,
            "vlm_mean_err_px": float(np.mean([r["vlm_err"] for r in sub if r.get("vlm_err") is not None])) if not args.no_vlm and any(r.get("vlm_err") is not None for r in sub) else None,
        }
    for g in geom_names:
        sub = [r for r in rows if r["target"] == g]
        if not sub:
            continue
        summary["by_target"][g] = {
            "n": len(sub),
            "color_hit_rate": float(np.mean([r["color_hit"] for r in sub])),
            "vlm_hit_rate": float(np.mean([r["vlm_hit"] for r in sub])) if not args.no_vlm else None,
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
