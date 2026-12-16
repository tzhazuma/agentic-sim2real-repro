#!/usr/bin/env python3
"""LIBERO real RGB frames -> 2D grounding with Qwen3-VL-4B (+ optional scripted pick-place closed loop).

Reuses existing LIBERO installation read-only (PYTHONPATH / LIBERO_CONFIG_PATH).
Ground truth = analytic pinhole projection of object body center through robosuite camera extrinsics
(segmentation rendering unavailable in this robosuite/mujoco3 wrapper).
"""
import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
import urllib.request

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "device")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/dev/shm/tangzh_spar/libero_cfg")
LIBERO_REPO = os.environ.get("LIBERO_REPO", "/dev/shm/tangzh_spar/LIBERO")
if LIBERO_REPO not in sys.path:
    sys.path.insert(0, LIBERO_REPO)

import numpy as np
from PIL import Image, ImageDraw


class VLMAgent:
    def __init__(self, base_url, model, timeout=90):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.parse_errors = 0
        self.request_errors = 0

    def ground(self, img, phrase, size):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        prompt = (f"This is a {size}x{size} robot-camera screenshot (agentview) of a tabletop scene. "
                  f"Locate the center of the {phrase} in the image. Return ONLY JSON with normalized "
                  f"0-1000 image coordinates like {{\"x\": 500, \"y\": 500}}.")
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
        except Exception as e:
            self.request_errors += 1
            self.parse_errors += 1
            return None, time.perf_counter() - t0, "request_error: %s" % type(e).__name__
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
            x, y = x * size / 1000.0, y * size / 1000.0
        x = min(max(x, 0.0), size - 1.0)
        y = min(max(y, 0.0), size - 1.0)
        return (x, y), dt, text


def project_point(sim, cam_idx, point, w, h):
    cam_pos = np.array(sim.data.cam_xpos[cam_idx], dtype=float)
    R = np.array(sim.data.cam_xmat[cam_idx], dtype=float).reshape(3, 3)
    fovy = float(sim.model.cam_fovy[cam_idx])
    d = np.array(point, dtype=float) - cam_pos
    xc = float(d @ R[:, 0])
    yc = float(d @ R[:, 1])
    zc = float(d @ R[:, 2])
    if zc >= -1e-6:
        return None
    depth = -zc
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    return (w / 2.0 + f * xc / depth, h / 2.0 + f * yc / depth)


def pixel_to_plane(sim, cam_idx, px, w, h, z_plane):
    cam_pos = np.array(sim.data.cam_xpos[cam_idx], dtype=float)
    R = np.array(sim.data.cam_xmat[cam_idx], dtype=float).reshape(3, 3)
    fovy = float(sim.model.cam_fovy[cam_idx])
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    d_cam = np.array([(px[0] - w / 2.0) / f, (px[1] - h / 2.0) / f, -1.0])
    d_world = R @ d_cam
    if abs(d_world[2]) < 1e-8:
        return None
    t = (z_plane - cam_pos[2]) / d_world[2]
    if t <= 0:
        return None
    return cam_pos + t * d_world


def nice_name(obj):
    n = re.sub(r"_\d+$", "", obj)
    return n.replace("_", " ")


def make_env(ts, task_idx, size):
    from libero.libero.envs import OffScreenRenderEnv
    task = ts.get_task(task_idx)
    bddl = ts.get_task_bddl_file_path(task_idx)
    env = OffScreenRenderEnv(**{"bddl_file_name": bddl, "camera_heights": size, "camera_widths": size})
    return env, task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--states-per-task", type=int, default=5)
    ap.add_argument("--targets-per-state", type=int, default=2)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--hit-px", type=float, default=24.0)
    ap.add_argument("--vlm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vlm-model", default="qwen3-vl-4b-instruct")
    ap.add_argument("--out", default="libero_grounding.json")
    ap.add_argument("--overlays-dir", default="")
    ap.add_argument("--closed-loop", action="store_true")
    ap.add_argument("--closed-loop-trials", type=int, default=3)
    args = ap.parse_args()

    from libero.libero import benchmark
    bd = benchmark.get_benchmark_dict()
    ts = bd[args.suite]()
    agent = VLMAgent(args.vlm_base_url, args.vlm_model)
    os.makedirs(args.overlays_dir, exist_ok=True) if args.overlays_dir else None
    rows = []
    t_start = time.time()
    overlay_i = 0

    for task_idx in args.tasks:
        env, task = make_env(ts, task_idx, args.size)
        init_states = ts.get_task_init_states(task_idx)
        cam_idx = env.sim.model.camera_name2id("agentview")
        n_states = min(args.states_per_task, len(init_states))
        for si in range(n_states):
            env.reset()
            env.set_init_state(init_states[si])
            obs, _, _, _ = env.step(np.zeros(7))
            rgb = np.asarray(obs["agentview_image"])[..., ::-1] if obs["agentview_image"].shape[-1] == 3 else obs["agentview_image"]
            # LIBERO renders RGB directly (no flip needed); keep copy
            rgb = np.asarray(obs["agentview_image"]).copy()
            img = Image.fromarray(rgb)
            objs = list(env.obj_of_interest)
            targets = [objs[j % len(objs)] for j in range(min(args.targets_per_state, len(objs)))]
            for tgt in targets:
                body_name = tgt if tgt in env.sim.model.body_names else tgt + "_main"
                bid = env.sim.model.body_name2id(body_name)
                pos = np.array(env.sim.data.body_xpos[bid], dtype=float)
                gt = project_point(env.sim, cam_idx, pos, args.size, args.size)
                if gt is None:
                    continue
                phrase = nice_name(tgt)
                pred, lat, raw = agent.ground(img, phrase, args.size)
                row = {
                    "task_idx": task_idx, "task_name": task.name, "language": task.language,
                    "state_idx": si, "target": tgt, "target_phrase": phrase,
                    "gt_xyz": [round(float(v), 4) for v in pos],
                    "gt_xy": [round(gt[0], 2), round(gt[1], 2)],
                    "hit_px": args.hit_px, "latency_s": round(lat, 3),
                    "raw": str(raw)[:200] if pred is not None else str(raw)[:200],
                }
                # baselines: image center
                cx, cy = args.size / 2.0, args.size / 2.0
                row["center_xy"] = [cx, cy]
                row["center_err"] = round(math.hypot(cx - gt[0], cy - gt[1]), 2)
                row["center_hit"] = bool(row["center_err"] <= args.hit_px)
                if pred is None:
                    row.update({"vlm_xy": None, "vlm_err": None, "vlm_hit": False})
                else:
                    err = math.hypot(pred[0] - gt[0], pred[1] - gt[1])
                    row.update({"vlm_xy": [round(pred[0], 2), round(pred[1], 2)],
                                "vlm_err": round(err, 2), "vlm_hit": bool(err <= args.hit_px)})
                rows.append(row)
                print("GRD", task_idx, si, tgt, "gt", row["gt_xy"], "vlm", row.get("vlm_xy"),
                      "err", row.get("vlm_err"), "hit", row.get("vlm_hit"), "lat", row["latency_s"], flush=True)
                if args.overlays_dir and overlay_i < 6:
                    im = img.copy(); d = ImageDraw.Draw(im)
                    d.ellipse([gt[0] - 10, gt[1] - 10, gt[0] + 10, gt[1] + 10], outline=(0, 255, 0), width=2)
                    if pred is not None:
                        d.line([(pred[0] - 10, pred[1]), (pred[0] + 10, pred[1])], fill=(255, 0, 255), width=2)
                        d.line([(pred[0], pred[1] - 10), (pred[0], pred[1] + 10)], fill=(255, 0, 255), width=2)
                    im.save(os.path.join(args.overlays_dir, f"libero_overlay_{overlay_i:02d}.png"))
                    overlay_i += 1
        env.close()

    errs = [r["vlm_err"] for r in rows if r.get("vlm_err") is not None]
    lats = [r["latency_s"] for r in rows]
    summary = {
        "config": vars(args),
        "queries": len(rows),
        "vlm": {
            "n": len(rows),
            "hit_rate": float(np.mean([r["vlm_hit"] for r in rows])) if rows else None,
            "mean_err_px": float(np.mean(errs)) if errs else None,
            "median_err_px": float(np.median(errs)) if errs else None,
        },
        "center_baseline": {
            "hit_rate": float(np.mean([r["center_hit"] for r in rows])) if rows else None,
            "mean_err_px": float(np.mean([r["center_err"] for r in rows])) if rows else None,
        },
        "vlm_latency_s": {
            "mean": float(np.mean(lats)) if lats else None,
            "p50": float(np.median(lats)) if lats else None,
            "p95": float(np.percentile(lats, 95)) if lats else None,
        },
        "vlm_parse_errors": agent.parse_errors,
        "vlm_request_errors": agent.request_errors,
        "by_task": {},
        "wall_time_s": float(time.time() - t_start),
        "rows": rows,
    }
    for tid in args.tasks:
        sub = [r for r in rows if r["task_idx"] == tid]
        if sub:
            summary["by_task"][str(tid)] = {
                "task_name": sub[0]["task_name"], "n": len(sub),
                "vlm_hit_rate": float(np.mean([r["vlm_hit"] for r in sub])),
                "vlm_mean_err_px": float(np.mean([r["vlm_err"] for r in sub if r.get("vlm_err") is not None]))
                if any(r.get("vlm_err") is not None for r in sub) else None,
            }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main()
