#!/usr/bin/env python3
"""Text-state policy/grounding evaluation against OpenAI-compatible text LLM endpoints.

Task set built from the same MuJoCo tabletop scenes as mj_grounding.py:
  A) projection: given camera pose + object 3D centers as text, predict target 0-1000 image coords
  B) selection:  which object is leftmost / rightmost / lowest / closest to camera (image/3D spatial)
  C) planning:   "grasp <target> and place at (x,y)" -> structured action JSON

Run:
  python text_policy_eval.py --base-url http://127.0.0.1:18200/v1 --model qwen3.5-4b \
      --out qwen35_4b_text.json --overlays_dir ""
"""
import argparse
import json
import math
import os
import re
import time
import urllib.request

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from mj_grounding import COLORS, H, W, gt_centroids, make_xml, sample_positions

SHAPE = {"red_cube": "cube", "green_sphere": "sphere", "blue_cylinder": "cylinder"}
COLORNAME = {"red_cube": "red", "green_sphere": "green", "blue_cylinder": "blue"}


def cam_pose(lookat, azimuth, elevation, distance):
    az = math.radians(azimuth)
    el = math.radians(elevation)
    # MuJoCo free camera convention (verified against rendered segmentation in script)
    pos = np.array([
        lookat[0] + distance * math.cos(el) * math.cos(az),
        lookat[1] + distance * math.cos(el) * math.sin(az),
        lookat[2] - distance * math.sin(el),
    ])
    return pos


def project(point, cam_pos, lookat, fovy, w=W, h=H):
    fwd = np.array(lookat, dtype=float) - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = np.array(point, dtype=float) - cam_pos
    z = float(np.dot(d, fwd))
    x = float(np.dot(d, right))
    y = float(np.dot(d, up))
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    if z <= 1e-6:
        return None
    return (w / 2.0 - f * x / z, h / 2.0 + f * y / z)


class TextLLM:
    def __init__(self, base_url, model, api_key="", timeout=90, max_tokens=160):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.request_errors = 0

    def ask(self, prompt):
        payload = {
            "model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode(), headers=headers)
        t0 = time.perf_counter()
        try:
            with self.opener.open(req, timeout=self.timeout) as r:
                obj = json.loads(r.read().decode())
            text = obj["choices"][0]["message"]["content"]
        except Exception as e:
            self.request_errors += 1
            return None, time.perf_counter() - t0, "%s: %s" % (type(e).__name__, str(e)[:120])
        return text, time.perf_counter() - t0, None


def parse_xy(text):
    if text is None:
        return None
    m = re.search(r'\{[^{}]*"x"[^{}]*"y"[^{}]*\}', text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return float(d["x"]), float(d["y"])
        except Exception:
            pass
    m = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?).*?"y"\s*:\s*(-?\d+(?:\.\d+)?)', text, re.S)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r'(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def build_prompt_state(cam_pos, lookat, fovy, positions, geom_names):
    lines = [
        "You are the planning module of a robot arm observing a 320x240 tabletop camera image.",
        "Camera: lookat=(%.3f, %.3f, %.3f), camera_position=(%.3f, %.3f, %.3f), vertical_fov=%.1f deg, image 320x240." % (
            lookat[0], lookat[1], lookat[2], cam_pos[0], cam_pos[1], cam_pos[2], fovy),
        "Objects on the table (axis-aligned centers in metres):",
    ]
    for name, pos in zip(geom_names, positions):
        lines.append("  - %s %s: center=(%.3f, %.3f, 0.045)" % (COLORNAME[name], SHAPE[name], pos[0], pos[1]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:18200/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen3.5-4b"))
    ap.add_argument("--api-key", default=os.environ.get("QWEN4_API_KEY", ""))
    ap.add_argument("--out", default="text_policy_result.json")
    ap.add_argument("--scenes", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--n-proj", type=int, default=20)
    ap.add_argument("--n-select", type=int, default=10)
    ap.add_argument("--n-plan", type=int, default=10)
    ap.add_argument("--hit-px", type=float, default=18.0)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--overlays-dir", default="")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    qrng = np.random.default_rng(77)
    agent = TextLLM(args.base_url, args.model, args.api_key, timeout=args.timeout,
                    max_tokens=args.max_tokens)
    geom_names = list(COLORS.keys())
    rows = []
    t_start = time.time()

    # Collect frames (scene -> positions, camera, seg gt, analytic projection check)
    frames = {}
    analytic_err = []
    for scene_i in range(args.scenes):
        positions = sample_positions(rng)
        model = mujoco.MjModel.from_xml_string(make_xml(positions))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        fovy = float(model.vis.global_.fovy)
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
            cam_pos = cam_pose(cam.lookat, cam.azimuth, cam.elevation, cam.distance)
            for name in geom_names:
                if name in gts and name in [geom_names[i] for i in range(3)]:
                    pass
            for name, pos in zip(geom_names, positions):
                if name in gts:
                    p = project([pos[0], pos[1], 0.045], cam_pos, np.array(cam.lookat), fovy)
                    if p is not None:
                        analytic_err.append(math.hypot(p[0] - gts[name][0], p[1] - gts[name][1]))
            frames[(scene_i, view)] = {
                "positions": positions, "cam": cam, "cam_pos": cam_pos, "lookat": np.array(cam.lookat),
                "fovy": fovy, "rgb": rgb, "gt": gts,
            }
        r_rgb.close(); r_seg.close()

    keys = list(frames.keys())
    # --- A) projection grounding queries ---
    proj_meta = []
    tries = 0
    while len(proj_meta) < args.n_proj and tries < args.n_proj * 5:
        tries += 1
        k = keys[int(qrng.integers(0, len(keys)))]
        tgt = geom_names[int(qrng.integers(0, 3))]
        fr = frames[k]
        if tgt not in fr["gt"]:
            continue
        proj_meta.append((k, tgt))
    # --- B) selection queries ---
    sel_rels = ["leftmost", "rightmost", "lowest", "closest to the camera"]
    sel_meta = []
    tries = 0
    while len(sel_meta) < args.n_select and tries < args.n_select * 20:
        tries += 1
        k = keys[int(qrng.integers(0, len(keys)))]
        fr = frames[k]
        if len(fr["gt"]) < 3:
            continue
        rel = sel_rels[len(sel_meta) % len(sel_rels)]
        if rel == "leftmost":
            ordered = sorted(fr["gt"].items(), key=lambda kv: kv[1][0])
            if ordered[1][1][0] - ordered[0][1][0] < 12:
                continue
            gt_obj = ordered[0][0]
        elif rel == "rightmost":
            ordered = sorted(fr["gt"].items(), key=lambda kv: -kv[1][0])
            if ordered[0][1][0] - ordered[1][1][0] < 12:
                continue
            gt_obj = ordered[0][0]
        elif rel == "lowest":
            ordered = sorted(fr["gt"].items(), key=lambda kv: -kv[1][1])
            if ordered[0][1][1] - ordered[1][1][1] < 12:
                continue
            gt_obj = ordered[0][0]
        else:
            dists = [(name, float(np.linalg.norm(np.array([pos[0], pos[1], 0.045]) - fr["cam_pos"])))
                     for name, pos in zip(geom_names, fr["positions"])]
            ordered = sorted(dists, key=lambda kv: kv[1])
            if ordered[1][1] - ordered[0][1] < 0.02:
                continue
            gt_obj = ordered[0][0]
        sel_meta.append((k, rel, gt_obj))
    # --- C) planning queries ---
    plan_meta = []
    tries = 0
    while len(plan_meta) < args.n_plan and tries < args.n_plan * 20:
        tries += 1
        k = keys[int(qrng.integers(0, len(keys)))]
        fr = frames[k]
        tgt = geom_names[int(qrng.integers(0, 3))]
        if tgt not in fr["gt"]:
            continue  # target must be visible/known
        place = [round(float(qrng.uniform(-0.18, 0.18)), 3), round(float(qrng.uniform(-0.12, 0.12)), 3)]
        plan_meta.append((k, tgt, place))

    os.makedirs(args.overlays_dir, exist_ok=True) if args.overlays_dir else None

    # Execute projection queries
    for qi, (k, tgt) in enumerate(proj_meta):
        fr = frames[k]
        state = build_prompt_state(fr["cam_pos"], fr["lookat"], fr["fovy"], fr["positions"], geom_names)
        prompt = (state + "\n\nTask: Estimate where the center of the %s %s projects into the 320x240 image. "
                  "Return ONLY JSON with normalized 0-1000 image coordinates like {\"x\": 500, \"y\": 500}."
                  % (COLORNAME[tgt], SHAPE[tgt]))
        text, lat, err = agent.ask(prompt)
        xy = parse_xy(text)
        gt_x, gt_y = fr["gt"][tgt][0], fr["gt"][tgt][1]
        row = {"type": "projection", "qid": qi, "scene": k[0], "view": k[1], "target": tgt,
               "gt_xy": [round(gt_x, 2), round(gt_y, 2)], "latency_s": round(lat, 3),
               "prompt": prompt, "raw": (text if text is not None else err)[:300] if text is not None else (err or "")[:300]}
        if xy is None:
            row.update({"pred_xy": None, "err_px": None, "hit": False, "parse_ok": False})
        else:
            x, y = xy
            if max(x, y) <= 1000.0:
                x, y = x * W / 1000.0, y * H / 1000.0
            x = min(max(x, 0.0), W - 1.0); y = min(max(y, 0.0), H - 1.0)
            e = math.hypot(x - gt_x, y - gt_y)
            row.update({"pred_xy": [round(x, 2), round(y, 2)], "err_px": round(e, 2),
                        "hit": bool(e <= args.hit_px), "parse_ok": True})
            if args.overlays_dir and qi < 4:
                im = Image.fromarray(fr["rgb"]); d = ImageDraw.Draw(im)
                d.ellipse([gt_x - 8, gt_y - 8, gt_x + 8, gt_y + 8], outline=(0, 255, 0), width=2)
                d.line([(x - 8, y), (x + 8, y)], fill=(255, 0, 255), width=2)
                d.line([(x, y - 8), (x, y + 8)], fill=(255, 0, 255), width=2)
                im.save(os.path.join(args.overlays_dir, "text_overlay_%02d.png" % qi))
        rows.append(row)
        print("PROJ", qi, k, tgt, "err", row["err_px"], "hit", row["hit"], "lat", row["latency_s"], flush=True)

    # Execute selection queries
    color_letters = {"red_cube": "red", "green_sphere": "green", "blue_cylinder": "blue"}
    for qi, (k, rel, gt_obj) in enumerate(sel_meta):
        fr = frames[k]
        state = build_prompt_state(fr["cam_pos"], fr["lookat"], fr["fovy"], fr["positions"], geom_names)
        prompt = (state + "\n\nTask: Which object appears %s in the camera image? "
                  "Answer ONLY JSON like {\"object\": \"red\"} using one of red/green/blue." % rel)
        text, lat, err = agent.ask(prompt)
        pred = None
        if text:
            m = re.search(r'"(?:object|color|answer)"\s*:\s*"([^"]+)"', text, re.I)
            cand = m.group(1) if m else text
            cand = cand.lower()
            for c in ("red", "green", "blue"):
                if c in cand:
                    pred = c
                    break
        row = {"type": "selection", "qid": qi, "scene": k[0], "view": k[1], "relation": rel,
               "gt_obj": gt_obj, "gt_color": color_letters[gt_obj], "pred_color": pred,
               "correct": bool(pred == color_letters[gt_obj]), "parse_ok": pred is not None,
               "latency_s": round(lat, 3), "prompt": prompt,
               "raw": (text if text is not None else err)[:300] if text is not None else (err or "")[:300]}
        rows.append(row)
        print("SEL", qi, rel, "gt", color_letters[gt_obj], "pred", pred, "ok", row["correct"], "lat", row["latency_s"], flush=True)

    # Execute planning queries
    for qi, (k, tgt, place) in enumerate(plan_meta):
        fr = frames[k]
        state = build_prompt_state(fr["cam_pos"], fr["lookat"], fr["fovy"], fr["positions"], geom_names)
        prompt = (state + "\n\nTask: Plan a pick-and-place: grasp the %s %s and place it at table position "
                  "(x=%.3f, y=%.3f). Return ONLY JSON of the form "
                  "{\"target\": \"<color>\", \"place_xy\": [x, y], \"actions\": [\"move_to\", \"grasp\", \"lift\", \"move_to_place\", \"release\"]}."
                  % (COLORNAME[tgt], SHAPE[tgt], place[0], place[1]))
        text, lat, err = agent.ask(prompt)
        parsed = None
        ok = False
        if text:
            m = re.search(r'\{.*\}', text, re.S)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None
        if isinstance(parsed, dict):
            t_str = str(parsed.get("target", "")).lower()
            tgt_ok = (COLORNAME[tgt] in t_str)
            place_v = parsed.get("place_xy")
            place_ok = False
            if isinstance(place_v, (list, tuple)) and len(place_v) == 2:
                try:
                    place_ok = abs(float(place_v[0]) - place[0]) < 5e-3 and abs(float(place_v[1]) - place[1]) < 5e-3
                except Exception:
                    place_ok = False
            acts = parsed.get("actions")
            actions_ok = isinstance(acts, list) and len(acts) >= 3 and any("grasp" in str(a).lower() for a in acts) and any("place" in str(a).lower() or "release" in str(a).lower() for a in acts)
            ok = bool(tgt_ok and place_ok and actions_ok)
        else:
            tgt_ok = place_ok = actions_ok = False
        row = {"type": "planning", "qid": qi, "scene": k[0], "view": k[1], "target": tgt, "place_xy": place,
               "parsed": parsed, "target_ok": tgt_ok, "place_ok": place_ok, "actions_ok": actions_ok,
               "correct": ok, "parse_ok": isinstance(parsed, dict),
               "latency_s": round(lat, 3), "prompt": prompt,
               "raw": (text if text is not None else err)[:300] if text is not None else (err or "")[:300]}
        rows.append(row)
        print("PLAN", qi, "gt", COLORNAME[tgt], place, "ok", ok, "lat", row["latency_s"], flush=True)

    def agg(sub, pred_key):
        hit = [bool(r[pred_key]) for r in sub]
        lat = [r["latency_s"] for r in sub]
        return {
            "n": len(sub),
            "accuracy": float(np.mean(hit)) if hit else None,
            "mean_latency_s": float(np.mean(lat)) if lat else None,
            "p50_latency_s": float(np.median(lat)) if lat else None,
            "p95_latency_s": float(np.percentile(lat, 95)) if lat else None,
        }

    proj_rows = [r for r in rows if r["type"] == "projection"]
    sel_rows = [r for r in rows if r["type"] == "selection"]
    plan_rows = [r for r in rows if r["type"] == "planning"]
    proj_errs = [r["err_px"] for r in proj_rows if r.get("err_px") is not None]
    summary = {
        "config": {k: v for k, v in vars(args).items() if k != "api_key"},
        "model": args.model,
        "endpoint": args.base_url,
        "analytic_projection_check_mean_px": float(np.mean(analytic_err)) if analytic_err else None,
        "queries": len(rows),
        "projection": {
            **agg(proj_rows, "hit"),
            "parse_rate": float(np.mean([r["parse_ok"] for r in proj_rows])) if proj_rows else None,
            "mean_err_px": float(np.mean(proj_errs)) if proj_errs else None,
            "median_err_px": float(np.median(proj_errs)) if proj_errs else None,
        },
        "selection": {
            **agg(sel_rows, "correct"),
            "parse_rate": float(np.mean([r["parse_ok"] for r in sel_rows])) if sel_rows else None,
        },
        "planning": {
            **agg(plan_rows, "correct"),
            "parse_rate": float(np.mean([r["parse_ok"] for r in plan_rows])) if plan_rows else None,
        },
        "request_errors": agent.request_errors,
        "wall_time_s": float(time.time() - t_start),
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
