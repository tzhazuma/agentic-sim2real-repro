#!/usr/bin/env python3
"""Lightweight Offline-vs-RealTime GUI/robot manipulation benchmark prototype.

Inspired by the Skydive / RUABench discussion (Xiaohongshu, 2026-12-15):
CUA-style agents control a robot through pixel clicks + keyboard, and the same
agent is evaluated with the simulator paused while it thinks (offline) versus
continuously running in real time.

Only numpy + Pillow are required for the rendered environment.  A VLM agent is
optional and talks to any OpenAI-compatible /v1/chat/completions endpoint.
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
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

W = H = 480
DT = 1.0 / 30.0
MAX_ACTIONS = 8

COLORS = {
    "object": (220, 45, 45),
    "bin": (35, 160, 70),
    "finger": (40, 95, 220),
}


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class Obj:
    x: float
    y: float
    r: float
    color: tuple
    name: str
    motion: str = "orbit"
    speed: float = 1.0
    phase: float = 0.0
    base: tuple = (0.0, 0.0)
    amplitude: tuple = (0.0, 0.0)

    def pos(self, t):
        if self.motion == "orbit":
            ang = self.phase + self.speed * t
            x = self.base[0] + self.amplitude[0] * math.cos(ang)
            y = self.base[1] + self.amplitude[1] * math.sin(ang * 1.3)
        elif self.motion == "line":
            # triangle wave in [-1, 1]
            u = (self.phase + self.speed * t) % 2.0
            u = u - 2.0 if u > 1.0 else u
            x = self.base[0] + self.amplitude[0] * u
            y = self.base[1] + self.amplitude[1] * math.sin(3.0 * self.speed * t + self.phase)
        elif self.motion == "lissajous":
            # chirped golden-ratio frequency: breaks periodicity and keeps the
            # target moving faster over time, removing turning-point aliasing
            x = self.base[0] + self.amplitude[0] * math.cos(
                self.phase + self.speed * t + 0.45 * t * t)
            y = self.base[1] + self.amplitude[1] * math.sin(
                1.3 * self.phase + self.speed * 1.618033988749895 * t + 0.30 * t * t)
        else:
            x, y = self.x, self.y
        return (x, y)


class TaskEnv:
    def __init__(self, task="click_grasp_moving", seed=0, mode="paused", nonperiodic=False):
        self.task = task
        self.mode = mode
        self.nonperiodic = nonperiodic
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.steps = 0
        self.done = False
        self.success = False
        self.events = []
        self.attached = False
        self.cursor = (W / 2, H / 2)
        self.stage = 0
        self.misses = 0
        self.spawn = 0

        motion = "lissajous" if self.nonperiodic else "orbit"
        if self.task == "click_grasp_moving":
            # one moving red object + static green bin
            ang = float(self.rng.uniform(0, 2 * math.pi))
            self.objects = [
                Obj(W / 2, H / 2, 18, COLORS["object"], "object", motion,
                    speed=float(self.rng.uniform(1.5, 2.2)), phase=ang,
                    base=(W / 2, H / 2), amplitude=(150, 115)),
                Obj(float(self.rng.uniform(80, W - 80)), float(self.rng.uniform(80, H - 80)),
                    30, COLORS["bin"], "bin", "fixed"),
            ]
        elif self.task == "dexterous_sequence":
            # abstract a high-DoF dexterous hand: 3 sequentially moving contact
            # points must be clicked in order before the object can be placed.
            self.objects = [
                Obj(W / 2, H / 2, 18, COLORS["object"], "object", motion,
                    speed=float(self.rng.uniform(1.8, 2.4)), phase=float(self.rng.uniform(0, 6.28)),
                    base=(W / 2, H / 2), amplitude=(145, 110)),
                Obj(W / 2, H / 2, 12, COLORS["finger"], "finger0", motion,
                    speed=2.7, phase=0.0, base=(W / 2, H / 2), amplitude=(145, 110)),
                Obj(W / 2, H / 2, 12, COLORS["finger"], "finger1", motion,
                    speed=2.7, phase=2.1, base=(W / 2, H / 2), amplitude=(145, 110)),
                Obj(W / 2, H / 2, 12, COLORS["finger"], "finger2", motion,
                    speed=2.7, phase=4.2, base=(W / 2, H / 2), amplitude=(145, 110)),
                Obj(float(self.rng.uniform(80, W - 80)), float(self.rng.uniform(80, H - 80)),
                    30, COLORS["bin"], "bin", "fixed"),
            ]
        else:
            raise ValueError("unknown task " + self.task)

    def bin_pos(self):
        return self.objects[1].pos(self.t) if self.task == "click_grasp_moving" else self.objects[-1].pos(self.t)

    def advance(self, dt):
        """Advance physics by dt.  In paused mode the caller simply passes the
        short action execution time; in realtime mode it passes wall elapsed."""
        if dt <= 0 or self.done:
            return
        # sub-step for determinism
        n = max(1, int(math.ceil(dt / DT)))
        self.t += dt
        # object does not need integration; analytic positions are functions of t.

    def render(self):
        img = Image.new("RGB", (W, H), (246, 246, 248))
        d = ImageDraw.Draw(img)
        # table grid to make the "screen" GUI-like
        for x in range(0, W, 40):
            d.line([(x, 0), (x, H)], fill=(232, 234, 238), width=1)
        for y in range(0, H, 40):
            d.line([(0, y), (W, y)], fill=(232, 234, 238), width=1)
        binp = self.bin_pos()
        d.ellipse([binp[0] - 34, binp[1] - 34, binp[0] + 34, binp[1] + 34],
                  outline=COLORS["bin"], width=5)
        d.text((binp[0] - 10, binp[1] - 6), "BIN", fill=COLORS["bin"])
        if self.task == "dexterous_sequence":
            for i in range(1, 4):
                p = self.objects[i].pos(self.t)
                active = (self.stage == i - 1)
                col = COLORS["finger"]
                if not active:
                    col = tuple(min(255, c + 120) for c in col)
                d.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], fill=col)
                d.text((p[0] + 10, p[1] - 8), f"F{i-1}", fill=(30, 30, 30))
        p = self.objects[0].pos(self.t)
        if self.attached:
            p = self.cursor
        d.ellipse([p[0] - 18, p[1] - 18, p[0] + 18, p[1] + 18], fill=COLORS["object"])
        # gripper cursor
        cx, cy = self.cursor
        d.line([(cx - 14, cy - 14), (cx - 4, cy - 4)], fill=(20, 20, 20), width=2)
        d.line([(cx + 14, cy - 14), (cx + 4, cy - 4)], fill=(20, 20, 20), width=2)
        d.line([(cx, cy), (cx, cy + 16)], fill=(20, 20, 20), width=2)
        d.text((8, 8), f"t={self.t:5.2f}s  stage={self.stage}  attach={int(self.attached)}",
               fill=(50, 50, 50))
        return img

    def frame_array(self):
        return np.asarray(self.render())

    def act(self, action):
        """Apply one CUA-like action at the current time (after thinking latency
        has already been advanced by the caller)."""
        if self.done:
            return self.info()
        self.steps += 1
        kind = action.get("kind", "click")
        if kind == "noop":
            self.events.append("noop")
        elif kind == "click":
            x = float(action.get("x", W / 2))
            y = float(action.get("y", H / 2))
            self.cursor = (x, y)
            hit = self._click_hit(x, y)
            self.events.append(("click", round(x, 1), round(y, 1), hit))
        elif kind == "key":
            # space toggles/confirms; included to mirror keyboard part of CUA.
            self.events.append(("key", action.get("key", "space")))
            if self.attached:
                self._try_release()
        elif kind == "drag":
            x1, y1 = float(action.get("x1", 0)), float(action.get("y1", 0))
            x2, y2 = float(action.get("x2", 0)), float(action.get("y2", 0))
            self.cursor = (x1, y1)
            hit = self._click_hit(x1, y1)
            self.cursor = (x2, y2)
            if self.attached:
                self._try_release()
            self.events.append(("drag", hit))
        else:
            self.events.append(("unknown", kind))
        self.misses = sum(1 for e in self.events if isinstance(e, tuple) and len(e) >= 4 and e[-1] is False)
        if self.steps >= MAX_ACTIONS and not self.done:
            self.done = True
        return self.info()

    def _click_hit(self, x, y):
        if self.task == "click_grasp_moving":
            if self.stage == 0:
                obj = self.objects[0].pos(self.t)
                if _dist((x, y), obj) <= 28:
                    self.attached = True
                    self.stage = 1
                    self.cursor = obj
                    return True
                return False
            if self.stage == 1:
                bp = self.bin_pos()
                if _dist((x, y), bp) <= 42:
                    self.cursor = bp
                    self.attached = False
                    self.stage = 2
                    self.success = True
                    self.done = True
                    return True
                return False
        else:
            # dexterous: click 3 moving fingers in order, then bin
            if self.stage < 3:
                obj = self.objects[1 + self.stage].pos(self.t)
                if _dist((x, y), obj) <= 20:
                    self.stage += 1
                    if self.stage == 3:
                        self.attached = True
                    return True
                return False
            if self.stage == 3:
                bp = self.bin_pos()
                if _dist((x, y), bp) <= 42:
                    self.cursor = bp
                    self.attached = False
                    self.stage = 4
                    self.success = True
                    self.done = True
                    return True
                return False
        return False

    def _try_release(self):
        if self.stage in (1, 3):
            bp = self.bin_pos()
            if _dist(self.cursor, bp) <= 42:
                self.attached = False
                self.stage += 1
                self.success = True
                self.done = True

    def info(self):
        return {"done": self.done, "success": self.success, "steps": self.steps,
                "sim_time": round(self.t, 3), "misses": self.misses}


def find_color_centroid(arr, color, tol=55):
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    mask = (abs(r - color[0]) <= tol) & (abs(g - color[1]) <= tol) & (abs(b - color[2]) <= tol)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


class ScriptedPixelAgent:
    """Perception is computed from the rendered screenshot only (color blob
    centroid), emulating a minuscule vision model with negligible compute."""
    name = "pixel_servo"

    def act(self, env):
        arr = env.frame_array()
        if env.task == "click_grasp_moving":
            if env.stage == 0:
                p = find_color_centroid(arr, COLORS["object"])
            else:
                p = find_color_centroid(arr, COLORS["bin"])
        else:
            if env.stage < 3:
                p = find_color_centroid(arr, COLORS["finger"])
                # among finger pixels choose the one closest to the active
                # target's expected location is unavailable; instead isolate
                # exact active finger via a brighter/darker shade is unavailable,
                # so use an explicit template from the image: fingers share the
                # same color, choose the one nearest to previous target order by
                # scanning connected components.
                p = _pick_nth_component_centroid(arr, COLORS["finger"], env.stage)
            else:
                p = find_color_centroid(arr, COLORS["bin"])
        if p is None:
            return {"kind": "noop"}
        return {"kind": "click", "x": round(p[0], 1), "y": round(p[1], 1)}


def _connected_components(mask):
    # tiny 4-neighbour BFS on 480x480; fast enough for small blobs
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for y in range(h):
        xs = np.nonzero(mask[y] & ~seen[y])[0]
        for x in xs:
            if seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            pts = []
            while stack:
                cy, cx = stack.pop()
                pts.append((cx, cy))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(pts) >= 8:
                comps.append((float(np.mean([p[0] for p in pts])),
                              float(np.mean([p[1] for p in pts])), len(pts)))
    comps.sort(key=lambda c: -c[2])
    return comps


def _pick_nth_component_centroid(arr, color, order):
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    mask = (abs(r - color[0]) <= 55) & (abs(g - color[1]) <= 55) & (abs(b - color[2]) <= 55)
    # ignore light inactive finger shades? active finger is exact color; inactive
    # are blended toward white so stricter tolerance isolates the active one.
    mask = (abs(r - color[0]) <= 25) & (abs(g - color[1]) <= 25) & (abs(b - color[2]) <= 25)
    comps = _connected_components(mask)
    if not comps:
        return find_color_centroid(arr, color)
    # components are spatially separated; order from top-left to bottom-right is
    # deterministic for the three fixed phase offsets at each instant; use the
    # component closest to the previous target is not available, but the active
    # finger is the only one drawn in exact saturated color.
    return (comps[0][0], comps[0][1])


class VLMAgent:
    def __init__(self, base_url, model, api_key=None, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.latencies = []
        self.parse_errors = 0
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.name = "vlm_" + model

    def _ask(self, img, prompt):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            ]}],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode(), headers=headers)
        t0 = time.perf_counter()
        with self.opener.open(req, timeout=self.timeout) as r:
            obj = json.loads(r.read().decode())
        dt = time.perf_counter() - t0
        text = obj["choices"][0]["message"]["content"]
        return text, dt

    def act(self, env):
        arr = env.runtime_frame if hasattr(env, "runtime_frame") else env.render()
        if env.task == "click_grasp_moving":
            if env.stage == 0:
                target = "the red object"
            else:
                target = "the green BIN circle"
        else:
            if env.stage < 3:
                target = f"the dark blue finger marker F{env.stage} (the active one)"
            else:
                target = "the green BIN circle"
        prompt = (f"You control a robot with mouse clicks. In this 480x480 screenshot, "
                  f"return the normalized 0-1000 coordinate of {target} "
                  f"(x=0 is left, y=0 is top). Return ONLY JSON like "
                  f'{{"x": 500, "y": 500}}.')
        t0 = time.perf_counter()
        try:
            text, _ = self._ask(arr, prompt)
        except Exception as e:
            self.parse_errors += 1
            return {"kind": "noop"}, time.perf_counter() - t0
        # parse JSON or tuple (Qwen3-VL emits 0-1000 normalized coordinates)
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
            return {"kind": "noop"}, time.perf_counter() - t0
        if max(x, y) <= 1000.0:
            x, y = x * W / 1000.0, y * H / 1000.0
        x = min(max(x, 0.0), W - 1.0)
        y = min(max(y, 0.0), H - 1.0)
        return {"kind": "click", "x": x, "y": y}, time.perf_counter() - t0


def run_episode(task, seed, mode, agent, latency_s=0.0, use_real_timing=False,
                max_actions=MAX_ACTIONS, save_frames=None, nonperiodic=False):
    """Run one episode.  For scripted latency sweeps, latency_s is simulated by
    advancing the environment clock; for a VLM call the real wall time is used."""
    env = TaskEnv(task=task, seed=seed, mode=mode, nonperiodic=nonperiodic)
    act_wall = []
    sim_trace = []
    frames = []
    while not env.done and env.steps < max_actions:
        img = env.render()
        if save_frames is not None:
            frames.append(img.copy())
        if isinstance(agent, VLMAgent):
            action, wall = agent.act(env)
            latency = wall
            act_wall.append(wall)
            if mode == "realtime":
                env.advance(latency)
        else:
            action = agent.act(env)
            latency = latency_s
            act_wall.append(latency)
            if mode == "realtime":
                env.advance(latency)
        info = env.act(action)
        if mode == "paused":
            # the simulator only advances a short action-execution tick after
            # the agent commits an action, then freezes again while it thinks.
            env.advance(0.05)
        sim_trace.append({"t": info["sim_time"], "action": action, "stage": env.stage,
                          "attached": env.attached, "done": info["done"]})
    if save_frames is not None:
        save_frames.append(env.render())
    res = env.info()
    res.update({"task": task, "seed": seed, "mode": mode, "agent": agent.name,
                "latency_s": latency_s, "wall_s": round(sum(act_wall), 4),
                "action_latencies": act_wall, "trace": sim_trace})
    return res, frames


def summarize(results):
    if not results:
        return {}
    succ = [r["success"] for r in results]
    all_lat = [x for r in results for x in r.get("action_latencies", [])]
    return {
        "n": len(results),
        "success_rate": round(float(np.mean(succ)), 4),
        "successes": int(sum(succ)),
        "mean_steps": round(float(np.mean([r["steps"] for r in results])), 3),
        "mean_sim_time": round(float(np.mean([r["sim_time"] for r in results])), 3),
        "mean_action_latency_s": round(float(np.mean(all_lat)), 3) if all_lat else None,
        "p50_action_latency_s": round(float(np.median(all_lat)), 3) if all_lat else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--latencies", default="0,0.5,1,2,5")
    ap.add_argument("--tasks", default="click_grasp_moving,dexterous_sequence")
    ap.add_argument("--vlm", action="store_true")
    ap.add_argument("--vlm-base-url", default=os.environ.get("VLM_BASE_URL", ""))
    ap.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "qwen3-vl-4b-instruct"))
    ap.add_argument("--vlm-trials", type=int, default=3)
    ap.add_argument("--save-frames", default="")
    ap.add_argument("--nonperiodic", action="store_true")
    args = ap.parse_args()

    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    lats = [float(x) for x in args.latencies.split(",")]
    out = {"config": vars(args), "sweep": {}, "vlm": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # 1) scripted pixel-servo sweep: paused vs realtime x latency
    for task in tasks:
        for mode in ("paused", "realtime"):
            for lat in lats:
                key = f"{task}|{mode}|{lat}"
                res = []
                frames = [] if (args.save_frames and lat in (0.0, 2.0)) else None
                for ep in range(args.episodes):
                    r, fr = run_episode(task, seed=1000 + ep, mode=mode,
                                        agent=ScriptedPixelAgent(), latency_s=lat,
                                        nonperiodic=args.nonperiodic)
                    res.append(r)
                    if frames is not None:
                        frames.extend(fr)
                out["sweep"][key] = {"summary": summarize(res), "episodes": res}
                if frames:
                    os.makedirs(args.save_frames, exist_ok=True)
                    for i, im in enumerate(frames[:4]):
                        im.save(os.path.join(args.save_frames, f"{task}_{mode}_{lat}_{i}.png"))
                print(key, out["sweep"][key]["summary"], flush=True)

    # 2) real VLM agent (optional)
    if args.vlm:
        if not args.vlm_base_url:
            raise SystemExit("--vlm requires --vlm-base-url")
        for task in tasks:
            for mode in ("paused", "realtime"):
                agent = VLMAgent(args.vlm_base_url, args.vlm_model)
                res = []
                for ep in range(args.vlm_trials):
                    r, _ = run_episode(task, seed=2000 + ep, mode=mode, agent=agent,
                                       nonperiodic=args.nonperiodic)
                    r["vlm_parse_errors"] = agent.parse_errors
                    res.append(r)
                key = f"{task}|{mode}"
                out["vlm"][key] = {"summary": summarize(res), "episodes": res,
                                   "parse_errors": agent.parse_errors}
                print("VLM", key, out["vlm"][key]["summary"], flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
