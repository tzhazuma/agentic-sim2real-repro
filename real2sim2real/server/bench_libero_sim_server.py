#!/usr/bin/env python
"""Minimal HTTP sim server for LIBERO / LIBERO-PRO (runs in LIBERO-PRO's venv).

Endpoints (JSON):
  POST /reset  {"task": "<cell>/<file>.bddl" | null, "seed": int, "render": bool}
  POST /step   {"action": [7 floats], "render": bool}
  POST /think  {"seconds": float, "rate": float, "render": bool}
  POST /render {}
  POST /close  {}
  GET  /health

The server owns physics only; latency protocols (offline vs realtime) are driven by the
client (r2s2r.benchmarks.LiberoProAdapter) which calls /think to advance simulated time
while holding the last controller target.

Run (on 149):
  LIBERO_CONFIG_PATH=/data/tangzh/roma_libero_pro/3rdparty/libero_pro/etc/libero \
  MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  /data/tangzh/roma_libero_pro/sim_env/bin/python bench_libero_sim_server.py \
      --port 18090 --host 127.0.0.1
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

LIBERO_ROOT = Path(
    os.environ.get(
        "LIBERO_PRO_ROOT",
        "/data/tangzh/roma_libero_pro/3rdparty/libero_pro/src/libero/libero",
    )
)
CAMERA_H = int(os.environ.get("BENCH_CAM_H", "256"))
CAMERA_W = int(os.environ.get("BENCH_CAM_W", "256"))
CONTROL_DT = 0.05  # robosuite control_freq=20
MAX_THINK_STEPS = 4000

STATE = {"env": None, "bddl": None, "init": None, "sim_time": 0.0, "success": False,
         "last_gripper": -1.0, "instruction": "", "objects": {}, "obj_of_interest": []}


def _resolve(task: str | None):
    bddl_root, init_root = LIBERO_ROOT / "bddl_files", LIBERO_ROOT / "init_files"
    if task is None:
        task = "libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
    p = Path(task)
    if p.is_absolute():
        bddl = p
    elif (bddl_root / task).exists():
        bddl = bddl_root / task
    else:
        hits = sorted(bddl_root.glob(f"**/{Path(task).name}"))
        if not hits:
            raise FileNotFoundError(f"bddl not found: {task}")
        bddl = hits[0]
    cell = bddl.parent.name
    stem = bddl.stem
    init = init_root / cell / f"{stem}.pruned_init"
    if not init.exists():
        init = init_root / cell / f"{stem}.init"
    return bddl, init


def _build_env(bddl: Path):
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=CAMERA_H,
        camera_widths=CAMERA_W,
        use_camera_obs=False,
        ignore_done=True,
        horizon=10**7,
    )
    return env


def _obs_dict(render: bool = False):
    env = STATE["env"]
    e = env.env
    sim = e.sim
    eef = e.robots[0].controller.ee_pos
    try:
        quat = e.robots[0].controller.ee_ori_mat  # 3x3; report first row as placeholder
        quat = np.asarray(quat).reshape(-1)[:4]
    except Exception:
        quat = np.zeros(4)
    objects = {}
    for name in sim.model.body_names:
        if name.endswith("_main") and not name.startswith(("robot", "gripper")):
            objects[name[:-5]] = np.round(sim.data.get_body_xpos(name), 4).tolist()
    STATE["objects"] = objects
    out = {
        "eef_pos": np.round(np.asarray(eef, dtype=float), 4).tolist(),
        "eef_quat": np.asarray(quat, dtype=float).tolist(),
        "gripper": float(STATE["last_gripper"]),
        "objects": objects,
        "obj_of_interest": STATE["obj_of_interest"],
        "goal_objects": STATE.get("goal_objects", []),
        "instruction": STATE["instruction"],
        "sim_time": round(float(STATE["sim_time"]), 4),
        "success": bool(STATE["success"]),
    }
    if render:
        out["rgb"] = _render_b64("agentview")
    return out


def _render_rgb(camera: str = "agentview") -> np.ndarray:
    env = STATE["env"]
    img = env.env.sim.render(camera_name=camera, height=CAMERA_H, width=CAMERA_W)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[::-1]  # robosuite renders bottom-up


def _render_b64(camera: str = "agentview") -> str:
    from PIL import Image

    arr = _render_rgb(camera)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _do_reset(payload: dict):
    seed = int(payload.get("seed", 0))
    bddl, init = _resolve(payload.get("task"))
    env = STATE["env"]
    if env is None or STATE["bddl"] != bddl:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        env = _build_env(bddl)
        STATE["env"] = env
        STATE["bddl"] = bddl
    import torch

    env.reset()
    states = torch.load(str(init), weights_only=False)
    st = np.asarray(states[seed % len(states)])
    env.set_init_state(st)
    env.env.sim.forward()
    STATE["init"] = init
    STATE["sim_time"] = 0.0
    STATE["last_gripper"] = -1.0
    STATE["success"] = bool(env.check_success())
    prob = getattr(env.env, "parsed_problem", {}) or {}
    lang = prob.get("language")
    if isinstance(lang, (list, tuple)):
        lang = lang[0] if lang else ""
    STATE["instruction"] = lang or bddl.stem.replace("_", " ")
    oi = []
    for item in prob.get("objects", []):
        parts = str(item).split(" - ")
        oi.append(parts[0].strip())
    if not oi:
        oi = getattr(env, "obj_of_interest", []) or []
    STATE["obj_of_interest"] = [str(x) for x in oi]
    goals = []
    def _walk(node):
        if isinstance(node, (list, tuple)):
            for x in node:
                _walk(x)
        elif isinstance(node, str) and node.endswith("_1"):
            base = node[:-2]
            if "basket" not in base and "plate" not in base and base not in goals:
                goals.append(base)
    _walk(prob.get("goal_state"))
    STATE["goal_objects"] = goals
    out = _obs_dict(render=bool(payload.get("render", False)))
    out["goal_objects"] = goals
    return out


def _do_step(payload: dict):
    env = STATE["env"]
    action = np.clip(np.asarray(payload.get("action", [0] * 7), dtype=float), -1.0, 1.0)
    if action.shape != (7,):
        action = np.resize(action, 7)
    STATE["last_gripper"] = float(action[6])
    env.step(action)
    STATE["sim_time"] += CONTROL_DT
    STATE["success"] = bool(env.check_success())
    return _obs_dict(render=bool(payload.get("render", False)))


def _do_think(payload: dict):
    env = STATE["env"]
    seconds = float(payload.get("seconds", 0.0))
    rate = float(payload.get("rate", 1.0))
    n = int(round(seconds * rate / CONTROL_DT))
    n = max(0, min(n, MAX_THINK_STEPS))
    hold = np.zeros(7, dtype=float)
    hold[6] = STATE["last_gripper"]  # keep gripper command, zero delta = hold pose
    for _ in range(n):
        if STATE["success"]:
            break
        env.step(hold)
        STATE["sim_time"] += CONTROL_DT
        STATE["success"] = bool(env.check_success())
    out = _obs_dict(render=bool(payload.get("render", False)))
    out["advanced_steps"] = n
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    lock = threading.Lock()

    def log_message(self, fmt, *args):
        sys.stderr.write("[sim] " + fmt % args + "\n")

    def _send(self, obj: dict, code: int = 200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _payload(self) -> dict:
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode())

    def do_GET(self):
        if self.path == "/health":
            self._send({"ok": True, "task": str(STATE["bddl"]), "sim_time": STATE["sim_time"]})
        else:
            self._send({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        try:
            payload = self._payload()
            with Handler.lock:
                if self.path == "/reset":
                    out = _do_reset(payload)
                elif self.path == "/step":
                    out = _do_step(payload)
                elif self.path == "/think":
                    out = _do_think(payload)
                elif self.path == "/render":
                    out = {"rgb": _render_b64(payload.get("camera", "agentview"))}
                elif self.path == "/close":
                    if STATE["env"] is not None:
                        try:
                            STATE["env"].close()
                        except Exception:
                            pass
                    STATE["env"] = None
                    STATE["bddl"] = None
                    out = {"ok": True}
                else:
                    self._send({"ok": False, "error": "not found"}, 404)
                    return
            self._send(out)
        except Exception as exc:  # surface errors to the client
            traceback.print_exc()
            self._send({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18090)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"LIBERO-PRO bench sim server on http://{args.host}:{args.port} (cam {CAMERA_H}x{CAMERA_W})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
