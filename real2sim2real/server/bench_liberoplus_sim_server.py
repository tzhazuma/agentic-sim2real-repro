#!/usr/bin/env python
"""Minimal HTTP sim server for LIBERO-Plus (runs in LIBERO-Plus's own venv).

Adapted from bench_libero_sim_server.py (LIBERO-PRO).  LIBERO-Plus is a fork of
LIBERO whose package is also called ``libero`` but whose scene/assets/BDDL sets
differ, so it lives in its own venv (/data/tangzh/liberoplus_venv) and repo
(/data/tangzh/LIBERO-plus-main).  Differences handled here:

  * asset/root resolution through LIBERO_CONFIG_PATH is bootstrapped automatically;
  * init-state lookup mirrors libero.libero.benchmark.Benchmark.get_task_init_states
    (perturbation suffixes _language_/_view_/_table_/_tb_/_light_/_add_/_level);
  * /reset returns ``goal_objects`` parsed from the BDDL ``(:goal ...)`` block so
    the client-side scripted policy picks the true goal object of a perturbed task
    (``_add_``/``_level`` variants move the goal object and add confounding ones);
  * /reset also returns ``task_meta`` (suite, perturbation suffix, init file, language).

Endpoints (JSON):
  POST /reset  {"task": "<cell>/<file>.bddl" | null, "seed": int, "render": bool}
  POST /step   {"action": [7 floats], "render": bool}
  POST /think  {"seconds": float, "rate": float, "render": bool}
  POST /render {}
  POST /close  {}
  GET  /health

Run (on 149):
  LIBERO_CONFIG_PATH=/data/tangzh/r2s2r_bench/liberoplus_cfg \
  MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  /data/tangzh/liberoplus_venv/bin/python -u bench_liberoplus_sim_server.py \
      --port 18091 --host 127.0.0.1
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

LIBERO_ROOT = Path(
    os.environ.get("LIBEROPLUS_ROOT", "/data/tangzh/LIBERO-plus-main/libero/libero")
)
CAMERA_H = int(os.environ.get("BENCH_CAM_H", "256"))
CAMERA_W = int(os.environ.get("BENCH_CAM_W", "256"))
CONTROL_DT = 0.05  # robosuite control_freq=20
MAX_THINK_STEPS = 4000

DEFAULT_TASK = "libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"

STATE = {"env": None, "bddl": None, "init": None, "sim_time": 0.0, "success": False,
         "last_gripper": -1.0, "instruction": "", "objects": {}, "obj_of_interest": [],
         "goal_objects": [], "task_meta": {}}


def _ensure_libero_config() -> None:
    """Write a config.yaml for LIBERO-Plus's libero package if none exists.

    libero.libero.__init__ calls input() when the config is missing, which would
    hang a headless server, so make sure the file exists before importing it.
    """
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", str(Path.home() / ".libero")))
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_dir / "config.yaml"
    if not cfg.exists():
        try:
            import yaml

            paths = {
                "benchmark_root": str(LIBERO_ROOT),
                "bddl_files": str(LIBERO_ROOT / "bddl_files"),
                "init_states": str(LIBERO_ROOT / "init_files"),
                "datasets": str(LIBERO_ROOT.parent / "datasets"),
                "assets": str(LIBERO_ROOT / "assets"),
            }
            cfg.write_text(yaml.safe_dump(paths))
            print(f"[sim] wrote default LIBERO-Plus config {cfg}", flush=True)
        except Exception as exc:  # pragma: no cover
            print(f"[sim] could not write config: {exc}", flush=True)


def _init_for(bddl: Path) -> Path:
    """Mirror Benchmark.get_task_init_states suffix stripping."""
    init_root = LIBERO_ROOT / "init_files"
    suite = bddl.parent.name
    stem = bddl.stem

    def _first(cands: list[Path]) -> Path | None:
        for c in cands:
            if c.exists():
                return c
        return None

    cands: list[Path] = []
    if "_language_" in stem:
        cands.append(init_root / suite / (stem.split("_language_")[0] + ".pruned_init"))
    if "_view_" in stem:
        cands.append(init_root / suite / (stem.split("_view_")[0] + ".pruned_init"))
    if "_table_" in stem:
        cands.append(init_root / suite / (re.sub(r"_table_\d+$", "", stem) + ".pruned_init"))
    if "_tb_" in stem:
        cands.append(init_root / suite / (re.sub(r"_tb_\d+$", "", stem) + ".pruned_init"))
    if "_light_" in stem:
        cands.append(init_root / suite / (stem.split("_light_")[0] + ".pruned_init"))
    if "_add_" in stem or "_level" in stem:
        cands.append(init_root / "libero_newobj" / suite / (stem + ".pruned_init"))
        cands.append(init_root / "libero_newobj" / suite / (stem + ".init"))
    # direct lookups: the file itself, the stripped base name, and .init variants
    cands.append(init_root / suite / (stem + ".pruned_init"))
    cands.append(init_root / suite / (stem + ".init"))
    base = stem.split("_view_")[0].split("_language_")[0].split("_light_")[0]
    cands.append(init_root / suite / (base + ".init"))
    cands.append(init_root / suite / (base + ".pruned_init"))
    hit = _first(cands)
    if hit is not None:
        return hit
    raise FileNotFoundError(f"no init file for {bddl}; tried {[str(c) for c in cands]}")


def _resolve(task: str | None):
    bddl_root = LIBERO_ROOT / "bddl_files"
    if not task:
        task = DEFAULT_TASK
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
    init = _init_for(bddl)
    return bddl, init


def _extract_goal_block(txt: str) -> str:
    i = txt.find("(:goal")
    if i < 0:
        return ""
    depth = 0
    j = i
    while j < len(txt):
        c = txt[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return txt[i:j + 1]


def _parse_goal_objects(bddl: Path) -> list[str]:
    """Goal object(s) from the BDDL (:goal ...) block.

    LIBERO goals also list initial ``(On <obj>_1 floor_*_region)`` predicates; the
    task goal is the predicate whose target is a basket / plate container.
    """
    try:
        txt = bddl.read_text(errors="replace")
    except Exception:
        return []
    block = _extract_goal_block(txt)
    goals: list[str] = []
    for m in re.finditer(r"\((In|On)\s+([A-Za-z0-9_\-]+?)_1\s+([A-Za-z0-9_\-]+)\)", block):
        pred, obj, tgt = m.group(1), m.group(2), m.group(3)
        if "basket" in obj or "plate" in obj:
            continue
        if pred == "In" or "basket" in tgt or "plate" in tgt:
            if obj not in goals:
                goals.append(obj)
    return goals


def _task_meta(bddl: Path, init: Path) -> dict:
    stem = bddl.stem
    suffix = ""
    for pat in ("_view_", "_language_", "_light_", "_table_", "_tb_", "_add_", "_level"):
        if pat in stem:
            suffix = pat.strip("_")
            break
    if not suffix:
        m = re.search(r"_(noise)_\d+$", stem)
        if m:
            suffix = "noise"
    return {
        "suite": bddl.parent.name,
        "bddl": bddl.name,
        "stem": stem,
        "perturbation": suffix or "baseline",
        "init_file": init.name,
    }


def _build_env(bddl: Path):
    _ensure_libero_config()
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
        quat = np.asarray(e.robots[0].controller.ee_ori_mat).reshape(-1)[:4]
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
        "goal_objects": STATE["goal_objects"],
        "task_meta": STATE["task_meta"],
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


def _load_init(path: Path):
    """Load a LIBERO init-state file (torch.save'd numpy array)."""
    try:
        import torch

        states = torch.load(str(path), weights_only=False)
    except Exception:
        # LIBERO-Plus init files are torch.save archives that hold a plain numpy
        # array (archive/data.pkl only), so stdlib pickle can read them without torch.
        import pickle
        import zipfile

        with zipfile.ZipFile(path) as z:
            pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
            states = pickle.loads(z.read(pkl))
    if hasattr(states, "reshape"):
        states = states.reshape(-1, states.shape[-1])
    return states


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

    env.reset()
    states = _load_init(init)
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
        oi.append(str(item).split(" - ")[0].strip())
    if not oi:
        oi = [str(x) for x in (getattr(env, "obj_of_interest", []) or [])]
    STATE["obj_of_interest"] = oi
    goals = _parse_goal_objects(bddl)
    if not goals:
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
    STATE["task_meta"] = _task_meta(bddl, init)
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
    ap.add_argument("--port", type=int, default=18091)
    args = ap.parse_args()
    _ensure_libero_config()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"LIBERO-Plus bench sim server on http://{args.host}:{args.port} (cam {CAMERA_H}x{CAMERA_W}, root {LIBERO_ROOT})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
