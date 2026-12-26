#!/usr/bin/env python
"""P3-2 standalone LIBERO / LIBERO-Plus real-episode evaluator (no HTTP server).

Runs true simulator episodes in the benchmark venv, with two baselines:
  - scripted oracle pick-and-place (ground-truth object positions from sim state)
  - uniform random action policy (seeded)

Records per-episode success, sim time, wall-clock step latency, and rendered frames.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import re
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ROOTS = {
    "libero_pro": "/data/tangzh/roma_libero_pro/3rdparty/libero_pro/src/libero/libero",
    "liberoplus": "/data/tangzh/LIBERO-plus-main/libero/libero",
}
DEFAULT_TASK = "libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
CAM_H = 256
CAM_W = 256
MAX_STEPS_DEFAULT = 400  # 20 s of sim at 20 Hz


def load_init_states(path: Path):
    try:
        import torch

        states = torch.load(str(path), weights_only=False)
    except Exception:
        with zipfile.ZipFile(path) as z:
            pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
            states = pickle.loads(z.read(pkl))
    if hasattr(states, "reshape"):
        states = states.reshape(-1, states.shape[-1])
    return states


def init_file_for(root: Path, bddl: Path) -> Path:
    init_root = root / "init_files"
    suite = bddl.parent.name
    stem = bddl.stem
    cands = []
    for pat, strip in (("_language_", "_language_"), ("_view_", "_view_"), ("_light_", "_light_"),
                       ("_table_", "_table_"), ("_tb_", "_tb_")):
        if pat in stem:
            cands.append(init_root / suite / (stem.split(strip)[0] + ".pruned_init"))
    if "_add_" in stem or "_level" in stem:
        cands.append(init_root / "libero_newobj" / suite / (stem + ".pruned_init"))
        cands.append(init_root / "libero_newobj" / suite / (stem + ".init"))
    cands.append(init_root / suite / (stem + ".pruned_init"))
    cands.append(init_root / suite / (stem + ".init"))
    base = stem.split("_view_")[0].split("_language_")[0].split("_light_")[0]
    cands.append(init_root / suite / (base + ".pruned_init"))
    cands.append(init_root / suite / (base + ".init"))
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(f"no init file for {bddl}; tried {[str(c) for c in cands]}")


def parse_goal_objects(bddl: Path) -> list[str]:
    try:
        txt = bddl.read_text(errors="replace")
    except Exception:
        return []
    i = txt.find("(:goal")
    if i < 0:
        return []
    depth = 0
    j = i
    while j < len(txt):
        if txt[j] == "(":
            depth += 1
        elif txt[j] == ")":
            depth -= 1
            if depth == 0:
                break
        j += 1
    block = txt[i:j + 1]
    goals = []
    for m in re.finditer(r"\((In|On)\s+([A-Za-z0-9_\-]+?)_1\s+([A-Za-z0-9_\-]+)\)", block):
        pred, obj, tgt = m.group(1), m.group(2), m.group(3)
        if "basket" in obj or "plate" in obj:
            continue
        if pred == "In" or "basket" in tgt or "plate" in tgt:
            if obj not in goals:
                goals.append(obj)
    return goals


def get_meta(env, bddl: Path) -> dict:
    e = env.env
    prob = getattr(e, "parsed_problem", {}) or {}
    lang = prob.get("language")
    if isinstance(lang, (list, tuple)):
        lang = lang[0] if lang else ""
    instruction = lang or bddl.stem.replace("_", " ")
    oi = []
    for item in prob.get("objects", []):
        oi.append(str(item).split(" - ")[0].strip())
    if not oi:
        oi = [str(x) for x in (getattr(env, "obj_of_interest", []) or [])]
    goals = parse_goal_objects(bddl)
    if not goals:
        def walk(node):
            if isinstance(node, (list, tuple)):
                for x in node:
                    walk(x)
            elif isinstance(node, str) and node.endswith("_1"):
                base = node[:-2]
                if "basket" not in base and "plate" not in base and base not in goals:
                    goals.append(base)
        walk(prob.get("goal_state"))
    return {"instruction": instruction, "obj_of_interest": oi, "goal_objects": goals}


def scene_objects(env) -> dict:
    sim = env.env.sim
    out = {}
    for name in sim.model.body_names:
        if name.endswith("_main") and not name.startswith(("robot", "gripper")):
            out[name[:-5]] = np.round(sim.data.get_body_xpos(name), 4).tolist()
    return out


def get_obs(env) -> dict:
    e = env.env
    eef = np.asarray(e.robots[0].controller.ee_pos, dtype=float).reshape(-1)[:3]
    return {"eef_pos": eef, "objects": scene_objects(env)}


def render(env) -> np.ndarray:
    img = env.env.sim.render(camera_name="agentview", height=CAM_H, width=CAM_W)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[::-1]


class ScriptedPickPlace:
    """Same deterministic oracle-state scripted pick-and-place as benchmarks.py."""

    def __init__(self, meta: dict):
        oi = list(meta.get("obj_of_interest", []))
        goals = list(meta.get("goal_objects", []))
        self.obj_name = goals[0] if goals else next(
            (n for n in oi if "basket" not in n and "plate" not in n), oi[0] if oi else None)
        self.dest_name = next((n for n in oi if "basket" in n or "plate" in n), None)
        if self.dest_name is None:
            self.dest_name = "basket_1" if any("basket" in k for k in meta.get("objects", {})) else None
        self.phase = 0
        self.phase_steps = 0
        self.MAX_STEP = 0.05
        self.GRIP_OPEN = -1.0
        self.GRIP_CLOSE = 1.0

    @staticmethod
    def _lookup(objects: dict, name: str | None):
        if not name:
            return None
        for k, v in objects.items():
            if k == name or k.startswith(name):
                return np.asarray(v, dtype=float)
        return None

    @staticmethod
    def _move(eef, target, gain=1.0, max_step=0.05):
        return np.clip((target - eef) / max_step * gain, -1.0, 1.0)

    def _next(self):
        self.phase += 1
        self.phase_steps = 0

    def act(self, obs: dict) -> np.ndarray:
        eef = np.asarray(obs["eef_pos"], dtype=float)
        objects = obs["objects"]
        obj = self._lookup(objects, self.obj_name)
        dest = self._lookup(objects, self.dest_name)
        if obj is None or dest is None:
            return np.array([0.0] * 6 + [self.GRIP_OPEN])
        self.phase_steps += 1
        action = np.zeros(7, dtype=float)
        action[6] = self.GRIP_OPEN
        if self.phase == 0:
            tgt = np.array([obj[0], obj[1], obj[2] + 0.12])
            action[:3] = self._move(eef, tgt, gain=0.5)
            if np.linalg.norm(tgt - eef) < 0.02 or self.phase_steps > 100:
                self._next()
        elif self.phase == 1:
            tgt = np.array([obj[0], obj[1], max(obj[2] + 0.012, 0.012)])
            action[:3] = self._move(eef, tgt, gain=0.45)
            if np.linalg.norm(tgt - eef) < 0.012 or self.phase_steps > 40:
                self._next()
        elif self.phase == 2:
            tgt = np.array([obj[0], obj[1], max(obj[2] + 0.012, 0.012)])
            action[:3] = np.clip((tgt - eef) / 0.05, -1, 1) * 0.2
            action[6] = self.GRIP_CLOSE
            if self.phase_steps > 14:
                self._next()
        elif self.phase == 3:
            tgt = np.array([obj[0], obj[1], obj[2] + 0.20])
            action[:3] = self._move(eef, tgt, gain=0.6)
            action[6] = self.GRIP_CLOSE
            if np.linalg.norm(tgt - eef) < 0.025 or self.phase_steps > 40:
                self._next()
        elif self.phase == 4:
            tgt = np.array([dest[0], dest[1], dest[2] + 0.30])
            action[:3] = self._move(eef, tgt, gain=0.5)
            action[6] = self.GRIP_CLOSE
            if np.linalg.norm(tgt - eef) < 0.03 or self.phase_steps > 140:
                self._next()
        elif self.phase == 5:
            tgt = np.array([dest[0], dest[1], dest[2] + 0.10])
            action[:3] = self._move(eef, tgt, gain=0.45)
            action[6] = self.GRIP_CLOSE
            if np.linalg.norm(tgt - eef) < 0.015 or self.phase_steps > 40:
                self._next()
        elif self.phase == 6:
            action[:3] = 0.0
            action[6] = self.GRIP_OPEN
            if self.phase_steps > 14:
                self._next()
        else:
            tgt = np.array([dest[0], dest[1], dest[2] + 0.32])
            action[:3] = self._move(eef, tgt, gain=0.6)
            action[6] = self.GRIP_OPEN
        return action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["libero_pro", "liberoplus"], required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--policy", choices=["scripted", "random"], required=True)
    ap.add_argument("--n-episodes", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS_DEFAULT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--capture-episode", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root or os.environ.get("LIBERO_ROOT") or DEFAULT_ROOTS[args.benchmark])
    bddl = root / "bddl_files" / args.task
    if not bddl.exists():
        hits = sorted((root / "bddl_files").glob(f"**/{Path(args.task).name}"))
        if not hits:
            raise FileNotFoundError(f"bddl not found: {args.task} under {root}")
        bddl = hits[0]
    init = init_file_for(root, bddl)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(args.frames_dir) if args.frames_dir else None
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)

    from libero.libero.envs import OffScreenRenderEnv

    t_build = time.perf_counter()
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=CAM_H,
        camera_widths=CAM_W,
        use_camera_obs=False,
        ignore_done=True,
        horizon=10 ** 7,
    )
    build_s = time.perf_counter() - t_build

    states = load_init_states(init)
    meta = get_meta(env, bddl)
    control_dt = float(getattr(env.env, "control_timestep", 0.05))
    episodes = []
    frames_saved = []

    for k in range(args.n_episodes):
        seed = args.seed_base + k
        t_reset = time.perf_counter()
        env.reset()
        st = np.asarray(states[seed % len(states)])
        env.set_init_state(st)
        env.env.sim.forward()
        reset_s = time.perf_counter() - t_reset

        if args.policy == "scripted":
            meta_run = dict(meta)
            meta_run["objects"] = scene_objects(env)
            pol = ScriptedPickPlace(meta_run)
            rng = None
        else:
            pol = None
            rng = np.random.RandomState(1000 + seed)

        obs = get_obs(env)
        success = bool(env.check_success())
        t_success = 0.0 if success else None
        step_walls = []
        render_walls = []
        steps = 0
        capture = frames_dir is not None and k == args.capture_episode
        if capture:
            t0 = time.perf_counter()
            arr = render(env)
            render_walls.append(time.perf_counter() - t0)
            fp = frames_dir / f"{args.policy}_{args.benchmark}_ep{k}_step000.png"
            Image.fromarray(arr).save(fp)
            frames_saved.append(str(fp))
        checkpoints = {30, 60, 90, 120}
        while steps < args.max_steps and not success:
            if pol is not None:
                action = pol.act(obs)
            else:
                action = rng.uniform(-1.0, 1.0, size=7)
                action[6] = 1.0 if action[6] > 0 else -1.0
            t0 = time.perf_counter()
            env.step(action)
            step_walls.append(time.perf_counter() - t0)
            steps += 1
            obs = get_obs(env)
            success = bool(env.check_success())
            if success:
                t_success = steps * control_dt
            if capture and (steps in checkpoints and steps < args.max_steps - 1):
                t0 = time.perf_counter()
                arr = render(env)
                render_walls.append(time.perf_counter() - t0)
                fp = frames_dir / f"{args.policy}_{args.benchmark}_ep{k}_step{steps:03d}.png"
                Image.fromarray(arr).save(fp)
                frames_saved.append(str(fp))
        if capture:
            t0 = time.perf_counter()
            arr = render(env)
            render_walls.append(time.perf_counter() - t0)
            tag = "success" if success else "end"
            fp = frames_dir / f"{args.policy}_{args.benchmark}_ep{k}_{tag}_step{steps:03d}.png"
            Image.fromarray(arr).save(fp)
            frames_saved.append(str(fp))

        step_walls = np.asarray(step_walls, dtype=float)
        ep = {
            "seed": seed,
            "init_index": int(seed % len(states)),
            "success": bool(success),
            "sim_time_success": float(t_success) if t_success is not None else None,
            "steps": int(steps),
            "sim_time_end": float(steps * control_dt),
            "wall_reset_s": round(reset_s, 4),
            "wall_episode_s": round(float(step_walls.sum() + reset_s), 4),
            "step_wall_ms_mean": round(float(step_walls.mean() * 1000), 3) if steps else None,
            "step_wall_ms_p50": round(float(np.median(step_walls) * 1000), 3) if steps else None,
            "step_wall_ms_p95": round(float(np.percentile(step_walls, 95) * 1000), 3) if steps else None,
            "render_ms_mean": round(float(np.mean(render_walls) * 1000), 2) if render_walls else None,
        }
        if capture:
            ep["frames"] = frames_saved[:]
        episodes.append(ep)
        print(json.dumps({"ep": k, "seed": seed, "success": ep["success"], "steps": ep["steps"],
                          "sim_t": ep["sim_time_success"], "wall_s": ep["wall_episode_s"],
                          "step_ms": ep["step_wall_ms_mean"]}), flush=True)

    env.close()
    n = len(episodes)
    succ = sum(int(e["success"]) for e in episodes)
    times = [e["sim_time_success"] for e in episodes if e["success"]]
    step_means = [e["step_wall_ms_mean"] for e in episodes if e["step_wall_ms_mean"] is not None]
    render_means = [e["render_ms_mean"] for e in episodes if e["render_ms_mean"] is not None]
    import robosuite
    import mujoco
    summary = {
        "benchmark": args.benchmark,
        "libero_root": str(root),
        "task": str(bddl.relative_to(root / "bddl_files")),
        "bddl_path": str(bddl),
        "init_file": str(init),
        "instruction": meta["instruction"],
        "obj_of_interest": meta["obj_of_interest"],
        "goal_objects": meta["goal_objects"],
        "policy": "scripted_oracle_pick_place(ground-truth sim object positions, no vision)"
                  if args.policy == "scripted" else "uniform_random_actions(seeded, +/-1 box)",
        "policy_type": args.policy,
        "n_episodes": n,
        "successes": succ,
        "sr": succ / n if n else 0.0,
        "mean_success_sim_time_s": float(np.mean(times)) if times else None,
        "max_steps": args.max_steps,
        "control_dt_s": control_dt,
        "camera_resolution": [CAM_W, CAM_H],
        "env_build_s": round(build_s, 3),
        "step_wall_ms_mean_of_eps": round(float(np.mean(step_means)), 3) if step_means else None,
        "render_ms_mean": round(float(np.mean(render_means)), 2) if render_means else None,
        "frames_saved": frames_saved,
        "episodes": episodes,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "robosuite": getattr(robosuite, "__version__", "?"),
            "mujoco": getattr(mujoco, "__version__", "?"),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "LIBERO_CONFIG_PATH": os.environ.get("LIBERO_CONFIG_PATH"),
        },
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps({k: summary[k] for k in
          ("benchmark", "task", "policy_type", "n_episodes", "successes", "sr",
           "mean_success_sim_time_s", "step_wall_ms_mean_of_eps", "render_ms_mean")}), flush=True)
    print("SAVED", str(out_path), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
