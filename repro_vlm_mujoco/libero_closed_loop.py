#!/usr/bin/env python3
"""Small scripted LIBERO pick-place closed loop comparing oracle 2D projection vs VLM 2D grounding.

The controller is a simple scripted phase machine using OSC_POSE delta actions:
open -> hover above target -> descend -> close -> lift -> move above place -> descend -> release -> check_success.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "device")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/dev/shm/tangzh_spar/libero_cfg")
LIBERO_REPO = os.environ.get("LIBERO_REPO", "/dev/shm/tangzh_spar/LIBERO")
if LIBERO_REPO not in sys.path:
    sys.path.insert(0, LIBERO_REPO)

import numpy as np
from PIL import Image, ImageDraw

from libero_grounding import VLMAgent, nice_name, pixel_to_plane, project_point


def move_to(env, obs, target_xyz, grip, tol=0.006, max_steps=220, k=30.0, step_clip=1.0):
    target_xyz = np.asarray(target_xyz, dtype=float)
    for i in range(max_steps):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
        d = target_xyz - eef
        if np.linalg.norm(d) < tol:
            return obs, i
        a = np.zeros(7)
        # OSC_POSE delta output_max is 0.05 m per unit action in robosuite by default
        a[:3] = np.clip(d / 0.05 * 1.5, -step_clip, step_clip)
        a[6] = grip
        obs = env.step(a)[0]
    return obs, max_steps


def hold(env, obs, grip, steps=8):
    a = np.zeros(7); a[6] = grip
    for _ in range(steps):
        obs = env.step(a)[0]
    return obs


def run_trial(env, task_idx, state_idx, init_state, mode, agent, size, cam_idx, target_obj, place_obj):
    env.reset()
    env.set_init_state(init_state)
    obs = env.step(np.zeros(7))[0]
    for _ in range(5):
        obs = env.step(np.zeros(7))[0]
    rgb = np.asarray(obs["agentview_image"]).copy()
    tgt_bid = env.sim.model.body_name2id(target_obj if target_obj in env.sim.model.body_names else target_obj + "_main")
    pl_bid = env.sim.model.body_name2id(place_obj if place_obj in env.sim.model.body_names else place_obj + "_main")
    tgt_xyz = np.asarray(env.sim.data.body_xpos[tgt_bid], dtype=float)
    place_xyz = np.asarray(env.sim.data.body_xpos[pl_bid], dtype=float)
    gt_px = project_point(env.sim, cam_idx, tgt_xyz, size, size)
    rec = {"task_idx": task_idx, "state_idx": state_idx, "mode": mode,
           "target_obj": target_obj, "place_obj": place_obj,
           "target_xyz": [round(float(v), 4) for v in tgt_xyz],
           "place_xyz": [round(float(v), 4) for v in place_xyz],
           "gt_px": [round(gt_px[0], 2), round(gt_px[1], 2)] if gt_px else None}
    t0 = time.time()
    if mode == "oracle":
        px = gt_px
        rec["latency_query_s"] = 0.0
    elif mode == "vlm":
        img = Image.fromarray(rgb)
        pred, lat, raw = agent.ground(img, nice_name(target_obj), size)
        rec["latency_query_s"] = round(lat, 3)
        rec["vlm_raw"] = str(raw)[:160]
        if pred is None:
            rec.update({"success": False, "reason": "vlm_parse_failed"})
            return rec
        px = pred
        # optional overlay saved in caller via rec
    else:
        raise ValueError(mode)
    rec["used_px"] = [round(float(px[0]), 2), round(float(px[1]), 2)]
    if gt_px is not None:
        rec["grounding_err_px"] = round(math.hypot(px[0] - gt_px[0], px[1] - gt_px[1]), 2)
    # Convert predicted 2D point to world xy on the tabletop plane (height = target center z)
    world = pixel_to_plane(env.sim, cam_idx, px, size, size, float(tgt_xyz[2]))
    if world is None:
        rec.update({"success": False, "reason": "ray_plane_failed"})
        return rec
    rec["pred_world_xy"] = [round(float(world[0]), 4), round(float(world[1]), 4)]
    rec["world_xy_err_m"] = round(float(np.linalg.norm(world[:2] - tgt_xyz[:2])), 4)
    # Scripted controller phases
    grip_open, grip_close = -1.0, 1.0
    hover_z = float(tgt_xyz[2]) + 0.18
    grasp_z = float(tgt_xyz[2]) + 0.010
    place_hover_z = float(place_xyz[2]) + 0.22
    place_z = float(place_xyz[2]) + 0.10
    obs = hold(env, obs, grip_open, steps=5)
    obs, _ = move_to(env, obs, [world[0], world[1], hover_z], grip_open)
    obs, _ = move_to(env, obs, [world[0], world[1], grasp_z], grip_open, tol=0.005, max_steps=150)
    obs = hold(env, obs, grip_close, steps=25)
    obs, _ = move_to(env, obs, [world[0], world[1], hover_z], grip_close)
    obs, _ = move_to(env, obs, [place_xyz[0], place_xyz[1], place_hover_z], grip_close)
    obs, _ = move_to(env, obs, [place_xyz[0], place_xyz[1], place_z], grip_close, tol=0.006, max_steps=150)
    obs = hold(env, obs, grip_open, steps=15)
    obs, _ = move_to(env, obs, [place_xyz[0], place_xyz[1], place_hover_z], grip_open)
    hold(env, obs, grip_open, steps=6)
    success = bool(env.check_success())
    # Also measure where the target object ended up
    tgt_after = np.asarray(env.sim.data.body_xpos[tgt_bid], dtype=float)
    rec["success"] = success
    rec["target_after_xyz"] = [round(float(v), 4) for v in tgt_after]
    rec["target_to_place_xy_m"] = round(float(np.linalg.norm(tgt_after[:2] - place_xyz[:2])), 4)
    rec["trial_wall_s"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--states", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=["oracle", "vlm"])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--vlm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vlm-model", default="qwen3-vl-4b-instruct")
    ap.add_argument("--out", default="libero_closed_loop.json")
    ap.add_argument("--overlays-dir", default="")
    args = ap.parse_args()

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    bd = benchmark.get_benchmark_dict()
    ts = bd[args.suite]()
    task = ts.get_task(args.task)
    bddl = ts.get_task_bddl_file_path(args.task)
    init_states = ts.get_task_init_states(args.task)
    env = OffScreenRenderEnv(**{"bddl_file_name": bddl, "camera_heights": args.size, "camera_widths": args.size})
    cam_idx = env.sim.model.camera_name2id("agentview")
    agent = VLMAgent(args.vlm_base_url, args.vlm_model)
    os.makedirs(args.overlays_dir, exist_ok=True) if args.overlays_dir else None

    # Identify target bowl / plate from task bddl obj_of_interest after reset
    env.reset()
    objs = list(env.obj_of_interest)
    print("obj_of_interest", objs, "task", task.name, flush=True)
    target_obj = objs[0]
    place_obj = objs[1] if len(objs) > 1 else objs[0]
    # Controller diagnostics
    try:
        ctrl = env.robots[0].controller
        print("controller", type(ctrl).__name__, "output_max", getattr(ctrl, "output_max", None),
              "input_max", getattr(ctrl, "input_max", None), "control_delta", getattr(ctrl, "control_delta", None), flush=True)
    except Exception as e:
        print("controller introspect fail", e, flush=True)
    rows = []
    t_start = time.time()
    for mode in args.modes:
        for si in args.states:
            rec = run_trial(env, args.task, si, init_states[si], mode, agent, args.size, cam_idx, target_obj, place_obj)
            rows.append(rec)
            print("TRIAL", mode, si, "success", rec.get("success"), "grderrp", rec.get("grounding_err_px"),
                  "worlderr", rec.get("world_xy_err_m"), "to_place", rec.get("target_to_place_xy_m"), flush=True)
    summary = {
        "config": vars(args),
        "task_name": task.name, "language": task.language,
        "obj_of_interest": objs, "target_obj": target_obj, "place_obj": place_obj,
        "trials": len(rows),
        "by_mode": {},
        "wall_time_s": float(time.time() - t_start),
        "rows": rows,
    }
    for mode in args.modes:
        sub = [r for r in rows if r["mode"] == mode]
        if sub:
            summary["by_mode"][mode] = {
                "n": len(sub),
                "success_rate": float(np.mean([bool(r.get("success")) for r in sub])),
                "mean_grounding_err_px": float(np.mean([r["grounding_err_px"] for r in sub if r.get("grounding_err_px") is not None]))
                if any(r.get("grounding_err_px") is not None for r in sub) else None,
                "mean_world_xy_err_m": float(np.mean([r["world_xy_err_m"] for r in sub if r.get("world_xy_err_m") is not None]))
                if any(r.get("world_xy_err_m") is not None for r in sub) else None,
            }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2)[:2500])
    env.close()


if __name__ == "__main__":
    main()
