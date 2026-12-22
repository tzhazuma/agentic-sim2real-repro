"""Policy + latency evaluation on real-video scenes (dynamic palette, arbitrary objects).

The Phase-0 policy assumes palette colours ('red'/'green') and a 4 cm cube. Real
video scenes built by `real_video.scene_from_features` use a dynamic palette and
mask-estimated cylinder sizes, so this module provides:
  * a dynamic-palette grounding node,
  * a plan node whose grasp/release heights follow the target object's size,
  * a verify node that works for arbitrary target/goal objects,
  * a CLI that runs the RUABench-style time protocols on a real-video scene.

Usage:
  python -m r2s2r.real_video_policy --scene <scene_revised.json> --target cup --goal bowl \
      --out <dir> [--episodes 6]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .latency_eval import evaluate
from .policy import Node, PolicyGraph, _node_act, _node_perceive
from .real_video import detect_dynamic
from .scene_spec import SceneSpec
from .sim_world import SimEnv
from .verify import _z_vis

HOME_WP_Z = 0.16


def _node_ground_dynamic(ctx: dict) -> None:
    blobs = detect_dynamic(ctx["frame"], ctx["palette"])
    tc, gc = ctx["target_color"], ctx["goal_color"]
    missing = [c for c in (tc, gc) if c not in blobs]
    if missing:
        raise RuntimeError(f"target/goal not visible: {missing}")
    ctx["target_px"] = (blobs[tc]["u"], blobs[tc]["v"])
    ctx["goal_px"] = (blobs[gc]["u"], blobs[gc]["v"])


def _node_locate_dynamic(ctx: dict) -> None:
    env = ctx["env"]
    cam = env.spec.camera
    to = env.spec.obj(env.spec.task.target)
    go = env.spec.obj(env.spec.task.goal_region)
    ctx["target_xy"] = cam.backproject(ctx["target_px"], _z_vis(to))
    ctx["goal_xy"] = cam.backproject(ctx["goal_px"], _z_vis(go))


def _node_plan_dynamic(ctx: dict) -> None:
    env = ctx["env"]
    ee = env.get_eef()
    to = env.spec.obj(env.spec.task.target)
    tx, ty = ctx["target_xy"]
    gx, gy = ctx["goal_xy"]
    top = to.z_rest + to.h  # object top height
    grasp_z = top + 0.007
    release_z = top + 0.010
    phase = ctx.get("phase", "to_target")

    if phase == "to_target":
        wp = np.array([tx, ty, HOME_WP_Z])
        if np.hypot(ee[0] - tx, ee[1] - ty) < 0.008:
            phase, wp = "descend", np.array([tx, ty, grasp_z])
    elif phase == "descend":
        wp = np.array([tx, ty, grasp_z])
        if ee[2] <= grasp_z + 0.004:
            env.grasp(True)
            phase, wp = "lift", np.array([tx, ty, HOME_WP_Z])
    elif phase == "lift":
        wp = np.array([tx, ty, HOME_WP_Z])
        if ee[2] >= HOME_WP_Z - 0.006:
            phase = "to_goal"
    elif phase == "to_goal":
        wp = np.array([gx, gy, HOME_WP_Z])
        if np.hypot(ee[0] - gx, ee[1] - gy) < 0.008:
            phase, wp = "lower", np.array([gx, gy, release_z])
    elif phase == "lower":
        wp = np.array([gx, gy, release_z])
        if ee[2] <= release_z + 0.004:
            env.grasp(False)
            phase, wp = "retreat", np.array([gx, gy, HOME_WP_Z + 0.02])
    elif phase == "retreat":
        wp = np.array([gx, gy, HOME_WP_Z + 0.02])
        if ee[2] >= HOME_WP_Z + 0.01:
            phase = "done"
    else:
        wp = ee.copy()
    ctx["phase"] = phase
    ctx["waypoint"] = wp


def _node_verify_dynamic(ctx: dict) -> None:
    env = ctx["env"]
    to = env.spec.obj(env.spec.task.target)
    go = env.spec.obj(env.spec.task.goal_region)
    tgt = env.obj_pos(env.spec.task.target)
    goal = env.get_plate_xy(env.spec.task.goal_region)
    dist = float(np.hypot(tgt[0] - goal[0], tgt[1] - goal[1]))
    ctx["final_dist"] = dist
    ctx["success"] = bool(dist < go.half - 0.005 and tgt[2] < to.z_rest + 0.03)


def make_dynamic_graph(palette: dict, target_color: str, goal_color: str) -> PolicyGraph:
    def factory():
        return PolicyGraph([
            Node("perceive", _node_perceive, provides=["frame"]),
            Node("ground", _node_ground_dynamic, requires=["frame"], provides=["target_px", "goal_px"]),
            Node("locate", _node_locate_dynamic, requires=["target_px", "goal_px"],
                 provides=["target_xy", "goal_xy"]),
            Node("plan", _node_plan_dynamic, requires=["target_xy", "goal_xy"], provides=["waypoint", "phase"]),
            Node("act", _node_act, requires=["waypoint"]),
            Node("verify", _node_verify_dynamic),
        ])

    def wrapped():
        g = factory()
        # palette / colour roles are injected through the context at run time
        orig_run = g.run

        def run(ctx, names=None):
            ctx.setdefault("palette", palette)
            ctx.setdefault("target_color", target_color)
            ctx.setdefault("goal_color", goal_color)
            return orig_run(ctx, names)

        g.run = run  # type: ignore[assignment]
        return g

    return wrapped


def prepare_scene(spec: SceneSpec, target: str, goal: str) -> SceneSpec:
    """Wire the task and turn the goal object into a kinematic goal region."""
    from .scene_spec import COLOR_RGBA

    s = spec.copy()
    # re-register the dynamic palette (it was only in memory in the process that built the scene)
    for key, rgb in (s.meta.get("palette") or {}).items():
        COLOR_RGBA[key] = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
    s.task.target = target
    s.task.goal_region = goal
    g = s.obj(goal)
    g.kind = "plate"
    g.h = 0.004
    g.z_rest = 0.004
    g.movable = False
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--goal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--amp", type=float, default=0.09)
    ap.add_argument("--period", type=float, default=6.0)
    args = ap.parse_args(argv)

    spec = SceneSpec.load(args.scene)
    palette = spec.meta.get("palette") or {}
    if not palette:
        raise SystemExit("scene has no dynamic palette in meta")
    spec = prepare_scene(spec, args.target, args.goal)
    tcol = spec.obj(args.target).color
    gcol = spec.obj(args.goal).color

    os.makedirs(args.out, exist_ok=True)
    spec.save(os.path.join(args.out, "scene_eval.json"))
    env = SimEnv(spec)
    rows = evaluate(env, protocols=("offline", "rt_0.25", "rt_1.0"), think_times=(0.05, 0.3, 0.9),
                    n_episodes=args.episodes, seed=0, amp=args.amp, period=args.period,
                    graph_factory=make_dynamic_graph(palette, tcol, gcol), goal_name=args.goal)
    env.close()
    with open(os.path.join(args.out, "latency_results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps([{k: r[k] for k in ("protocol", "t_think", "success_rate", "at_score",
                                          "mean_time_s", "mean_final_dist_mm")} for r in rows], indent=2))


if __name__ == "__main__":
    main()
