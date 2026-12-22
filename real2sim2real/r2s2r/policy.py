"""Layered runtime policy as a small typed task graph (GaP-style skeleton).

Nodes: perceive -> ground (4B-VLM slot; here colour grounding) -> locate
(analytic geometry tool) -> plan -> act -> verify.  Each node records a trace
so failures are attributable to a node, as in the compute-graph idea.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .perception import detect_color_blobs
from .scene_spec import OBJECT_TEMPLATE


@dataclass
class Node:
    name: str
    fn: Callable[[dict], None]
    requires: list[str] = field(default_factory=list)
    provides: list[str] = field(default_factory=list)


class PolicyGraph:
    def __init__(self, nodes: list[Node]):
        self.nodes = {n.name: n for n in nodes}
        self.order = [n.name for n in nodes]
        self.trace: list[dict] = []

    def run(self, ctx: dict, names: list[str] | None = None) -> dict:
        for name in names or self.order:
            n = self.nodes[name]
            ok = True
            err = None
            try:
                n.fn(ctx)
            except Exception as e:  # noqa: BLE001
                ok = False
                err = repr(e)
            self.trace.append({"node": name, "ok": ok, "err": err})
            if not ok:
                raise RuntimeError(f"policy node failed: {name}: {err}")
        return ctx


# ---------------------------------------------------------------------------
# pick-place task graph
# ---------------------------------------------------------------------------
HOME_WP_Z = 0.11
GRASP_Z = 0.047
RELEASE_Z = 0.050
TARGET_Z_VIS = OBJECT_TEMPLATE["red_cube"]["z_rest"] + 0.5 * OBJECT_TEMPLATE["red_cube"]["half"]
GOAL_Z_VIS = OBJECT_TEMPLATE["green_plate"]["z_rest"]


def _node_perceive(ctx: dict) -> None:
    env = ctx["env"]
    # allow an externally supplied (stale) frame for latency studies
    if ctx.get("fresh_frame") is not None:
        ctx["frame"] = ctx.pop("fresh_frame")
    else:
        ctx["frame"] = env.render("ext")


def _node_ground(ctx: dict) -> None:
    blobs = detect_color_blobs(ctx["frame"])
    missing = [c for c in ("red", "green") if c not in blobs]
    if missing:
        raise RuntimeError(f"target/goal not visible: {missing}")
    ctx["target_px"] = (blobs["red"]["u"], blobs["red"]["v"])
    ctx["goal_px"] = (blobs["green"]["u"], blobs["green"]["v"])


def _node_locate(ctx: dict) -> None:
    cam = ctx["env"].spec.camera
    ctx["target_xy"] = cam.backproject(ctx["target_px"], TARGET_Z_VIS)
    ctx["goal_xy"] = cam.backproject(ctx["goal_px"], GOAL_Z_VIS)


def _node_plan(ctx: dict) -> None:
    """State machine -> next waypoint (world xyz)."""
    env = ctx["env"]
    ee = env.get_eef()
    tx, ty = ctx["target_xy"]
    gx, gy = ctx["goal_xy"]
    phase = ctx.get("phase", "to_target")
    l1 = np.hypot(ee[0] - tx, ee[1] - ty)

    if phase == "to_target":
        wp = np.array([tx, ty, HOME_WP_Z])
        if l1 < 0.008:
            phase = "descend"
            wp = np.array([tx, ty, GRASP_Z])
    elif phase == "descend":
        wp = np.array([tx, ty, GRASP_Z])
        if ee[2] <= GRASP_Z + 0.004:
            env.grasp(True)
            ctx["grasp_on"] = True
            phase = "lift"
            wp = np.array([tx, ty, HOME_WP_Z])
    elif phase == "lift":
        wp = np.array([tx, ty, HOME_WP_Z])
        if ee[2] >= HOME_WP_Z - 0.006:
            phase = "to_goal"
    elif phase == "to_goal":
        wp = np.array([gx, gy, HOME_WP_Z])
        if np.hypot(ee[0] - gx, ee[1] - gy) < 0.008:
            phase = "lower"
            wp = np.array([gx, gy, RELEASE_Z])
    elif phase == "lower":
        wp = np.array([gx, gy, RELEASE_Z])
        if ee[2] <= RELEASE_Z + 0.004:
            env.grasp(False)
            ctx["grasp_on"] = False
            phase = "retreat"
            wp = np.array([gx, gy, 0.13])
    elif phase == "retreat":
        wp = np.array([gx, gy, 0.13])
        if ee[2] >= 0.12:
            phase = "done"
    else:  # done
        wp = ee.copy()
    ctx["phase"] = phase
    ctx["waypoint"] = wp


def _node_act(ctx: dict) -> None:
    env = ctx["env"]
    ee = env.get_eef()
    wp = ctx["waypoint"]
    vmax = ctx.get("vmax", 0.45)
    dt = env.control_dt
    delta = wp - ee
    dist = np.linalg.norm(delta)
    max_step = vmax * dt
    if dist > 1e-9:
        delta = delta / dist * min(dist, max_step)
    env.set_eef(ee + delta)
    ctx["last_delta"] = delta


def _node_verify(ctx: dict) -> None:
    env = ctx["env"]
    target = env.spec.task.target
    goal = env.spec.task.goal_region
    cube = env.obj_pos(target)
    plate = env.get_plate_xy(goal)
    plate_r = env.spec.obj(goal).half
    dist = float(np.hypot(cube[0] - plate[0], cube[1] - plate[1]))
    ctx["final_dist"] = dist
    ctx["success"] = bool(dist < plate_r - 0.005 and cube[2] < 0.035)


def make_pick_place_graph() -> PolicyGraph:
    return PolicyGraph(
        [
            Node("perceive", _node_perceive, provides=["frame"]),
            Node("ground", _node_ground, requires=["frame"], provides=["target_px", "goal_px"]),
            Node("locate", _node_locate, requires=["target_px", "goal_px"], provides=["target_xy", "goal_xy"]),
            Node("plan", _node_plan, requires=["target_xy", "goal_xy"], provides=["waypoint", "phase"]),
            Node("act", _node_act, requires=["waypoint"]),
            Node("verify", _node_verify),
        ]
    )
