#!/usr/bin/env python3
"""Time-Aware 3D MuJoCo Tabletop Simulation Engine v2 & RUABench AT-Score Metrics.

Hardened v2 additions over v1:
- Typed MJCF Helper API exposed to synthesized task code:
    * set_mocap_pos(model, data, body_name, xyz)
    * set_freejoint_pos(model, data, body_name, xyz)
    * set_body_pos(model, data, body_name, xyz)
    * get_body_pos(model, data, body_name)
    * get_joint_qpos(model, data, name)
  eliminating raw body-id vs mocap-id IndexError crashes in multi-body scenes.
- Honors MJCF initial `eef` body position in reset() so camera self-occlusion
  repairs that relocate `eef` take effect cleanly.
- Provides `check_camera_occlusion` projecting `eef`, `target`, and `goal_bin`
  through `top_cam` to detect gripper-over-bin and gripper-over-target self-occlusion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

RENDER_W = 480
RENDER_H = 360
DEFAULT_Z_PLANE = 0.035


# ---------------------------------------------------------------------------
# RUABench AT-Score (exact port of ruabench/runner/evaluation/metrics/anytime.py)
# ---------------------------------------------------------------------------

def _finite(value: Any) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    )


@dataclass
class ProgressTrace:
    events: List[Dict[str, Any]] = field(default_factory=list)
    _keys: Optional[Tuple[Tuple[str, str], ...]] = None
    _previous: Optional[Tuple[Any, ...]] = None

    def observe(
        self,
        status: str,
        score: int,
        points: Dict[str, int],
        wall_s: float,
        sim_s: float,
        weights: Dict[str, int],
    ) -> None:
        if self._keys is None:
            self._keys = tuple((name, name) for name in (weights or {}))
        values = tuple(int(points.get(name, 0)) for name, _ in self._keys)
        state = (str(status), int(score), values)
        if state != self._previous:
            self._previous = state
            self.events.append(
                {
                    "wall_s": float(wall_s),
                    "sim_s": float(sim_s),
                    "native_status": str(status),
                    "native_score": int(score),
                    "points": {
                        name: int(val)
                        for (name, _), val in zip(self._keys, values)
                    },
                }
            )


def calculate_at_score(
    events: List[Dict[str, Any]],
    weights: Dict[str, int],
    horizon: float,
    verdict: Optional[bool],
) -> Dict[str, Any]:
    """Integrate right-continuous progress step curve up to fixed wall horizon."""
    if not _finite(horizon) or horizon <= 0:
        raise ValueError(f"invalid AT-Score wall horizon: {horizon}")
    peaks: Dict[str, int] = {}
    height = 0
    wall = 0.0
    sim = 0.0
    curve = []
    increments = []
    for event in events:
        t = float(event["wall_s"])
        s = float(event["sim_s"])
        score = int(event["native_score"])
        status = str(event["native_status"])
        points = event["points"]
        if (
            not _finite(t)
            or t < wall - 1e-9
            or not _finite(s)
            or s < sim - 1e-9
            or not (0 <= score <= 100)
            or status not in {"success", "running", "failure"}
            or (score == 100) != (status == "success")
        ):
            raise ValueError(f"invalid AT-Score observation: {event}")
        t = max(t, wall)
        s = max(s, sim)
        wall, sim = t, s
        if sum(points.values()) <= score:
            for name, val in points.items():
                if name in weights:
                    peaks[name] = max(peaks.get(name, 0), min(int(val), int(weights[name])))
        new_height = 100 if status == "success" else max(height, score, min(99, sum(peaks.values())))
        progress = new_height / 100.0
        curve.append({**event, "progress": progress})
        increments.append((progress - height / 100.0) * max(0.0, horizon - t))
        height = new_height
    measured = verdict is not None and bool(curve)
    area = math.fsum(increments) if measured else None
    at_score = (area / horizon) if (measured and area is not None) else None
    return {
        "schema": "ruabench.anytime-progress.v1",
        "t_max_wall_s": float(horizon),
        "events": curve,
        "area_wall_s": area,
        "at_score": at_score,
        "at_score_100": (100.0 * at_score) if at_score is not None else None,
    }


# ---------------------------------------------------------------------------
# Typed MJCF Helper API (safe wrappers for synthesized task code)
# ---------------------------------------------------------------------------

def _resolve_body_id(model: mujoco.MjModel, body_name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(body_name))
    if bid < 0:
        raise ValueError(f"Body '{body_name}' not found in MJCF")
    return int(bid)


def set_mocap_pos(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, xyz: Any) -> None:
    """Safely set position of a mocap body by name (maps body_id -> body_mocapid)."""
    bid = _resolve_body_id(model, body_name)
    mocap_id = int(model.body_mocapid[bid])
    if mocap_id < 0:
        raise ValueError(
            f"Body '{body_name}' (body_id={bid}) is not a mocap body (mocapid={mocap_id}); "
            "add mocap='true' in MJCF or use set_freejoint_pos()."
        )
    arr = np.asarray(xyz, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite xyz passed to set_mocap_pos('{body_name}'): {xyz}")
    data.mocap_pos[mocap_id] = arr


def set_freejoint_pos(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, xyz: Any) -> None:
    """Safely set position (and zero velocity) of a freejoint body by body name."""
    bid = _resolve_body_id(model, body_name)
    jnum = int(model.body_jntnum[bid])
    jadr = int(model.body_jntadr[bid])
    if jnum < 1 or int(model.jnt_type[jadr]) != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body '{body_name}' does not have a freejoint")
    qadr = int(model.jnt_qposadr[jadr])
    vadr = int(model.jnt_dofadr[jadr])
    arr = np.asarray(xyz, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite xyz passed to set_freejoint_pos('{body_name}'): {xyz}")
    data.qpos[qadr : qadr + 3] = arr
    data.qvel[vadr : vadr + 6] = 0.0


def set_body_pos(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, xyz: Any) -> None:
    """Set body position safely whether the body is mocap, freejoint, or 3-axis slide."""
    bid = _resolve_body_id(model, body_name)
    arr = np.asarray(xyz, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite xyz passed to set_body_pos('{body_name}'): {xyz}")
    mocap_id = int(model.body_mocapid[bid])
    if mocap_id >= 0:
        data.mocap_pos[mocap_id] = arr
        return
    jnum = int(model.body_jntnum[bid])
    jadr = int(model.body_jntadr[bid])
    if jnum >= 1:
        jtype = int(model.jnt_type[jadr])
        qadr = int(model.jnt_qposadr[jadr])
        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            data.qpos[qadr : qadr + 3] = arr
            vadr = int(model.jnt_dofadr[jadr])
            data.qvel[vadr : vadr + 6] = 0.0
            return
        if jtype == mujoco.mjtJoint.mjJNT_SLIDE and jnum >= 3:
            for k in range(3):
                qk = int(model.jnt_qposadr[jadr + k])
                data.qpos[qk] = arr[k]
            if model.nu >= 3:
                data.ctrl[:3] = arr[:3]
            return
    raise ValueError(f"Body '{body_name}' is neither mocap nor freejoint/slide-3")


def get_body_pos(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray:
    """Safely read current 3D position of a body (handles mocap and freejoint before mj_forward)."""
    bid = _resolve_body_id(model, body_name)
    mocap_id = int(model.body_mocapid[bid])
    if mocap_id >= 0:
        return data.mocap_pos[mocap_id].copy()
    jnum = int(model.body_jntnum[bid])
    jadr = int(model.body_jntadr[bid])
    if jnum >= 1 and int(model.jnt_type[jadr]) == mujoco.mjtJoint.mjJNT_FREE:
        qadr = int(model.jnt_qposadr[jadr])
        return data.qpos[qadr : qadr + 3].copy()
    return data.xpos[bid].copy()


def get_joint_qpos(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    """Safely read qpos slice for a joint name (or first joint of a body name)."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
    if jid < 0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(name))
        if bid >= 0 and int(model.body_jntnum[bid]) >= 1:
            jid = int(model.body_jntadr[bid])
    if jid < 0:
        raise ValueError(f"Joint or jointed body '{name}' not found in MJCF")
    qadr = int(model.jnt_qposadr[jid])
    jtype = int(model.jnt_type[jid])
    if jtype == mujoco.mjtJoint.mjJNT_FREE:
        nq = 7
    elif jtype == mujoco.mjtJoint.mjJNT_BALL:
        nq = 4
    else:
        nq = 1
    return data.qpos[qadr : qadr + nq].copy()


# ---------------------------------------------------------------------------
# Restricted Dynamic / Oracle / Scorer Compilation
# ---------------------------------------------------------------------------

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in {"math", "numpy", "mujoco"}:
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"Import of '{name}' is restricted in synthesized task sandbox")


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "int": int,
    "float": float,
    "bool": bool,
    "str": str,
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "sum": sum,
    "any": any,
    "all": all,
    "sorted": sorted,
    "dict": dict,
    "list": list,
    "tuple": tuple,
    "set": set,
    "isinstance": isinstance,
    "True": True,
    "False": False,
    "None": None,
}


def compile_task_functions(spec: Dict[str, Any]) -> Tuple[Callable, Callable, Callable]:
    """Compile synthesized step_dynamics, oracle_policy, and score_milestones with typed MJCF helpers."""
    ns: Dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "math": math,
        "np": np,
        "numpy": np,
        "mujoco": mujoco,
        # Typed MJCF Helper API
        "set_mocap_pos": set_mocap_pos,
        "set_freejoint_pos": set_freejoint_pos,
        "set_body_pos": set_body_pos,
        "get_body_pos": get_body_pos,
        "get_joint_qpos": get_joint_qpos,
    }
    for key in ("dynamic_step_code", "oracle_code", "scorer_code"):
        code = spec.get(key, "")
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"Missing or empty {key}")
        exec(compile(code, f"<{key}>", "exec"), ns, ns)

    step_fn = ns.get("step_dynamics")
    oracle_fn = ns.get("oracle_policy")
    scorer_fn = ns.get("score_milestones")
    if not callable(step_fn) or not callable(oracle_fn) or not callable(scorer_fn):
        raise ValueError("Task code must define callable step_dynamics, oracle_policy, score_milestones")
    return step_fn, oracle_fn, scorer_fn


# ---------------------------------------------------------------------------
# MuJoCo Camera Calibration, Projection & Self-Occlusion Check
# ---------------------------------------------------------------------------

def get_camera_matrices(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str = "top_cam",
    width: int = RENDER_W,
    height: int = RENDER_H,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (K, R_c2w, C_world) for MuJoCo camera."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{cam_name}' not found in MJCF")
    fovy_deg = float(model.cam_fovy[cam_id])
    fy = 0.5 * height / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    C = data.cam_xpos[cam_id].copy()
    R_mj = data.cam_xmat[cam_id].reshape(3, 3).copy()
    T_img_to_mj = np.diag([1.0, -1.0, -1.0])
    R_c2w = R_mj @ T_img_to_mj
    return K, R_c2w, C


def pixel_to_world_plane(
    u: float,
    v: float,
    K: np.ndarray,
    R_c2w: np.ndarray,
    C: np.ndarray,
    z_plane: float = DEFAULT_Z_PLANE,
) -> Tuple[float, float]:
    """RoMA-style calibrated ray-plane intersection: p = C + lambda * R * K^-1 [u, v, 1]^T."""
    ray_cam = np.linalg.inv(K) @ np.array([float(u), float(v), 1.0], dtype=np.float64)
    ray_world = R_c2w @ ray_cam
    dz = ray_world[2]
    if abs(dz) < 1e-6:
        return 0.0, 0.0
    lam = (z_plane - C[2]) / dz
    if lam < 0:
        lam = abs(lam)
    p = C + lam * ray_world
    return float(np.clip(p[0], -0.38, 0.38)), float(np.clip(p[1], -0.30, 0.30))


def world_to_pixel(
    wx: float,
    wy: float,
    wz: float,
    K: np.ndarray,
    R_c2w: np.ndarray,
    C: np.ndarray,
) -> Tuple[float, float]:
    p_cam = R_c2w.T @ (np.array([wx, wy, wz], dtype=np.float64) - C)
    if p_cam[2] <= 1e-5:
        return RENDER_W * 0.5, RENDER_H * 0.5
    uvw = K @ p_cam
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])


def check_camera_occlusion(
    env: "DynamicTabletopEnv",
    seeds: Tuple[int, ...] = (0, 1, 2),
    min_eef_bin_px: float = 45.0,
    min_eef_target_px: float = 40.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Project initial eef, target, and goal_bin through top_cam across seeds."""
    min_eb = float("inf")
    min_et = float("inf")
    per_seed: List[Dict[str, Any]] = []
    failing_reasons: List[str] = []

    for s in seeds:
        env.reset(seed=s)
        K, R_c2w, C = get_camera_matrices(env.model, env.data, "top_cam", RENDER_W, RENDER_H)
        eef = get_body_pos(env.model, env.data, "eef")
        tgt = get_body_pos(env.model, env.data, "target")
        gbin = get_body_pos(env.model, env.data, "goal_bin")

        eu = world_to_pixel(float(eef[0]), float(eef[1]), float(eef[2]), K, R_c2w, C)
        tu = world_to_pixel(float(tgt[0]), float(tgt[1]), float(tgt[2]), K, R_c2w, C)
        bu = world_to_pixel(float(gbin[0]), float(gbin[1]), float(gbin[2]), K, R_c2w, C)

        d_eb = math.hypot(eu[0] - bu[0], eu[1] - bu[1])
        d_et = math.hypot(eu[0] - tu[0], eu[1] - tu[1])
        min_eb = min(min_eb, d_eb)
        min_et = min(min_et, d_et)

        per_seed.append({
            "seed": s,
            "eef_uv": [round(eu[0], 1), round(eu[1], 1)],
            "bin_uv": [round(bu[0], 1), round(bu[1], 1)],
            "target_uv": [round(tu[0], 1), round(tu[1], 1)],
            "dist_eef_bin_px": round(d_eb, 2),
            "dist_eef_target_px": round(d_et, 2),
        })
        if d_eb < min_eef_bin_px:
            failing_reasons.append(
                f"seed={s}: dist_px(eef_uv, bin_uv)={d_eb:.1f} < {min_eef_bin_px:.0f} "
                f"(eef_uv={[round(v,1) for v in eu]}, bin_uv={[round(v,1) for v in bu]})"
            )
        if d_et < min_eef_target_px:
            failing_reasons.append(
                f"seed={s}: dist_px(eef_uv, target_uv)={d_et:.1f} < {min_eef_target_px:.0f} "
                f"(eef_uv={[round(v,1) for v in eu]}, target_uv={[round(v,1) for v in tu]})"
            )

    ok = len(failing_reasons) == 0
    stats = {
        "occlusion_ok": ok,
        "min_dist_eef_bin_px": round(min_eb, 2),
        "min_dist_eef_target_px": round(min_et, 2),
        "thresholds_px": {"eef_bin": min_eef_bin_px, "eef_target": min_eef_target_px},
        "per_seed": per_seed,
        "reasons": failing_reasons,
    }
    return ok, stats


# ---------------------------------------------------------------------------
# Dynamic MuJoCo Tabletop Environment v2
# ---------------------------------------------------------------------------

class DynamicTabletopEnv:
    """Time-aware 3D MuJoCo tabletop manipulation environment with CUA interface."""

    def __init__(self, spec: Dict[str, Any], seed: int = 0, render_rgb: bool = True):
        self.spec = spec
        self.meta = spec["metadata"]
        self.mjcf_xml = spec["mjcf_xml"]
        self.step_fn, self.oracle_fn, self.scorer_fn = compile_task_functions(spec)

        self.model = mujoco.MjModel.from_xml_string(self.mjcf_xml)
        self.data = mujoco.MjData(self.model)
        self.render_enabled = render_rgb
        self.renderer: Optional[mujoco.Renderer] = None
        if self.render_enabled:
            self.renderer = mujoco.Renderer(self.model, height=RENDER_H, width=RENDER_W)

        self.physics_dt = float(self.model.opt.timestep)
        self.control_dt = float(self.meta.get("control_dt", 0.05))
        self.substeps = max(1, int(round(self.control_dt / self.physics_dt)))
        self.max_sim_time_s = float(self.meta.get("max_sim_time_s", 8.0))
        self.max_actions = int(self.meta.get("max_actions", 10))
        self.eef_speed = float(self.meta.get("eef_speed", 0.85))
        self.grasp_radius = float(self.meta.get("grasp_radius", 0.06))
        self.place_radius = float(self.meta.get("place_radius", 0.07))
        self.weights = {
            str(k): int(v)
            for k, v in self.meta.get("milestone_weights", {"reach": 25, "grasp": 25, "transport": 25, "place": 25}).items()
        }

        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.sim_t = 0.0
        self.wall_t = 0.0
        self.actions_taken = 0
        self.grasped = False
        self.done = False
        self.success = False
        self.status = "running"
        self.score = 0
        self.points: Dict[str, int] = {}
        self.env_state: Dict[str, Any] = {}
        self.trace = ProgressTrace()
        self.reset(seed)

    def close(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None

    def _get_body_pos(self, name: str) -> np.ndarray:
        return get_body_pos(self.model, self.data, name)

    def _set_mocap_or_qpos(self, body_name: str, pos: np.ndarray) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return
        set_body_pos(self.model, self.data, body_name, pos)

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)
        self.sim_t = 0.0
        self.wall_t = 0.0
        self.actions_taken = 0
        self.grasped = False
        self.done = False
        self.success = False
        self.status = "running"

        # Respect MJCF initial `eef` position so self-occlusion repairs take effect
        eef_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "eef")
        if eef_bid >= 0:
            eef_init = self.model.body_pos[eef_bid].copy()
            if float(np.linalg.norm(eef_init)) < 1e-6:
                eef_init = np.array([0.0, -0.18, 0.14], dtype=np.float64)
        else:
            eef_init = np.array([0.0, -0.18, 0.14], dtype=np.float64)

        self.env_state = {
            "seed": int(self.seed),
            "phase_offset": float(self.rng.uniform(0.0, 2.0 * math.pi)),
            "rng_x": float(self.rng.uniform(-0.08, 0.08)),
            "rng_y": float(self.rng.uniform(-0.06, 0.06)),
            "grasped": False,
            "eef_target": eef_init.astype(np.float64),
            "switch_activated": False,
            "deadline_expired": False,
            "obstacle_collision": False,
            "collision_count": 0,
            "grasp_attempts": 0,
            "sim_t": 0.0,
            "grasp_radius": float(self.grasp_radius),
            "place_radius": float(self.place_radius),
        }
        # Set initial eef pos before step_fn so step_fn sees valid eef_pos at t=0
        self._set_mocap_or_qpos("eef", self.env_state["eef_target"])
        # Initialize dynamic objects at t=0
        self.step_fn(self.model, self.data, 0.0, self.physics_dt, self.env_state)
        self._set_mocap_or_qpos("eef", self.env_state["eef_target"])
        mujoco.mj_forward(self.model, self.data)
        self.trace = ProgressTrace()
        self._update_score()
        return self.get_obs()

    def _update_score(self) -> None:
        self.env_state["grasped"] = bool(self.grasped)
        self.env_state["sim_t"] = float(self.sim_t)
        res = self.scorer_fn(self.model, self.data, float(self.sim_t), self.env_state)
        score = int(res["score"])
        status = str(res["status"])
        points = {str(k): int(v) for k, v in res.get("points", {}).items()}
        if score == 100 and status != "success":
            score = 99
        if status == "success":
            score = 100
        self.score = int(np.clip(score, 0, 100))
        self.status = status
        self.points = points
        if status == "success":
            self.success = True
            self.done = True
        elif status == "failure" or self.sim_t >= self.max_sim_time_s - 1e-6:
            self.done = True
            if self.status == "running":
                self.status = "failure"
        self.trace.observe(self.status, self.score, self.points, self.wall_t, self.sim_t, self.weights)

    def step_physics(self, dt_seconds: float, wall_elapsed_delta: Optional[float] = None) -> None:
        """Advance simulation by dt_seconds in control_dt increments."""
        if dt_seconds <= 0.0 or self.done:
            return
        n_ctrl = max(1, int(math.ceil(dt_seconds / self.control_dt)))
        step_dt = dt_seconds / n_ctrl
        n_sub = max(1, int(round(step_dt / self.physics_dt)))
        sub_dt = step_dt / n_sub
        wall_per_ctrl = (wall_elapsed_delta / n_ctrl) if wall_elapsed_delta is not None else step_dt

        for _ in range(n_ctrl):
            if self.done:
                break
            for _s in range(n_sub):
                self.sim_t += sub_dt
                self.env_state["sim_t"] = self.sim_t
                self.step_fn(self.model, self.data, self.sim_t, sub_dt, self.env_state)
                if self.grasped:
                    eef_pos = self._get_body_pos("eef")
                    self._set_mocap_or_qpos("target", np.array([eef_pos[0], eef_pos[1], max(0.035, eef_pos[2] - 0.04)]))
                mujoco.mj_step(self.model, self.data)
            self.wall_t += wall_per_ctrl
            self._update_score()

    def move_eef_to(self, wx: float, wy: float, wz: float = 0.12) -> None:
        """Move 3D gripper smoothly to (wx, wy, wz) at finite eef_speed."""
        cur = self._get_body_pos("eef").copy()
        dest = np.array([float(np.clip(wx, -0.38, 0.38)), float(np.clip(wy, -0.30, 0.30)), float(wz)], dtype=np.float64)
        dist = float(np.linalg.norm(dest[:2] - cur[:2]))
        travel_t = max(self.control_dt, dist / self.eef_speed)
        n_ctrl = max(1, int(math.ceil(travel_t / self.control_dt)))
        for i in range(1, n_ctrl + 1):
            if self.done:
                break
            alpha = i / n_ctrl
            p = cur * (1.0 - alpha) + dest * alpha
            self.env_state["eef_target"] = p
            self._set_mocap_or_qpos("eef", p)
            self.step_physics(self.control_dt)

    def execute_cua_action(
        self,
        action_dict: Dict[str, Any],
        thinking_latency_s: float = 0.0,
        realtime: bool = False,
        time_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Execute one CUA action, optionally advancing sim during thinking_latency_s."""
        if self.done:
            return self.get_obs()

        if realtime and thinking_latency_s > 0.0:
            sim_advance = thinking_latency_s * time_scale
            self.step_physics(sim_advance, wall_elapsed_delta=thinking_latency_s)
            if self.done:
                return self.get_obs()

        self.actions_taken += 1
        act = str(action_dict.get("action", "wait")).lower().strip()

        if "wx" in action_dict and "wy" in action_dict:
            wx, wy = float(action_dict["wx"]), float(action_dict["wy"])
        elif "x" in action_dict and "y" in action_dict:
            K, R_c2w, C = get_camera_matrices(self.model, self.data, "top_cam", RENDER_W, RENDER_H)
            x_val = float(action_dict["x"])
            y_val = float(action_dict["y"])
            if action_dict.get("coord_mode", "norm1000") == "norm1000" or (
                0.0 <= x_val <= 1000.0 and 0.0 <= y_val <= 1000.0 and action_dict.get("coord_mode") != "pixel"
            ):
                u = x_val * RENDER_W / 1000.0
                v = y_val * RENDER_H / 1000.0
            else:
                u, v = x_val, y_val
            wx, wy = pixel_to_world_plane(u, v, K, R_c2w, C, DEFAULT_Z_PLANE)
        else:
            eef_p = self._get_body_pos("eef")
            wx, wy = float(eef_p[0]), float(eef_p[1])

        if act == "click_move":
            self.move_eef_to(wx, wy, 0.12)
        elif act == "grasp":
            self.env_state["grasp_attempts"] = int(self.env_state.get("grasp_attempts", 0)) + 1
            self.move_eef_to(wx, wy, 0.12)
            if not self.done:
                self.move_eef_to(wx, wy, 0.06)
                eef_pos = self._get_body_pos("eef")
                tgt_pos = self._get_body_pos("target")
                dist_xy = float(np.linalg.norm(eef_pos[:2] - tgt_pos[:2]))
                blocked = bool(self.env_state.get("gate_closed_blocking", False))
                expired = bool(self.env_state.get("deadline_expired", False))
                collided = bool(self.env_state.get("obstacle_collision", False))
                needs_switch = bool(self.meta.get("requires_switch", False))
                switch_ok = (not needs_switch) or bool(self.env_state.get("switch_activated", False))
                if dist_xy <= self.grasp_radius and not blocked and not expired and not collided and switch_ok:
                    self.grasped = True
                    self.env_state["grasped"] = True
                self.move_eef_to(wx, wy, 0.13)
        elif act == "release":
            self.move_eef_to(wx, wy, 0.13)
            if not self.done:
                self.move_eef_to(wx, wy, 0.075)
                if self.grasped:
                    self.grasped = False
                    self.env_state["grasped"] = False
                    self.env_state["ever_released"] = True
                    eef_pos = self._get_body_pos("eef")
                    self._set_mocap_or_qpos("target", np.array([eef_pos[0], eef_pos[1], 0.032]))
                    mujoco.mj_forward(self.model, self.data)
                    self._update_score()
                    if self.success:
                        self.env_state["placed_settled"] = True
                if not self.done:
                    self.step_physics(0.20)
                if not self.done:
                    self.move_eef_to(wx, wy, 0.14)
        else:  # wait
            self.step_physics(0.25)

        if not self.done and self.actions_taken >= self.max_actions:
            self.done = True
            if self.status == "running":
                self.status = "failure"
            self.trace.observe(self.status, self.score, self.points, self.wall_t, self.sim_t, self.weights)

        return self.get_obs()

    def render_rgb(self) -> Optional[Image.Image]:
        if self.renderer is None:
            return None
        self.renderer.update_scene(self.data, camera="top_cam")
        arr = self.renderer.render().copy()
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        hud = f"t={self.sim_t:.2f}/{self.max_sim_time_s:.1f}s | grasped={int(self.grasped)}"
        if "thermal_temp" in self.env_state:
            hud += f" | T={self.env_state['thermal_temp']:.0f}C"
        if "switch_activated" in self.env_state and self.meta.get("requires_switch"):
            hud += f" | sw={int(self.env_state['switch_activated'])}"
        if self.env_state.get("gate_closed_blocking"):
            hud += " | GATE_BLK"
        draw.rectangle([4, 4, 380, 22], fill=(20, 24, 32))
        draw.text((8, 6), hud, fill=(240, 245, 250))
        return img

    def get_obs(self) -> Dict[str, Any]:
        eef_pos = self._get_body_pos("eef")
        tgt_pos = self._get_body_pos("target")
        bin_pos = self._get_body_pos("goal_bin")
        obs: Dict[str, Any] = {
            "sim_t": float(self.sim_t),
            "wall_t": float(self.wall_t),
            "max_sim_time_s": float(self.max_sim_time_s),
            "actions_taken": int(self.actions_taken),
            "max_actions": int(self.max_actions),
            "grasped": bool(self.grasped),
            "done": bool(self.done),
            "success": bool(self.success),
            "status": self.status,
            "score": int(self.score),
            "points": dict(self.points),
            "eef_pos": eef_pos.tolist(),
            "target_pos": tgt_pos.tolist(),
            "bin_pos": bin_pos.tolist(),
            "env_state": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.env_state.items()
            },
        }
        return obs

    def finalize_metrics(self, time_scale: float = 1.0) -> Dict[str, Any]:
        horizon = self.max_sim_time_s / max(time_scale, 1e-6)
        at = calculate_at_score(self.trace.events, self.weights, horizon, bool(self.success))
        return {
            "success": bool(self.success),
            "score": int(self.score),
            "at_score": float(at["at_score"] or 0.0),
            "at_score_100": float(at["at_score_100"] or 0.0),
            "sim_t": float(self.sim_t),
            "wall_t": float(self.wall_t),
            "actions_taken": int(self.actions_taken),
            "trace_events": len(at["events"]),
        }


# ---------------------------------------------------------------------------
# Episode Rollout Helpers (Oracle, Blind-Sweep Adversary)
# ---------------------------------------------------------------------------

def run_oracle_episode(
    spec: Dict[str, Any],
    seed: int = 0,
    latency_s: float = 0.0,
    realtime: bool = False,
    render_rgb: bool = False,
    capture_trace: bool = False,
) -> Dict[str, Any]:
    env = DynamicTabletopEnv(spec, seed=seed, render_rgb=render_rgb)
    step_log = []
    try:
        obs = env.get_obs()
        while not env.done:
            action = env.oracle_fn(obs)
            t_before = obs["sim_t"]
            obs = env.execute_cua_action(
                action,
                thinking_latency_s=latency_s,
                realtime=realtime or (latency_s > 0.0),
                time_scale=1.0,
            )
            if capture_trace:
                step_log.append({
                    "t_obs": round(t_before, 3),
                    "action": action,
                    "t_after": round(obs["sim_t"], 3),
                    "grasped": obs["grasped"],
                    "score": obs["score"],
                    "tgt": [round(v, 3) for v in obs["target_pos"][:2]],
                    "bin": [round(v, 3) for v in obs["bin_pos"][:2]],
                })
        out = env.finalize_metrics(time_scale=1.0)
        if capture_trace:
            out["step_trace"] = step_log
        return out
    finally:
        env.close()


def run_blind_adversary_episode(
    spec: Dict[str, Any],
    seed: int = 0,
    latency_s: float = 0.0,
) -> Dict[str, Any]:
    """Blind-sweep adversary: ignores target motion & sweeps fixed/random grid."""
    env = DynamicTabletopEnv(spec, seed=seed, render_rgb=False)
    rng = np.random.default_rng(1000 + seed)
    grid_pts = [
        (0.0, 0.0), (-0.12, 0.0), (0.12, 0.0), (0.0, 0.10),
        (0.0, -0.10), (-0.15, 0.10), (0.15, -0.10),
    ]
    try:
        step_idx = 0
        while not env.done:
            if not env.grasped:
                gx, gy = grid_pts[step_idx % len(grid_pts)]
                gx += float(rng.uniform(-0.02, 0.02))
                gy += float(rng.uniform(-0.02, 0.02))
                action = {"action": "grasp", "wx": gx, "wy": gy}
            else:
                bx, by = grid_pts[(step_idx + 3) % len(grid_pts)]
                action = {"action": "release", "wx": bx, "wy": by}
            env.execute_cua_action(
                action,
                thinking_latency_s=latency_s,
                realtime=(latency_s > 0.0),
                time_scale=1.0,
            )
            step_idx += 1
        return env.finalize_metrics(time_scale=1.0)
    finally:
        env.close()
