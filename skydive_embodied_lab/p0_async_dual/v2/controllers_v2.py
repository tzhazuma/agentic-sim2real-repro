"""Controllers v2: Pluggable Heterogeneous Multi-Backend Async Dual-System.

Upgrades Phase-1 `full_async_dual` (preserving the 0.60 s interrupt refractory
cooldown, timestamped StateRingBuffer, TargetKalmanFilter, and A+tau anticipation)
to support pluggable System 2 backends:
  - qwen3_vl_4b        : standard JSON VLM (148:8000)
  - qwen3_vl_4b_uitars : localdive UITARSAdapter(coordinate_mode="normalized")
  - hetero_async_dual  : qwen3-vl-4b semantic anchor + qwen4-basalt (~0.14s) replanner

Supports BOTH:
  1. P0 DynamicTabletopEnv (200 Hz MuJoCo / 20 Hz control, speed_mult 1.0x and 2.4x)
  2. P1 Agentic-TimeBench DynamicTabletopEnv (sim_engine.py, Offline and Online 1.0x)
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_P0_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_P1_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "p1_agentic_timebench"))

if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _P0_DIR not in sys.path:
    sys.path.insert(0, _P0_DIR)

from mjcf_env import DynamicTabletopEnv as P0TabletopEnv
from vlm_perception import (
    LocalROITracker,
    RingStateEntry,
    StateRingBuffer,
    TargetKalmanFilter,
)
from hetero_backends import (
    S2GroundingResult,
    S2QueryObservation,
    System2Backend,
    back_project_uv_norm,
    world_to_uv_norm,
)

GRIP_OPEN = 0.0
GRIP_CLOSE = 0.030
EMPTY_GRIP_THRESHOLD = 0.044
INTERRUPT_COOLDOWN_S = 0.60


def _load_p1_sim_engine():
    """Load P1 sim_engine.py cleanly via importlib without mutating P1 files."""
    mod_name = "p1_sim_engine_readonly"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = os.path.join(_P1_DIR, "sim_engine.py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load P1 sim_engine from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class ControllerV2Telemetry:
    s2_calls: int = 0
    vlm_calls: int = 0
    basalt_calls: int = 0
    s2_parse_failures: int = 0
    s2_latencies_s: List[float] = field(default_factory=list)
    vlm_latencies_s: List[float] = field(default_factory=list)
    basalt_latencies_s: List[float] = field(default_factory=list)
    frame_ages_s: List[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    interrupt_count: int = 0
    aborted_stale_plans: int = 0
    slip_recoveries: int = 0


def _record_s2(tel: ControllerV2Telemetry, res: S2GroundingResult, sim_now: float) -> None:
    tel.s2_calls += 1
    if res.is_vlm_call:
        tel.vlm_calls += 1
        tel.vlm_latencies_s.append(res.inference_latency_s)
    else:
        tel.basalt_calls += 1
        tel.basalt_latencies_s.append(res.inference_latency_s)
    if not res.ok:
        tel.s2_parse_failures += 1
    tel.s2_latencies_s.append(res.inference_latency_s)
    tel.frame_ages_s.append(max(0.0, sim_now - res.captured_sim_time_s))
    tel.prompt_tokens += res.prompt_tokens
    tel.completion_tokens += res.completion_tokens


def _telemetry_to_dict(tel: ControllerV2Telemetry) -> Dict[str, Any]:
    s2_arr = tel.s2_latencies_s
    return {
        "vlm_calls": tel.vlm_calls,
        "basalt_calls": tel.basalt_calls,
        "s2_calls": tel.s2_calls,
        "vlm_parse_failures": tel.s2_parse_failures,
        "parse_failure_rate": round(tel.s2_parse_failures / max(tel.s2_calls, 1), 4),
        "mean_s2_latency_s": round(float(np.mean(s2_arr)) if s2_arr else 0.0, 4),
        "p50_s2_latency_s": round(float(np.percentile(s2_arr, 50)) if s2_arr else 0.0, 4),
        "p95_s2_latency_s": round(float(np.percentile(s2_arr, 95)) if s2_arr else 0.0, 4),
        "mean_vlm_latency_s": round(float(np.mean(tel.vlm_latencies_s)) if tel.vlm_latencies_s else 0.0, 4),
        "mean_basalt_latency_s": round(float(np.mean(tel.basalt_latencies_s)) if tel.basalt_latencies_s else 0.0, 4),
        "p50_basalt_latency_s": round(float(np.percentile(tel.basalt_latencies_s, 50)) if tel.basalt_latencies_s else 0.0, 4),
        "mean_lag_sim_s": round(float(np.mean(tel.frame_ages_s)) if tel.frame_ages_s else 0.0, 4),
        "prompt_tokens": tel.prompt_tokens,
        "completion_tokens": tel.completion_tokens,
        "interrupt_count": tel.interrupt_count,
        "aborted_stale_plans": tel.aborted_stale_plans,
        "slip_recoveries": tel.slip_recoveries,
    }


# ---------------------------------------------------------------------------
# 1. P0 DynamicTabletopEnv Async Dual-System v2 (supports 1.0x and 2.4x)
# ---------------------------------------------------------------------------

def run_p0_async_dual_v2(
    env: P0TabletopEnv,
    backend: System2Backend,
    controller_label: str,
) -> Dict[str, Any]:
    """Run upgraded full_async_dual on P0's 200 Hz / 20 Hz MuJoCo benchmark."""
    if hasattr(backend, "reset"):
        backend.reset()

    tel = ControllerV2Telemetry()
    ring = StateRingBuffer(maxlen=256)
    kf = TargetKalmanFilter()
    roi_tracker = LocalROITracker(roi_radius_px=46)

    state_lock = threading.Lock()
    replan_event = threading.Event()
    first_s2_event = threading.Event()
    stop_event = threading.Event()

    shared: Dict[str, Any] = {
        "gen_id": 0,
        "s2_red_xy": None,
        "s2_red_uv": None,
        "s2_cap_sim_s": 0.0,
        "s2_green_xy": np.array([0.22, -0.20], dtype=np.float64),
        "s2_green_uv": None,
        "s1_last_xy": None,
        "need_fresh_s2": True,
        "rcr_history": [],
        "phase": "WAIT_S2",
    }

    def _to_qobs(obs: Any, is_anchor: bool, prev_red_uv: Any, prev_green_uv: Any, rcr_tail: List[str]) -> S2QueryObservation:
        vx, vy = (float(kf.x[2]), float(kf.x[3])) if kf.initialized else (0.0, 0.0)
        # Approximate UV velocity from world velocity
        vel_uv = (vx * 1100.0, -vy * 1100.0)
        return S2QueryObservation(
            rgb=obs.rgb_top,
            cam_pos=obs.cam_pos,
            cam_mat=obs.cam_mat,
            cam_f=obs.cam_f,
            img_w=obs.img_w,
            img_h=obs.img_h,
            sim_time_s=obs.captured_sim_time_s,
            wall_time_s=obs.wall_time_s,
            ee_pos=obs.ee_pos,
            grasped=bool(obs.gripper_q_sum < EMPTY_GRIP_THRESHOLD and obs.ee_pos[2] > 0.05),
            instruction=obs.instruction,
            requires_switch=False,
            switch_activated=False,
            target_z_plane=0.025,
            bin_z_plane=0.002,
            is_anchor=is_anchor,
            prev_red_uv=prev_red_uv,
            prev_green_uv=prev_green_uv,
            vel_uv_per_s=vel_uv,
            rcr_history=rcr_tail,
        )

    def s2_worker() -> None:
        is_first = True
        while not stop_event.is_set() and not env.done:
            obs_snap = env.get_latest_obs()
            with state_lock:
                gen = shared["gen_id"]
                prev_red_uv = shared["s2_red_uv"]
                prev_green_uv = shared["s2_green_uv"]
                rcr_tail = list(shared["rcr_history"][-4:])
            qobs = _to_qobs(obs_snap, is_first, prev_red_uv, prev_green_uv, rcr_tail)
            res = backend.query(qobs, generation_id=gen)
            sim_now = env.get_latest_obs().sim_time_s

            with state_lock:
                _record_s2(tel, res, sim_now)
                if res.generation_id != shared["gen_id"]:
                    tel.aborted_stale_plans += 1
                    replan_event.clear()
                    continue
                if res.ok and res.red_xy is not None:
                    is_first = False
                    shared["s2_red_xy"] = res.red_xy.copy()
                    shared["s2_red_uv"] = res.red_uv
                    shared["s2_cap_sim_s"] = res.captured_sim_time_s
                    shared["need_fresh_s2"] = False
                    kf.update(res.red_xy, res.captured_sim_time_s, r_std=0.010)
                    _ = ring.lookup_nearest(res.captured_sim_time_s)
                    first_s2_event.set()
                if res.green_xy is not None:
                    shared["s2_green_xy"] = res.green_xy.copy()
                    shared["s2_green_uv"] = res.green_uv

            replan_event.wait(timeout=0.02)
            replan_event.clear()

    s2_thread = threading.Thread(target=s2_worker, daemon=True)
    s2_thread.start()

    if env.speed_factor is None:
        first_s2_event.wait(timeout=10.0)

    rho = env.speed_factor if env.speed_factor is not None else 1.0
    wall_step = env.CONTROL_DT / rho
    next_wall = time.perf_counter()

    phase = "WAIT_S2"
    phase_steps = 0
    locked_grasp_xy = np.zeros(2, dtype=np.float64)
    last_interrupt_sim_s = -10.0

    try:
        while not env.done:
            if env.speed_factor is not None:
                now = time.perf_counter()
                if now < next_wall:
                    time.sleep(min(0.004, next_wall - now))
                    continue
                next_wall += wall_step
                if time.perf_counter() - next_wall > 2.0 * wall_step:
                    next_wall = time.perf_counter() + wall_step

            obs = env.get_latest_obs()
            t_now = obs.sim_time_s
            phase_steps += 1

            with state_lock:
                s2_red = None if shared["s2_red_xy"] is None else shared["s2_red_xy"].copy()
                s2_cap_t = float(shared["s2_cap_sim_s"])
                bin_xy = shared["s2_green_xy"].copy()
                need_fresh = bool(shared["need_fresh_s2"])
                shared["phase"] = phase

            # 1. System 1 20 Hz perception update (anchored by System 2)
            s1_obs_xy: Optional[np.ndarray] = None
            innov_m = 0.0
            if s2_red is not None and phase in {"APPROACH", "DESCEND", "WAIT_S2"}:
                anchor = kf.predict_to(t_now) if kf.initialized else s2_red
                s1_obs_xy = roi_tracker.track_in_roi(obs, anchor)
                if s1_obs_xy is None and (t_now - s2_cap_t) < 0.35:
                    # Also probe directly around fresh System 2 position (helps at 2.4x speed)
                    s1_obs_xy = roi_tracker.track_in_roi(obs, s2_red)
                if s1_obs_xy is not None:
                    with state_lock:
                        shared["s1_last_xy"] = s1_obs_xy.copy()
                        if len(shared["rcr_history"]) == 0 or phase_steps % 4 == 0:
                            uv = world_to_uv_norm(
                                np.array([s1_obs_xy[0], s1_obs_xy[1], 0.025]),
                                obs.cam_pos, obs.cam_mat, obs.cam_f, obs.img_w, obs.img_h,
                            )
                            shared["rcr_history"].append(
                                f"t={t_now:.2f} ph={phase} tgt_uv=({uv[0]:.0f},{uv[1]:.0f})"
                            )
                    innov_m = kf.update(s1_obs_xy, t_now, r_std=0.006)

            if s2_red is None:
                target_xy = None
            elif kf.initialized:
                lead_s = 0.20 if phase in {"APPROACH", "DESCEND"} else 0.0
                target_xy = kf.extrapolate(lead_s)
            elif s1_obs_xy is not None:
                target_xy = s1_obs_xy.copy()
            else:
                target_xy = s2_red.copy()

            ring.push(RingStateEntry(
                sim_time_s=t_now,
                wall_time_s=obs.wall_time_s,
                ee_pos=obs.ee_pos.copy(),
                gripper_q_sum=obs.gripper_q_sum,
                target_xy_est=None if target_xy is None else target_xy.copy(),
            ))

            # 2. Interrupt Gate checks (preserving 0.60 s refractory cooldown)
            interrupted = False
            can_interrupt = (t_now - last_interrupt_sim_s) >= INTERRUPT_COOLDOWN_S
            if can_interrupt:
                if phase in {"APPROACH", "DESCEND"} and s1_obs_xy is not None and s2_red is not None:
                    if innov_m > 0.048:
                        interrupted = True
                        last_interrupt_sim_s = t_now
                        with state_lock:
                            tel.interrupt_count += 1
                            shared["gen_id"] += 1
                            shared["need_fresh_s2"] = True
                            kf.reset_velocity_cov()
                        replan_event.set()
                        if phase == "DESCEND":
                            phase = "APPROACH"
                            phase_steps = 0

                if not interrupted and phase in {"LIFT", "CARRY"} and phase_steps >= 4:
                    if obs.gripper_q_sum > EMPTY_GRIP_THRESHOLD:
                        interrupted = True
                        last_interrupt_sim_s = t_now
                        with state_lock:
                            tel.interrupt_count += 1
                            tel.slip_recoveries += 1
                            shared["gen_id"] += 1
                            shared["need_fresh_s2"] = True
                            shared["s1_last_xy"] = None
                            kf.reset_velocity_cov()
                        replan_event.set()
                        phase = "APPROACH"
                        phase_steps = 0
                        env.set_action(np.array([obs.ee_pos[0], obs.ee_pos[1], 0.14]), GRIP_OPEN)

                if not interrupted and phase == "APPROACH" and (t_now - s2_cap_t) > 1.8 and not need_fresh:
                    last_interrupt_sim_s = t_now
                    with state_lock:
                        tel.interrupt_count += 1
                        shared["gen_id"] += 1
                        shared["need_fresh_s2"] = True
                    replan_event.set()

            # 3. System 1 20 Hz Finite-State Servo
            if phase == "WAIT_S2":
                env.set_action(np.array([-0.14, 0.25, 0.22]), GRIP_OPEN)
                if target_xy is not None:
                    phase = "APPROACH"
                    phase_steps = 0

            elif phase == "APPROACH":
                assert target_xy is not None
                env.set_action(np.array([target_xy[0], target_xy[1], 0.125]), GRIP_OPEN)
                err_xy = float(np.linalg.norm(obs.ee_pos[:2] - target_xy))
                if err_xy < 0.032 and obs.ee_pos[2] < 0.155:
                    phase = "DESCEND"
                    phase_steps = 0
                    locked_grasp_xy = target_xy.copy()

            elif phase == "DESCEND":
                assert target_xy is not None
                env.set_action(np.array([target_xy[0], target_xy[1], 0.025]), GRIP_OPEN)
                err_xy = float(np.linalg.norm(obs.ee_pos[:2] - target_xy))
                if (obs.ee_pos[2] < 0.036 and err_xy < 0.025) or phase_steps >= 10:
                    locked_grasp_xy = target_xy.copy()
                    phase = "GRASP"
                    phase_steps = 0

            elif phase == "GRASP":
                grasp_xy = target_xy if target_xy is not None else locked_grasp_xy
                env.set_action(np.array([grasp_xy[0], grasp_xy[1], 0.025]), GRIP_CLOSE)
                if phase_steps >= 6:
                    phase = "LIFT"
                    phase_steps = 0

            elif phase == "LIFT":
                env.set_action(np.array([obs.ee_pos[0], obs.ee_pos[1], 0.175]), GRIP_CLOSE)
                if obs.ee_pos[2] > 0.140 or phase_steps >= 9:
                    phase = "CARRY"
                    phase_steps = 0

            elif phase == "CARRY":
                env.set_action(np.array([bin_xy[0], bin_xy[1], 0.175]), GRIP_CLOSE)
                if np.linalg.norm(obs.ee_pos[:2] - bin_xy) < 0.028 or phase_steps >= 16:
                    phase = "LOWER"
                    phase_steps = 0

            elif phase == "LOWER":
                env.set_action(np.array([bin_xy[0], bin_xy[1], 0.068]), GRIP_CLOSE)
                if obs.ee_pos[2] < 0.080 or phase_steps >= 7:
                    phase = "RELEASE"
                    phase_steps = 0

            elif phase == "RELEASE":
                env.set_action(np.array([bin_xy[0], bin_xy[1], 0.068]), GRIP_OPEN)
                if phase_steps >= 7:
                    phase = "APPROACH"
                    phase_steps = 0

            env.step_control()
    finally:
        stop_event.set()
        replan_event.set()
        s2_thread.join(timeout=2.0)

    out = env.evaluate_summary()
    out["controller"] = controller_label
    out["backend"] = backend.backend_name
    with state_lock:
        out.update(_telemetry_to_dict(tel))
    return out


# ---------------------------------------------------------------------------
# 2. P1 Agentic-TimeBench Cross-Suite Evaluators (Offline & Online 1.0x)
# ---------------------------------------------------------------------------

def _p1_cam_params(env: Any, sim_mod: Any) -> Tuple[np.ndarray, np.ndarray, float]:
    cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam")
    cam_pos = env.data.cam_xpos[cam_id].copy()
    cam_mat = env.data.cam_xmat[cam_id].reshape(3, 3).copy()
    fovy = float(env.model.cam_fovy[cam_id])
    cam_f = 0.5 * sim_mod.RENDER_H / math.tan(math.radians(fovy) * 0.5)
    return cam_pos, cam_mat, cam_f


class P1TargetKalmanFilter(TargetKalmanFilter):
    """TargetKalmanFilter with P1 tabletop workspace clipping bounds."""

    def extrapolate(self, delta_t_s: float) -> np.ndarray:
        if not self.initialized:
            return np.zeros(2, dtype=np.float64)
        dt = float(np.clip(delta_t_s, 0.0, 0.85))
        pred = self.x[:2] + self.x[2:] * dt
        return np.array(
            [np.clip(pred[0], -0.34, 0.34), np.clip(pred[1], -0.24, 0.24)],
            dtype=np.float64,
        )


def _p1_track_roi_color(
    rgb: np.ndarray,
    anchor_xy: np.ndarray,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    cam_f: float,
    img_w: int,
    img_h: int,
    z_plane: float,
    color: str = "red",
    roi_radius_px: int = 56,
) -> Optional[np.ndarray]:
    """20 Hz System 1 local visual centroid tracker for P1 scenes (zero GT state)."""
    u_1000, v_1000 = world_to_uv_norm(
        np.array([anchor_xy[0], anchor_xy[1], z_plane]),
        cam_pos, cam_mat, cam_f, img_w, img_h,
    )
    cx = int(round(u_1000 / 1000.0 * img_w))
    cy = int(round(v_1000 / 1000.0 * img_h))
    x0, x1 = max(0, cx - roi_radius_px), min(img_w, cx + roi_radius_px + 1)
    y0, y1 = max(24, cy - roi_radius_px), min(img_h, cy + roi_radius_px + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = rgb[y0:y1, x0:x1].astype(np.int16)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    if color == "purple":
        mask = (b > 130) & (r > 85) & ((b - g) > 35)
    else:
        mask = (r > 130) & ((r - np.maximum(g, b)) > 45)
    if int(np.sum(mask)) < 6:
        return None
    ys, xs = np.nonzero(mask)
    u_norm = (x0 + float(xs.mean())) / img_w * 1000.0
    v_norm = (y0 + float(ys.mean())) / img_h * 1000.0
    world = back_project_uv_norm(u_norm, v_norm, cam_pos, cam_mat, cam_f, img_w, img_h, z_plane=z_plane)
    return np.array([np.clip(world[0], -0.35, 0.35), np.clip(world[1], -0.26, 0.26)], dtype=np.float64)


def run_p1_sync_vlm(
    spec: Dict[str, Any],
    seed: int,
    timing_mode: str,
    backend: System2Backend,
) -> Dict[str, Any]:
    """Run synchronous VLM baseline on P1's DynamicTabletopEnv (Offline or Online 1.0x)."""
    sim_mod = _load_p1_sim_engine()
    is_realtime = timing_mode == "online_rt_1x"
    env = sim_mod.DynamicTabletopEnv(spec, seed=seed, render_rgb=True)
    tel = ControllerV2Telemetry()
    instr = spec["metadata"].get("instruction", spec["metadata"]["task_id"])
    req_sw = bool(spec["metadata"].get("requires_switch", False))

    try:
        obs = env.get_obs()
        cam_pos, cam_mat, cam_f = _p1_cam_params(env, sim_mod)
        bin_xy = np.array([0.22, 0.14], dtype=np.float64)

        while not env.done:
            img = env.render_rgb()
            rgb = np.asarray(img.convert("RGB"))
            sw_active = bool(obs["env_state"].get("switch_activated", False))
            qobs = S2QueryObservation(
                rgb=rgb,
                cam_pos=cam_pos,
                cam_mat=cam_mat,
                cam_f=cam_f,
                img_w=sim_mod.RENDER_W,
                img_h=sim_mod.RENDER_H,
                sim_time_s=obs["sim_t"],
                wall_time_s=obs["wall_t"],
                ee_pos=np.asarray(obs["eef_pos"], dtype=np.float64),
                grasped=bool(obs["grasped"]),
                instruction=instr,
                requires_switch=req_sw,
                switch_activated=sw_active,
                target_z_plane=0.032,
                bin_z_plane=0.004,
                switch_z_plane=0.040,
                is_anchor=True,
            )
            res = backend.query(qobs)
            _record_s2(tel, res, obs["sim_t"])
            if res.green_xy is not None:
                bin_xy = res.green_xy.copy()

            if req_sw and not sw_active and res.switch_xy is not None:
                act = {"action": "click_move", "wx": float(res.switch_xy[0]), "wy": float(res.switch_xy[1])}
            elif obs["grasped"]:
                act = {"action": "release", "wx": float(bin_xy[0]), "wy": float(bin_xy[1])}
            elif res.red_xy is not None:
                act = {"action": "grasp", "wx": float(res.red_xy[0]), "wy": float(res.red_xy[1])}
            else:
                act = {"action": "wait"}

            obs = env.execute_cua_action(
                act,
                thinking_latency_s=res.inference_latency_s,
                realtime=is_realtime,
                time_scale=1.0,
            )

        out = env.finalize_metrics(time_scale=1.0)
        out["controller"] = "sync_vlm"
        out["timing_mode"] = timing_mode
        out["task_id"] = spec["metadata"]["task_id"]
        out["seed"] = seed
        out["sr"] = 1.0 if out["success"] else 0.0
        out["at_score_01"] = round(out["at_score"], 4)
        out["at_score_100"] = round(out["at_score_100"], 2)
        out.update(_telemetry_to_dict(tel))
        return out
    finally:
        env.close()


def run_p1_async_dual(
    spec: Dict[str, Any],
    seed: int,
    timing_mode: str,
    backend: System2Backend,
    controller_label: str,
) -> Dict[str, Any]:
    """Run Async Dual-System v2 (full_async_dual or hetero_async_dual) on P1 sim_engine.py.

    System 2 runs asynchronously in a background thread over public RGB images;
    System 1 runs a 20 Hz visual-proprioceptive Kalman tracker on the main EGL thread,
    compensates for lag (A + tau) via TargetKalmanFilter + StateRingBuffer, enforces
    the 0.60s interrupt cooldown, and invokes P1's execute_cua_action.
    """
    sim_mod = _load_p1_sim_engine()
    is_realtime = timing_mode == "online_rt_1x"
    if hasattr(backend, "reset"):
        backend.reset()

    env = sim_mod.DynamicTabletopEnv(spec, seed=seed, render_rgb=True)
    tel = ControllerV2Telemetry()
    instr = spec["metadata"].get("instruction", spec["metadata"]["task_id"])
    req_sw = bool(spec["metadata"].get("requires_switch", False))
    eef_speed = float(spec["metadata"].get("eef_speed", 0.85))

    ring = StateRingBuffer(maxlen=256)
    kf_target = P1TargetKalmanFilter()
    kf_switch = P1TargetKalmanFilter()

    state_lock = threading.Lock()
    replan_event = threading.Event()
    first_s2_event = threading.Event()
    stop_event = threading.Event()

    try:
        cam_pos, cam_mat, cam_f = _p1_cam_params(env, sim_mod)
        init_rgb = np.asarray(env.render_rgb().convert("RGB"))
        init_obs = env.get_obs()

        shared: Dict[str, Any] = {
            "gen_id": 0,
            "latest_rgb": init_rgb,
            "latest_obs": init_obs,
            "s2_red_xy": None,
            "s2_red_uv": None,
            "s2_green_xy": None,
            "s2_green_uv": None,
            "s2_switch_xy": None,
            "s2_switch_uv": None,
            "s2_cap_sim_s": 0.0,
            "need_fresh_s2": True,
            "obs_ticks_after_s2": 0,
            "rcr_history": [],
        }

        def s2_worker() -> None:
            is_first = True
            while not stop_event.is_set() and not env.done:
                with state_lock:
                    rgb_snap = shared["latest_rgb"].copy()
                    obs_snap = shared["latest_obs"]
                    gen = shared["gen_id"]
                    prev_r = shared["s2_red_uv"]
                    prev_g = shared["s2_green_uv"]
                    prev_s = shared["s2_switch_uv"]
                    rcr_tail = list(shared["rcr_history"][-4:])

                sw_active = bool(obs_snap["env_state"].get("switch_activated", False))
                active_kf = kf_switch if (req_sw and not sw_active) else kf_target
                vx, vy = (float(active_kf.x[2]), float(active_kf.x[3])) if active_kf.initialized else (0.0, 0.0)

                qobs = S2QueryObservation(
                    rgb=rgb_snap,
                    cam_pos=cam_pos,
                    cam_mat=cam_mat,
                    cam_f=cam_f,
                    img_w=sim_mod.RENDER_W,
                    img_h=sim_mod.RENDER_H,
                    sim_time_s=float(obs_snap["sim_t"]),
                    wall_time_s=float(obs_snap["wall_t"]),
                    ee_pos=np.asarray(obs_snap["eef_pos"], dtype=np.float64),
                    grasped=bool(obs_snap["grasped"]),
                    instruction=instr,
                    requires_switch=req_sw,
                    switch_activated=sw_active,
                    target_z_plane=0.032,
                    bin_z_plane=0.004,
                    switch_z_plane=0.040,
                    is_anchor=is_first,
                    prev_red_uv=prev_r,
                    prev_green_uv=prev_g,
                    prev_switch_uv=prev_s,
                    vel_uv_per_s=(vx * 1100.0, -vy * 1100.0),
                    rcr_history=rcr_tail,
                )
                res = backend.query(qobs, generation_id=gen)
                with state_lock:
                    sim_now = float(shared["latest_obs"]["sim_t"])
                    _record_s2(tel, res, sim_now)
                    if res.generation_id != shared["gen_id"]:
                        tel.aborted_stale_plans += 1
                        replan_event.clear()
                        continue
                    if res.ok:
                        is_first = False
                        shared["s2_cap_sim_s"] = res.captured_sim_time_s
                        shared["need_fresh_s2"] = False
                        if res.red_xy is not None:
                            shared["s2_red_xy"] = res.red_xy.copy()
                            shared["s2_red_uv"] = res.red_uv
                            if kf_target.initialized and (res.captured_sim_time_s - kf_target.last_time_s) > 0.6 and shared["obs_ticks_after_s2"] == 0:
                                kf_target.initialized = False
                            kf_target.update(res.red_xy, res.captured_sim_time_s, r_std=0.012)
                        if res.green_xy is not None:
                            shared["s2_green_xy"] = res.green_xy.copy()
                            shared["s2_green_uv"] = res.green_uv
                        if res.switch_xy is not None:
                            shared["s2_switch_xy"] = res.switch_xy.copy()
                            shared["s2_switch_uv"] = res.switch_uv
                            if kf_switch.initialized and (res.captured_sim_time_s - kf_switch.last_time_s) > 0.6 and shared["obs_ticks_after_s2"] == 0:
                                kf_switch.initialized = False
                            kf_switch.update(res.switch_xy, res.captured_sim_time_s, r_std=0.012)
                        _ = ring.lookup_nearest(res.captured_sim_time_s)
                        first_s2_event.set()

                replan_event.wait(timeout=0.03)
                replan_event.clear()

        s2_thread = threading.Thread(target=s2_worker, daemon=True)
        s2_thread.start()

        # In offline mode, wait for initial System 2 grounding before advancing sim clock
        if not is_realtime:
            first_s2_event.wait(timeout=15.0)

        ctrl_dt = env.control_dt
        next_wall = time.perf_counter() + ctrl_dt
        last_interrupt_sim_s = -10.0
        prev_sw_active = bool(init_obs["env_state"].get("switch_activated", False))
        last_act_sim_s = -1.0

        def _sync_snapshot(obs_now: Dict[str, Any]) -> np.ndarray:
            rgb_now = np.asarray(env.render_rgb().convert("RGB"))
            with state_lock:
                shared["latest_rgb"] = rgb_now
                shared["latest_obs"] = obs_now
            return rgb_now

        while not env.done:
            if is_realtime:
                now = time.perf_counter()
                if now < next_wall:
                    time.sleep(min(0.004, next_wall - now))
                    continue
                next_wall += ctrl_dt
                if time.perf_counter() - next_wall > 2.0 * ctrl_dt:
                    next_wall = time.perf_counter() + ctrl_dt

            obs_now = env.get_obs()
            t_now = float(obs_now["sim_t"])
            sw_active = bool(obs_now["env_state"].get("switch_activated", False))
            grasped = bool(obs_now["grasped"])
            rgb_now = _sync_snapshot(obs_now)

            with state_lock:
                s2_red = None if shared["s2_red_xy"] is None else shared["s2_red_xy"].copy()
                s2_sw = None if shared["s2_switch_xy"] is None else shared["s2_switch_xy"].copy()
                s2_bin = None if shared["s2_green_xy"] is None else shared["s2_green_xy"].copy()
                s2_cap_t = float(shared["s2_cap_sim_s"])

            # Detect stage switch (purple switch just activated -> target stage)
            if req_sw and sw_active and not prev_sw_active:
                prev_sw_active = True
                with state_lock:
                    shared["obs_ticks_after_s2"] = 0
                if (t_now - last_interrupt_sim_s) >= INTERRUPT_COOLDOWN_S:
                    last_interrupt_sim_s = t_now
                    with state_lock:
                        tel.interrupt_count += 1
                        shared["gen_id"] += 1
                        shared["need_fresh_s2"] = True
                        kf_target.reset_velocity_cov()
                    replan_event.set()
                    if not is_realtime:
                        # Wait briefly for refreshed target position in offline mode
                        t_w0 = time.perf_counter()
                        while time.perf_counter() - t_w0 < 3.0 and shared["need_fresh_s2"]:
                            time.sleep(0.02)

            # System 1 20 Hz visual tracking + Kalman update
            if req_sw and not sw_active:
                anchor = kf_switch.predict_to(t_now) if kf_switch.initialized else s2_sw
                if anchor is not None:
                    s1_sw = _p1_track_roi_color(
                        rgb_now, anchor, cam_pos, cam_mat, cam_f,
                        sim_mod.RENDER_W, sim_mod.RENDER_H, z_plane=0.040, color="purple",
                    )
                    if s1_sw is None and s2_sw is not None:
                        s1_sw = _p1_track_roi_color(
                            rgb_now, s2_sw, cam_pos, cam_mat, cam_f,
                            sim_mod.RENDER_W, sim_mod.RENDER_H, z_plane=0.040, color="purple",
                        )
                    if s1_sw is not None:
                        kf_switch.update(s1_sw, t_now, r_std=0.006)
                        with state_lock:
                            shared["obs_ticks_after_s2"] += 1
            elif not grasped:
                anchor = kf_target.predict_to(t_now) if kf_target.initialized else s2_red
                if anchor is not None:
                    s1_red = _p1_track_roi_color(
                        rgb_now, anchor, cam_pos, cam_mat, cam_f,
                        sim_mod.RENDER_W, sim_mod.RENDER_H, z_plane=0.032, color="red",
                    )
                    if s1_red is None and s2_red is not None:
                        s1_red = _p1_track_roi_color(
                            rgb_now, s2_red, cam_pos, cam_mat, cam_f,
                            sim_mod.RENDER_W, sim_mod.RENDER_H, z_plane=0.032, color="red",
                        )
                    if s1_red is not None:
                        innov_m = kf_target.update(s1_red, t_now, r_std=0.006)
                        with state_lock:
                            shared["obs_ticks_after_s2"] += 1
                        if innov_m > 0.055 and (t_now - last_interrupt_sim_s) >= INTERRUPT_COOLDOWN_S:
                            last_interrupt_sim_s = t_now
                            with state_lock:
                                tel.interrupt_count += 1
                                shared["gen_id"] += 1
                                shared["need_fresh_s2"] = True
                                kf_target.reset_velocity_cov()
                            replan_event.set()

            ring.push(RingStateEntry(
                sim_time_s=t_now,
                wall_time_s=float(obs_now["wall_t"]),
                ee_pos=np.asarray(obs_now["eef_pos"], dtype=np.float64),
                gripper_q_sum=0.0 if grasped else 0.06,
                target_xy_est=kf_target.x[:2].copy() if kf_target.initialized else s2_red,
            ))

            # Decide whether System 1 has enough anchor+velocity confidence to execute CUA action
            ready_to_act = False
            act_to_run: Optional[Dict[str, Any]] = None
            eef_xy = np.asarray(obs_now["eef_pos"][:2], dtype=np.float64)
            with state_lock:
                n_obs_ticks = shared["obs_ticks_after_s2"]

            if grasped and s2_bin is not None:
                act_to_run = {"action": "release", "wx": float(s2_bin[0]), "wy": float(s2_bin[1])}
                ready_to_act = True
            elif req_sw and not sw_active and kf_switch.initialized and n_obs_ticks >= 3:
                dist = float(np.linalg.norm(eef_xy - kf_switch.x[:2]))
                tau = dist / eef_speed + 0.04
                pred_sw = kf_switch.extrapolate(tau)
                act_to_run = {"action": "click_move", "wx": float(pred_sw[0]), "wy": float(pred_sw[1])}
                ready_to_act = True
            elif (not req_sw or sw_active) and not grasped and kf_target.initialized and n_obs_ticks >= 3:
                dist = float(np.linalg.norm(eef_xy - kf_target.x[:2]))
                # Compensate travel_t + half descend_t (~0.06s)
                tau = dist / eef_speed + 0.06
                pred_tgt = kf_target.extrapolate(tau)
                act_to_run = {"action": "grasp", "wx": float(pred_tgt[0]), "wy": float(pred_tgt[1])}
                ready_to_act = True

            if ready_to_act and act_to_run is not None and (t_now - last_act_sim_s) >= 0.10:
                obs_after = env.execute_cua_action(act_to_run, thinking_latency_s=0.0, realtime=False)
                last_act_sim_s = float(obs_after["sim_t"])
                _sync_snapshot(obs_after)
                with state_lock:
                    shared["rcr_history"].append(
                        f"t={last_act_sim_s:.2f} {act_to_run['action']} grasped={obs_after['grasped']}"
                    )
                if act_to_run["action"] == "grasp" and not obs_after["grasped"] and not env.done:
                    # Missed grasp: trigger interrupt (with 0.60s cooldown) to re-anchor
                    with state_lock:
                        shared["obs_ticks_after_s2"] = 0
                    if (last_act_sim_s - last_interrupt_sim_s) >= INTERRUPT_COOLDOWN_S:
                        last_interrupt_sim_s = last_act_sim_s
                        with state_lock:
                            tel.interrupt_count += 1
                            shared["gen_id"] += 1
                            shared["need_fresh_s2"] = True
                            kf_target.reset_velocity_cov()
                        replan_event.set()
                next_wall = time.perf_counter() + ctrl_dt
                continue

            # Periodic stale-plan check in online mode (0.60s cooldown)
            if (
                s2_red is not None
                and (t_now - s2_cap_t) > 1.8
                and (t_now - last_interrupt_sim_s) >= INTERRUPT_COOLDOWN_S
            ):
                last_interrupt_sim_s = t_now
                with state_lock:
                    tel.interrupt_count += 1
                    shared["gen_id"] += 1
                    shared["need_fresh_s2"] = True
                replan_event.set()

            # Step physics 1 control tick (50 ms) while System 2 runs in background
            env.step_physics(ctrl_dt, wall_elapsed_delta=ctrl_dt)

        out = env.finalize_metrics(time_scale=1.0)
        out["controller"] = controller_label
        out["backend"] = backend.backend_name
        out["timing_mode"] = timing_mode
        out["task_id"] = spec["metadata"]["task_id"]
        out["seed"] = seed
        out["sr"] = 1.0 if out["success"] else 0.0
        out["at_score_01"] = round(out["at_score"], 4)
        out["at_score_100"] = round(out["at_score_100"], 2)
        with state_lock:
            out.update(_telemetry_to_dict(tel))
        return out
    finally:
        stop_event.set()
        replan_event.set()
        s2_thread.join(timeout=2.0)
        env.close()
