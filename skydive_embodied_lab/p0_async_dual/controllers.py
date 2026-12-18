"""Four Embodied Controllers + Ablation Variants for Real-Time Dynamic Manipulation.

Controllers:
  (a) offline_sync_rua    : Paused physics while VLM thinks (Sync-RUA upper bound).
  (b) online_sync_rua     : Unpaused physics blocking on VLM inference.
  (c) naive_async_dual    : Async System 2 VLM + 20 Hz System 1 servo, NO anticipation, NO interrupt.
  (d) full_async_dual     : Timestamped state ring buffer, Kalman motion anticipation (A + tau),
                            20 Hz System 1 visual-proprioceptive tracker, and interrupt gate.
Ablations:
  - no_anticipation       : full_async_dual minus velocity/Kalman anticipation (t_lead=0, no A+tau lead).
  - no_interrupt          : full_async_dual minus deviation/slip interrupt & stale-plan abort.

Note: MuJoCo EGL contexts are thread-affine; therefore env.step_control() (which renders)
is ALWAYS executed on the main thread across all controllers.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from mjcf_env import DynamicTabletopEnv, PublicObservation
from vlm_perception import (
    LocalROITracker,
    RingStateEntry,
    StateRingBuffer,
    TargetKalmanFilter,
    VLMGroundingResult,
    VLMSystem2Client,
)

GRIP_OPEN = 0.0
GRIP_CLOSE = 0.030
EMPTY_GRIP_THRESHOLD = 0.044  # Fingers close to ~0.060 when empty vs ~0.030 holding 4.4cm block


@dataclass
class ControllerTelemetry:
    vlm_calls: int = 0
    vlm_parse_failures: int = 0
    vlm_latencies_s: List[float] = field(default_factory=list)
    frame_ages_s: List[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    interrupt_count: int = 0
    aborted_stale_plans: int = 0
    slip_recoveries: int = 0


def _record_vlm(tel: ControllerTelemetry, res: VLMGroundingResult, sim_now: float) -> None:
    tel.vlm_calls += 1
    if not res.ok:
        tel.vlm_parse_failures += 1
    tel.vlm_latencies_s.append(res.inference_latency_s)
    tel.frame_ages_s.append(max(0.0, sim_now - res.captured_sim_time_s))
    tel.prompt_tokens += res.prompt_tokens
    tel.completion_tokens += res.completion_tokens


def _telemetry_dict(tel: ControllerTelemetry) -> Dict[str, Any]:
    return {
        "vlm_calls": tel.vlm_calls,
        "vlm_parse_failures": tel.vlm_parse_failures,
        "parse_failure_rate": round(tel.vlm_parse_failures / max(tel.vlm_calls, 1), 4),
        "mean_vlm_latency_s": round(float(np.mean(tel.vlm_latencies_s)) if tel.vlm_latencies_s else 0.0, 4),
        "p95_vlm_latency_s": round(float(np.percentile(tel.vlm_latencies_s, 95)) if tel.vlm_latencies_s else 0.0, 4),
        "mean_lag_sim_s": round(float(np.mean(tel.frame_ages_s)) if tel.frame_ages_s else 0.0, 4),
        "prompt_tokens": tel.prompt_tokens,
        "completion_tokens": tel.completion_tokens,
        "interrupt_count": tel.interrupt_count,
        "aborted_stale_plans": tel.aborted_stale_plans,
        "slip_recoveries": tel.slip_recoveries,
    }


def run_offline_sync_rua(env: DynamicTabletopEnv, vlm: VLMSystem2Client) -> Dict[str, Any]:
    """(a) Synchronous RUA with physics paused during VLM inference."""
    tel = ControllerTelemetry()
    obs = env.get_latest_obs()
    bin_xy = np.array([0.22, -0.20], dtype=np.float64)

    while not env.done:
        res = vlm.query(obs)
        _record_vlm(tel, res, env.get_latest_obs().sim_time_s)
        if not res.ok or res.red_xy is None:
            obs = env.step_control()
            continue
        tgt_xy = res.red_xy.copy()
        if res.green_xy is not None:
            bin_xy = res.green_xy.copy()

        # 1. Hover offset behind target so top_cam stays unoccluded
        pre_x = float(np.clip(tgt_xy[0] - 0.10, -0.20, 0.25))
        for _ in range(9):
            if env.done:
                break
            env.set_action(np.array([pre_x, tgt_xy[1], 0.125]), GRIP_OPEN)
            obs = env.step_control()
            if np.linalg.norm(obs.ee_pos[:2] - np.array([pre_x, tgt_xy[1]])) < 0.03:
                break

        if env.done:
            break

        # 2. Re-query VLM with 2.5x zoomed crop around target (physics paused)
        if res.red_uv is not None:
            res2 = vlm.query_zoomed(obs, res.red_uv, zoom=2.5)
        else:
            res2 = vlm.query(obs)
        _record_vlm(tel, res2, env.get_latest_obs().sim_time_s)
        if res2.ok and res2.red_xy is not None:
            tgt_xy = res2.red_xy.copy()
        if res2.green_xy is not None:
            bin_xy = res2.green_xy.copy()

        # 3. Fast align, descend & grasp
        for _ in range(4):
            if env.done:
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.11]), GRIP_OPEN)
            obs = env.step_control()
        for _ in range(5):
            if env.done:
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.025]), GRIP_OPEN)
            obs = env.step_control()
        for _ in range(5):
            if env.done:
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.025]), GRIP_CLOSE)
            obs = env.step_control()
        for _ in range(8):
            if env.done:
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.175]), GRIP_CLOSE)
            obs = env.step_control()

        if env.done:
            break

        if obs.gripper_q_sum > EMPTY_GRIP_THRESHOLD:
            tel.slip_recoveries += 1
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.175]), GRIP_OPEN)
            obs = env.step_control()
            continue

        # 4. Transport to bin & release
        for _ in range(14):
            if env.done:
                break
            env.set_action(np.array([bin_xy[0], bin_xy[1], 0.175]), GRIP_CLOSE)
            obs = env.step_control()
            if np.linalg.norm(obs.ee_pos[:2] - bin_xy) < 0.025:
                break
        for _ in range(7):
            if env.done:
                break
            env.set_action(np.array([bin_xy[0], bin_xy[1], 0.068]), GRIP_CLOSE)
            obs = env.step_control()
        for _ in range(7):
            if env.done:
                break
            env.set_action(np.array([bin_xy[0], bin_xy[1], 0.068]), GRIP_OPEN)
            obs = env.step_control()

    out = env.evaluate_summary()
    out["controller"] = "offline_sync_rua"
    out.update(_telemetry_dict(tel))
    return out


def _wait_sim_steps(env: DynamicTabletopEnv, n_steps: int, stop_early: Optional[Any] = None) -> PublicObservation:
    """Wait on policy thread until n_steps * 0.05 s of sim time have elapsed."""
    start_sim = env.get_latest_obs().sim_time_s
    target_sim = start_sim + n_steps * env.CONTROL_DT - 1e-4
    rho = env.speed_factor if env.speed_factor is not None else 1.0
    sleep_s = min(0.01, 0.25 * env.CONTROL_DT / rho)
    while not env.done:
        obs = env.get_latest_obs()
        if obs.sim_time_s >= target_sim:
            return obs
        if stop_early is not None and stop_early(obs):
            return obs
        time.sleep(sleep_s)
    return env.get_latest_obs()


def run_online_sync_rua(env: DynamicTabletopEnv, vlm: VLMSystem2Client) -> Dict[str, Any]:
    """(b) Synchronous RUA with UNPAUSED real-time physics blocking on VLM calls.

    Main thread runs the 20 Hz MuJoCo+EGL loop; policy thread runs synchronous
    blocking VLM calls and holds the previous joint target while waiting.
    """
    if env.speed_factor is None:
        raise ValueError("online_sync_rua requires an online timing mode (0.25x or 1.0x)")

    tel = ControllerTelemetry()
    tel_lock = threading.Lock()
    stop_event = threading.Event()

    def policy_worker() -> None:
        bin_xy = np.array([0.22, -0.20], dtype=np.float64)
        while not stop_event.is_set() and not env.done:
            obs = env.get_latest_obs()
            res = vlm.query(obs)
            with tel_lock:
                _record_vlm(tel, res, env.get_latest_obs().sim_time_s)
            if env.done or stop_event.is_set():
                break
            if not res.ok or res.red_xy is None:
                _wait_sim_steps(env, 1)
                continue

            tgt_xy = res.red_xy.copy()
            if res.green_xy is not None:
                bin_xy = res.green_xy.copy()

            # 1. Hover offset behind target so top_cam stays unoccluded
            pre_x = float(np.clip(tgt_xy[0] - 0.10, -0.20, 0.25))
            env.set_action(np.array([pre_x, tgt_xy[1], 0.125]), GRIP_OPEN)
            obs = _wait_sim_steps(
                env, 9,
                stop_early=lambda o: np.linalg.norm(o.ee_pos[:2] - np.array([pre_x, tgt_xy[1]])) < 0.03,
            )
            if env.done or stop_event.is_set():
                break

            # 2. Blocking zoomed VLM re-query while target keeps moving!
            if res.red_uv is not None:
                res2 = vlm.query_zoomed(obs, res.red_uv, zoom=2.5)
            else:
                res2 = vlm.query(obs)
            with tel_lock:
                _record_vlm(tel, res2, env.get_latest_obs().sim_time_s)
            if env.done or stop_event.is_set():
                break
            if res2.ok and res2.red_xy is not None:
                tgt_xy = res2.red_xy.copy()
            if res2.green_xy is not None:
                bin_xy = res2.green_xy.copy()

            # 3. Align, descend & grasp
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.11]), GRIP_OPEN)
            _wait_sim_steps(env, 4)
            if env.done or stop_event.is_set():
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.025]), GRIP_OPEN)
            _wait_sim_steps(env, 5)
            if env.done or stop_event.is_set():
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.025]), GRIP_CLOSE)
            _wait_sim_steps(env, 5)
            if env.done or stop_event.is_set():
                break
            env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.175]), GRIP_CLOSE)
            obs = _wait_sim_steps(env, 8)
            if env.done or stop_event.is_set():
                break

            if obs.gripper_q_sum > EMPTY_GRIP_THRESHOLD:
                with tel_lock:
                    tel.slip_recoveries += 1
                env.set_action(np.array([tgt_xy[0], tgt_xy[1], 0.175]), GRIP_OPEN)
                _wait_sim_steps(env, 2)
                continue

            # 4. Carry & release
            env.set_action(np.array([bin_xy[0], bin_xy[1], 0.175]), GRIP_CLOSE)
            _wait_sim_steps(env, 14, stop_early=lambda o: np.linalg.norm(o.ee_pos[:2] - bin_xy) < 0.025)
            if env.done or stop_event.is_set():
                break
            env.set_action(np.array([bin_xy[0], bin_xy[1], 0.068]), GRIP_CLOSE)
            _wait_sim_steps(env, 7)
            if env.done or stop_event.is_set():
                break
            env.set_action(np.array([bin_xy[0], bin_xy[1], 0.068]), GRIP_OPEN)
            _wait_sim_steps(env, 7)

    worker = threading.Thread(target=policy_worker, daemon=True)
    worker.start()

    rho = env.speed_factor
    wall_step = env.CONTROL_DT / rho
    next_wall = time.perf_counter()
    try:
        while not env.done:
            now = time.perf_counter()
            if now < next_wall:
                time.sleep(min(0.004, next_wall - now))
                continue
            env.step_control()
            next_wall += wall_step
            if time.perf_counter() - next_wall > 2.0 * wall_step:
                next_wall = time.perf_counter() + wall_step
    finally:
        stop_event.set()
        worker.join(timeout=2.0)

    out = env.evaluate_summary()
    out["controller"] = "online_sync_rua"
    with tel_lock:
        out.update(_telemetry_dict(tel))
    return out


def run_async_dual_controller(
    env: DynamicTabletopEnv,
    vlm: VLMSystem2Client,
    variant: str = "full_async_dual",
) -> Dict[str, Any]:
    """Run (c) naive_async_dual, (d) full_async_dual, or ablations (no_anticipation, no_interrupt)."""
    if variant == "naive_async_dual":
        use_anticipation = False
        use_s1_visual = False
        use_interrupt = False
    elif variant == "full_async_dual":
        use_anticipation = True
        use_s1_visual = True
        use_interrupt = True
    elif variant == "no_anticipation":
        use_anticipation = False
        use_s1_visual = True
        use_interrupt = True
    elif variant == "no_interrupt":
        use_anticipation = True
        use_s1_visual = True
        use_interrupt = False
    else:
        raise ValueError(f"Unknown async variant: {variant}")

    tel = ControllerTelemetry()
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
        "s2_cap_sim_s": 0.0,
        "s2_green_xy": np.array([0.22, -0.20], dtype=np.float64),
        "s1_last_xy": None,
        "need_fresh_s2": True,
    }

    def s2_worker() -> None:
        while not stop_event.is_set() and not env.done:
            obs_snap = env.get_latest_obs()
            with state_lock:
                gen = shared["gen_id"]
            res = vlm.query(obs_snap, generation_id=gen)
            sim_now = env.get_latest_obs().sim_time_s
            with state_lock:
                _record_vlm(tel, res, sim_now)
                if use_interrupt and res.generation_id != shared["gen_id"]:
                    tel.aborted_stale_plans += 1
                    replan_event.clear()
                    continue
                if res.ok and res.red_xy is not None:
                    shared["s2_red_xy"] = res.red_xy.copy()
                    shared["s2_cap_sim_s"] = res.captured_sim_time_s
                    shared["need_fresh_s2"] = False
                    if use_anticipation:
                        kf.update(res.red_xy, res.captured_sim_time_s, r_std=0.012)
                    _ = ring.lookup_nearest(res.captured_sim_time_s)
                    first_s2_event.set()
                if res.green_xy is not None:
                    shared["s2_green_xy"] = res.green_xy.copy()

            replan_event.wait(timeout=0.03)
            replan_event.clear()

    s2_thread = threading.Thread(target=s2_worker, daemon=True)
    s2_thread.start()

    # In offline mode, pause physics until first System 2 grounding returns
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

            # 1. System 1 20 Hz perception update (anchored by System 2 VLM)
            s1_obs_xy: Optional[np.ndarray] = None
            innov_m = 0.0
            if s2_red is not None and use_s1_visual and phase in {"APPROACH", "DESCEND", "WAIT_S2"}:
                if use_anticipation and kf.initialized:
                    anchor = kf.predict_to(t_now)
                else:
                    with state_lock:
                        anchor = shared["s1_last_xy"] if shared["s1_last_xy"] is not None else s2_red
                s1_obs_xy = roi_tracker.track_in_roi(obs, anchor)
                if s1_obs_xy is not None:
                    with state_lock:
                        shared["s1_last_xy"] = s1_obs_xy.copy()
                    if use_anticipation:
                        innov_m = kf.update(s1_obs_xy, t_now, r_std=0.006)
                    else:
                        innov_m = float(np.linalg.norm(s1_obs_xy - anchor))

            if s2_red is None:
                target_xy = None
            elif use_anticipation and kf.initialized:
                lead_s = 0.20 if phase in {"APPROACH", "DESCEND"} else 0.0
                target_xy = kf.extrapolate(lead_s)
            elif use_s1_visual and s1_obs_xy is not None:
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

            # 2. Interrupt Gate checks (with 0.60 s refractory cooldown to prevent chatter)
            interrupted = False
            can_interrupt = (t_now - last_interrupt_sim_s) >= 0.60
            if use_interrupt and can_interrupt:
                if phase in {"APPROACH", "DESCEND"} and s1_obs_xy is not None and s2_red is not None:
                    if innov_m > 0.048:
                        interrupted = True
                        last_interrupt_sim_s = t_now
                        with state_lock:
                            tel.interrupt_count += 1
                            shared["gen_id"] += 1
                            shared["need_fresh_s2"] = True
                            if use_anticipation:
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
                            if use_anticipation:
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
                track_xy = target_xy if (use_s1_visual or use_anticipation) else locked_grasp_xy
                env.set_action(np.array([track_xy[0], track_xy[1], 0.025]), GRIP_OPEN)
                err_xy = float(np.linalg.norm(obs.ee_pos[:2] - track_xy))
                if (obs.ee_pos[2] < 0.036 and err_xy < 0.025) or phase_steps >= 10:
                    locked_grasp_xy = track_xy.copy()
                    phase = "GRASP"
                    phase_steps = 0

            elif phase == "GRASP":
                grasp_xy = target_xy if (use_anticipation and target_xy is not None) else locked_grasp_xy
                env.set_action(np.array([grasp_xy[0], grasp_xy[1], 0.025]), GRIP_CLOSE)
                if phase_steps >= 6:
                    phase = "LIFT"
                    phase_steps = 0

            elif phase == "LIFT":
                env.set_action(np.array([obs.ee_pos[0], obs.ee_pos[1], 0.175]), GRIP_CLOSE)
                if obs.ee_pos[2] > 0.140 or phase_steps >= 9:
                    if not use_interrupt and obs.gripper_q_sum > EMPTY_GRIP_THRESHOLD:
                        tel.slip_recoveries += 1
                        phase = "APPROACH"
                        phase_steps = 0
                        env.set_action(np.array([obs.ee_pos[0], obs.ee_pos[1], 0.14]), GRIP_OPEN)
                    else:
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
    out["controller"] = variant
    with state_lock:
        out.update(_telemetry_dict(tel))
    return out
