"""RLinf/RUABench-Compatible Heterogeneous Async Dual-System PolicySpec Adapter.

Matches Kimi's `RLinf/RUABench` `PolicySpec` / `zero_policy.py` contract:
  - Exports `SPEC = PolicySpec(kind="vla", name="p0-hetero-async-dual", ...)`
  - Exports `build_async_dual_policy(env_index)` factory returning `VLAAdapter`
  - Implements `RuabenchHeteroAsyncPolicy` with `reset()` and `act(obs)` (plus
    `predict(obs)` for `VLAAdapter`) operating on 20 Hz RGB-D + proprioception.
  - Non-blocking System 1 (< 5 ms P50) runs Kalman lag compensation (A + tau) +
    local ROI tracking at 20 Hz while an async System 2 worker (qwen3-vl-4b
    semantic anchor + qwen4-basalt ~0.14s Visual-to-Text replanner) updates
    target grounding in the background without ever stalling the 20 Hz control loop.

Includes standalone unit test (`python ruabench_async_policy.py --test`) verifying
output shape, finite bounds, and 20 Hz step latency on synthetic RGB-D observations.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_P0_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _P0_DIR not in sys.path:
    sys.path.insert(0, _P0_DIR)

from hetero_backends import (
    HeteroAsyncDualBackend,
    S2GroundingResult,
    S2QueryObservation,
)
import importlib.util
import types

if importlib.util.find_spec("openai") is None and "openai" not in sys.modules:
    # `vlm_perception.py` imports `OpenAI` at module top level, while `hetero_backends.py`
    # uses pure `urllib`. Provide a stub so this policy runs inside `venv-isaac` without pip changes.
    _openai_stub = types.ModuleType("openai")
    _openai_stub.OpenAI = None  # type: ignore[attr-defined]
    sys.modules["openai"] = _openai_stub

if importlib.util.find_spec("mujoco") is None and "mujoco" not in sys.modules:
    # `vlm_perception.py` imports `PublicObservation` from `mjcf_env` (which imports `mujoco`),
    # though `StateRingBuffer` and `TargetKalmanFilter` do not use MuJoCo at runtime.
    _mujoco_stub = types.ModuleType("mujoco")
    sys.modules["mujoco"] = _mujoco_stub

from vlm_perception import StateRingBuffer, RingStateEntry, TargetKalmanFilter

# Import RUABench PolicySpec / VLAAdapter if available (read-only), else provide exact contract shim.
_RUABENCH_SRC = "/data/tangzh/ruabench_src"
if os.path.isdir(_RUABENCH_SRC) and _RUABENCH_SRC not in sys.path:
    sys.path.insert(0, _RUABENCH_SRC)

try:
    from ruabench.runner.evaluation.policy_spec import PolicySpec
    from ruabench.runner.vla_adapter import VLAAdapter

    HAS_RUABENCH = True
except Exception:
    HAS_RUABENCH = False

    @dataclass(frozen=True)
    class PolicySpec:  # type: ignore[no-redef]
        kind: str
        name: str
        entries: Mapping[str, str] = field(default_factory=dict)
        controller_command: Optional[Callable[..., List[str]]] = None
        endpoint_env: Optional[str] = None
        default_endpoint: Optional[str] = None
        probe_path: Optional[str] = "/metadata"
        protocol: Optional[str] = None
        contract_env: Optional[str] = None
        default_contracts: Mapping[str, Any] = field(default_factory=dict)
        load_contract: Optional[Callable[..., Dict[str, Any]]] = None
        control_hz: Optional[int] = 20
        chunk_size: Optional[int] = None
        reports_model_timing: bool = False

    class VLAAdapter:  # type: ignore[no-redef]
        """Minimal compatible fallback when ruabench package is not on PYTHONPATH."""

        def __init__(self, model: Any, *, action_kind: str = "joint_abs", max_chunk_actions: int = 256):
            if action_kind not in {"joint_abs", "joint_delta", "ee_abs"}:
                raise ValueError("Unsupported action_kind")
            self.model = model
            self.action_kind = action_kind
            self.max_chunk_actions = max_chunk_actions

        def __call__(self, request: Dict[str, Any]) -> Dict[str, Any]:
            robots = request["robots"]
            images = {k: np.asarray(v)[..., :3].copy() for k, v in request["frames"].items()}
            obs = {
                "instruction": request["instruction"],
                "task_description": request.get("task_description", request["instruction"]),
                "images": images,
                "robots": robots,
                "state_sim_time_s": request["sim_time_s"],
                "image_sim_time_s": request["captured_sim_time_s"],
                "control_hz": request.get("control_hz", 20),
            }
            if "depth_frames" in request:
                obs["depths"] = {k: np.asarray(v).copy() for k, v in request["depth_frames"].items()}
            if "depth_units" in request:
                obs["depth_units"] = request["depth_units"]
            pred = self.model.predict(obs)
            return {"arms": pred} if isinstance(pred, dict) else {"actions": pred}


PANDA_JOINT_LIMITS_RAD: List[Tuple[float, float]] = [
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
]


class RuabenchHeteroAsyncPolicy:
    """20 Hz RGB-D + proprioception Heterogeneous Async Dual-System policy.

    System 1 (`act(obs)`) never blocks on LLM/VLM calls:
      - Tracks red target centroid in local ROI on RGB + optional Depth Z reading.
      - Updates timestamped StateRingBuffer + TargetKalmanFilter (A + tau lead).
      - Produces smooth bounded joint/gripper action chunks [chunk, D] per arm
        matching `zero_policy.py` and `VLAAdapter` schemas.
    System 2 (background thread):
      - Step-0 semantic anchor via qwen3-vl-4b-instruct (148:8000).
      - Fast ~0.14s replanner via qwen4-basalt (127.0.0.1:18080, Visual-to-Text).
    """

    def __init__(
        self,
        chunk: int = 4,
        control_hz: float = 20.0,
        enable_live_s2: bool = True,
        max_joint_step_rad: float = 0.08,
        joint_limits: Tuple[float, float] = (-3.14159, 3.14159),
        gripper_limits: Tuple[float, float] = (0.0, 0.08),
    ):
        self.chunk = int(chunk)
        self.control_hz = float(control_hz)
        self.enable_live_s2 = bool(enable_live_s2)
        self.max_joint_step_rad = float(max_joint_step_rad)
        self.joint_limits = joint_limits
        self.gripper_limits = gripper_limits

        self.backend = HeteroAsyncDualBackend() if enable_live_s2 else None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._s2_thread: Optional[threading.Thread] = None

        self.ring = StateRingBuffer(maxlen=256)
        self.kf = TargetKalmanFilter()
        self.gen_id = 0
        self.last_interrupt_sim_s = -10.0
        self._latest_qobs: Optional[S2QueryObservation] = None
        self._s2_red_xy: Optional[np.ndarray] = None
        self._s2_red_uv: Optional[Tuple[float, float]] = None
        self._s2_green_uv: Optional[Tuple[float, float]] = None
        self._s2_cap_sim_s: float = 0.0
        self._step_count: int = 0
        self.s2_calls: int = 0
        self.act_latencies_ms: List[float] = []

    def reset(self) -> None:
        """Reset internal filters, ring buffer, generation counter, and async System 2."""
        self.close()
        with self._lock:
            self.ring = StateRingBuffer(maxlen=256)
            self.kf = TargetKalmanFilter()
            self.gen_id += 1
            self.last_interrupt_sim_s = -10.0
            self._latest_qobs = None
            self._s2_red_xy = None
            self._s2_red_uv = None
            self._s2_green_uv = None
            self._s2_cap_sim_s = 0.0
            self._step_count = 0
            self.s2_calls = 0
            self.act_latencies_ms.clear()
            if self.backend is not None:
                self.backend.reset()

        if self.enable_live_s2:
            self._stop_event.clear()
            self._s2_thread = threading.Thread(target=self._s2_worker, daemon=True)
            self._s2_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._s2_thread is not None:
            self._s2_thread.join(timeout=1.5)
            self._s2_thread = None

    def _s2_worker(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.05)
            self._wake_event.clear()
            if self._stop_event.is_set() or self.backend is None:
                break
            with self._lock:
                qobs = self._latest_qobs
                gen = self.gen_id
            if qobs is None:
                continue
            res: S2GroundingResult = self.backend.query(qobs, generation_id=gen)
            with self._lock:
                self.s2_calls += 1
                if res.generation_id != self.gen_id:
                    continue
                if res.ok and res.red_xy is not None:
                    self._s2_red_xy = res.red_xy.copy()
                    self._s2_red_uv = res.red_uv
                    self._s2_cap_sim_s = res.captured_sim_time_s
                    self.kf.update(res.red_xy, res.captured_sim_time_s, r_std=0.012)
                if res.green_uv is not None:
                    self._s2_green_uv = res.green_uv

    @staticmethod
    def _select_primary_camera(obs: Dict[str, Any]) -> Tuple[str, np.ndarray, Optional[np.ndarray]]:
        images = obs.get("images") or obs.get("frames") or {}
        depths = obs.get("depths") or obs.get("depth_frames") or {}
        if not images:
            raise ValueError("Observation must contain non-empty 'images' (or 'frames')")
        for preferred in ("top", "head", "front", "overhead", "rgb", "cam_high"):
            for k in images:
                if preferred in k.lower():
                    rgb = np.asarray(images[k])[..., :3]
                    dep = np.asarray(depths[k]) if k in depths else None
                    return k, rgb, dep
        k0 = next(iter(images))
        rgb = np.asarray(images[k0])[..., :3]
        dep = np.asarray(depths[k0]) if k0 in depths else None
        return k0, rgb, dep

    @staticmethod
    def _fast_rgb_depth_centroid(
        rgb: np.ndarray,
        depth: Optional[np.ndarray],
        depth_units: str = "m",
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        """Fast (< 2 ms) System 1 visual centroid + median depth extraction."""
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int16)
        red_score = arr[:, :, 0] - np.maximum(arr[:, :, 1], arr[:, :, 2])
        mask = (arr[:, :, 0] > 130) & (red_score > 45)
        if int(np.sum(mask)) < 6:
            return None, 0.85
        ys, xs = np.nonzero(mask)
        u_norm = float(xs.mean()) * 1000.0 / w
        v_norm = float(ys.mean()) * 1000.0 / h
        z_cam = 0.85
        if depth is not None:
            dep2d = depth[..., 0] if depth.ndim == 3 else depth
            vals = dep2d[ys, xs].astype(np.float64)
            vals = vals[np.isfinite(vals) & (vals > 0.0)]
            if len(vals) > 0:
                med = float(np.median(vals))
                if depth_units.lower() == "mm" or med > 20.0:
                    med *= 0.001
                z_cam = float(np.clip(med, 0.15, 3.0))
        return (u_norm, v_norm), z_cam

    def act(self, observation: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Compute [chunk, D] actions per arm in < 5 ms (non-blocking 20 Hz System 1)."""
        t0 = time.perf_counter()
        if self._s2_thread is None and self.enable_live_s2:
            self._stop_event.clear()
            self._s2_thread = threading.Thread(target=self._s2_worker, daemon=True)
            self._s2_thread.start()

        _, rgb, depth = self._select_primary_camera(observation)
        h, w, _ = rgb.shape
        sim_t = float(observation.get("state_sim_time_s", self._step_count / self.control_hz))
        img_t = float(observation.get("image_sim_time_s", sim_t))
        depth_units = str(observation.get("depth_units", "m"))
        instr = str(observation.get("instruction", observation.get("task_description", "")))

        # Camera intrinsics/extrinsics from observation metadata or calibrated tabletop default
        cam_meta = observation.get("camera_meta") or {}
        cam_pos = np.asarray(cam_meta.get("cam_pos", [0.02, 0.0, 0.90]), dtype=np.float64)
        cam_mat = np.asarray(cam_meta.get("cam_mat", np.eye(3)), dtype=np.float64).reshape(3, 3)
        cam_f = float(cam_meta.get("cam_f", 0.5 * h / math.tan(math.radians(46.0) * 0.5)))

        uv_fast, z_depth = self._fast_rgb_depth_centroid(rgb, depth, depth_units=depth_units)

        # Back-project 2D + Depth into local planar XY for Kalman filter
        meas_xy: Optional[np.ndarray] = None
        if uv_fast is not None:
            u_px = uv_fast[0] / 1000.0 * w
            v_px = uv_fast[1] / 1000.0 * h
            x_cam = (u_px - w * 0.5) / cam_f * z_depth
            y_cam = -(v_px - h * 0.5) / cam_f * z_depth
            meas_xy = np.array([float(np.clip(x_cam, -0.5, 0.5)), float(np.clip(y_cam, -0.5, 0.5))], dtype=np.float64)

        with self._lock:
            self._step_count += 1
            innov_m = 0.0
            if meas_xy is not None:
                innov_m = self.kf.update(meas_xy, img_t, r_std=0.008)
            pred_xy = self.kf.extrapolate(0.20) if self.kf.initialized else np.zeros(2, dtype=np.float64)

            # Update timestamped ring buffer and check 0.60s cooldown interrupt gate
            robots = observation["robots"]
            first_arm = next(iter(robots.values()))
            ee_pos = np.asarray(
                first_arm.get("state", {}).get("ee_pos", [0.0, 0.0, 0.20]), dtype=np.float64
            )[:3]
            self.ring.push(RingStateEntry(
                sim_time_s=sim_t,
                wall_time_s=time.perf_counter(),
                ee_pos=ee_pos,
                gripper_q_sum=float(first_arm.get("state", {}).get("finger_gap", 0.04)),
                target_xy_est=pred_xy.copy(),
            ))

            if self.enable_live_s2:
                is_anchor = self._s2_red_xy is None
                if innov_m > 0.05 and (sim_t - self.last_interrupt_sim_s) >= 0.60:
                    self.last_interrupt_sim_s = sim_t
                    self.gen_id += 1
                    self.kf.reset_velocity_cov()
                self._latest_qobs = S2QueryObservation(
                    rgb=rgb.copy(),
                    cam_pos=cam_pos,
                    cam_mat=cam_mat,
                    cam_f=cam_f,
                    img_w=w,
                    img_h=h,
                    sim_time_s=img_t,
                    wall_time_s=time.perf_counter(),
                    ee_pos=ee_pos,
                    grasped=False,
                    instruction=instr,
                    is_anchor=is_anchor,
                    prev_red_uv=self._s2_red_uv or uv_fast,
                    prev_green_uv=self._s2_green_uv,
                    vel_uv_per_s=(float(self.kf.x[2]) * 1000.0, -float(self.kf.x[3]) * 1000.0),
                )
                self._wake_event.set()

        # Convert extrapolated target direction into smooth bounded joint-space chunk
        rows: Dict[str, np.ndarray] = {}
        j_lo_scalar, j_hi_scalar = self.joint_limits
        g_lo, g_hi = self.gripper_limits
        for arm_id, robot in observation["robots"].items():
            state = robot.get("state", {})
            positions = np.asarray([float(v) for v in robot["positions"]], dtype=np.float64)
            n_arm = len(positions)
            hands = tuple(state.get("hand_joint_names", ()))

            # Use exact per-joint limits when Franka Panda (7-DoF) or provided in metadata
            spec_limits = (observation.get("action_spec") or {}).get("joint_limits_rad")
            if spec_limits is not None and len(spec_limits) == n_arm:
                lo_arr = np.asarray([float(x[0]) for x in spec_limits], dtype=np.float64)
                hi_arr = np.asarray([float(x[1]) for x in spec_limits], dtype=np.float64)
            elif n_arm == 7:
                lo_arr = np.asarray([x[0] for x in PANDA_JOINT_LIMITS_RAD], dtype=np.float64)
                hi_arr = np.asarray([x[1] for x in PANDA_JOINT_LIMITS_RAD], dtype=np.float64)
            else:
                lo_arr = np.full(n_arm, j_lo_scalar, dtype=np.float64)
                hi_arr = np.full(n_arm, j_hi_scalar, dtype=np.float64)

            # Smooth proportional nudge on first 2 joints toward extrapolated target offset
            delta_arm = np.zeros(n_arm, dtype=np.float64)
            if n_arm >= 1:
                delta_arm[0] = float(np.clip(pred_xy[1] * 0.25, -self.max_joint_step_rad, self.max_joint_step_rad))
            if n_arm >= 2:
                delta_arm[1] = float(np.clip(pred_xy[0] * 0.20, -self.max_joint_step_rad, self.max_joint_step_rad))

            chunk_rows = []
            for k in range(1, self.chunk + 1):
                frac = k / self.chunk
                q_cmd = np.clip(positions + frac * delta_arm, lo_arr, hi_arr)
                if hands:
                    hand_pos = np.clip(
                        np.asarray([float(v) for v in state["hand_joint_pos"]], dtype=np.float64),
                        j_lo_scalar,
                        j_hi_scalar,
                    )
                    row = np.concatenate([q_cmd, hand_pos])
                else:
                    fg = float(np.clip(state.get("finger_gap", 0.04), g_lo, g_hi))
                    row = np.concatenate([q_cmd, np.array([fg], dtype=np.float64)])
                chunk_rows.append(row)
            rows[arm_id] = np.asarray(chunk_rows, dtype=np.float64)

        self.act_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return rows

    def predict(self, observation: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """VLAAdapter entry point delegating to `act(observation)`."""
        return self.act(observation)


def build_async_dual_policy(env_index: int = 0, enable_live_s2: bool = True) -> VLAAdapter:
    """Factory matching `PolicySpec` entry `ruabench_async_policy:build_async_dual_policy`."""
    del env_index
    return VLAAdapter(
        RuabenchHeteroAsyncPolicy(chunk=4, control_hz=20.0, enable_live_s2=enable_live_s2),
        action_kind="joint_abs",
        max_chunk_actions=256,
    )


SPEC = PolicySpec(
    kind="vla",
    name="p0-hetero-async-dual",
    entries={"default": "ruabench_async_policy:build_async_dual_policy"},
    control_hz=20,
    chunk_size=4,
    reports_model_timing=True,
)


def run_unit_test(live_s2: bool = False) -> Dict[str, Any]:
    """Standalone unit test verifying output shape, bounds, and 20 Hz latency on synthetic RGB-D."""
    assert SPEC.kind == "vla"
    assert SPEC.control_hz == 20
    assert "default" in SPEC.entries

    policy = RuabenchHeteroAsyncPolicy(chunk=4, control_hz=20.0, enable_live_s2=live_s2)
    adapter = VLAAdapter(policy, action_kind="joint_abs", max_chunk_actions=256)
    policy.reset()

    rng = np.random.default_rng(7)
    n_steps = 40
    joint_names = [f"panda_joint{i}" for i in range(1, 8)]
    latencies_ms: List[float] = []

    try:
        for i in range(n_steps):
            sim_t = i * 0.05
            # Synthetic 20 Hz 480x360 RGB-D with a moving red block
            rgb = np.full((360, 480, 3), 215, dtype=np.uint8)
            cx = int(180 + 80 * math.sin(1.4 * sim_t))
            cy = int(180 + 50 * math.cos(1.1 * sim_t))
            rgb[cy - 14 : cy + 14, cx - 14 : cx + 14] = [235, 30, 30]
            depth = np.full((360, 480), 0.88, dtype=np.float32)
            depth[cy - 14 : cy + 14, cx - 14 : cx + 14] = 0.82

            q_cur = rng.uniform(-0.4, 0.4, size=7).tolist()
            obs = {
                "instruction": "Pick the moving red block from the conveyor and place it in the green basket.",
                "images": {"top_cam": rgb},
                "depths": {"top_cam": depth},
                "depth_units": "m",
                "state_sim_time_s": sim_t,
                "image_sim_time_s": sim_t,
                "control_hz": 20,
                "robots": {
                    "arm_0": {
                        "joint_names": joint_names,
                        "positions": q_cur,
                        "state": {
                            "finger_gap": 0.04,
                            "ee_pos": [0.0, 0.0, 0.22],
                        },
                    }
                },
            }

            t0 = time.perf_counter()
            out = policy.act(obs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            assert "arm_0" in out
            arr = out["arm_0"]
            assert arr.shape == (4, 8), f"Expected (4, 8), got {arr.shape}"
            assert np.isfinite(arr).all(), "Non-finite output detected"
            assert np.all((arr[:, :7] >= -3.1416) & (arr[:, :7] <= 3.1416)), "Joint out of bounds"
            assert np.all((arr[:, 7] >= 0.0) & (arr[:, 7] <= 0.085)), "Gripper out of bounds"

            # Also verify VLAAdapter request/response wrapper on step 0 and last step
            if i in (0, n_steps - 1):
                req = {
                    "instruction": obs["instruction"],
                    "frames": obs["images"],
                    "depth_frames": obs["depths"],
                    "depth_units": "m",
                    "robots": obs["robots"],
                    "sim_time_s": sim_t,
                    "captured_sim_time_s": sim_t,
                    "control_hz": 20,
                }
                wrapped = adapter(req)
                assert "arms" in wrapped and "arm_0" in wrapped["arms"]

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        max_ms = float(np.max(latencies_ms))
        assert p95 < 50.0, f"Exceeded 20 Hz (50 ms) budget: p95={p95:.2f} ms"
        summary = {
            "passed": True,
            "has_ruabench_pkg": HAS_RUABENCH,
            "steps_tested": n_steps,
            "output_shape": [4, 8],
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "max_ms": round(max_ms, 3),
            "live_s2_enabled": live_s2,
            "s2_calls_completed": policy.s2_calls,
        }
        return summary
    finally:
        policy.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Run synthetic 20 Hz RGB-D unit test")
    ap.add_argument("--live-s2", action="store_true", help="Also exercise live S2 threads during unit test")
    args = ap.parse_args()
    res = run_unit_test(live_s2=args.live_s2)
    print(res)
