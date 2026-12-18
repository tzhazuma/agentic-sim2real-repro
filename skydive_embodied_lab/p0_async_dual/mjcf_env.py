"""Real-Time Unpaused 3D Dynamic Manipulation MuJoCo Benchmark Environment.

Implements a 200 Hz physics (dt=0.005 s) / 20 Hz control & rendering (50 ms)
tabletop manipulation environment with non-periodic conveyor and chirped
Lissajous trajectories, supporting `offline`, `0.25x`, and `1.0x` real-time
clock coupling and computing RUABench-compatible SR, Score (0-100), and
AT-Score ([0, 1] and 0-100).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np


TABLETOP_MJCF = r"""
<mujoco model="tabletop_dynamic_p0">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" noslip_iterations="3"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <default>
    <joint damping="1.8" armature="0.15"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.94 0.96" rgb2="0.86 0.88 0.90" width="256" height="256"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" specular="0.05" shininess="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.0 0.0 2.0" dir="0 0 -1" diffuse="0.95 0.95 0.95" specular="0.1 0.1 0.1"/>
    <light pos="0.4 -0.4 1.3" dir="-0.25 0.25 -1" diffuse="0.30 0.30 0.30"/>
    <camera name="top_cam" pos="0.02 0.0 0.90" quat="1 0 0 0" fovy="46"/>
    <camera name="iso_cam" pos="0.58 -0.48 0.65" xyaxes="0.64 0.76 0.0 -0.38 0.32 0.86" fovy="45"/>

    <!-- Table surface at z = 0 -->
    <geom name="table" type="box" pos="0.02 0.0 -0.025" size="0.48 0.42 0.025"
          material="table_mat" friction="0.25 0.005 0.0001"/>

    <!-- 4-DoF + Parallel Gripper Tabletop Arm (FIRST in worldbody) -->
    <body name="arm_base" pos="-0.36 0.0 0.0">
      <geom name="pedestal" type="cylinder" pos="0 0 0.16" size="0.040 0.16"
            rgba="0.24 0.26 0.30 1" contype="0" conaffinity="0"/>
      <body name="shoulder_yaw_link" pos="0 0 0.33" gravcomp="1">
        <joint name="j_yaw" type="hinge" axis="0 0 1" range="-2.6 2.6"/>
        <geom type="cylinder" size="0.034 0.026" mass="0.3" rgba="0.35 0.38 0.42 1" contype="0" conaffinity="0"/>
        <body name="upper_arm" pos="0 0 0.0" gravcomp="1">
          <joint name="j_shoulder" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
          <geom type="capsule" fromto="0 0 0 0.38 0 0" size="0.018" mass="0.3" rgba="0.45 0.48 0.52 1" contype="0" conaffinity="0"/>
          <body name="forearm" pos="0.38 0 0" gravcomp="1">
            <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
            <geom type="capsule" fromto="0 0 0 0.34 0 0" size="0.015" mass="0.25" rgba="0.55 0.58 0.62 1" contype="0" conaffinity="0"/>
            <body name="wrist" pos="0.34 0 0" gravcomp="1">
              <joint name="j_wrist" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
              <geom type="cylinder" pos="0 0 -0.025" size="0.016 0.025" mass="0.15" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0"/>
              <geom name="palm" type="box" pos="0 0 -0.055" size="0.015 0.044 0.006" mass="0.08" rgba="0.20 0.20 0.24 1" contype="0" conaffinity="0"/>
              <site name="ee_site" pos="0 0 -0.100" size="0.005" rgba="1 1 0 1"/>
              <body name="finger_l" pos="0 0.042 -0.090" gravcomp="1">
                <joint name="j_finger_l" type="slide" axis="0 -1 0" range="0.0 0.034" damping="1.5" armature="0.05"/>
                <geom name="finger_l_geom" type="box" size="0.016 0.005 0.024" mass="0.03"
                      rgba="0.14 0.14 0.18 1" friction="2.5 0.05 0.005" condim="4"
                      solref="0.004 1" solimp="0.95 0.99 0.001"/>
              </body>
              <body name="finger_r" pos="0 -0.042 -0.090" gravcomp="1">
                <joint name="j_finger_r" type="slide" axis="0 1 0" range="0.0 0.034" damping="1.5" armature="0.05"/>
                <geom name="finger_r_geom" type="box" size="0.016 0.005 0.024" mass="0.03"
                      rgba="0.14 0.14 0.18 1" friction="2.5 0.05 0.005" condim="4"
                      solref="0.004 1" solimp="0.95 0.99 0.001"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Green Goal Bin -->
    <body name="goal_bin" pos="0.22 -0.20 0.002">
      <geom name="bin_pad" type="box" size="0.090 0.090 0.002" rgba="0.10 0.78 0.22 1" contype="0" conaffinity="0"/>
      <geom name="bin_wall_n" type="box" pos="0 0.093 0.010" size="0.097 0.004 0.010" rgba="0.08 0.58 0.18 1"/>
      <geom name="bin_wall_s" type="box" pos="0 -0.093 0.010" size="0.097 0.004 0.010" rgba="0.08 0.58 0.18 1"/>
      <geom name="bin_wall_e" type="box" pos="0.093 0 0.010" size="0.004 0.093 0.010" rgba="0.08 0.58 0.18 1"/>
      <geom name="bin_wall_w" type="box" pos="-0.093 0 0.010" size="0.004 0.093 0.010" rgba="0.08 0.58 0.18 1"/>
    </body>

    <!-- Red Target Block -->
    <body name="target" pos="0.02 0.10 0.025">
      <freejoint name="target_free"/>
      <geom name="target_geom" type="box" size="0.022 0.022 0.025" mass="0.04"
            rgba="0.95 0.10 0.10 1" friction="2.2 0.05 0.005" condim="4"
            solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </body>

    <!-- Blue Distractor Block -->
    <body name="distractor" pos="-0.08 -0.15 0.025">
      <freejoint name="distractor_free"/>
      <geom name="distractor_geom" type="box" size="0.022 0.022 0.025" mass="0.04"
            rgba="0.10 0.30 0.95 1" friction="1.0 0.02 0.005"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a_yaw" joint="j_yaw" kp="180" kv="24" ctrlrange="-2.6 2.6"/>
    <position name="a_shoulder" joint="j_shoulder" kp="220" kv="28" ctrlrange="-2.2 2.2"/>
    <position name="a_elbow" joint="j_elbow" kp="180" kv="24" ctrlrange="-2.6 2.6"/>
    <position name="a_wrist" joint="j_wrist" kp="140" kv="20" ctrlrange="-2.6 2.6"/>
    <position name="a_finger_l" joint="j_finger_l" kp="150" kv="12" ctrlrange="0.0 0.034"/>
    <position name="a_finger_r" joint="j_finger_r" kp="150" kv="12" ctrlrange="0.0 0.034"/>
  </actuator>
</mujoco>
"""

TIMING_MODES: Dict[str, Optional[float]] = {
    "offline": None,
    "0.25x": 0.25,
    "1.0x": 1.0,
}

TASK_INSTRUCTIONS: Dict[str, str] = {
    "conveyor_intercept": (
        "Intercept the moving RED block on the curved conveyor, grasp it, "
        "and place it inside the GREEN square bin while ignoring the blue distractor."
    ),
    "lissajous_chirp_place": (
        "Track and grasp the RED block moving on a non-periodic chirped Lissajous path "
        "(with possible mid-episode disturbance), and place it inside the GREEN square bin."
    ),
}


def analytical_ik(target_ee_pos: np.ndarray) -> np.ndarray:
    """Closed-form 4-DoF IK keeping the parallel gripper pointing vertically down."""
    base_x, base_y, shoulder_z = -0.36, 0.0, 0.33
    l1, l2, ee_drop = 0.38, 0.34, 0.100

    dx = float(target_ee_pos[0]) - base_x
    dy = float(target_ee_pos[1]) - base_y
    yaw = math.atan2(dy, dx)
    r = math.hypot(dx, dy)
    zw = (float(target_ee_pos[2]) + ee_drop) - shoulder_z

    # Clamp smoothly inside reachable annulus
    d = math.hypot(r, zw)
    max_reach = (l1 + l2) * 0.97
    min_reach = abs(l1 - l2) + 0.04
    if d > max_reach and d > 1e-6:
        scale = max_reach / d
        r *= scale
        zw *= scale
    elif d < min_reach and d > 1e-6:
        scale = min_reach / d
        r *= scale
        zw *= scale

    d2 = r * r + zw * zw
    cos_q2 = float(np.clip((d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.995, 0.995))
    q2 = math.acos(cos_q2)
    q1 = math.atan2(-zw, r) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    q3 = -(q1 + q2)
    return np.array([
        np.clip(yaw, -2.55, 2.55),
        np.clip(q1, -2.15, 2.15),
        np.clip(q2, -2.55, 2.55),
        np.clip(q3, -2.55, 2.55),
    ], dtype=np.float64)


@dataclass
class PublicObservation:
    """Strictly deployable robot observation (zero ground-truth object state)."""

    rgb_top: np.ndarray
    cam_pos: np.ndarray
    cam_mat: np.ndarray
    cam_f: float
    img_w: int
    img_h: int
    sim_time_s: float
    captured_sim_time_s: float
    wall_time_s: float
    ee_pos: np.ndarray
    qpos_arm: np.ndarray
    gripper_q_sum: float
    instruction: str


@dataclass
class TrajectoryConfig:
    task: str
    seed: int
    bin_pos: np.ndarray = field(default_factory=lambda: np.array([0.22, -0.20, 0.002]))
    perturb_time_s: float = 2.4
    perturb_dx: float = 0.0
    perturb_dy: float = 0.0


def build_trajectory_fn(task: str, seed: int, speed_mult: float = 1.0) -> Tuple[Callable[[float], np.ndarray], Callable[[float], np.ndarray], TrajectoryConfig]:
    """Return deterministic non-periodic target_xy(t), distractor_xy(t), and config."""
    rng = np.random.default_rng(seed)
    cfg = TrajectoryConfig(task=task, seed=seed)

    if task == "conveyor_intercept":
        x0 = float(rng.uniform(-0.10, -0.02))
        y0 = float(rng.uniform(0.10, 0.17))
        vx = float(rng.uniform(0.032, 0.044)) * speed_mult
        vy = float(rng.uniform(-0.022, -0.012)) * speed_mult
        ax = float(rng.uniform(0.018, 0.028)) * min(speed_mult, 1.8)
        ay = float(rng.uniform(0.022, 0.032)) * min(speed_mult, 1.8)
        w1 = 0.85 * math.sqrt(speed_mult)
        w2 = w1 * math.sqrt(2.0)  # Irrational ratio -> strictly non-periodic
        chirp = 0.06 * speed_mult
        phi = float(rng.uniform(0.0, 2.0 * math.pi))

        def target_xy(t: float) -> np.ndarray:
            # Smoothly advance along curved speed-modulated conveyor inside workspace
            x = x0 + vx * min(t, 8.0) + ax * math.sin(w1 * t + chirp * t * t + phi)
            y = y0 + vy * min(t, 8.0) + ay * math.cos(w2 * t + 0.5 * phi)
            return np.array([np.clip(x, -0.18, 0.24), np.clip(y, -0.05, 0.26)], dtype=np.float64)

        def distractor_xy(t: float) -> np.ndarray:
            dx = -0.08 + 0.06 * math.sin(0.65 * t + 0.3)
            dy = -0.15 + 0.04 * math.cos(0.65 * math.sqrt(2.0) * t)
            return np.array([dx, dy], dtype=np.float64)

    elif task == "lissajous_chirp_place":
        xc = float(rng.uniform(-0.01, 0.05))
        yc = float(rng.uniform(0.05, 0.10))
        ax = float(rng.uniform(0.08, 0.11)) * min(speed_mult, 1.5)
        ay = float(rng.uniform(0.07, 0.10)) * min(speed_mult, 1.5)
        w1 = 0.90 * speed_mult
        w2 = w1 * math.sqrt(2.0)  # Non-periodic irrational frequency ratio
        c1, c2 = 0.08 * speed_mult, 0.06 * speed_mult
        px = float(rng.uniform(0.0, 2.0 * math.pi))
        py = float(rng.uniform(0.0, 2.0 * math.pi))
        cfg.perturb_time_s = float(rng.uniform(2.1, 2.7))
        cfg.perturb_dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.055, 0.075))
        cfg.perturb_dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.045, 0.065))

        def target_xy(t: float) -> np.ndarray:
            # Smooth step perturbation after perturb_time_s (0.2 s ramp)
            alpha = float(np.clip((t - cfg.perturb_time_s) / 0.20, 0.0, 1.0))
            x = xc + ax * math.sin(w1 * t + c1 * t * t + px) + alpha * cfg.perturb_dx
            y = yc + ay * math.sin(w2 * t + c2 * t * t + py) + alpha * cfg.perturb_dy
            return np.array([np.clip(x, -0.18, 0.24), np.clip(y, -0.06, 0.26)], dtype=np.float64)

        def distractor_xy(t: float) -> np.ndarray:
            dx = -0.10 + 0.05 * math.cos(0.7 * t + px)
            dy = -0.14 + 0.04 * math.sin(0.7 * math.sqrt(2.0) * t)
            return np.array([dx, dy], dtype=np.float64)
    else:
        raise ValueError(f"Unknown task: {task}")

    return target_xy, distractor_xy, cfg


def compute_at_score(
    progress_samples: List[Tuple[float, float]],
    horizon_wall_s: float,
) -> Tuple[float, float]:
    """Compute RUABench AT-Score by integrating non-decreasing progress h(t) in [0, 100].

    Returns:
        (at_score_01, at_score_100)
    """
    if horizon_wall_s <= 0.0 or not progress_samples:
        return 0.0, 0.0

    # Enforce monotonic non-decreasing envelope h(t)
    sorted_pts = sorted(progress_samples, key=lambda x: x[0])
    area = 0.0
    prev_t = 0.0
    prev_h = 0.0
    for t_wall, h_raw in sorted_pts:
        t_clamped = min(max(0.0, t_wall), horizon_wall_s)
        h_mono = max(prev_h, min(100.0, float(h_raw)))
        if t_clamped > prev_t:
            area += prev_h * (t_clamped - prev_t)
            prev_t = t_clamped
        prev_h = h_mono
        if t_clamped >= horizon_wall_s:
            break
    if prev_t < horizon_wall_s:
        area += prev_h * (horizon_wall_s - prev_t)

    at_01 = float(np.clip(area / (100.0 * horizon_wall_s), 0.0, 1.0))
    return at_01, 100.0 * at_01


class DynamicTabletopEnv:
    """Thread-safe 200 Hz MuJoCo environment with 20 Hz stepping and dual-clock pacing."""

    PHYSICS_DT = 0.005  # 200 Hz
    CONTROL_DT = 0.050  # 20 Hz
    SUBSTEPS = 10

    def __init__(
        self,
        task: str = "conveyor_intercept",
        seed: int = 0,
        timing_mode: str = "1.0x",
        episode_budget_s: float = 10.0,
        img_w: int = 400,
        img_h: int = 300,
        speed_mult: float = 1.0,
    ):
        if timing_mode not in TIMING_MODES:
            raise ValueError(f"Unsupported timing_mode: {timing_mode}")
        self.task = task
        self.seed = seed
        self.timing_mode = timing_mode
        self.speed_factor = TIMING_MODES[timing_mode]  # None for offline
        self.episode_budget_s = episode_budget_s
        self.img_w = img_w
        self.img_h = img_h
        self.speed_mult = speed_mult

        self.model = mujoco.MjModel.from_xml_string(TABLETOP_MJCF)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=img_h, width=img_w)

        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.tgt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.dist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "distractor")
        self.bin_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_bin")
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam")

        arm_names = ["j_yaw", "j_shoulder", "j_elbow", "j_wrist"]
        self.arm_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_names]
        self.arm_qidx = [int(self.model.jnt_qposadr[j]) for j in self.arm_jids]
        self.finger_qidx = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in ["j_finger_l", "j_finger_r"]
        ]
        self.tgt_qidx = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_free")])
        self.tgt_vidx = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_free")])
        self.dist_qidx = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "distractor_free")])
        self.dist_vidx = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "distractor_free")])

        fovy = float(self.model.cam_fovy[self.cam_id])
        self.cam_f = 0.5 * self.img_h / math.tan(math.radians(fovy) / 2.0)

        self.target_xy_fn, self.distractor_xy_fn, self.cfg = build_trajectory_fn(task, seed, speed_mult=speed_mult)
        self._lock = threading.Lock()
        self._desired_ee_pos = np.array([-0.14, 0.25, 0.22], dtype=np.float64)
        self._desired_grip = 0.0  # 0.0=open, 0.024=closed
        self._wall_start = time.perf_counter()
        self._last_obs: Optional[PublicObservation] = None

        # Evaluator milestone tracking
        self.best_score: float = 0.0
        self.settled_steps: int = 0
        self.done: bool = False
        self.success: bool = False
        self.progress_samples: List[Tuple[float, float]] = [(0.0, 0.0)]
        self.step_compute_ms: List[float] = []
        self._target_drop_offset = np.zeros(2, dtype=np.float64)
        self._was_lifted = False

        self.reset()

    def reset(self) -> PublicObservation:
        mujoco.mj_resetData(self.model, self.data)
        self._desired_ee_pos = np.array([-0.14, 0.25, 0.22], dtype=np.float64)
        self._desired_grip = 0.0
        q_init = analytical_ik(self._desired_ee_pos)
        self.data.qpos[self.arm_qidx] = q_init
        self.data.ctrl[:4] = q_init
        self.data.ctrl[4:6] = 0.0

        xy0 = self.target_xy_fn(0.0)
        self.data.qpos[self.tgt_qidx:self.tgt_qidx + 3] = [xy0[0], xy0[1], 0.025]
        self.data.qpos[self.tgt_qidx + 3:self.tgt_qidx + 7] = [1, 0, 0, 0]

        dxy0 = self.distractor_xy_fn(0.0)
        self.data.qpos[self.dist_qidx:self.dist_qidx + 3] = [dxy0[0], dxy0[1], 0.025]
        self.data.qpos[self.dist_qidx + 3:self.dist_qidx + 7] = [1, 0, 0, 0]

        mujoco.mj_forward(self.model, self.data)
        self._wall_start = time.perf_counter()
        self.best_score = 0.0
        self.settled_steps = 0
        self.done = False
        self.success = False
        self.progress_samples = [(0.0, 0.0)]
        self.step_compute_ms = []
        self._target_drop_offset = np.zeros(2, dtype=np.float64)
        self._was_lifted = False

        self._last_obs = self._render_obs_locked()
        return self._last_obs

    def set_action(self, ee_pos: np.ndarray, grip_close: float) -> None:
        """Set 20 Hz System 1 Cartesian EE target + gripper target (0=open, 0.030=closed)."""
        with self._lock:
            self._desired_ee_pos = np.array([
                np.clip(float(ee_pos[0]), -0.22, 0.30),
                np.clip(float(ee_pos[1]), -0.28, 0.28),
                np.clip(float(ee_pos[2]), 0.022, 0.26),
            ], dtype=np.float64)
            self._desired_grip = float(np.clip(grip_close, 0.0, 0.032))

    def close(self) -> None:
        """Cleanly release EGL renderer resources on the owning thread."""
        with self._lock:
            if self.renderer is not None:
                try:
                    self.renderer.close()
                except Exception:
                    pass
                self.renderer = None

    def _apply_surface_conveyor(self, t_sim: float) -> None:
        """Drive blocks along tabletop trajectories ONLY while resting ungrasped on table."""
        tgt_pos = self.data.qpos[self.tgt_qidx:self.tgt_qidx + 3]
        ee_pos = self.data.site_xpos[self.ee_id]
        finger_sum = float(np.sum(self.data.qpos[self.finger_qidx]))

        # Detect if target is held or inside bin
        dist_bin = float(np.linalg.norm(tgt_pos[:2] - self.cfg.bin_pos[:2]))
        grasped_near = (np.linalg.norm(tgt_pos - ee_pos) < 0.045) and (finger_sum > 0.010)
        if tgt_pos[2] > 0.055:
            self._was_lifted = True

        # If target rests on table outside bin and is not pinched, slide along conveyor
        if tgt_pos[2] < 0.042 and not grasped_near and dist_bin > 0.085:
            ref = self.target_xy_fn(t_sim)
            if self._was_lifted:
                # Dropped outside bin: track relative to drop point
                self._target_drop_offset = tgt_pos[:2] - ref
                self._was_lifted = False
            desired_xy = np.clip(ref + self._target_drop_offset, [-0.20, -0.10], [0.26, 0.27])
            dt_small = 0.05
            vx_cmd = (desired_xy[0] - tgt_pos[0]) / dt_small
            vy_cmd = (desired_xy[1] - tgt_pos[1]) / dt_small
            self.data.qvel[self.tgt_vidx] = np.clip(vx_cmd, -0.35, 0.35)
            self.data.qvel[self.tgt_vidx + 1] = np.clip(vy_cmd, -0.35, 0.35)
            self.data.qvel[self.tgt_vidx + 3:self.tgt_vidx + 6] = 0.0

        # Distractor moves smoothly along its separate lane
        d_pos = self.data.qpos[self.dist_qidx:self.dist_qidx + 3]
        if d_pos[2] < 0.042:
            d_ref = self.distractor_xy_fn(t_sim)
            self.data.qvel[self.dist_vidx] = np.clip((d_ref[0] - d_pos[0]) / 0.05, -0.25, 0.25)
            self.data.qvel[self.dist_vidx + 1] = np.clip((d_ref[1] - d_pos[1]) / 0.05, -0.25, 0.25)

    def _update_evaluator_metrics_locked(self) -> None:
        tgt_pos = self.data.qpos[self.tgt_qidx:self.tgt_qidx + 3]
        ee_pos = self.data.site_xpos[self.ee_id]
        finger_sum = float(np.sum(self.data.qpos[self.finger_qidx]))
        dist_ee = float(np.linalg.norm(tgt_pos - ee_pos))
        dist_bin = float(np.linalg.norm(tgt_pos[:2] - self.cfg.bin_pos[:2]))

        score = 0.0
        if dist_ee < 0.075:
            score = max(score, 20.0)
        if tgt_pos[2] > 0.070 and dist_ee < 0.065:
            score = max(score, 45.0)
        if tgt_pos[2] > 0.070 and dist_bin < 0.115:
            score = max(score, 70.0)
        if dist_bin < 0.090 and tgt_pos[2] < 0.052 and finger_sum < 0.015:
            self.settled_steps += 1
            if self.settled_steps >= 2:
                score = 100.0
                self.success = True
                self.done = True
        else:
            self.settled_steps = 0

        if score > self.best_score:
            self.best_score = score

        wall_now = time.perf_counter() - self._wall_start
        self.progress_samples.append((wall_now, self.best_score))

        if self.data.time >= self.episode_budget_s - 1e-6:
            self.done = True

    def _render_obs_locked(self) -> PublicObservation:
        self.renderer.update_scene(self.data, camera="top_cam")
        rgb = self.renderer.render().copy()
        sim_t = float(self.data.time)
        wall_t = time.perf_counter() - self._wall_start
        return PublicObservation(
            rgb_top=rgb,
            cam_pos=self.data.cam_xpos[self.cam_id].copy(),
            cam_mat=self.data.cam_xmat[self.cam_id].reshape(3, 3).copy(),
            cam_f=self.cam_f,
            img_w=self.img_w,
            img_h=self.img_h,
            sim_time_s=sim_t,
            captured_sim_time_s=sim_t,
            wall_time_s=wall_t,
            ee_pos=self.data.site_xpos[self.ee_id].copy(),
            qpos_arm=self.data.qpos[self.arm_qidx].copy(),
            gripper_q_sum=float(np.sum(self.data.qpos[self.finger_qidx])),
            instruction=TASK_INSTRUCTIONS[self.task],
        )

    def step_control(self) -> PublicObservation:
        """Advance exactly one 20 Hz control step (10 x 5 ms = 50 ms physics) + render."""
        t0 = time.perf_counter()
        with self._lock:
            if not self.done:
                q_goal = analytical_ik(self._desired_ee_pos)
                grip_goal = self._desired_grip
                for _ in range(self.SUBSTEPS):
                    self._apply_surface_conveyor(float(self.data.time))
                    dq = np.clip(q_goal - self.data.ctrl[:4], -0.032, 0.032)
                    self.data.ctrl[:4] += dq
                    self.data.ctrl[4:6] = grip_goal
                    mujoco.mj_step(self.model, self.data)
                self._update_evaluator_metrics_locked()
            obs = self._render_obs_locked()
            self._last_obs = obs
        self.step_compute_ms.append((time.perf_counter() - t0) * 1000.0)
        return obs

    def get_latest_obs(self) -> PublicObservation:
        with self._lock:
            assert self._last_obs is not None
            return self._last_obs

    def evaluate_summary(self) -> Dict[str, Any]:
        """Return final episode evaluation summary (RUABench schema compatible)."""
        wall_elapsed = time.perf_counter() - self._wall_start
        sim_elapsed = float(self.data.time)
        if self.speed_factor is None:
            at_01, at_100 = None, None
        else:
            horizon_wall = self.episode_budget_s / self.speed_factor
            at_01, at_100 = compute_at_score(self.progress_samples, horizon_wall)
        return {
            "task": self.task,
            "seed": self.seed,
            "timing_mode": self.timing_mode,
            "speed_factor": self.speed_factor,
            "sr": 1.0 if self.success else 0.0,
            "score": float(self.best_score),
            "at_score_01": round(at_01, 4) if at_01 is not None else None,
            "at_score_100": round(at_100, 2) if at_100 is not None else None,
            "sim_time_s": round(sim_elapsed, 3),
            "wall_time_s": round(wall_elapsed, 3),
            "effective_rtf": round(sim_elapsed / max(wall_elapsed, 1e-6), 4),
            "mean_step_compute_ms": round(float(np.mean(self.step_compute_ms)) if self.step_compute_ms else 0.0, 2),
            "max_step_compute_ms": round(float(np.max(self.step_compute_ms)) if self.step_compute_ms else 0.0, 2),
        }
