#!/usr/bin/env python3
"""Headless MuJoCo NanoSkydive-style CUA/RUA manipulation environment (mujoco 4.1.0 + EGL).

Supports:
- `mj_static_pick`: static 3D tabletop pick-and-place (evaluates multi-step grounding &
  frame-diff novelty gating during robot settling/dwell phases).
- `mj_moving_pick`: continuously moving 3D conveyor/chirped cube + green bin
  (evaluates Offline vs 0.25x vs 1.0x vs 2.0x real-time degradation, RCR, and Fast-Slow).

CUA interface: click(x, y), drag(x1, y1, x2, y2), key("space"), noop.
Maps 0-1000 normalized -> 320x240 image pixels -> exact camera ray-plane intersection in 3D.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from backend_router import BackendRouter
from rt_bench_v2 import REGIME_SCALES, compute_at_score

MJ_W, MJ_H = 480, 480
MJ_MAX_ACTIONS = 10
MJ_MAX_SIM_TIME_S = 14.0
PHYSICS_DT = 0.005  # 200Hz MuJoCo physics
GRASP_TOL_M = 0.065
BIN_TOL_M = 0.085
MISS_COOLDOWN_S = 0.35


def _build_mjcf(bin_xy: Tuple[float, float], cube_xy: Tuple[float, float]) -> str:
    return f"""<mujoco model="nanoskydive_tabletop">
  <option timestep="{PHYSICS_DT}" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{MJ_W}" offheight="{MJ_H}"/>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
  </visual>
  <worldbody>
    <light pos="0 0 2.0" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <camera name="top_cam" pos="0.0 -0.04 0.70" xyaxes="1 0 0 0 0.998 0.06" fovy="46"/>
    <geom name="table" type="plane" pos="0 0 0" size="0.8 0.8 0.05" rgba="0.86 0.87 0.89 1"/>
    <geom name="grid_x" type="box" pos="0 0 0.001" size="0.35 0.002 0.001" rgba="0.72 0.74 0.78 1"/>
    <geom name="grid_y" type="box" pos="0 0 0.001" size="0.002 0.26 0.001" rgba="0.72 0.74 0.78 1"/>

    <body name="bin_body" pos="{bin_xy[0]:.4f} {bin_xy[1]:.4f} 0.006">
      <geom name="green_bin" type="cylinder" size="0.070 0.006" rgba="0.14 0.68 0.28 1"/>
      <geom name="bin_inner" type="cylinder" pos="0 0 0.002" size="0.048 0.005" rgba="0.82 0.95 0.84 1"/>
    </body>

    <body name="cube_mocap" mocap="true" pos="{cube_xy[0]:.4f} {cube_xy[1]:.4f} 0.036">
      <geom name="red_cube" type="box" size="0.036 0.036 0.036" rgba="0.88 0.16 0.16 1"/>
    </body>

    <body name="eef_mocap" mocap="true" pos="0.0 0.0 0.22">
      <geom name="eef_palm" type="box" size="0.022 0.014 0.010" rgba="0.18 0.38 0.85 1"/>
      <geom name="eef_jaw_l" type="box" pos="-0.020 0 -0.020" size="0.004 0.009 0.014" rgba="0.15 0.15 0.18 1"/>
      <geom name="eef_jaw_r" type="box" pos="0.020 0 -0.020" size="0.004 0.009 0.014" rgba="0.15 0.15 0.18 1"/>
    </body>
  </worldbody>
</mujoco>"""


class MuJoCoSkydiveEnv:
    """Headless MuJoCo 4.1.0 NanoSkydive-style tabletop environment."""

    TASKS = ("mj_static_pick", "mj_moving_pick")

    def __init__(self, task: str = "mj_moving_pick", seed: int = 0, regime: str = "offline"):
        if task not in self.TASKS:
            raise ValueError(f"Unknown MuJoCo task '{task}', expected {self.TASKS}")
        if regime not in REGIME_SCALES:
            raise ValueError(f"Unknown regime '{regime}'")
        self.task = task
        self.regime = regime
        self.time_scale = REGIME_SCALES[regime]
        self.rng = np.random.default_rng(seed)
        self.renderer = None
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.wall_t = 0.0
        self.steps = 0
        self.done = False
        self.success = False
        self.attached = False
        self.stage = 0
        self.invalid_clicks = 0
        self.penalty_pts = 0
        self.raw_milestone_score = 0

        self.phase = float(self.rng.uniform(0, 2 * math.pi))
        self.speed = float(self.rng.uniform(1.4, 2.0))
        # Keep bin well separated from cube start
        bx = float(self.rng.choice([-1, 1]) * self.rng.uniform(0.14, 0.22))
        by = float(self.rng.uniform(-0.12, 0.12))
        self.bin_xy = (bx, by)
        if self.task == "mj_static_pick":
            cx = -bx * 0.85 + float(self.rng.uniform(-0.04, 0.04))
            cy = float(self.rng.uniform(-0.10, 0.10))
            self.static_cube_xy = (cx, cy)
        else:
            self.static_cube_xy = self._moving_cube_xy(0.0)

        xml = _build_mjcf(self.bin_xy, self.static_cube_xy)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam")
        self.cube_mocap_id = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_mocap")
        ]
        self.eef_mocap_id = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "eef_mocap")
        ]
        if self.renderer is not None:
            self.renderer.close()
        self.renderer = mujoco.Renderer(self.model, height=MJ_H, width=MJ_W)
        self.eef_pos = np.array([0.0, 0.0, 0.20], dtype=np.float64)
        self._sync_mujoco(0.05)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _moving_cube_xy(self, t: float) -> Tuple[float, float]:
        if self.task == "mj_static_pick":
            return self.static_cube_xy
        # Chirped Lissajous conveyor motion on tabletop
        x = 0.19 * math.cos(self.phase + self.speed * t + 0.35 * t * t)
        y = 0.12 * math.sin(1.2 * self.phase + self.speed * 1.6180339887 * t + 0.25 * t * t)
        return (float(x), float(y))

    def _sync_mujoco(self, sim_dt: float) -> None:
        steps = max(1, int(round(sim_dt / PHYSICS_DT)))
        for _ in range(steps):
            if self.attached:
                cxy = (float(self.eef_pos[0]), float(self.eef_pos[1]))
                cz = float(max(0.032, self.eef_pos[2] - 0.04))
            else:
                cxy = self._moving_cube_xy(self.data.time)
                cz = 0.032
            self.data.mocap_pos[self.cube_mocap_id] = [cxy[0], cxy[1], cz]
            self.data.mocap_pos[self.eef_mocap_id] = self.eef_pos
            mujoco.mj_step(self.model, self.data)

    def advance_thinking(self, wall_dt: float) -> None:
        wall_dt = max(0.0, float(wall_dt))
        self.wall_t += wall_dt
        if self.time_scale is not None and not self.done:
            sim_dt = wall_dt * self.time_scale
            self.t += sim_dt
            self._sync_mujoco(sim_dt)

    def advance_sim_tick(self, sim_dt: float) -> None:
        if sim_dt > 0 and not self.done:
            self.t += sim_dt
            self._sync_mujoco(sim_dt)
            if self.time_scale is not None:
                self.wall_t += sim_dt / self.time_scale
            else:
                self.wall_t += sim_dt

    def pixel_to_table_xy(self, px_x: float, px_y: float, z_plane: float = 0.032) -> Optional[Tuple[float, float]]:
        """Exact camera ray-plane intersection from pixel (x, y) to tabletop z=z_plane."""
        cam_pos = self.data.cam_xpos[self.cam_id]
        cam_mat = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        fovy_rad = math.radians(float(self.model.cam_fovy[self.cam_id]))
        f_y = (0.5 * MJ_H) / math.tan(0.5 * fovy_rad)
        cx, cy = 0.5 * MJ_W, 0.5 * MJ_H
        # MuJoCo camera looks along -Z in camera frame, +X right, +Y up
        ray_cam = np.array([(px_x - cx) / f_y, -(px_y - cy) / f_y, -1.0], dtype=np.float64)
        ray_world = cam_mat @ ray_cam
        ray_world /= np.linalg.norm(ray_world)
        if abs(ray_world[2]) < 1e-6:
            return None
        s = (z_plane - cam_pos[2]) / ray_world[2]
        if s <= 0:
            return None
        hit = cam_pos + s * ray_world
        return (float(np.clip(hit[0], -0.45, 0.45)), float(np.clip(hit[1], -0.35, 0.35)))

    def render(self) -> Image.Image:
        self.renderer.update_scene(self.data, camera=self.cam_id)
        rgb = self.renderer.render()
        img = Image.fromarray(rgb)
        d = ImageDraw.Draw(img)
        d.text(
            (6, 6),
            f"t={self.t:5.2f}s s={self.stage} att={int(self.attached)} miss={self.invalid_clicks}",
            fill=(20, 20, 25),
        )
        return img

    def current_score(self) -> int:
        if self.success:
            return 100
        return max(0, min(99, self.raw_milestone_score - self.penalty_pts))

    def current_instruction(self) -> str:
        if self.stage == 0:
            return "Click the RED cube center on the MuJoCo table to grasp it."
        return "Click the GREEN circular bin pad on the MuJoCo table to place the red cube."

    def act(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bool]]:
        if self.done:
            return self.info(), None
        self.steps += 1
        kind = action.get("kind", "click")
        hit: Optional[bool] = None

        if kind == "click":
            px_x, px_y = float(action.get("x", MJ_W / 2)), float(action.get("y", MJ_H / 2))
            hit = self._apply_click_xy(px_x, px_y)
        elif kind == "drag":
            x1, y1 = float(action.get("x1", 0)), float(action.get("y1", 0))
            x2, y2 = float(action.get("x2", 0)), float(action.get("y2", 0))
            hit1 = self._apply_click_xy(x1, y1)
            if hit1 and not self.done:
                hit = self._apply_click_xy(x2, y2)
            else:
                hit = hit1
        elif kind == "key":
            if self.attached:
                hit = self._try_release()
            else:
                hit = False
        else:
            hit = None

        if hit is False:
            self.invalid_clicks += 1
            self.penalty_pts += 5
            if self.time_scale is not None:
                self.advance_sim_tick(MISS_COOLDOWN_S * self.time_scale)

        if (self.steps >= MJ_MAX_ACTIONS or self.t >= MJ_MAX_SIM_TIME_S) and not self.done:
            self.done = True
        return self.info(), hit

    def _apply_click_xy(self, px_x: float, px_y: float) -> bool:
        wxy = self.pixel_to_table_xy(px_x, px_y, z_plane=0.032)
        if wxy is None:
            return False
        wx, wy = wxy
        if self.stage == 0:
            self.eef_pos = np.array([wx, wy, 0.08], dtype=np.float64)
            cxy = self._moving_cube_xy(self.data.time)
            dist = math.hypot(wx - cxy[0], wy - cxy[1])
            self._sync_mujoco(0.04)
            if dist <= GRASP_TOL_M:
                self.attached = True
                self.stage = 1
                self.raw_milestone_score = 50
                self.eef_pos[2] = 0.14
                self._sync_mujoco(0.02)
                return True
            self.eef_pos[2] = 0.20
            self._sync_mujoco(0.02)
            return False

        if self.stage == 1:
            self.eef_pos = np.array([wx, wy, 0.14], dtype=np.float64)
            self._sync_mujoco(0.04)
            return self._try_release()
        return False

    def _try_release(self) -> bool:
        dist = math.hypot(float(self.eef_pos[0]) - self.bin_xy[0], float(self.eef_pos[1]) - self.bin_xy[1])
        if dist <= BIN_TOL_M:
            self.attached = False
            self.static_cube_xy = self.bin_xy
            self.eef_pos[2] = 0.20
            self._sync_mujoco(0.03)
            self.stage = 2
            self.raw_milestone_score = 100
            self.success = True
            self.done = True
            return True
        return False

    def info(self) -> Dict[str, Any]:
        return {
            "done": self.done,
            "success": self.success,
            "score": self.current_score(),
            "steps": self.steps,
            "sim_time": round(self.t, 3),
            "wall_time": round(self.wall_t, 3),
            "invalid_clicks": self.invalid_clicks,
        }


def run_mujoco_episode(task: str, seed: int, regime: str, router: BackendRouter) -> Dict[str, Any]:
    env = MuJoCoSkydiveEnv(task=task, seed=seed, regime=regime)
    router.reset_episode()
    trace = [{"wall_s": 0.0, "sim_s": 0.0, "score": 0, "status": "running"}]
    latencies: List[float] = []
    ttfts: List[float] = []
    ptok = ctok = ttok = pfails = skips = escs = calls = 0

    try:
        while not env.done and env.steps < MJ_MAX_ACTIONS and env.t < MJ_MAX_SIM_TIME_S:
            img = env.render()
            tel = router.predict(
                img=img,
                instruction=env.current_instruction(),
                sim_t=env.t,
                stage=env.stage,
                complex_stage=(env.stage >= 1),
            )
            calls += 1
            latencies.append(tel.total_s)
            ttfts.append(tel.ttft_s)
            ptok += tel.prompt_tokens
            ctok += tel.completion_tokens
            ttok += tel.total_tokens
            if not tel.parse_ok:
                pfails += 1
            if tel.skipped_by_frame_diff:
                skips += 1
            if tel.escalated:
                escs += 1

            action = tel.parsed_action if tel.parsed_action is not None else {"kind": "noop"}
            env.advance_thinking(tel.total_s)
            info, hit = env.act(action)
            router.record_outcome(sim_t=env.t, stage=env.stage, action=action, hit=hit, img=img)
            if env.time_scale is None and not env.done:
                env.advance_sim_tick(0.05)
            trace.append({
                "wall_s": round(env.wall_t, 4),
                "sim_s": round(env.t, 4),
                "score": info["score"],
                "status": "success" if info["success"] else "running",
            })
    finally:
        env.close()

    scale = env.time_scale if env.time_scale is not None else 1.0
    at_info = compute_at_score(trace, horizon_s=MJ_MAX_SIM_TIME_S / scale, verdict=env.success)
    return {
        "task": task,
        "seed": seed,
        "regime": regime,
        "agent": router.name,
        "success": env.success,
        "score": env.current_score(),
        "at_score_01": at_info["at_score_01"],
        "at_score_100": at_info["at_score_100"],
        "steps": env.steps,
        "invalid_clicks": env.invalid_clicks,
        "sim_time": round(env.t, 3),
        "wall_time": round(env.wall_t, 3),
        "calls": calls,
        "parse_fails": pfails,
        "fdiff_skips": skips,
        "escalations": escs,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "total_tokens": ttok,
        "latencies": latencies,
        "ttfts": ttfts,
    }
