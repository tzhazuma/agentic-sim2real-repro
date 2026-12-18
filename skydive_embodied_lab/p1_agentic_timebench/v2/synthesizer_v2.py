#!/usr/bin/env python3
"""Agentic Time-Aware MuJoCo Task Synthesizer v2 + Stage-1 Verifier & Self-Repair.

Hardened v2 additions over v1:
  1. Typed MJCF Helper API (`set_mocap_pos`, `set_freejoint_pos`, `set_body_pos`,
     `get_body_pos`, `get_joint_qpos`) injected into synthesized task code and
     enforced in SYSTEM_PROMPT to eliminate raw `mocap_pos[idx]` IndexErrors.
  2. Stage-1 Camera Self-Occlusion Gate (`check_camera_occlusion`): projects
     initial `eef`, `target`, and `goal_bin` through `top_cam` across seeds 0..2
     and rejects/repairs any layout with `dist_px(eef_uv, bin_uv) < 45` or
     `dist_px(eef_uv, target_uv) < 40`.
  3. Expanded 12-archetype benchmark: 10 real dynamic tasks (t01-t08 + 2 new
     dynamic multi-stage / obstacle-avoidance tasks) + 2 intentional negative
     stress controls (`t11_stress_quasi_static`, `t12_stress_wide_tolerance`).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from sim_engine_v2 import (
    DynamicTabletopEnv,
    check_camera_occlusion,
    compile_task_functions,
    run_oracle_episode,
)

DEFAULT_SYNTH_URL = "http://127.0.0.1:18080/v1"
DEFAULT_SYNTH_MODEL = "qwen4-basalt"

TASK_PROMPTS: List[Dict[str, Any]] = [
    {
        "task_id": "t01_conveyor_intercept",
        "category": "linear_conveyor",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Linear Conveyor Intercept': "
            "A red cube moves smoothly along a linear conveyor track across the table: "
            "x(t) = 0.23 * math.sin(1.25 * t + phase_offset), y(t) = 0.08 + 0.3 * rng_y. "
            "The static green goal_bin is at (0.20, -0.14). "
            "eef_speed=0.85, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=7.0. "
            "Make sure oracle_policy leads the target by estimated travel time (dist / 0.85) so L=0.0s succeeds 100% "
            "while L>=0.5s latency causes misses."
        ),
    },
    {
        "task_id": "t02_turntable_pick",
        "category": "rotating_turntable",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Rotating Turntable Pick': "
            "A red cylinder rests on a rotating circular turntable centered at (-0.04, 0.02) with radius 0.14 m "
            "and angular velocity omega=1.65 rad/s (include a flat visual turntable disc geom or mocap ring with contype='0' conaffinity='0'). "
            "The static green goal_bin is at (0.24, 0.14). "
            "eef_speed=0.85, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=7.0. "
            "Oracle leads circular motion by travel_time = dist / 0.85."
        ),
    },
    {
        "task_id": "t03_chirped_nonperiodic",
        "category": "chirped_nonperiodic",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Chirped Non-Periodic Catch': "
            "A red box moves along a non-periodic chirped golden-ratio Lissajous trajectory: "
            "x(t) = 0.18 * cos(phase_offset + 1.4*t + 0.25*t*t), y(t) = 0.12 * sin(1.3*phase_offset + 1.4*1.618*t + 0.18*t*t). "
            "Static green goal_bin is at (-0.22, -0.15). "
            "eef_speed=0.90, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=7.0. "
            "Oracle leads by travel_time = dist / 0.90 using the exact trajectory formula."
        ),
    },
    {
        "task_id": "t04_thermal_anneal_deadline",
        "category": "analytical_thermal_deadline",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Thermal Anneal Deadline': "
            "A hot red-orange cube moves moderately (x = 0.14 * math.sin(1.2*t + phase_offset), y = 0.08 + 0.04 * math.cos(1.2*t)) "
            "while cooling analytically: T(t) = 25.0 + 175.0 * math.exp(-0.42 * t). Store env_state['thermal_temp'] = T(t). "
            "If NOT grasped before T(t) < 65.0 (approx t=3.5s), set env_state['deadline_expired'] = True "
            "and tint the target geom gray! Must grasp before deadline and place in green quench goal_bin at (0.22, 0.15). "
            "eef_speed=0.85, grasp_radius=0.058, place_radius=0.068, max_sim_time_s=6.5."
        ),
    },
    {
        "task_id": "t05_moving_bin_transfer",
        "category": "moving_bin_placement",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Moving Bin Transfer': "
            "A red target cube slides gently in y (y = 0.08 * math.sin(1.2*t + phase_offset), x = -0.16 + 0.3*rng_x), "
            "while the green mocap 'goal_bin' moves dynamically across the right side: "
            "bx = 0.12 + 0.15 * math.sin(1.7 * t + phase_offset), by = 0.12 * math.cos(1.1 * t). "
            "Use set_mocap_pos(model, data, 'goal_bin', [bx, by, 0.004]) and set_freejoint_pos(model, data, 'target', [tx, ty, 0.032]). "
            "eef_speed=0.90, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=7.5. "
            "Oracle leads both target pickup and moving bin release by dist / 0.90!"
        ),
    },
    {
        "task_id": "t06_oscillating_gate_slalom",
        "category": "oscillating_gate",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Oscillating Gate Interception': "
            "Include a yellow mocap 'gate' body (contype='0' conaffinity='0') oscillating horizontally across y=0.02: "
            "gate_x = 0.18 * math.sin(1.9 * t + phase_offset). Update it with set_mocap_pos(model, data, 'gate', [gate_x, 0.02, 0.04]). "
            "When abs(gate_x) < 0.09, set env_state['gate_closed_blocking']=True; otherwise False. "
            "The red target moves behind the gate at y=0.10, x = 0.13 * math.cos(1.3*t + phase_offset). "
            "Static green goal_bin is at (-0.20, -0.15). "
            "Oracle waits if gate will be closed at arrival time (or if currently closed when grasping), and grasps when open! "
            "eef_speed=0.85, grasp_radius=0.058, place_radius=0.068, max_sim_time_s=8.0."
        ),
    },
    {
        "task_id": "t07_switch_relay_conveyor",
        "category": "multi_stage_relay",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Switch Relay Conveyor': "
            "Set metadata['requires_switch'] = True. Include a purple mocap 'switch' body (contype='0' conaffinity='0') moving slowly at "
            "sx = -0.18 + 0.08 * math.sin(1.5*t + phase_offset), sy = -0.10. Update it via set_mocap_pos(model, data, 'switch', [sx, sy, 0.01]). "
            "When gripper moves/grasps within 0.072 m XY of switch (checked via get_body_pos(model, data, 'eef') and get_body_pos(model, data, 'switch')), "
            "set env_state['switch_activated'] = True. "
            "Only after switch_activated is True can the moving red target cube (x = 0.18*math.sin(1.6*t + phase_offset), y=0.10) be grasped "
            "and placed in green goal_bin at (0.22, -0.14). "
            "eef_speed=0.90, grasp_radius=0.06, place_radius=0.07, max_sim_time_s=8.5, max_actions=10."
        ),
    },
    {
        "task_id": "t08_pendulum_rendezvous",
        "category": "harmonic_pendulum",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Harmonic Pendulum Rendezvous': "
            "A red sphere swings rapidly on a driven 2D pendulum arc: "
            "x = 0.22 * math.sin(2.0 * t + phase_offset), y = 0.08 + 0.08 * math.cos(2.0 * t + phase_offset). "
            "Static green goal_bin is at (0.0, -0.16). "
            "eef_speed=0.90, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=7.0. "
            "Oracle predicts arrival position at t + dist / 0.90."
        ),
    },
    {
        "task_id": "t09_moving_obstacle_courier",
        "category": "dynamic_obstacle_avoidance",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Moving Obstacle Courier': "
            "A red target cube oscillates in the upper zone: tx = -0.12 + 0.14 * math.sin(1.4 * t + phase_offset), ty = 0.13. "
            "A tall orange/yellow mocap 'obstacle' pillar (size='0.035 0.035 0.07', rgba='0.95 0.55 0.10 1', contype='0' conaffinity='0') "
            "patrols rapidly across the midline at y=0.0: ox = 0.22 * math.sin(2.1 * t + phase_offset). "
            "Static green goal_bin is at (0.20, -0.14), and initial eef is at (-0.22, -0.16, 0.14). "
            "In step_dynamics, check XY distance between get_body_pos(model, data, 'eef') and obstacle: if < 0.065 m, "
            "set env_state['obstacle_collision'] = True and increment env_state['collision_count']. "
            "In score_milestones, if env_state.get('obstacle_collision', False), return status='failure' (score <= 99)! "
            "Oracle samples 5 intermediate points alpha in [0.2, 0.4, 0.6, 0.8, 1.0] along the straight path at "
            "t_i = sim_t + alpha * (dist / eef_speed) and emits 'wait' if ANY point is within 0.095 m of obstacle_x(t_i), "
            "otherwise executes grasp/release! eef_speed=0.90, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=8.5, max_actions=12."
        ),
    },
    {
        "task_id": "t10_waypoint_barrier_intercept",
        "category": "dynamic_multistage_waypoint",
        "prompt": (
            "Design a 3D dynamic MuJoCo tabletop task 'Dynamic Waypoint Relay & Moving Bin': "
            "Set metadata['requires_switch'] = True. Include a purple mocap 'switch' beacon (contype='0' conaffinity='0') moving on a circle "
            "at sx = -0.15 + 0.07 * math.cos(1.4 * t + phase_offset), sy = -0.06 + 0.06 * math.sin(1.4 * t + phase_offset). "
            "When gripper comes within 0.072 m XY of switch, set env_state['switch_activated'] = True. "
            "A red target cube follows a figure-8 path in the upper workspace: "
            "tx = 0.19 * math.sin(1.5 * t + phase_offset), ty = 0.11 + 0.05 * math.sin(3.0 * t + phase_offset). "
            "Meanwhile the green mocap 'goal_bin' oscillates along y on the right: "
            "bx = 0.20, by = -0.08 + 0.07 * math.sin(1.3 * t + phase_offset). "
            "Use set_mocap_pos for switch & goal_bin and set_freejoint_pos for target! "
            "eef_speed=0.95, grasp_radius=0.055, place_radius=0.065, max_sim_time_s=9.0, max_actions=12. "
            "Oracle leads switch, figure-8 target, and moving goal_bin by dist / 0.95."
        ),
    },
    {
        "task_id": "t11_stress_quasi_static",
        "category": "stress_quasi_static",
        "prompt": (
            "Design a 3D MuJoCo tabletop task 'Quasi-Static Slow Drift' (specifically meant as a negative stress control to test latency-insensitivity): "
            "A red cube sits nearly stationary (drifting only at x = -0.12 + 0.005*math.sin(0.2*t), y = 0.08), "
            "and static green goal_bin is at (0.18, -0.12). "
            "eef_speed=0.85, grasp_radius=0.065, place_radius=0.075, max_sim_time_s=10.0."
        ),
    },
    {
        "task_id": "t12_stress_wide_tolerance",
        "category": "stress_wide_tolerance",
        "prompt": (
            "Design a 3D MuJoCo tabletop task 'Wide Tolerance Slow Orbit' (specifically meant as a negative stress control to test overly permissive tolerances): "
            "A large red cylinder (size 0.06 0.03) orbits near the center at small radius 0.06 m and slow speed 0.4 rad/s, "
            "with a large green goal_bin (size 0.14 0.004) at (0.20, 0.0), very generous grasp_radius=0.22, place_radius=0.24, max_sim_time_s=9.0."
        ),
    },
]


SYSTEM_PROMPT = """You are an expert Robotics & MuJoCo Simulation Engineer building a Time-Aware Embodied Benchmark (v2).
Given a task specification, emit ONE valid JSON object (no markdown outside JSON, or clean ```json block) with keys:
{
  "metadata": {
    "task_id": "...",
    "category": "...",
    "instruction": "Concise 1-sentence instruction for a vision-language robot agent.",
    "max_sim_time_s": 7.0,
    "max_actions": 10,
    "eef_speed": 0.85,
    "grasp_radius": 0.055,
    "place_radius": 0.065,
    "requires_switch": false,
    "milestone_weights": {"reach": 25, "grasp": 25, "transport": 25, "place": 25}
  },
  "mjcf_xml": "<mujoco>...</mujoco>",
  "dynamic_step_code": "def step_dynamics(model, data, sim_t, dt, env_state):\\n ...",
  "oracle_code": "def oracle_policy(obs):\\n ...",
  "scorer_code": "def score_milestones(model, data, sim_t, env_state):\\n ..."
}

STRICT TECHNICAL CONTRACT (must obey 100%):
1. MJCF XML requirements:
   - Include <option timestep="0.005" gravity="0 0 -9.81"/>
   - Include <visual><global offwidth="640" offheight="480"/></visual>
   - Inside <worldbody>:
     * <light pos="0 0 2" diffuse="0.9 0.9 0.9"/>
     * <camera name="top_cam" pos="0 -0.18 0.92" xyaxes="1 0 0 0 0.98 0.19" fovy="45"/>
     * <geom name="table" type="plane" size="0.5 0.5 0.05" rgba="0.86 0.87 0.90 1"/>
     * <body name="eef" mocap="true" pos="0 -0.18 0.14"><geom name="eef_geom" type="box" size="0.022 0.022 0.022" rgba="0.15 0.45 0.92 1" contype="0" conaffinity="0"/></body>
     * <body name="goal_bin" mocap="true" pos="0.2 -0.14 0.004"><geom name="bin_geom" type="cylinder" size="0.06 0.004" rgba="0.15 0.78 0.30 1" contype="0" conaffinity="0"/></body>
     * <body name="target" pos="0 0.05 0.032"><freejoint name="target_free"/><geom name="target_geom" type="box" size="0.028 0.028 0.028" rgba="0.92 0.16 0.16 1"/></body>
     * Optional mocap bodies: "gate", "switch", "obstacle", "turntable_visual" — ALL non-table mocap bodies MUST have contype="0" conaffinity="0"!
     * CAMERA SELF-OCCLUSION GATE: At t=0, initial `eef` MUST NOT sit over `goal_bin` or `target` in `top_cam`! Specifically, dist_px(eef_uv, bin_uv) MUST be >= 45 px and dist_px(eef_uv, target_uv) MUST be >= 40 px. If `goal_bin` is near `(0.0, -0.16)`, place initial `eef` away from `(0, -0.18)` (e.g., `pos="-0.22 -0.18 0.14"` or `pos="0.22 -0.18 0.14"`).

2. TYPED MJCF HELPER API (ALWAYS use these safe helpers; NEVER index `data.mocap_pos[...]` or `data.xpos[...]` with raw integers!):
   Available in scope: `math`, `np`, `numpy`, `mujoco`, AND:
   - `set_mocap_pos(model, data, body_name, [x, y, z])`: safely moves any mocap body (`goal_bin`, `gate`, `switch`, `obstacle`, `eef`).
   - `set_freejoint_pos(model, data, body_name, [x, y, z])`: safely moves freejoint body (`target`) and zeros its velocity.
   - `set_body_pos(model, data, body_name, [x, y, z])`: moves either mocap or freejoint body safely.
   - `get_body_pos(model, data, body_name)`: returns current `np.ndarray([x, y, z])` for any body.
   - `get_joint_qpos(model, data, joint_or_body_name)`: returns `np.ndarray` of joint qpos.

3. dynamic_step_code:
   - Defines `def step_dynamics(model, data, sim_t, dt, env_state):`
   - Use `env_state["phase_offset"]`, `env_state["rng_x"]`, `env_state["rng_y"]` for seed variation.
   - Only update `target` position via `set_freejoint_pos(model, data, "target", [tx, ty, 0.032])` when `not env_state.get("grasped", False) and not env_state.get("placed_settled", False)`.
   - Keep `tx` inside [-0.28, 0.28] and `ty` inside [-0.20, 0.20].
   - If `switch` body exists and `not env_state.get("switch_activated", False)`, check XY distance between `get_body_pos(model, data, "eef")[:2]` and `get_body_pos(model, data, "switch")[:2]`: if `< 0.072`, set `env_state["switch_activated"] = True`.

4. oracle_code:
   - Defines `def oracle_policy(obs):` returning `{"action": "click_move"|"grasp"|"release"|"wait", "wx": float, "wy": float}`.
   - `obs` dict has: `sim_t`, `grasped`, `eef_pos` [x,y,z], `target_pos` [x,y,z], `bin_pos` [x,y,z], `env_state`.
   - `obs["sim_t"]` is the observation timestamp BEFORE thinking latency! Predict target/bin/switch arrival position at `t_arr = obs["sim_t"] + dist / eef_speed`.
   - If `requires_switch` and not `switch_activated`: return `{"action": "click_move", "wx": pred_sx, "wy": pred_sy}`.
   - If not `grasped`: return `{"action": "grasp", "wx": pred_tx, "wy": pred_ty}` (or `"wait"` if gate/obstacle blocks).
   - If `grasped`: return `{"action": "release", "wx": pred_bx, "wy": pred_by}` (or `"wait"` if obstacle blocks).

5. scorer_code:
   - Defines `def score_milestones(model, data, sim_t, env_state):` returning `{"score": int, "status": "running"|"success"|"failure", "points": {...}}`.
   - Keys in `points` MUST match `metadata["milestone_weights"]` (`reach`, `grasp`, `transport`, `place`, summing to 100).
   - INVARIANTS:
     * At `sim_t == 0.0`, `score < 100` and `status == "running"`.
     * `status == "success"` IFF `score == 100`! If not succeeded, `score <= 99`.
     * Use `place_rad = float(env_state.get("place_radius", 0.065))` and `grasp_rad = float(env_state.get("grasp_radius", 0.055))`.
     * Track `env_state["peak_reach"]`, `env_state["ever_grasped"]`, `env_state["peak_transport"]`. Note: set `peak_transport = 1.0` whenever `env_state.get("ever_grasped", False)` and `(dist_target_bin > place_rad or env_state.get("ever_released", False))` so fast release cannot miss `transport`!
     * Set `place_pts = 25` and `env_state["placed_settled"] = True` when `not env_state.get("grasped", False) and env_state.get("ever_grasped", False) and dist_target_bin <= place_rad and not env_state.get("deadline_expired", False) and not env_state.get("obstacle_collision", False)`.
     * If `env_state.get("obstacle_collision", False)` or (`env_state.get("deadline_expired", False)` and not `env_state.get("ever_grasped", False)`), return `status = "failure"` with `score <= 99`!
"""


def call_basalt(
    messages: List[Dict[str, str]],
    base_url: str = DEFAULT_SYNTH_URL,
    model: str = DEFAULT_SYNTH_MODEL,
    max_tokens: int = 3800,
    temperature: float = 0.2,
) -> Tuple[str, float]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=180) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = raw["choices"][0]["message"]["content"]
    return text, dt


def extract_json_object(text: str) -> Dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            s = s[start : end + 1]
    return json.loads(s)


def verify_stage1(spec: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Run Stage-1 Static, Camera Self-Occlusion Gate, Physics Warmup, and Oracle Solvability."""
    diag: Dict[str, Any] = {
        "schema_ok": False,
        "mjcf_ok": False,
        "egl_render_ok": False,
        "occlusion_ok": False,
        "warmup_ok": False,
        "oracle_ok": False,
        "error_stage": None,
        "error_detail": None,
        "occlusion_stats": {},
        "warmup_stats": {},
        "oracle_stats": {},
    }

    # 1. Schema & Code Compilation
    try:
        for req_key in ("metadata", "mjcf_xml", "dynamic_step_code", "oracle_code", "scorer_code"):
            if req_key not in spec:
                raise ValueError(f"Missing required key: {req_key}")
        meta = spec["metadata"]
        weights = meta.get("milestone_weights", {})
        if not isinstance(weights, dict) or sum(int(v) for v in weights.values()) != 100:
            raise ValueError(f"milestone_weights must sum to 100, got {weights}")
        compile_task_functions(spec)
        diag["schema_ok"] = True
    except Exception as e:
        diag["error_stage"] = "schema_compile"
        diag["error_detail"] = f"{type(e).__name__}: {e}"
        return False, diag

    # 2. MJCF Compilation + Required Bodies/Camera + EGL Render + Self-Occlusion Gate
    env: Optional[DynamicTabletopEnv] = None
    try:
        env = DynamicTabletopEnv(spec, seed=0, render_rgb=True)
        for bname in ("eef", "target", "goal_bin"):
            bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                raise ValueError(f"Required body '{bname}' missing from MJCF")
        cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam")
        if cid < 0:
            raise ValueError("Required camera 'top_cam' missing from MJCF")
        diag["mjcf_ok"] = True

        img = env.render_rgb()
        if img is None:
            raise ValueError("EGL render returned None")
        arr = np.asarray(img)
        if arr.mean() < 5.0 or arr.std() < 5.0:
            raise ValueError(f"EGL image looks blank (mean={arr.mean():.2f}, std={arr.std():.2f})")
        diag["egl_render_ok"] = True

        occ_ok, occ_stats = check_camera_occlusion(env, seeds=(0, 1, 2), min_eef_bin_px=45.0, min_eef_target_px=40.0)
        diag["occlusion_stats"] = occ_stats
        if not occ_ok:
            diag["error_stage"] = "camera_self_occlusion"
            diag["error_detail"] = (
                "Stage-1 Camera Self-Occlusion Gate FAILED: " + "; ".join(occ_stats["reasons"])
                + ". Relocate initial `eef` pos in MJCF (e.g., pos='-0.22 -0.18 0.14' or '0.22 -0.18 0.14') "
                "or move `goal_bin` so dist_px(eef_uv, bin_uv) >= 45 and dist_px(eef_uv, target_uv) >= 40."
            )
            env.close()
            return False, diag
        diag["occlusion_ok"] = True
    except Exception as e:
        diag["error_stage"] = "mjcf_or_render"
        diag["error_detail"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"
        if env is not None:
            env.close()
        return False, diag

    # 3. 100-Step Physics Stability Warmup
    try:
        obs0 = env.reset(seed=0)
        if obs0["score"] >= 100 or obs0["status"] == "success":
            raise ValueError(f"Initial state already succeeded! score={obs0['score']}, status={obs0['status']}")

        max_qvel = 0.0
        min_contact_dist = 0.0
        max_abs_xy = 0.0
        min_z = 999.0

        for step_i in range(100):
            env.step_fn(env.model, env.data, env.sim_t, env.physics_dt, env.env_state)
            mujoco.mj_step(env.model, env.data)
            env.sim_t += env.physics_dt
            if not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all():
                raise ValueError(f"NaN/Inf detected in qpos/qvel at warmup step {step_i}")
            qv = float(np.max(np.abs(env.data.qvel))) if env.data.qvel.size > 0 else 0.0
            max_qvel = max(max_qvel, qv)
            if qv > 20.0:
                raise ValueError(f"Velocity blowup detected: max(|qvel|)={qv:.2f} at step {step_i}")
            for ci in range(int(env.data.ncon)):
                c = env.data.contact[ci]
                min_contact_dist = min(min_contact_dist, float(c.dist))
                if c.dist < -0.015:
                    raise ValueError(f"Deep interpenetration detected: contact dist={c.dist:.4f} at step {step_i}")
            tgt_p = env._get_body_pos("target")
            max_abs_xy = max(max_abs_xy, abs(float(tgt_p[0])), abs(float(tgt_p[1])))
            min_z = min(min_z, float(tgt_p[2]))
            if max_abs_xy > 0.48 or tgt_p[2] < -0.05:
                raise ValueError(f"Target out of workspace bounds: pos={tgt_p.tolist()} at step {step_i}")

        diag["warmup_stats"] = {
            "steps": 100,
            "max_qvel": round(max_qvel, 4),
            "min_contact_dist": round(min_contact_dist, 5),
            "max_abs_xy": round(max_abs_xy, 4),
            "min_z": round(min_z, 4),
        }
        diag["warmup_ok"] = True
    except Exception as e:
        diag["error_stage"] = "physics_warmup"
        diag["error_detail"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"
        env.close()
        return False, diag
    finally:
        env.close()

    # 4. Offline Oracle Solvability Check (3 seeds, L=0.0s)
    try:
        runs = []
        for s in (0, 1, 2):
            res = run_oracle_episode(
                spec, seed=s, latency_s=0.0, realtime=False, render_rgb=False, capture_trace=(s == 0)
            )
            runs.append(res)
        sr = float(np.mean([1.0 if r["success"] else 0.0 for r in runs]))
        mean_score = float(np.mean([r["score"] for r in runs]))
        mean_at = float(np.mean([r["at_score"] for r in runs]))
        diag["oracle_stats"] = {
            "offline_sr": sr,
            "offline_mean_score": round(mean_score, 2),
            "offline_mean_at_score": round(mean_at, 4),
            "runs": [{k: v for k, v in r.items() if k != "step_trace"} for r in runs],
            "seed0_trace": runs[0].get("step_trace", [])[:8],
        }
        if sr < 1.0:
            raise ValueError(
                f"Offline oracle failed solvability check: SR={sr:.2f}, mean_score={mean_score:.1f}"
            )
        diag["oracle_ok"] = True
    except Exception as e:
        diag["error_stage"] = "oracle_solvability"
        diag["error_detail"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
        return False, diag

    return True, diag


def synthesize_all(
    out_dir: Path,
    base_url: str = DEFAULT_SYNTH_URL,
    model: str = DEFAULT_SYNTH_MODEL,
    max_repair_rounds: int = 3,
    task_limit: Optional[int] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = out_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    prompts = TASK_PROMPTS[:task_limit] if task_limit else TASK_PROMPTS
    records = []
    occlusion_gate_catches = 0

    for item in prompts:
        tid = item["task_id"]
        tdir = tasks_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        print(f"\n[Synthesizer v2] === {tid} ({item['category']}) ===", flush=True)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"task_id: {tid}\ncategory: {item['category']}\n\n{item['prompt']}"},
        ]

        attempts = []
        final_spec = None
        passed = False
        pass_round = None
        task_occ_catches = 0

        for rnd in range(0, max_repair_rounds + 1):
            raw_text = ""
            llm_dt = 0.0
            spec = None
            try:
                raw_text, llm_dt = call_basalt(messages, base_url=base_url, model=model)
                spec = extract_json_object(raw_text)
                spec.setdefault("metadata", {})
                spec["metadata"]["task_id"] = tid
                spec["metadata"]["category"] = item["category"]
                ok, diag = verify_stage1(spec)
            except Exception as e:
                ok = False
                diag = {
                    "schema_ok": False,
                    "mjcf_ok": False,
                    "egl_render_ok": False,
                    "occlusion_ok": False,
                    "warmup_ok": False,
                    "oracle_ok": False,
                    "error_stage": "llm_or_json_parse",
                    "error_detail": f"{type(e).__name__}: {e}",
                }

            if diag.get("error_stage") == "camera_self_occlusion":
                occlusion_gate_catches += 1
                task_occ_catches += 1

            attempts.append({
                "round": rnd,
                "llm_latency_s": round(llm_dt, 3),
                "passed": ok,
                "diag": diag,
            })
            print(
                f"  round={rnd} | llm={llm_dt:.2f}s | passed={ok} | "
                f"stage={diag.get('error_stage')} | detail={str(diag.get('error_detail'))[:150]}",
                flush=True,
            )

            if ok and spec is not None:
                final_spec = spec
                passed = True
                pass_round = rnd
                break

            if rnd < max_repair_rounds:
                messages.append({"role": "assistant", "content": raw_text[:12000] if raw_text else "{}"})
                repair_msg = (
                    f"Stage-1 verification FAILED at round {rnd}.\n"
                    f"Structured diagnostics:\n{json.dumps(diag, indent=2)}\n\n"
                    "Fix the exact root cause in mjcf_xml, dynamic_step_code, oracle_code, or scorer_code "
                    "and return the complete repaired JSON object."
                )
                messages.append({"role": "user", "content": repair_msg})

        if final_spec is not None:
            (tdir / "spec.json").write_text(json.dumps(final_spec, indent=2), encoding="utf-8")
            (tdir / "scene.xml").write_text(final_spec["mjcf_xml"], encoding="utf-8")

        records.append({
            "task_id": tid,
            "category": item["category"],
            "passed_stage1": passed,
            "pass_round": pass_round,
            "num_attempts": len(attempts),
            "occlusion_gate_catches": task_occ_catches,
            "attempts": attempts,
        })

    n_total = len(records)
    pass_at_1 = sum(1 for r in records if r["passed_stage1"] and r["pass_round"] == 0)
    pass_at_k = sum(1 for r in records if r["passed_stage1"])
    initially_failed = [r for r in records if not (r["passed_stage1"] and r["pass_round"] == 0)]
    repaired = [r for r in initially_failed if r["passed_stage1"]]
    repair_recovery_rate = (len(repaired) / len(initially_failed)) if initially_failed else 1.0

    summary = {
        "pipeline_version": "v2",
        "synthesizer_model": model,
        "synthesizer_url": base_url,
        "max_repair_rounds": max_repair_rounds,
        "n_total": n_total,
        "pass_at_1_count": pass_at_1,
        "pass_at_1_rate": pass_at_1 / max(1, n_total),
        "pass_at_k_count": pass_at_k,
        "pass_at_k_rate": pass_at_k / max(1, n_total),
        "initially_failed_count": len(initially_failed),
        "repaired_count": len(repaired),
        "repair_recovery_rate": repair_recovery_rate,
        "occlusion_gate_catches": occlusion_gate_catches,
        "records": records,
    }
    (out_dir / "synthesis_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[Synthesizer v2 Summary] Pass@1={pass_at_1}/{n_total} ({summary['pass_at_1_rate']:.1%}), "
        f"Pass@{max_repair_rounds+1}={pass_at_k}/{n_total} ({summary['pass_at_k_rate']:.1%}), "
        f"RepairRecovery={len(repaired)}/{len(initially_failed)} ({repair_recovery_rate:.1%}), "
        f"OcclusionGateCatches={occlusion_gate_catches}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/data/tangzh/skydive_lab/p1_agentic_timebench/v2")
    ap.add_argument("--base-url", default=DEFAULT_SYNTH_URL)
    ap.add_argument("--model", default=DEFAULT_SYNTH_MODEL)
    ap.add_argument("--max-repair-rounds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    synthesize_all(
        Path(args.out_dir),
        base_url=args.base_url,
        model=args.model,
        max_repair_rounds=args.max_repair_rounds,
        task_limit=(args.limit if args.limit > 0 else None),
    )


if __name__ == "__main__":
    main()
