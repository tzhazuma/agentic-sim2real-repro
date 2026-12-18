#!/usr/bin/env python3
"""rt_bench_v2: Stage-2 Offline vs Multi-Scale Real-Time CUA/RUA Benchmark.

Improvements over rt_bench.py (kept read-only untouched):
1. Fixes --nonperiodic accidental hits via tighter tolerances (13px object, 12px finger,
   28px bin/goal) + invalid-click cooldown (0.35s) & score penalty.
2. Adds two Stage-2 tasks: `drag_to_goal` and `multi_stage_key`, alongside
   `click_grasp_moving` and `dexterous_sequence`.
3. Supports 5 timing regimes: `offline`, `0.25x`, `1.0x`, `2.0x`, `4.0x`.
4. Computes RUABench-aligned metrics: `SR`, `Score (0-100)`, `AT-Score` (both `[0,1]`
   and `0-100`), `parse_failure_rate`, `TTFT` (mean/P50/P95), `latency` (mean/P50/P95),
   prompt/completion/total tokens, frame-diff skips, and fast-slow escalations.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from backend_router import BackendRouter, RouterOptions, get_preset

W = H = 480
DT = 1.0 / 30.0
MAX_ACTIONS = 10
MAX_SIM_TIME_S = 12.0

OBJ_TOL_PX = 13.0     # tightened from 28px -> 13px (within 12-14px target)
FINGER_TOL_PX = 12.0  # tightened from 20px -> 12px
BIN_TOL_PX = 28.0     # tightened from 42px -> 28px
MISS_COOLDOWN_S = 0.35
MISS_PENALTY_PTS = 5

REGIME_SCALES: Dict[str, Optional[float]] = {
    "offline": None,
    "0.25x": 0.25,
    "1.0x": 1.0,
    "2.0x": 2.0,
    "4.0x": 4.0,
}

COLORS = {
    "object": (220, 45, 45),
    "bin": (35, 160, 70),
    "finger": (40, 95, 220),
    "dock": (40, 110, 225),
}


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class Obj:
    x: float
    y: float
    r: float
    color: tuple
    name: str
    motion: str = "orbit"
    speed: float = 1.0
    phase: float = 0.0
    base: tuple = (0.0, 0.0)
    amplitude: tuple = (0.0, 0.0)

    def pos(self, t: float) -> Tuple[float, float]:
        if self.motion == "orbit":
            ang = self.phase + self.speed * t
            x = self.base[0] + self.amplitude[0] * math.cos(ang)
            y = self.base[1] + self.amplitude[1] * math.sin(ang * 1.3)
        elif self.motion == "lissajous":
            # Chirped golden-ratio frequency: eliminates periodic aliasing
            x = self.base[0] + self.amplitude[0] * math.cos(
                self.phase + self.speed * t + 0.45 * t * t
            )
            y = self.base[1] + self.amplitude[1] * math.sin(
                1.3 * self.phase + self.speed * 1.618033988749895 * t + 0.30 * t * t
            )
        else:
            x, y = self.x, self.y
        return (float(x), float(y))


def compute_at_score(
    events: List[Dict[str, Any]],
    horizon_s: float,
    verdict: bool,
) -> Dict[str, Optional[float]]:
    """RUABench anytime.py right-continuous monotonic integral over [0, horizon_s]."""
    if horizon_s <= 0 or not events:
        return {"at_score_01": 0.0, "at_score_100": 0.0, "area_wall_s": 0.0, "horizon_s": horizon_s}
    height = 0
    area = 0.0
    for ev in events:
        t = min(max(0.0, float(ev["wall_s"])), horizon_s)
        sc = int(ev["score"])
        st = ev["status"]
        new_height = 100 if st == "success" else max(height, min(99, sc))
        if new_height > height:
            area += ((new_height - height) / 100.0) * max(0.0, horizon_s - t)
            height = new_height
    at_01 = area / horizon_s
    return {
        "at_score_01": round(at_01, 4),
        "at_score_100": round(at_01 * 100.0, 2),
        "area_wall_s": round(area, 4),
        "horizon_s": round(horizon_s, 4),
    }


class TaskEnvV2:
    """Stage-2 2D Real-Time CUA benchmark environment."""

    TASKS = ("click_grasp_moving", "dexterous_sequence", "drag_to_goal", "multi_stage_key")

    def __init__(self, task: str = "click_grasp_moving", seed: int = 0, regime: str = "offline", nonperiodic: bool = True):
        if task not in self.TASKS:
            raise ValueError(f"Unknown task '{task}', expected one of {self.TASKS}")
        if regime not in REGIME_SCALES:
            raise ValueError(f"Unknown regime '{regime}', expected one of {list(REGIME_SCALES)}")
        self.task = task
        self.regime = regime
        self.time_scale = REGIME_SCALES[regime]
        self.nonperiodic = nonperiodic
        self.rng = np.random.default_rng(seed)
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
        self.cursor = (W / 2.0, H / 2.0)
        self.stage = 0
        self.invalid_clicks = 0
        self.penalty_pts = 0
        self.raw_milestone_score = 0
        self.events: List[Any] = []

        motion = "lissajous" if self.nonperiodic else "orbit"
        ang = float(self.rng.uniform(0, 2 * math.pi))
        spd = float(self.rng.uniform(1.6, 2.3))

        if self.task == "click_grasp_moving":
            self.objects = [
                Obj(W / 2, H / 2, 16, COLORS["object"], "object", motion, speed=spd, phase=ang, base=(W / 2, H / 2), amplitude=(150, 115)),
                Obj(float(self.rng.uniform(80, W - 80)), float(self.rng.uniform(80, H - 80)), 26, COLORS["bin"], "bin", "fixed"),
            ]
        elif self.task == "dexterous_sequence":
            self.objects = [
                Obj(W / 2, H / 2, 16, COLORS["object"], "object", motion, speed=spd, phase=ang, base=(W / 2, H / 2), amplitude=(140, 105)),
                Obj(W / 2, H / 2, 10, COLORS["finger"], "finger0", motion, speed=2.4, phase=0.0, base=(W / 2, H / 2), amplitude=(140, 105)),
                Obj(W / 2, H / 2, 10, COLORS["finger"], "finger1", motion, speed=2.4, phase=2.1, base=(W / 2, H / 2), amplitude=(140, 105)),
                Obj(W / 2, H / 2, 10, COLORS["finger"], "finger2", motion, speed=2.4, phase=4.2, base=(W / 2, H / 2), amplitude=(140, 105)),
                Obj(float(self.rng.uniform(80, W - 80)), float(self.rng.uniform(80, H - 80)), 26, COLORS["bin"], "bin", "fixed"),
            ]
        elif self.task == "drag_to_goal":
            self.objects = [
                Obj(W / 2, H / 2, 16, COLORS["object"], "object", motion, speed=spd, phase=ang, base=(W / 2, H / 2), amplitude=(145, 110)),
                Obj(float(self.rng.uniform(90, W - 90)), float(self.rng.uniform(90, H - 90)), 26, COLORS["bin"], "goal", "fixed"),
            ]
        elif self.task == "multi_stage_key":
            self.objects = [
                Obj(W / 2, H / 2, 16, COLORS["object"], "object", motion, speed=spd, phase=ang, base=(W / 2, H / 2), amplitude=(140, 105)),
                Obj(W / 2, H / 2, 14, COLORS["dock"], "dock", motion, speed=spd * 0.9, phase=ang + 2.4, base=(W / 2, H / 2), amplitude=(130, 100)),
                Obj(float(self.rng.uniform(80, W - 80)), float(self.rng.uniform(80, H - 80)), 26, COLORS["bin"], "bin", "fixed"),
            ]

    def bin_pos(self) -> Tuple[float, float]:
        return self.objects[-1].pos(self.t)

    def advance_thinking(self, wall_dt: float) -> None:
        """Advance wall clock and (if online regime) simulation clock during inference."""
        wall_dt = max(0.0, float(wall_dt))
        self.wall_t += wall_dt
        if self.time_scale is not None and not self.done:
            self.t += wall_dt * self.time_scale

    def advance_sim_tick(self, sim_dt: float) -> None:
        """Advance simulation clock for physical action commit/cooldown."""
        if sim_dt > 0 and not self.done:
            self.t += sim_dt
            if self.time_scale is not None:
                self.wall_t += sim_dt / self.time_scale
            else:
                self.wall_t += sim_dt

    def current_score(self) -> int:
        if self.success:
            return 100
        return max(0, min(99, self.raw_milestone_score - self.penalty_pts))

    def current_instruction(self) -> str:
        if self.task == "click_grasp_moving":
            if self.stage == 0:
                return "Click the moving RED object center to grasp it."
            return "Click the green BIN circle to place the grasped object."
        if self.task == "dexterous_sequence":
            if self.stage < 3:
                return f"Click the bright dark-blue active finger marker F{self.stage} (not faded ones)."
            return "Click the green BIN circle to complete placement."
        if self.task == "drag_to_goal":
            return (
                "Perform a single DRAG from the moving RED object (x1,y1) to the green GOAL circle (x2,y2): "
                '{"kind":"drag","x1":...,"y1":...,"x2":...,"y2":...}'
            )
        if self.task == "multi_stage_key":
            if self.stage == 0:
                return "Stage 0: Click the moving RED object center."
            if self.stage == 1:
                return 'Stage 1: Press key "space" to arm tool -> {"kind":"key","key":"space"}'
            if self.stage == 2:
                return "Stage 2: Click the moving BLUE dock circle."
            return 'Stage 3: Press key "enter" to finish -> {"kind":"key","key":"enter"}'
        return ""

    def render(self) -> Image.Image:
        img = Image.new("RGB", (W, H), (246, 246, 248))
        d = ImageDraw.Draw(img)
        for x in range(0, W, 40):
            d.line([(x, 0), (x, H)], fill=(232, 234, 238), width=1)
        for y in range(0, H, 40):
            d.line([(0, y), (W, y)], fill=(232, 234, 238), width=1)

        binp = self.bin_pos()
        label = "GOAL" if self.task == "drag_to_goal" else "BIN"
        d.ellipse([binp[0] - 28, binp[1] - 28, binp[0] + 28, binp[1] + 28], outline=COLORS["bin"], width=5)
        d.text((binp[0] - 12, binp[1] - 6), label, fill=COLORS["bin"])

        if self.task == "dexterous_sequence":
            for i in range(1, 4):
                p = self.objects[i].pos(self.t)
                active = self.stage == i - 1
                col = COLORS["finger"] if active else (180, 195, 235)
                d.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], fill=col)
                d.text((p[0] + 10, p[1] - 8), f"F{i-1}", fill=(30, 30, 30))
        elif self.task == "multi_stage_key":
            dp = self.objects[1].pos(self.t)
            d.ellipse([dp[0] - 13, dp[1] - 13, dp[0] + 13, dp[1] + 13], fill=COLORS["dock"])
            d.text((dp[0] + 14, dp[1] - 7), "DOCK", fill=(20, 40, 140))

        p = self.objects[0].pos(self.t)
        if self.attached:
            p = self.cursor
        d.ellipse([p[0] - 15, p[1] - 15, p[0] + 15, p[1] + 15], fill=COLORS["object"])

        # Gripper cursor
        cx, cy = self.cursor
        d.line([(cx - 12, cy - 12), (cx - 3, cy - 3)], fill=(20, 20, 20), width=2)
        d.line([(cx + 12, cy - 12), (cx + 3, cy - 3)], fill=(20, 20, 20), width=2)
        d.line([(cx, cy), (cx, cy + 14)], fill=(20, 20, 20), width=2)

        hud = f"t={self.t:5.2f}s s={self.stage} miss={self.invalid_clicks}"
        if self.task == "multi_stage_key":
            if self.stage == 1:
                hud += "  [PRESS KEY: space]"
            elif self.stage == 3:
                hud += "  [PRESS KEY: enter]"
        d.text((8, 8), hud, fill=(30, 30, 30))
        return img

    def frame_array(self) -> np.ndarray:
        return np.asarray(self.render())

    def act(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bool]]:
        if self.done:
            return self.info(), None
        self.steps += 1
        kind = action.get("kind", "click")
        hit: Optional[bool] = None

        if kind == "noop":
            self.events.append(("noop", None))
        elif kind == "click":
            x, y = float(action.get("x", W / 2)), float(action.get("y", H / 2))
            self.cursor = (x, y)
            hit = self._handle_click(x, y)
            self.events.append(("click", round(x, 1), round(y, 1), hit))
        elif kind == "drag":
            x1, y1 = float(action.get("x1", 0)), float(action.get("y1", 0))
            x2, y2 = float(action.get("x2", 0)), float(action.get("y2", 0))
            self.cursor = (x1, y1)
            hit = self._handle_drag(x1, y1, x2, y2)
            self.cursor = (x2, y2)
            self.events.append(("drag", round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), hit))
        elif kind == "key":
            key = str(action.get("key", "")).lower().strip()
            hit = self._handle_key(key)
            self.events.append(("key", key, hit))
        else:
            hit = False
            self.events.append(("unknown", kind, False))

        if hit is False:
            self.invalid_clicks += 1
            self.penalty_pts += MISS_PENALTY_PTS
            # Misclick recovery cooldown in real-time regimes prevents blind-click spam
            if self.time_scale is not None:
                self.advance_sim_tick(MISS_COOLDOWN_S * self.time_scale)

        if (self.steps >= MAX_ACTIONS or self.t >= MAX_SIM_TIME_S) and not self.done:
            self.done = True
        return self.info(), hit

    def _handle_click(self, x: float, y: float) -> bool:
        if self.task == "click_grasp_moving":
            if self.stage == 0:
                obj = self.objects[0].pos(self.t)
                if _dist((x, y), obj) <= OBJ_TOL_PX:
                    self.attached = True
                    self.stage = 1
                    self.raw_milestone_score = 50
                    self.cursor = obj
                    return True
                return False
            if self.stage == 1:
                bp = self.bin_pos()
                if _dist((x, y), bp) <= BIN_TOL_PX:
                    self.cursor = bp
                    self.attached = False
                    self.stage = 2
                    self.raw_milestone_score = 100
                    self.success = True
                    self.done = True
                    return True
                return False
        elif self.task == "dexterous_sequence":
            if self.stage < 3:
                obj = self.objects[1 + self.stage].pos(self.t)
                if _dist((x, y), obj) <= FINGER_TOL_PX:
                    self.stage += 1
                    self.raw_milestone_score = self.stage * 25
                    if self.stage == 3:
                        self.attached = True
                    return True
                return False
            if self.stage == 3:
                bp = self.bin_pos()
                if _dist((x, y), bp) <= BIN_TOL_PX:
                    self.cursor = bp
                    self.attached = False
                    self.stage = 4
                    self.raw_milestone_score = 100
                    self.success = True
                    self.done = True
                    return True
                return False
        elif self.task == "drag_to_goal":
            # Clicking alone cannot finish drag_to_goal; allow partial grasp credit only on hit
            if self.stage == 0:
                obj = self.objects[0].pos(self.t)
                if _dist((x, y), obj) <= OBJ_TOL_PX:
                    self.attached = True
                    self.stage = 1
                    self.raw_milestone_score = max(self.raw_milestone_score, 40)
                    return True
                return False
            if self.stage == 1:
                bp = self.bin_pos()
                if _dist((x, y), bp) <= BIN_TOL_PX:
                    self.attached = False
                    self.stage = 2
                    self.raw_milestone_score = 100
                    self.success = True
                    self.done = True
                    return True
                return False
        elif self.task == "multi_stage_key":
            if self.stage == 0:
                obj = self.objects[0].pos(self.t)
                if _dist((x, y), obj) <= OBJ_TOL_PX:
                    self.stage = 1
                    self.raw_milestone_score = 30
                    return True
                return False
            if self.stage == 2:
                dp = self.objects[1].pos(self.t)
                if _dist((x, y), dp) <= OBJ_TOL_PX:
                    self.stage = 3
                    self.raw_milestone_score = 75
                    return True
                return False
            return False
        return False

    def _handle_drag(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        if self.task == "drag_to_goal":
            obj = self.objects[0].pos(self.t)
            bp = self.bin_pos()
            if _dist((x1, y1), obj) <= OBJ_TOL_PX:
                self.raw_milestone_score = max(self.raw_milestone_score, 40)
                if _dist((x2, y2), bp) <= BIN_TOL_PX:
                    self.stage = 2
                    self.raw_milestone_score = 100
                    self.success = True
                    self.done = True
                    return True
                self.attached = True
                self.stage = 1
                return True
            return False
        return self._handle_click(x1, y1)

    def _handle_key(self, key: str) -> bool:
        if self.task == "multi_stage_key":
            if self.stage == 1 and key in ("space", " "):
                self.stage = 2
                self.raw_milestone_score = 50
                return True
            if self.stage == 3 and key in ("enter", "return"):
                self.stage = 4
                self.raw_milestone_score = 100
                self.success = True
                self.done = True
                return True
            return False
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


def _find_centroid(arr: np.ndarray, color: Tuple[int, int, int], tol: int = 40) -> Optional[Tuple[float, float]]:
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    mask = (abs(r - color[0]) <= tol) & (abs(g - color[1]) <= tol) & (abs(b - color[2]) <= tol)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


class ScriptedPixelAgentV2:
    """Fast pixel-servo baseline covering all 4 Stage-2 tasks."""

    name = "pixel_servo_v2"

    def act(self, env: TaskEnvV2) -> Dict[str, Any]:
        arr = env.frame_array()
        if env.task == "click_grasp_moving":
            p = _find_centroid(arr, COLORS["object"] if env.stage == 0 else COLORS["bin"])
            return {"kind": "click", "x": p[0], "y": p[1]} if p else {"kind": "noop"}
        if env.task == "dexterous_sequence":
            if env.stage < 3:
                p = _find_centroid(arr, COLORS["finger"], tol=25)
            else:
                p = _find_centroid(arr, COLORS["bin"])
            return {"kind": "click", "x": p[0], "y": p[1]} if p else {"kind": "noop"}
        if env.task == "drag_to_goal":
            p1 = _find_centroid(arr, COLORS["object"])
            p2 = _find_centroid(arr, COLORS["bin"])
            if p1 and p2:
                return {"kind": "drag", "x1": p1[0], "y1": p1[1], "x2": p2[0], "y2": p2[1]}
            return {"kind": "noop"}
        if env.task == "multi_stage_key":
            if env.stage == 0:
                p = _find_centroid(arr, COLORS["object"])
                return {"kind": "click", "x": p[0], "y": p[1]} if p else {"kind": "noop"}
            if env.stage == 1:
                return {"kind": "key", "key": "space"}
            if env.stage == 2:
                p = _find_centroid(arr, COLORS["dock"], tol=30)
                return {"kind": "click", "x": p[0], "y": p[1]} if p else {"kind": "noop"}
            return {"kind": "key", "key": "enter"}
        return {"kind": "noop"}


class BlindRandomAgent:
    """Adversarial sanity-check agent emitting random clicks to verify low accidental-hit rate."""

    name = "blind_random"

    def __init__(self, seed: int = 999):
        self.rng = np.random.default_rng(seed)

    def act(self, env: TaskEnvV2) -> Dict[str, Any]:
        return {
            "kind": "click",
            "x": float(self.rng.uniform(40, W - 40)),
            "y": float(self.rng.uniform(40, H - 40)),
        }


def run_episode(
    task: str,
    seed: int,
    regime: str,
    agent: Any,
    latency_s: float = 0.0,
    nonperiodic: bool = True,
) -> Dict[str, Any]:
    env = TaskEnvV2(task=task, seed=seed, regime=regime, nonperiodic=nonperiodic)
    if isinstance(agent, BackendRouter):
        agent.reset_episode()

    trace = [{"wall_s": 0.0, "sim_s": 0.0, "score": 0, "status": "running"}]
    latencies: List[float] = []
    ttfts: List[float] = []
    prompt_toks = 0
    comp_toks = 0
    total_toks = 0
    parse_fails = 0
    fdiff_skips = 0
    escalations = 0
    calls = 0

    while not env.done and env.steps < MAX_ACTIONS and env.t < MAX_SIM_TIME_S:
        img = env.render()
        if isinstance(agent, BackendRouter):
            tel = agent.predict(
                img=img,
                instruction=env.current_instruction(),
                sim_t=env.t,
                stage=env.stage,
                complex_stage=(env.task in ("dexterous_sequence", "multi_stage_key") and env.stage >= 1),
            )
            calls += 1
            wall_dt = tel.total_s
            latencies.append(tel.total_s)
            ttfts.append(tel.ttft_s)
            prompt_toks += tel.prompt_tokens
            comp_toks += tel.completion_tokens
            total_toks += tel.total_tokens
            if not tel.parse_ok:
                parse_fails += 1
            if tel.skipped_by_frame_diff:
                fdiff_skips += 1
            if tel.escalated:
                escalations += 1
            action = tel.parsed_action if tel.parsed_action is not None else {"kind": "noop"}
            env.advance_thinking(wall_dt)
            info, hit = env.act(action)
            agent.record_outcome(sim_t=env.t, stage=env.stage, action=action, hit=hit, img=img)
        else:
            action = agent.act(env)
            calls += 1
            latencies.append(latency_s)
            ttfts.append(latency_s)
            env.advance_thinking(latency_s)
            info, _ = env.act(action)

        if env.time_scale is None and not env.done:
            env.advance_sim_tick(0.05)

        trace.append({
            "wall_s": round(env.wall_t, 4),
            "sim_s": round(env.t, 4),
            "score": info["score"],
            "status": "success" if info["success"] else "running",
        })

    scale = env.time_scale if env.time_scale is not None else 1.0
    horizon_s = MAX_SIM_TIME_S / scale
    at_info = compute_at_score(trace, horizon_s=horizon_s, verdict=env.success)

    return {
        "task": task,
        "seed": seed,
        "regime": regime,
        "nonperiodic": nonperiodic,
        "agent": agent.name,
        "success": env.success,
        "score": env.current_score(),
        "at_score_01": at_info["at_score_01"],
        "at_score_100": at_info["at_score_100"],
        "steps": env.steps,
        "invalid_clicks": env.invalid_clicks,
        "sim_time": round(env.t, 3),
        "wall_time": round(env.wall_t, 3),
        "calls": calls,
        "parse_fails": parse_fails,
        "fdiff_skips": fdiff_skips,
        "escalations": escalations,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "latencies": latencies,
        "ttfts": ttfts,
    }


def summarize_episodes(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    lats = [x for r in rows for x in r["latencies"]]
    ttfts = [x for r in rows for x in r["ttfts"]]
    calls = sum(r["calls"] for r in rows)
    pfails = sum(r["parse_fails"] for r in rows)
    skips = sum(r["fdiff_skips"] for r in rows)
    escs = sum(r["escalations"] for r in rows)
    return {
        "n": len(rows),
        "sr": round(float(np.mean([r["success"] for r in rows])), 4),
        "score": round(float(np.mean([r["score"] for r in rows])), 2),
        "at_score_01": round(float(np.mean([r["at_score_01"] for r in rows])), 4),
        "at_score_100": round(float(np.mean([r["at_score_100"] for r in rows])), 2),
        "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
        "mean_invalid_clicks": round(float(np.mean([r["invalid_clicks"] for r in rows])), 2),
        "parse_failure_rate": round(pfails / max(1, calls), 4),
        "frame_diff_skip_rate": round(skips / max(1, calls), 4),
        "escalation_rate": round(escs / max(1, calls), 4),
        "mean_ttft_s": round(float(np.mean(ttfts)), 4) if ttfts else 0.0,
        "p50_ttft_s": round(float(np.percentile(ttfts, 50)), 4) if ttfts else 0.0,
        "p95_ttft_s": round(float(np.percentile(ttfts, 95)), 4) if ttfts else 0.0,
        "mean_latency_s": round(float(np.mean(lats)), 4) if lats else 0.0,
        "p50_latency_s": round(float(np.percentile(lats, 50)), 4) if lats else 0.0,
        "p95_latency_s": round(float(np.percentile(lats, 95)), 4) if lats else 0.0,
        "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rows])), 1),
        "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in rows])), 1),
        "mean_total_tokens": round(float(np.mean([r["total_tokens"] for r in rows])), 1),
        "mean_prompt_tokens_per_step": round(float(sum(r["prompt_tokens"] for r in rows) / max(1, calls)), 1),
        "mean_total_tokens_per_step": round(float(sum(r["total_tokens"] for r in rows) / max(1, calls)), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rt_v2_results.json")
    ap.add_argument("--tasks", default="click_grasp_moving,dexterous_sequence,drag_to_goal,multi_stage_key")
    ap.add_argument("--regimes", default="offline,0.25x,1.0x,2.0x,4.0x")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--latencies", default="0,0.5,1,2")
    ap.add_argument("--sweep-only", action="store_true")
    ap.add_argument("--backend", default="qwen3-vl-4b", help="Primary preset or none")
    ap.add_argument("--slow-backend", default="qwen4-basalt")
    ap.add_argument("--rcr", action="store_true", default=True)
    ap.add_argument("--no-rcr", dest="rcr", action="store_false")
    ap.add_argument("--frame-diff", action="store_true")
    ap.add_argument("--fast-slow", action="store_true")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    lats = [float(x) for x in args.latencies.split(",") if x.strip()]

    out: Dict[str, Any] = {"config": vars(args), "scripted_sweep": {}, "blind_sanity": {}, "vlm": {}}

    # 1) Scripted + Blind-Random sanity check across tasks & regimes
    for task in tasks:
        blind_rows = [run_episode(task, seed=900 + i, regime="1.0x", agent=BlindRandomAgent(seed=900 + i), latency_s=0.5) for i in range(10)]
        out["blind_sanity"][task] = summarize_episodes(blind_rows)
        for regime in regimes:
            for lat in lats:
                if regime == "offline" and lat not in (0.0, 1.0):
                    continue
                rows = [run_episode(task, seed=1000 + i, regime=regime, agent=ScriptedPixelAgentV2(), latency_s=lat) for i in range(args.episodes)]
                key = f"{task}|{regime}|{lat}"
                out["scripted_sweep"][key] = summarize_episodes(rows)

    if not args.sweep_only:
        opts = RouterOptions(
            enable_rcr=args.rcr,
            enable_frame_diff=args.frame_diff,
            enable_fast_slow=args.fast_slow,
        )
        primary = get_preset(args.backend)
        slow = get_preset(args.slow_backend) if args.fast_slow else None
        router = BackendRouter(primary=primary, slow=slow, options=opts)
        for task in tasks:
            for regime in regimes:
                rows = [run_episode(task, seed=2000 + i, regime=regime, agent=router) for i in range(args.episodes)]
                key = f"{router.name}|{task}|{regime}"
                out["vlm"][key] = summarize_episodes(rows)
                print(key, out["vlm"][key], flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
