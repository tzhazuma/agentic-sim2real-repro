#!/usr/bin/env python3
"""Non-destructive multi-backend wrapper around upstream NanoSkydive (oss/NanoSkydive).

Imports `/data/tangzh/skydive_lab/oss/NanoSkydive/robot.py` and `nano.py` via `sys.path`
without modifying a single byte of the upstream repository.

Features:
1. Fixes NanoSkydive's `self.grid` bug for non-Gemini models (`coord_mode="normalized_1000"`),
   while keeping `coord_mode="broken_upstream"` available as an explicit ablation baseline.
2. Supports all 4 built-in NanoSkydive MuJoCo tabletop tasks:
     - `put`:   "put the red block on the blue pad"
     - `sort`:  "sort the blocks onto their pads"
     - `stack`: "put the red block on the green block"
     - `tower`: "put the green block on the blue block and the red block on the green block"
3. Adds `--realtime` unpaused Moving-Block MuJoCo mode (`realtime_put`, `realtime_sort`, etc.):
   unplaced blocks drift continuously on the tabletop during VLM inference (`sim_dt = wall_dt * time_scale`),
   directly exposing VLM latency vs Pre-Gate fast-path tracking.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

_NANO_DIR = "/data/tangzh/skydive_lab/oss/NanoSkydive"
if _NANO_DIR not in sys.path:
    sys.path.insert(0, _NANO_DIR)

_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

import nano as nano_mod  # noqa: E402
import robot as nano_robot  # noqa: E402
from backend_router import BackendRouter, OpenAIBackendClient, RouterOptions, encode_image_b64, get_preset  # noqa: E402
from pregate_router import PreGateRouter, UITARSAdapter  # noqa: E402
from rt_bench_v2 import compute_at_score  # noqa: E402


TASK_PROMPTS: Dict[str, str] = {
    "put": "put the red block on the blue pad",
    "sort": "sort the blocks onto their pads",
    "stack": "put the red block on the green block",
    "tower": "put the green block on the blue block and the red block on the green block",
}

MAX_ACTIONS = 10
MAX_SIM_TIME_S = 24.0
OFFLINE_AT_HORIZON_S = 30.0
MISS_COOLDOWN_S = 0.25


class NanoSkydiveMultiBackendEnv:
    """Non-destructive wrapper over upstream `robot.Robot` supporting real-time moving blocks."""

    def __init__(
        self,
        task: str = "put",
        seed: int = 0,
        realtime: bool = False,
        time_scale: float = 1.0,
        drift_speed_mps: float = 0.09,
    ):
        if task not in TASK_PROMPTS:
            raise ValueError(f"Unknown task '{task}'. Expected one of {list(TASK_PROMPTS)}")
        self.task_name = task
        self.instruction_base = TASK_PROMPTS[task]
        self.seed = seed
        self.realtime = realtime
        self.time_scale = float(time_scale) if realtime else 0.0
        self.drift_speed_mps = float(drift_speed_mps)

        self.robot = nano_robot.Robot(SimpleNamespace(seed=seed, video=None))
        self._drift_anchors: Dict[str, np.ndarray] = {}
        self._drift_phases: Dict[str, float] = {}
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None and seed != self.seed:
            self.robot.r.close()
            self.seed = seed
            self.robot = nano_robot.Robot(SimpleNamespace(seed=seed, video=None))
        self.robot.reset(self.instruction_base)
        self.wall_t = 0.0
        self.sim_t = 0.0
        self.steps = 0
        self.invalid_actions = 0
        self.penalty_pts = 0
        self.done = False
        self.success = False

        rng = np.random.default_rng(self.seed + 101)
        self._drift_anchors.clear()
        self._drift_phases.clear()
        for c in nano_robot.COLOURS:
            pos = self.robot.d.body(c).xpos[:2].copy()
            self._drift_anchors[c] = pos
            self._drift_phases[c] = float(rng.uniform(0.0, 2.0 * math.pi))

    def close(self) -> None:
        self.robot.close()

    def _clause_satisfied(self, a: str, b: str, kind: str) -> bool:
        target_pos = self.robot.m.geom(b + " pad").pos if kind == "pad" else self.robot.d.body(b).xpos
        gap = self.robot.d.body(a).xpos - target_pos
        if kind == "pad":
            return bool(np.hypot(*gap[:2]) < nano_robot.PAD)
        return bool(np.hypot(*gap[:2]) < nano_robot.S and abs(gap[2] - 2 * nano_robot.S) < nano_robot.S / 2)

    def satisfied_count(self) -> int:
        return sum(1 for g in self.robot.goal if self._clause_satisfied(*g))

    def current_score(self) -> int:
        if self.robot.done():
            return 100
        n_goal = max(1, len(self.robot.goal))
        raw = int(round(90.0 * self.satisfied_count() / n_goal))
        return max(0, min(99, raw - self.penalty_pts))

    def current_stage(self) -> int:
        return self.satisfied_count()

    def current_instruction(self) -> str:
        help_short = (
            "Top-down 512x512 MuJoCo table. Blocks are SMALL bright solid squares (red/green/blue); "
            "pads are LARGE pale pastel circles. Only DRAG moves blocks: drag(x1,y1,x2,y2) lifts the "
            "block at (x1,y1) and places it at (x2,y2)."
        )
        return f"{self.instruction_base}. ({help_short})"

    def _movable_blocks(self) -> set[str]:
        """Blocks not yet resting at their goal destination continue drifting in --realtime mode."""
        settled = {a for (a, b, kind) in self.robot.goal if self._clause_satisfied(a, b, kind)}
        # In tower/stack, keep base block settled if second clause depends on it once placed, or drift target
        movable = set()
        for (a, b, kind) in self.robot.goal:
            if a not in settled:
                movable.add(a)
        return movable

    def _step_realtime_drift(self, sim_dt: float) -> None:
        if sim_dt <= 0 or not self.realtime:
            return
        movable = self._movable_blocks()
        # Smooth bounded figure-8 / orbital drift on tabletop (keeps z=S and within [-0.21, 0.21])
        dt_step = self.robot.m.opt.timestep
        n_ticks = max(1, int(round(sim_dt / dt_step)))
        radius = 0.055  # 5.5cm drift radius around anchor; v_max = radius * omega
        omega = self.drift_speed_mps / max(1e-4, radius)
        for _ in range(n_ticks):
            t_cur = self.robot.d.time + dt_step
            for c in movable:
                if c == self.robot.held:
                    continue
                anc = self._drift_anchors[c]
                ph = self._drift_phases[c]
                # Chirped non-periodic drift so periodic aliasing cannot occur
                ang = ph + omega * t_cur + 0.15 * t_cur * t_cur
                nx = float(np.clip(anc[0] + radius * math.cos(ang), -0.22, 0.22))
                ny = float(np.clip(anc[1] + radius * math.sin(1.37 * ang), -0.22, 0.22))
                j = self.robot.d.joint(c)
                j.qpos[0] = nx
                j.qpos[1] = ny
                j.qpos[2] = nano_robot.S
                j.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                j.qvel[:] = 0.0
            mujoco.mj_step(self.robot.m, self.robot.d)

    def advance_thinking(self, wall_dt: float) -> None:
        wall_dt = max(0.0, float(wall_dt))
        self.wall_t += wall_dt
        if self.realtime and not self.done:
            sim_dt = wall_dt * self.time_scale
            self.sim_t += sim_dt
            self._step_realtime_drift(sim_dt)

    def render(self) -> Image.Image:
        raw = self.robot.observe()
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def act_pixels(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bool]]:
        if self.done:
            return self.info(), None
        self.steps += 1
        kind = action.get("kind", "noop")
        t_before = self.robot.d.time
        prev_sat = self.satisfied_count()
        hit: Optional[bool] = None

        if kind == "drag":
            coords = [
                int(round(float(action["x1"]))),
                int(round(float(action["y1"]))),
                int(round(float(action["x2"]))),
                int(round(float(action["y2"]))),
            ]
            fb = self.robot.act("drag", coords)
            hit = not fb.startswith("error")
        elif kind == "click":
            coords = [int(round(float(action["x"]))), int(round(float(action["y"])))]
            fb = self.robot.act("click", coords)
            # Hovering alone does not complete any block move
            hit = False
        else:
            fb = "error: invalid or noop action"
            hit = False

        sim_used = max(0.0, self.robot.d.time - t_before)
        self.sim_t += sim_used
        if self.realtime:
            self.wall_t += sim_used / max(1e-6, self.time_scale)
        else:
            self.wall_t += sim_used

        if not hit:
            self.invalid_actions += 1
            self.penalty_pts += 5
            if self.realtime:
                self.sim_t += MISS_COOLDOWN_S * self.time_scale
                self._step_realtime_drift(MISS_COOLDOWN_S * self.time_scale)
                self.wall_t += MISS_COOLDOWN_S

        # Check progress or goal completion
        if self.robot.done():
            self.success = True
            self.done = True
        elif self.satisfied_count() > prev_sat:
            hit = True

        if (self.steps >= MAX_ACTIONS or self.sim_t >= MAX_SIM_TIME_S) and not self.done:
            self.done = True
        return self.info(), hit

    def info(self) -> Dict[str, Any]:
        return {
            "done": self.done,
            "success": self.success,
            "score": self.current_score(),
            "steps": self.steps,
            "invalid_actions": self.invalid_actions,
            "sim_time": round(self.sim_t, 3),
            "wall_time": round(self.wall_t, 3),
            "feedback_satisfied": self.satisfied_count(),
            "goal_total": len(self.robot.goal),
        }


# ---------------------------------------------------------------------------
# Episode Runners: Upstream Unfixed Bug vs Grid-Fix+RCR vs PreGate Hetero
# ---------------------------------------------------------------------------

def _run_unfixed_upstream_episode(env: NanoSkydiveMultiBackendEnv, client: OpenAIBackendClient) -> Dict[str, Any]:
    """Reproduces NanoSkydive's self.grid=False bug for non-Gemini models (`qwen3-vl-4b`)."""
    # Upstream nano.py sets: self.grid = 'gemini' in self.name  -> False for qwen3-vl-4b
    broken_grid = "gemini" in client.cfg.model.lower()
    sys_prompt = nano_mod.decide_prompt(env.robot, grid=broken_grid, max_cmds=1)
    did: List[Tuple[str, str]] = []

    trace = [{"wall_s": 0.0, "sim_s": 0.0, "score": 0, "status": "running"}]
    lats, ttfts = [], []
    ptok = ctok = ttok = pfails = calls = 0

    while not env.done and env.steps < MAX_ACTIONS and env.sim_t < MAX_SIM_TIME_S:
        img = env.render()
        b64 = encode_image_b64(img)
        user_txt = f"Instruction: {env.instruction_base}\n"
        if did:
            user_txt += "Already executed:\n" + "".join(f"- {c} -> {f}\n" for c, f in did[-6:])
        res = client.chat(
            [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_txt},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    ],
                },
            ]
        )
        calls += 1
        lats.append(res["total_s"])
        ttfts.append(res["ttft_s"])
        ptok += res["prompt_tokens"]
        ctok += res["completion_tokens"]
        ttok += res["total_tokens"]

        env.advance_thinking(res["total_s"])
        first_line = (res["text"].strip().splitlines() or [""])[0]
        cmd = nano_mod.parse(first_line, env.robot.size, grid=broken_grid)
        if cmd is None or cmd[0] == "error" or cmd[0] not in ("drag", "click"):
            pfails += 1
            reason = cmd[1][0] if (cmd and cmd[0] == "error") else "unparsed"
            did.append((first_line[:60], f"rejected: {reason}"))
            info, _ = env.act_pixels({"kind": "noop"})
        else:
            verb, args = cmd
            if verb == "drag" and len(args) >= 4:
                act = {"kind": "drag", "x1": args[0], "y1": args[1], "x2": args[2], "y2": args[3]}
            else:
                act = {"kind": "click", "x": args[0], "y": args[1]}
            info, hit = env.act_pixels(act)
            did.append((first_line[:60], "ok" if hit else "miss"))

        trace.append({
            "wall_s": round(env.wall_t, 4),
            "sim_s": round(env.sim_t, 4),
            "score": info["score"],
            "status": "success" if info["success"] else "running",
        })

    horizon_s = (MAX_SIM_TIME_S / env.time_scale) if env.realtime else OFFLINE_AT_HORIZON_S
    at_info = compute_at_score(trace, horizon_s=horizon_s, verdict=env.success)
    return {
        "task": f"{env.task_name}{'_rt' if env.realtime else ''}",
        "seed": env.seed,
        "realtime": env.realtime,
        "agent": "qwen3-vl-4b_unfixed_grid",
        "success": env.success,
        "score": env.current_score(),
        "at_score_01": at_info["at_score_01"],
        "at_score_100": at_info["at_score_100"],
        "steps": env.steps,
        "invalid_clicks": env.invalid_actions,
        "sim_time": round(env.sim_t, 3),
        "wall_time": round(env.wall_t, 3),
        "calls": calls,
        "parse_fails": pfails,
        "fdiff_skips": 0,
        "escalations": 0,
        "fast_calls": 0,
        "slow_calls": calls,
        "skip_calls": 0,
        "pregate_ms": [],
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "total_tokens": ttok,
        "latencies": lats,
        "ttfts": ttfts,
    }


def _run_gridfix_rcr_episode(env: NanoSkydiveMultiBackendEnv, client: OpenAIBackendClient) -> Dict[str, Any]:
    """Fixed coord_mode='normalized_1000' + localdive UITARSAdapter + RCR on qwen3-vl-4b."""
    history_lines: List[str] = []
    trace = [{"wall_s": 0.0, "sim_s": 0.0, "score": 0, "status": "running"}]
    lats, ttfts = [], []
    ptok = ctok = ttok = pfails = calls = 0
    w, h = env.robot.size

    while not env.done and env.steps < MAX_ACTIONS and env.sim_t < MAX_SIM_TIME_S:
        img = env.render()
        b64 = encode_image_b64(img)
        rcr_txt = "\n".join(history_lines[-5:]) if history_lines else "# init"
        prompt = UITARSAdapter.build_prompt(
            instruction=f"{env.current_instruction()}\nStage: {env.current_stage()}/{len(env.robot.goal)}\nRCR:\n{rcr_txt}",
            allow_drag=True,
            allow_key=False,
        )
        res = client.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    ],
                }
            ]
        )
        calls += 1
        lats.append(res["total_s"])
        ttfts.append(res["ttft_s"])
        ptok += res["prompt_tokens"]
        ctok += res["completion_tokens"]
        ttok += res["total_tokens"]

        env.advance_thinking(res["total_s"])
        parsed, _ = UITARSAdapter.parse(res["text"], w, h)
        if parsed is None:
            pfails += 1
            act = {"kind": "noop"}
        else:
            act = parsed
        info, hit = env.act_pixels(act)
        history_lines.append(f"# s={env.current_stage()} act={res['text'].strip()[:60]} -> {'HIT' if hit else 'MISS'}")

        trace.append({
            "wall_s": round(env.wall_t, 4),
            "sim_s": round(env.sim_t, 4),
            "score": info["score"],
            "status": "success" if info["success"] else "running",
        })

    horizon_s = (MAX_SIM_TIME_S / env.time_scale) if env.realtime else OFFLINE_AT_HORIZON_S
    at_info = compute_at_score(trace, horizon_s=horizon_s, verdict=env.success)
    return {
        "task": f"{env.task_name}{'_rt' if env.realtime else ''}",
        "seed": env.seed,
        "realtime": env.realtime,
        "agent": "qwen3-vl-4b_gridfix_rcr",
        "success": env.success,
        "score": env.current_score(),
        "at_score_01": at_info["at_score_01"],
        "at_score_100": at_info["at_score_100"],
        "steps": env.steps,
        "invalid_clicks": env.invalid_actions,
        "sim_time": round(env.sim_t, 3),
        "wall_time": round(env.wall_t, 3),
        "calls": calls,
        "parse_fails": pfails,
        "fdiff_skips": 0,
        "escalations": 0,
        "fast_calls": 0,
        "slow_calls": calls,
        "skip_calls": 0,
        "pregate_ms": [],
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "total_tokens": ttok,
        "latencies": lats,
        "ttfts": ttfts,
    }


def _run_pregate_episode(env: NanoSkydiveMultiBackendEnv, router: PreGateRouter) -> Dict[str, Any]:
    """Runs PreGate heterogeneous router (fast 35B + slow 4B UITARSAdapter) on NanoSkydive."""
    router.reset_episode()
    trace = [{"wall_s": 0.0, "sim_s": 0.0, "score": 0, "status": "running"}]
    lats, ttfts, pg_ms = [], [], []
    ptok = ctok = ttok = pfails = skips = escs = fast_c = slow_c = calls = 0

    while not env.done and env.steps < MAX_ACTIONS and env.sim_t < MAX_SIM_TIME_S:
        img = env.render()
        tel = router.predict(
            img=img,
            instruction=env.current_instruction(),
            sim_t=env.sim_t,
            stage=env.current_stage(),
            time_scale=env.time_scale if env.realtime else 0.0,
            allow_drag=True,
            allow_key=False,
        )
        calls += 1
        lats.append(tel.total_s)
        ttfts.append(tel.ttft_s)
        pg_ms.append(tel.pregate_ms)
        ptok += tel.prompt_tokens
        ctok += tel.completion_tokens
        ttok += tel.total_tokens
        if not tel.parse_ok:
            pfails += 1
        if tel.route_taken == "skip":
            skips += 1
        elif tel.route_taken == "fast":
            fast_c += 1
        else:
            slow_c += 1
            escs += 1

        action = tel.parsed_action if tel.parsed_action is not None else {"kind": "noop"}
        env.advance_thinking(tel.total_s)
        info, hit = env.act_pixels(action)
        router.record_outcome(
            sim_t=env.sim_t,
            stage=env.current_stage(),
            action=action,
            hit=hit,
            img=img,
            used_route=tel.route_taken,
        )

        trace.append({
            "wall_s": round(env.wall_t, 4),
            "sim_s": round(env.sim_t, 4),
            "score": info["score"],
            "status": "success" if info["success"] else "running",
        })

    horizon_s = (MAX_SIM_TIME_S / env.time_scale) if env.realtime else OFFLINE_AT_HORIZON_S
    at_info = compute_at_score(trace, horizon_s=horizon_s, verdict=env.success)
    return {
        "task": f"{env.task_name}{'_rt' if env.realtime else ''}",
        "seed": env.seed,
        "realtime": env.realtime,
        "agent": router.name,
        "success": env.success,
        "score": env.current_score(),
        "at_score_01": at_info["at_score_01"],
        "at_score_100": at_info["at_score_100"],
        "steps": env.steps,
        "invalid_clicks": env.invalid_actions,
        "sim_time": round(env.sim_t, 3),
        "wall_time": round(env.wall_t, 3),
        "calls": calls,
        "parse_fails": pfails,
        "fdiff_skips": skips,
        "escalations": escs,
        "fast_calls": fast_c,
        "slow_calls": slow_c,
        "skip_calls": skips,
        "pregate_ms": pg_ms,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "total_tokens": ttok,
        "latencies": lats,
        "ttfts": ttfts,
    }


def run_nanoskydive_episode(
    task: str,
    seed: int,
    mode: str,
    realtime: bool = False,
    time_scale: float = 1.0,
    router: Optional[PreGateRouter] = None,
    vl_client: Optional[OpenAIBackendClient] = None,
) -> Dict[str, Any]:
    """Run one episode under `unfixed_grid`, `gridfix_rcr`, or `pregate_hetero`."""
    env = NanoSkydiveMultiBackendEnv(task=task, seed=seed, realtime=realtime, time_scale=time_scale)
    try:
        if mode == "unfixed_grid":
            cli = vl_client or OpenAIBackendClient(get_preset("qwen3-vl-4b", max_tokens=48))
            return _run_unfixed_upstream_episode(env, cli)
        if mode == "gridfix_rcr":
            cli = vl_client or OpenAIBackendClient(get_preset("qwen3-vl-4b", max_tokens=48))
            return _run_gridfix_rcr_episode(env, cli)
        if mode == "pregate_hetero":
            r = router or PreGateRouter()
            return _run_pregate_episode(env, r)
        raise ValueError(f"Unknown mode '{mode}'")
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="NanoSkydive Multi-Backend Wrapper")
    ap.add_argument("--task", choices=list(TASK_PROMPTS), default="put")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["unfixed_grid", "gridfix_rcr", "pregate_hetero"], default="pregate_hetero")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--time-scale", type=float, default=1.0)
    args = ap.parse_args()

    res = run_nanoskydive_episode(
        task=args.task,
        seed=args.seed,
        mode=args.mode,
        realtime=args.realtime,
        time_scale=args.time_scale,
    )
    print(json.dumps({k: v for k, v in res.items() if k not in ("latencies", "ttfts", "pregate_ms")}, indent=2))


if __name__ == "__main__":
    main()
