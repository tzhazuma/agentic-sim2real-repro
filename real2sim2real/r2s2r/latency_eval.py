"""Latency-aware evaluation (RUABench-style time protocols) on the MuJoCo env.

Protocols:
  offline : world is frozen while the policy 'thinks' (classic simulation eval)
  rt_1.0  : world keeps running at 1.0x during think (true real-time)
  rt_0.25 : world runs at 0.25x during think
Task variant: goal plate moves sinusoidally; policy must re-ground every control
cycle, so stale observations (think latency) cause placement error.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .policy import make_pick_place_graph
from .sim_world import SimEnv


def _plate_y(y0: float, amp: float, period: float, t: float) -> float:
    if amp <= 0.0:
        return y0
    return y0 + amp * math.sin(2.0 * math.pi * t / period)


class Rollout:
    def __init__(self, env: SimEnv, amp: float, period: float, goal_name: str = "green_plate"):
        self.env = env
        self.amp = amp
        self.period = period
        self.goal_name = goal_name
        self.t = 0.0
        self.plate0 = env.get_plate_xy(goal_name).copy()

    def set_plate(self) -> None:
        y = _plate_y(self.plate0[1], self.amp, self.period, self.t)
        self.env.set_plate_xy(self.goal_name, [self.plate0[0], y])

    def advance(self, dt: float) -> None:
        """Advance sim by dt with the moving goal plate."""
        n = max(1, int(round(dt / self.env.control_dt)))
        for _ in range(n):
            self.t += self.env.control_dt
            self.set_plate()
            self.env.step(self.env.control_dt)


def run_episode(env: SimEnv, protocol: str, t_think: float, seed: int, T_budget: float = 20.0,
                amp: float = 0.09, period: float = 6.0, jitter: float = 0.006,
                graph_factory=None, goal_name: str = "green_plate") -> dict:
    env.reset()
    rng = np.random.default_rng(seed)
    # paired initial jitter across protocols (same seed -> same jitter)
    names = [o.name for o in env.spec.objects if o.kind != "plate"]
    if "red_cube" in names and "blue_cube" in names:  # keep the default scene's behaviour identical
        names = ["red_cube", "blue_cube"]
    for name in names:
        o = env.spec.obj(name)
        env.set_object_xy(name, [o.xy[0] + rng.normal(0, jitter), o.xy[1] + rng.normal(0, jitter)])
    env.set_eef([-0.16, -0.12, 0.14])
    env.grasp(False)

    ro = Rollout(env, amp=amp, period=period, goal_name=goal_name)
    ro.set_plate()
    graph = (graph_factory or make_pick_place_graph)()
    ctx = {"env": env}

    rate = {"offline": 0.0, "rt_0.125": 0.125, "rt_0.25": 0.25, "rt_1.0": 1.0}.get(protocol)
    if rate is None:
        raise ValueError(protocol)

    success = False
    t_success = T_budget
    release_seen = False
    released = False

    while ro.t < T_budget:
        # fresh observation (perceive node)
        graph.run(ctx, names=["perceive"])
        # --- think latency: world advances only in non-offline protocols ---
        if rate > 0:
            ro.advance(t_think * rate)
        if ro.t >= T_budget:
            break
        # --- stale observation -> ground/locate/plan/act ---
        graph.run(ctx, names=["ground", "locate", "plan", "act"])
        ro.advance(env.control_dt)
        if ro.t > T_budget:
            break

        if ctx.get("phase") == "retreat" and not release_seen:
            release_seen = True
            released = True
            ro.advance(0.2)
            graph.run(ctx, names=["verify"])
            if ctx.get("success"):
                success = True
                t_success = ro.t
            break
        if ctx.get("phase") == "done":
            break

    at = (1.0 - t_success / T_budget) if success else 0.0
    return {
        "protocol": protocol,
        "t_think": t_think,
        "seed": seed,
        "success": bool(success),
        "released": bool(released),
        "time": float(t_success),
        "at_score": float(max(0.0, at)),
        "final_dist_mm": float(ctx.get("final_dist", float("nan")) * 1000.0),
    }


def evaluate(env: SimEnv, protocols=("offline", "rt_0.25", "rt_1.0"),
             think_times=(0.05, 0.3, 0.9, 3.0), n_episodes: int = 6, seed: int = 0,
             T_budget: float = 20.0, amp: float = 0.09, period: float = 6.0,
             graph_factory=None, goal_name: str = "green_plate") -> list[dict]:
    rows = []
    for protocol in protocols:
        for t_think in think_times:
            eps = [run_episode(env, protocol, t_think, seed=seed + k, T_budget=T_budget, amp=amp, period=period,
                               graph_factory=graph_factory, goal_name=goal_name)
                   for k in range(n_episodes)]
            sr = float(np.mean([e["success"] for e in eps]))
            at = float(np.mean([e["at_score"] for e in eps]))
            tm = float(np.mean([e["time"] for e in eps]))
            fd = float(np.nanmean([e["final_dist_mm"] for e in eps]))
            rows.append({
                "protocol": protocol, "t_think": t_think, "n": n_episodes,
                "success_rate": sr, "at_score": at, "mean_time_s": tm, "mean_final_dist_mm": fd,
                "episodes": eps,
            })
            print(f"  [{protocol:8s} think={t_think:4.2f}s] SR={sr:.2f} AT={at:.3f} "
                  f"t={tm:.2f}s dist={fd:.1f}mm")
    return rows
