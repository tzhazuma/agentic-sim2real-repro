"""RSI-style self-evolving evaluation: failure analysis + difficulty ladder.

Loop per generation:
  evaluate current policy on the difficulty vector -> collect failures ->
  analyse failure modes -> raise difficulty if too easy / ease if too hard
  (frontier seeking) -> record hard cases for later scene/model evolution.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .latency_eval import run_episode
from .sim_world import SimEnv


@dataclass
class Difficulty:
    amp: float = 0.09       # moving-goal amplitude (m)
    period: float = 9.0     # moving-goal period (s); smaller = faster
    jitter: float = 0.006   # initial object jitter sigma (m)

    def speed(self) -> float:
        return 2.0 * 3.141592653589793 * self.amp / self.period

    def to_dict(self) -> dict:
        d = asdict(self)
        d["goal_speed_mps"] = round(self.speed(), 4)
        return d


def evaluate_round(env: SimEnv, diff: Difficulty, protocol: str = "rt_1.0", t_think: float = 0.9,
                   n: int = 4, seed: int = 0, T_budget: float = 20.0) -> dict:
    eps = []
    for k in range(n):
        r = run_episode(env, protocol, t_think, seed=seed + k, T_budget=T_budget,
                        amp=diff.amp, period=diff.period, jitter=diff.jitter)
        eps.append(r)
    sr = float(np.mean([e["success"] for e in eps]))
    at = float(np.mean([e["at_score"] for e in eps]))
    fails = [e for e in eps if not e["success"]]
    reason = {"timeout": 0, "miss": 0}
    for e in fails:
        reason["timeout" if e.get("released") is False else "miss"] += 1
    return {"sr": sr, "at": at, "n": n, "failures": len(fails), "reason": reason, "episodes": eps}


def escalate(diff: Difficulty, stats: dict, gen: int, target_sr: float = 0.5) -> tuple[Difficulty, str]:
    """Frontier-seeking: keep success near target by moving difficulty up/down."""
    d = Difficulty(**asdict(diff))
    sr = stats["sr"]
    if sr > target_sr:
        # too easy -> make the moving goal faster (and slightly wider / noisier)
        d.period = max(2.5, d.period * 0.85)
        d.amp = min(0.12, d.amp * 1.03)
        d.jitter = min(0.012, d.jitter * 1.15)
        action = f"escalate: period {diff.period:.2f}->{d.period:.2f}s, speed {diff.speed():.3f}->{d.speed():.3f}m/s"
    elif sr < target_sr - 0.25:
        # clearly too hard -> back off one notch to stay informative
        d.period = min(12.0, d.period * 1.15)
        d.amp = max(0.06, d.amp * 0.97)
        action = f"ease: period {diff.period:.2f}->{d.period:.2f}s (frontier back-off)"
    else:
        action = "hold (near frontier)"
    return d, action


def run_rsi(env: SimEnv, gens: int = 4, protocol: str = "rt_1.0", t_think: float = 0.3,
            n: int = 4, seed: int = 0, target_sr: float = 0.5) -> tuple[list[dict], list[dict]]:
    diff = Difficulty()
    rows: list[dict] = []
    hard_cases: list[dict] = []
    for g in range(gens):
        stats = evaluate_round(env, diff, protocol=protocol, t_think=t_think, n=n, seed=seed + 100 * g)
        next_diff, action = escalate(diff, stats, g, target_sr=target_sr)
        rows.append({
            "gen": g,
            "difficulty": diff.to_dict(),
            "sr": stats["sr"], "at": stats["at"],
            "failures": stats["failures"], "reason": stats["reason"],
            "action": action,
            "next_difficulty": next_diff.to_dict(),
        })
        for e in stats["episodes"]:
            if not e["success"]:
                hard_cases.append({"gen": g, "difficulty": diff.to_dict(), "episode": e})
        print(f"  [rsi gen {g}] diff(amp={diff.amp:.3f}, period={diff.period:.2f}s, jitter={diff.jitter:.3f}) "
              f"SR={stats['sr']:.2f} AT={stats['at']:.3f} -> {action}")
        diff = next_diff
    return rows, hard_cases
