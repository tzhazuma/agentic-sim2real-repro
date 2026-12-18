"""Benchmark runner for Real-Time Unpaused 3D Dynamic Manipulation (P0 Async Dual-System).

Runs live-VLM multi-episode experiments across offline, 0.25x, and 1.0x timing modes,
all 4 controllers (offline_sync_rua, online_sync_rua, naive_async_dual, full_async_dual),
and ablations (no_anticipation, no_interrupt). Saves raw episode logs + aggregated tables
to results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from controllers import run_async_dual_controller, run_offline_sync_rua, run_online_sync_rua
from mjcf_env import DynamicTabletopEnv
from vlm_perception import VLMSystem2Client


def run_one(
    controller: str,
    task: str,
    timing_mode: str,
    seed: int,
    budget_s: float,
    vlm: VLMSystem2Client,
    speed_mult: float = 1.0,
) -> Dict[str, Any]:
    env = DynamicTabletopEnv(
        task=task,
        seed=seed,
        timing_mode=timing_mode,
        episode_budget_s=budget_s,
        speed_mult=speed_mult,
    )
    try:
        if controller == "offline_sync_rua":
            return run_offline_sync_rua(env, vlm)
        if controller == "online_sync_rua":
            return run_online_sync_rua(env, vlm)
        return run_async_dual_controller(env, vlm, variant=controller)
    finally:
        env.close()


def aggregate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["timing_mode"], r["controller"], r["task"])].append(r)

    summary = []
    for (mode, ctrl, task), items in sorted(groups.items()):
        at_01_vals = [x["at_score_01"] for x in items if x["at_score_01"] is not None]
        at_100_vals = [x["at_score_100"] for x in items if x["at_score_100"] is not None]
        summary.append({
            "timing_mode": mode,
            "controller": ctrl,
            "task": task,
            "n": len(items),
            "sr_pct": round(100.0 * float(np.mean([x["sr"] for x in items])), 2),
            "score": round(float(np.mean([x["score"] for x in items])), 2),
            "at_score_01": round(float(np.mean(at_01_vals)), 4) if at_01_vals else None,
            "at_score_100": round(float(np.mean(at_100_vals)), 2) if at_100_vals else None,
            "mean_sim_s": round(float(np.mean([x["sim_time_s"] for x in items])), 2),
            "mean_wall_s": round(float(np.mean([x["wall_time_s"] for x in items])), 2),
            "mean_vlm_lat_s": round(float(np.mean([x["mean_vlm_latency_s"] for x in items])), 3),
            "mean_lag_sim_s": round(float(np.mean([x["mean_lag_sim_s"] for x in items])), 3),
            "mean_interrupts": round(float(np.mean([x["interrupt_count"] for x in items])), 2),
            "mean_aborted": round(float(np.mean([x["aborted_stale_plans"] for x in items])), 2),
            "parse_fail_rate": round(float(np.mean([x["parse_failure_rate"] for x in items])), 4),
        })

    # Also compute macro averages across tasks per (timing_mode, controller)
    macro_groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        macro_groups[(r["timing_mode"], r["controller"])].append(r)
    for (mode, ctrl), items in sorted(macro_groups.items()):
        at_01_vals = [x["at_score_01"] for x in items if x["at_score_01"] is not None]
        at_100_vals = [x["at_score_100"] for x in items if x["at_score_100"] is not None]
        summary.append({
            "timing_mode": mode,
            "controller": ctrl,
            "task": "ALL_TASKS_MACRO",
            "n": len(items),
            "sr_pct": round(100.0 * float(np.mean([x["sr"] for x in items])), 2),
            "score": round(float(np.mean([x["score"] for x in items])), 2),
            "at_score_01": round(float(np.mean(at_01_vals)), 4) if at_01_vals else None,
            "at_score_100": round(float(np.mean(at_100_vals)), 2) if at_100_vals else None,
            "mean_sim_s": round(float(np.mean([x["sim_time_s"] for x in items])), 2),
            "mean_wall_s": round(float(np.mean([x["wall_time_s"] for x in items])), 2),
            "mean_vlm_lat_s": round(float(np.mean([x["mean_vlm_latency_s"] for x in items])), 3),
            "mean_lag_sim_s": round(float(np.mean([x["mean_lag_sim_s"] for x in items])), 3),
            "mean_interrupts": round(float(np.mean([x["interrupt_count"] for x in items])), 2),
            "mean_aborted": round(float(np.mean([x["aborted_stale_plans"] for x in items])), 2),
            "parse_fail_rate": round(float(np.mean([x["parse_failure_rate"] for x in items])), 4),
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://10.19.138.148:8000/v1")
    parser.add_argument("--model", default="qwen3-vl-4b-instruct")
    parser.add_argument("--episodes", type=int, default=3, help="Episodes per task per cell")
    parser.add_argument("--budget", type=float, default=9.0, help="Sim budget (s) per episode")
    parser.add_argument("--out", default="/data/tangzh/skydive_lab/p0_async_dual/results.json")
    parser.add_argument("--quick", action="store_true", help="Run 1 episode per cell smoke check")
    parser.add_argument("--stress-ablation", action="store_true", help="Run high-speed 1.0x ablation (speed_mult=2.4)")
    parser.add_argument("--speed-mult", type=float, default=1.0)
    args = parser.parse_args()

    n_ep = 1 if args.quick else args.episodes
    tasks = ["conveyor_intercept", "lissajous_chirp_place"]
    vlm = VLMSystem2Client(base_url=args.base_url, model=args.model)

    if args.stress_ablation:
        speed_mult = 2.4 if args.speed_mult == 1.0 else args.speed_mult
        schedule = [
            ("1.0x", "full_async_dual"),
            ("1.0x", "no_anticipation"),
            ("1.0x", "no_interrupt"),
        ]
    else:
        speed_mult = args.speed_mult
        schedule = [
            ("offline", "offline_sync_rua"),
            ("offline", "full_async_dual"),
            ("0.25x", "online_sync_rua"),
            ("0.25x", "naive_async_dual"),
            ("0.25x", "full_async_dual"),
            ("1.0x", "online_sync_rua"),
            ("1.0x", "naive_async_dual"),
            ("1.0x", "full_async_dual"),
            ("1.0x", "no_anticipation"),
            ("1.0x", "no_interrupt"),
        ]

    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for mode, ctrl in schedule:
        for task in tasks:
            for ep_idx in range(n_ep):
                seed = 100 + ep_idx
                res = run_one(ctrl, task, mode, seed, args.budget, vlm, speed_mult=speed_mult)
                records.append(res)
                print(
                    f"[{mode:7s} | {ctrl:18s} | {task:21s} | seed={seed}] "
                    f"SR={res['sr']:.0f} Score={res['score']:5.1f} "
                    f"AT01={res['at_score_01']} sim={res['sim_time_s']:.2f}s "
                    f"wall={res['wall_time_s']:.2f}s vlm={res['mean_vlm_latency_s']:.2f}s "
                    f"intr={res['interrupt_count']} abort={res['aborted_stale_plans']}",
                    flush=True,
                )

    summary = aggregate_records(records)
    payload = {
        "meta": {
            "vlm_base_url": args.base_url,
            "vlm_model": args.model,
            "episodes_per_task": n_ep,
            "episode_budget_s": args.budget,
            "physics_hz": 200,
            "control_hz": 20,
            "total_wall_s": round(time.perf_counter() - t_start, 2),
        },
        "summary": summary,
        "episodes": records,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== MACRO SUMMARY (ALL_TASKS_MACRO) ===", flush=True)
    for row in summary:
        if row["task"] == "ALL_TASKS_MACRO":
            print(
                f"{row['timing_mode']:7s} | {row['controller']:18s} | "
                f"SR={row['sr_pct']:6.2f}% | Score={row['score']:6.2f} | "
                f"AT[0,1]={row['at_score_01']} | AT[0-100]={row['at_score_100']} | "
                f"VLM={row['mean_vlm_lat_s']:.3f}s | Intr={row['mean_interrupts']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
