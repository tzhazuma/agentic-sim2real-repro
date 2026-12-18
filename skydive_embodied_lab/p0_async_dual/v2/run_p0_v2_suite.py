"""P0 v2 Master Evaluation Suite: Heterogeneous Multi-Backend Async Dual-System.

Runs:
  1. Endpoint probes (148:8000, 127.0.0.1:18080, optional 127.0.0.1:18400).
  2. Unit test for `ruabench_async_policy.py` (20 Hz RGB-D + proprioception).
  3. UITARSAdapter(coordinate_mode="normalized") backend verification on P0 1.0x.
  4. Cross-suite evaluation on P1's 4 TemporalGuard-calibrated tasks
     (t02_turntable_pick, t04_thermal_anneal_deadline, t07_switch_relay_conveyor,
      t08_pendulum_rendezvous) comparing:
       - sync_vlm
       - full_async_dual (qwen3-vl-4b)
       - hetero_async_dual (qwen3-vl-4b + qwen4-basalt)
     across Offline and Online-Real-Time 1.0x (5 episodes/task/mode).
  5. High-speed 2.4x velocity head-to-head (1.0x Real-Time) on P0's
     conveyor_intercept + lissajous_chirp_place (4 episodes/task).

Saves full raw + aggregated results to results_p0_v2.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_P0_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_P1_TASKS_DIR = "/data/tangzh/skydive_lab/p1_agentic_timebench/tasks"

if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _P0_DIR not in sys.path:
    sys.path.insert(0, _P0_DIR)

from controllers_v2 import (
    run_p0_async_dual_v2,
    run_p1_async_dual,
    run_p1_sync_vlm,
)
from hetero_backends import (
    DEFAULT_BASALT_MODEL,
    DEFAULT_BASALT_URL,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_URL,
    OPTIONAL_PROBE_URL,
    create_system2_backend,
    probe_endpoint,
)
from mjcf_env import DynamicTabletopEnv as P0TabletopEnv
from ruabench_async_policy import run_unit_test

P1_CALIBRATED_TASKS = [
    "t02_turntable_pick",
    "t04_thermal_anneal_deadline",
    "t07_switch_relay_conveyor",
    "t08_pendulum_rendezvous",
]
P0_TASKS = ["conveyor_intercept", "lissajous_chirp_place"]


def _aggregate_p1(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["timing_mode"], r["controller"], r["task_id"])].append(r)
        groups[(r["timing_mode"], r["controller"], "ALL_P1_MACRO")].append(r)

    rows = []
    for (mode, ctrl, tid), items in sorted(groups.items()):
        rows.append({
            "timing_mode": mode,
            "controller": ctrl,
            "task_id": tid,
            "n": len(items),
            "sr_pct": round(100.0 * float(np.mean([x["sr"] for x in items])), 2),
            "score": round(float(np.mean([x["score"] for x in items])), 2),
            "at_score_01": round(float(np.mean([x["at_score_01"] for x in items])), 4),
            "at_score_100": round(float(np.mean([x["at_score_100"] for x in items])), 2),
            "mean_sim_s": round(float(np.mean([x["sim_t"] for x in items])), 3),
            "mean_wall_s": round(float(np.mean([x["wall_t"] for x in items])), 3),
            "mean_s2_lat_s": round(float(np.mean([x["mean_s2_latency_s"] for x in items])), 3),
            "mean_vlm_calls": round(float(np.mean([x["vlm_calls"] for x in items])), 2),
            "mean_basalt_calls": round(float(np.mean([x["basalt_calls"] for x in items])), 2),
            "mean_interrupts": round(float(np.mean([x["interrupt_count"] for x in items])), 2),
            "parse_fail_rate": round(float(np.mean([x["parse_failure_rate"] for x in items])), 4),
        })
    return rows


def _aggregate_p0(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["controller"], r["task"])].append(r)
        groups[(r["controller"], "ALL_P0_MACRO")].append(r)

    rows = []
    for (ctrl, task), items in sorted(groups.items()):
        at01 = [x["at_score_01"] for x in items if x["at_score_01"] is not None]
        at100 = [x["at_score_100"] for x in items if x["at_score_100"] is not None]
        rows.append({
            "controller": ctrl,
            "task": task,
            "n": len(items),
            "sr_pct": round(100.0 * float(np.mean([x["sr"] for x in items])), 2),
            "score": round(float(np.mean([x["score"] for x in items])), 2),
            "at_score_01": round(float(np.mean(at01)), 4) if at01 else None,
            "at_score_100": round(float(np.mean(at100)), 2) if at100 else None,
            "mean_sim_s": round(float(np.mean([x["sim_time_s"] for x in items])), 3),
            "mean_wall_s": round(float(np.mean([x["wall_time_s"] for x in items])), 3),
            "mean_s2_lat_s": round(float(np.mean([x["mean_s2_latency_s"] for x in items])), 3),
            "mean_lag_sim_s": round(float(np.mean([x["mean_lag_sim_s"] for x in items])), 3),
            "mean_vlm_calls": round(float(np.mean([x["vlm_calls"] for x in items])), 2),
            "mean_basalt_calls": round(float(np.mean([x["basalt_calls"] for x in items])), 2),
            "mean_interrupts": round(float(np.mean([x["interrupt_count"] for x in items])), 2),
            "mean_aborted": round(float(np.mean([x["aborted_stale_plans"] for x in items])), 2),
            "parse_fail_rate": round(float(np.mean([x["parse_failure_rate"] for x in items])), 4),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/tangzh/skydive_lab/p0_async_dual/v2/results_p0_v2.json")
    ap.add_argument("--p1-episodes", type=int, default=5)
    ap.add_argument("--p0-episodes", type=int, default=4)
    ap.add_argument("--speed-mult", type=float, default=2.4)
    ap.add_argument("--budget", type=float, default=9.0)
    ap.add_argument("--smoke", action="store_true", help="1 episode per cell smoke check")
    args = ap.parse_args()

    p1_eps = 1 if args.smoke else args.p1_episodes
    p0_eps = 1 if args.smoke else args.p0_episodes

    t_start = time.perf_counter()

    # 1. Endpoint probes (18400 optional, non-fatal if down)
    probes = {
        "qwen3_vl_4b_148_8000": probe_endpoint(f"{DEFAULT_VLM_URL}/models"),
        "qwen4_basalt_127_18080": probe_endpoint(f"{DEFAULT_BASALT_URL}/models"),
        "optional_127_18400": probe_endpoint(OPTIONAL_PROBE_URL),
    }
    print(f"[Endpoints] {probes}", flush=True)
    if not probes["qwen3_vl_4b_148_8000"] or not probes["qwen4_basalt_127_18080"]:
        raise RuntimeError(f"Required live endpoints unavailable: {probes}")

    # 2. RUABench PolicySpec unit test
    unit_res = run_unit_test(live_s2=True)
    print(f"[RUABench Unit Test] {unit_res}", flush=True)

    # 3. UITARSAdapter backend smoke verification on P0 1.0x
    uitars_backend = create_system2_backend("qwen3_vl_4b_uitars")
    uitars_records: List[Dict[str, Any]] = []
    for task in P0_TASKS:
        env = P0TabletopEnv(task=task, seed=100, timing_mode="1.0x", episode_budget_s=args.budget, speed_mult=1.0)
        try:
            r = run_p0_async_dual_v2(env, uitars_backend, controller_label="full_async_dual_uitars")
            uitars_records.append(r)
            print(
                f"[UITARS Check | {task:21s}] SR={r['sr']:.0f} Score={r['score']:5.1f} "
                f"AT01={r['at_score_01']} s2_lat={r['mean_s2_latency_s']:.3f}s",
                flush=True,
            )
        finally:
            env.close()

    # 4. P1 Cross-Suite Evaluation (4 TemporalGuard tasks x 2 modes x 3 controllers x p1_eps)
    p1_specs = {}
    for tid in P1_CALIBRATED_TASKS:
        spec_path = os.path.join(_P1_TASKS_DIR, tid, "spec.json")
        with open(spec_path, "r", encoding="utf-8") as f:
            p1_specs[tid] = json.load(f)

    p1_records: List[Dict[str, Any]] = []
    p1_controllers = [
        ("sync_vlm", create_system2_backend("qwen3_vl_4b")),
        ("full_async_dual", create_system2_backend("qwen3_vl_4b")),
        ("hetero_async_dual", create_system2_backend("hetero_async_dual")),
    ]
    for mode in ("offline", "online_rt_1x"):
        for ctrl_name, backend in p1_controllers:
            for tid in P1_CALIBRATED_TASKS:
                for ep in range(p1_eps):
                    if ctrl_name == "sync_vlm":
                        res = run_p1_sync_vlm(p1_specs[tid], seed=ep, timing_mode=mode, backend=backend)
                    else:
                        res = run_p1_async_dual(
                            p1_specs[tid], seed=ep, timing_mode=mode, backend=backend, controller_label=ctrl_name
                        )
                    p1_records.append(res)
                    print(
                        f"[P1 | {mode:12s} | {ctrl_name:17s} | {tid:27s} | s={ep}] "
                        f"SR={res['sr']:.0f} Score={res['score']:3d} AT01={res['at_score_01']:.4f} "
                        f"AT100={res['at_score_100']:5.2f} sim={res['sim_t']:.2f}s "
                        f"vlm={res['vlm_calls']} basalt={res['basalt_calls']} intr={res['interrupt_count']}",
                        flush=True,
                    )

    # Checkpoint after P1
    payload = {
        "meta": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoints": probes,
            "vlm_url": DEFAULT_VLM_URL,
            "vlm_model": DEFAULT_VLM_MODEL,
            "basalt_url": DEFAULT_BASALT_URL,
            "basalt_model": DEFAULT_BASALT_MODEL,
            "p1_episodes_per_task_mode": p1_eps,
            "p0_episodes_per_task": p0_eps,
            "p0_speed_mult": args.speed_mult,
            "interrupt_cooldown_s": 0.60,
        },
        "ruabench_unit_test": unit_res,
        "uitars_backend_check_1x": uitars_records,
        "p1_cross_suite_summary": _aggregate_p1(p1_records),
        "p1_cross_suite_episodes": p1_records,
        "p0_fast_24x_summary": [],
        "p0_fast_24x_episodes": [],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # 5. High-Speed 2.4x Velocity Head-to-Head (1.0x Real-Time) on P0
    p0_records: List[Dict[str, Any]] = []
    p0_controllers = [
        ("full_async_dual", create_system2_backend("qwen3_vl_4b")),
        ("hetero_async_dual", create_system2_backend("hetero_async_dual")),
    ]
    for ctrl_name, backend in p0_controllers:
        for task in P0_TASKS:
            for ep in range(p0_eps):
                seed = 100 + ep
                env = P0TabletopEnv(
                    task=task,
                    seed=seed,
                    timing_mode="1.0x",
                    episode_budget_s=args.budget,
                    speed_mult=args.speed_mult,
                )
                try:
                    res = run_p0_async_dual_v2(env, backend, controller_label=ctrl_name)
                finally:
                    env.close()
                p0_records.append(res)
                print(
                    f"[P0 {args.speed_mult}x | {ctrl_name:17s} | {task:21s} | seed={seed}] "
                    f"SR={res['sr']:.0f} Score={res['score']:5.1f} AT01={res['at_score_01']} "
                    f"AT100={res['at_score_100']} sim={res['sim_time_s']:.2f}s wall={res['wall_time_s']:.2f}s "
                    f"lag={res['mean_lag_sim_s']:.3f}s vlm={res['vlm_calls']} basalt={res['basalt_calls']} "
                    f"intr={res['interrupt_count']}",
                    flush=True,
                )

    payload["meta"]["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    payload["p0_fast_24x_summary"] = _aggregate_p0(p0_records)
    payload["p0_fast_24x_episodes"] = p0_records
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== P1 CROSS-SUITE MACRO SUMMARY (ALL_P1_MACRO) ===", flush=True)
    for row in payload["p1_cross_suite_summary"]:
        if row["task_id"] == "ALL_P1_MACRO":
            print(
                f"{row['timing_mode']:12s} | {row['controller']:17s} | "
                f"SR={row['sr_pct']:6.2f}% | Score={row['score']:6.2f} | "
                f"AT[0,1]={row['at_score_01']:.4f} | AT[0-100]={row['at_score_100']:6.2f} | "
                f"S2={row['mean_s2_lat_s']:.3f}s",
                flush=True,
            )

    print(f"\n=== P0 {args.speed_mult}x MACRO SUMMARY (ALL_P0_MACRO) ===", flush=True)
    for row in payload["p0_fast_24x_summary"]:
        if row["task"] == "ALL_P0_MACRO":
            print(
                f"{row['controller']:17s} | SR={row['sr_pct']:6.2f}% | Score={row['score']:6.2f} | "
                f"AT[0,1]={row['at_score_01']} | AT[0-100]={row['at_score_100']} | "
                f"Lag={row['mean_lag_sim_s']:.3f}s | S2={row['mean_s2_lat_s']:.3f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
