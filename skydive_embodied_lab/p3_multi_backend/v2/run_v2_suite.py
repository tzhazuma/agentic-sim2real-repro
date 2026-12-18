#!/usr/bin/env python3
"""Head-to-head P3 v2 Ablation Suite on 149.

Evaluates:
1. `rt_bench_v2` (importing `../rt_bench_v2.py`) across `offline`, `0.25x`, `1.0x`, `2.0x`
   (n=4 episodes per task-cell, all 4 tasks: click_grasp_moving, dexterous_sequence,
   drag_to_goal, multi_stage_key):
     - `qwen3-vl-4b_rcr`
     - `sync_retry_after_miss` (P3 v1 T_fast + T_slow bottleneck)
     - `pregate_hetero` (P3 v2 <5ms Pre-Gate -> Direct Fast 35B / Slow Anchor 4B UITARSAdapter)
2. `nanoskydive_multibackend.py` (NanoSkydive MuJoCo `put`, `sort`, `stack`, `tower` +
   Real-Time Moving-Block `realtime_put` at 1.0x, n=4/cell):
     - `qwen3-vl-4b_unfixed_grid` (upstream self.grid=False bug)
     - `qwen3-vl-4b_gridfix_rcr` (coord_mode="normalized_1000" + UITARSAdapter + RCR)
     - `pregate_hetero` (P3 v2 <5ms Pre-Gate heterogeneous router)

Saves raw telemetry and aggregated summaries to `results_p3_v2.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List

import numpy as np

_V2_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.abspath(os.path.join(_V2_DIR, ".."))
for p in (_V2_DIR, _PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend_router import BackendRouter, OpenAIBackendClient, RouterOptions, get_preset  # noqa: E402
from nanoskydive_multibackend import run_nanoskydive_episode  # noqa: E402
from pregate_router import PreGateRouter, PreGateTelemetry, SyncRetryAfterMissRouter  # noqa: E402
from rt_bench_v2 import MAX_ACTIONS, MAX_SIM_TIME_S, TaskEnvV2, compute_at_score  # noqa: E402


def probe_endpoint(url: str, timeout_s: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/models", method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as r:
            return r.status == 200
    except Exception:
        return False


def save_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def summarize_v2_episodes(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    lats = [x for r in rows for x in r["latencies"]]
    ttfts = [x for r in rows for x in r["ttfts"]]
    pg_ms = [x for r in rows for x in r.get("pregate_ms", [])]
    calls = sum(r["calls"] for r in rows)
    pfails = sum(r["parse_fails"] for r in rows)
    skips = sum(r.get("skip_calls", r.get("fdiff_skips", 0)) for r in rows)
    escs = sum(r.get("escalations", 0) for r in rows)
    fast_c = sum(r.get("fast_calls", 0) for r in rows)
    slow_c = sum(r.get("slow_calls", 0) for r in rows)
    if fast_c == 0 and slow_c == 0 and skips == 0 and calls > 0:
        slow_c = calls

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
        "pregate_pct_fast": round(100.0 * fast_c / max(1, calls), 2),
        "pregate_pct_slow": round(100.0 * slow_c / max(1, calls), 2),
        "pregate_pct_skip": round(100.0 * skips / max(1, calls), 2),
        "mean_pregate_ms": round(float(np.mean(pg_ms)), 3) if pg_ms else 0.0,
        "p95_pregate_ms": round(float(np.percentile(pg_ms, 95)), 3) if pg_ms else 0.0,
        "mean_ttft_s": round(float(np.mean(ttfts)), 4) if ttfts else 0.0,
        "p50_ttft_s": round(float(np.percentile(ttfts, 50)), 4) if ttfts else 0.0,
        "p95_ttft_s": round(float(np.percentile(ttfts, 95)), 4) if ttfts else 0.0,
        "mean_latency_s": round(float(np.mean(lats)), 4) if lats else 0.0,
        "p50_latency_s": round(float(np.percentile(lats, 50)), 4) if lats else 0.0,
        "p95_latency_s": round(float(np.percentile(lats, 95)), 4) if lats else 0.0,
        "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rows])), 1),
        "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in rows])), 1),
        "mean_total_tokens": round(float(np.mean([r["total_tokens"] for r in rows])), 1),
        "mean_total_tokens_per_step": round(float(sum(r["total_tokens"] for r in rows) / max(1, calls)), 1),
    }


def run_rt_bench_v2_episode(task: str, seed: int, regime: str, agent: Any) -> Dict[str, Any]:
    env = TaskEnvV2(task=task, seed=seed, regime=regime, nonperiodic=True)
    agent.reset_episode()

    trace = [{"wall_s": 0.0, "sim_s": 0.0, "score": 0, "status": "running"}]
    latencies: List[float] = []
    ttfts: List[float] = []
    pregate_ms: List[float] = []
    ptok = ctok = ttok = pfails = skips = escs = fast_c = slow_c = calls = 0

    while not env.done and env.steps < MAX_ACTIONS and env.t < MAX_SIM_TIME_S:
        img = env.render()
        if isinstance(agent, PreGateRouter):
            tel: PreGateTelemetry = agent.predict(
                img=img,
                instruction=env.current_instruction(),
                sim_t=env.t,
                stage=env.stage,
                time_scale=env.time_scale if env.time_scale is not None else 0.0,
                allow_drag=(env.task == "drag_to_goal"),
                allow_key=(env.task == "multi_stage_key"),
            )
            pregate_ms.append(tel.pregate_ms)
            if tel.route_taken == "skip":
                skips += 1
            elif tel.route_taken == "fast":
                fast_c += 1
            else:
                slow_c += 1
                escs += 1
        else:
            tel = agent.predict(
                img=img,
                instruction=env.current_instruction(),
                sim_t=env.t,
                stage=env.stage,
                complex_stage=(env.task in ("dexterous_sequence", "multi_stage_key") and env.stage >= 1),
            )
            if tel.skipped_by_frame_diff:
                skips += 1
            elif isinstance(agent, SyncRetryAfterMissRouter):
                # v1 always ran 4B first, then escalated to 35B synchronously
                if tel.escalated:
                    escs += 1
                    slow_c += 1
                    fast_c += 1
                else:
                    slow_c += 1
            else:
                slow_c += 1

        calls += 1
        latencies.append(tel.total_s)
        ttfts.append(tel.ttft_s)
        ptok += tel.prompt_tokens
        ctok += tel.completion_tokens
        ttok += tel.total_tokens
        if not tel.parse_ok:
            pfails += 1

        action = tel.parsed_action if tel.parsed_action is not None else {"kind": "noop"}
        env.advance_thinking(tel.total_s)
        info, hit = env.act(action)
        if isinstance(agent, PreGateRouter):
            agent.record_outcome(
                sim_t=env.t,
                stage=env.stage,
                action=action,
                hit=hit,
                img=img,
                used_route=tel.route_taken,
            )
        else:
            agent.record_outcome(sim_t=env.t, stage=env.stage, action=action, hit=hit, img=img)

        if env.time_scale is None and not env.done:
            env.advance_sim_tick(0.05)

        trace.append({
            "wall_s": round(env.wall_t, 4),
            "sim_s": round(env.t, 4),
            "score": info["score"],
            "status": "success" if info["success"] else "running",
        })

    scale = env.time_scale if env.time_scale is not None else 1.0
    at_info = compute_at_score(trace, horizon_s=MAX_SIM_TIME_S / scale, verdict=env.success)
    return {
        "task": task,
        "seed": seed,
        "regime": regime,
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
        "parse_fails": pfails,
        "fdiff_skips": skips,
        "escalations": escs,
        "fast_calls": fast_c,
        "slow_calls": slow_c,
        "skip_calls": skips,
        "pregate_ms": pregate_ms,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "total_tokens": ttok,
        "latencies": latencies,
        "ttfts": ttfts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/tangzh/skydive_lab/p3_multi_backend/v2/results_p3_v2.json")
    ap.add_argument("--n-rt", type=int, default=4)
    ap.add_argument("--n-nano", type=int, default=4)
    args = ap.parse_args()

    t_start = time.perf_counter()
    results: Dict[str, Any] = {
        "meta": {
            "started_unix": time.time(),
            "args": vars(args),
            "endpoint_reachability": {
                "qwen3-vl-4b (148:8000)": probe_endpoint("http://10.19.138.148:8000/v1"),
                "qwen4-basalt (149:18080)": probe_endpoint("http://127.0.0.1:18080/v1"),
            },
        },
        "rt_bench_v2": {},
        "rt_bench_v2_aggregate": {},
        "nanoskydive": {},
        "nanoskydive_aggregate": {},
    }
    print("[endpoints]", results["meta"]["endpoint_reachability"], flush=True)

    # ------------------------------------------------------------------
    # 1. rt_bench_v2 Ablation: qwen3-vl-4b_rcr vs sync_retry_after_miss vs pregate_hetero
    # ------------------------------------------------------------------
    rt_tasks = ["click_grasp_moving", "dexterous_sequence", "drag_to_goal", "multi_stage_key"]
    rt_regimes = ["offline", "0.25x", "1.0x", "2.0x"]

    rt_agents = [
        ("qwen3-vl-4b_rcr", lambda: BackendRouter(get_preset("qwen3-vl-4b"), options=RouterOptions(enable_rcr=True))),
        ("sync_retry_after_miss", SyncRetryAfterMissRouter),
        ("pregate_hetero", PreGateRouter),
    ]

    for aname, make_agent in rt_agents:
        agent = make_agent()
        all_rows_for_agent: List[Dict[str, Any]] = []
        rows_by_reg: Dict[str, List[Dict[str, Any]]] = {reg: [] for reg in rt_regimes}
        for task in rt_tasks:
            for reg in rt_regimes:
                rows = [run_rt_bench_v2_episode(task, seed=2000 + i, regime=reg, agent=agent) for i in range(args.n_rt)]
                all_rows_for_agent.extend(rows)
                rows_by_reg[reg].extend(rows)
                key = f"{aname}|{task}|{reg}"
                results["rt_bench_v2"][key] = summarize_v2_episodes(rows)
                print(f"[rt_v2] {key} -> SR={results['rt_bench_v2'][key]['sr']} AT={results['rt_bench_v2'][key]['at_score_100']} P50={results['rt_bench_v2'][key]['p50_latency_s']}s fast={results['rt_bench_v2'][key]['pregate_pct_fast']}%", flush=True)
            save_json(args.out, results)
        results["rt_bench_v2_aggregate"][aname] = summarize_v2_episodes(all_rows_for_agent)
        for reg in rt_regimes:
            results["rt_bench_v2_aggregate"][f"{aname}|{reg}"] = summarize_v2_episodes(rows_by_reg[reg])
        save_json(args.out, results)

    # ------------------------------------------------------------------
    # 2. NanoSkydive MuJoCo Ablation: unfixed_grid vs gridfix_rcr vs pregate_hetero
    # ------------------------------------------------------------------
    nano_cells = [
        ("put", False),
        ("sort", False),
        ("put", True),   # Real-Time Moving-Block MuJoCo 1.0x
    ]
    extra_cells = [
        ("stack", False),
        ("tower", False),
    ]
    vl_client = OpenAIBackendClient(get_preset("qwen3-vl-4b", max_tokens=48))
    pg_router = PreGateRouter()

    for mode_name in ("unfixed_grid", "gridfix_rcr", "pregate_hetero"):
        agg_rows: List[Dict[str, Any]] = []
        cells = nano_cells + (extra_cells if mode_name in ("gridfix_rcr", "pregate_hetero") else [])
        for task, is_rt in cells:
            rows = [
                run_nanoskydive_episode(
                    task=task,
                    seed=300 + i,
                    mode=mode_name,
                    realtime=is_rt,
                    time_scale=1.0,
                    router=pg_router,
                    vl_client=vl_client,
                )
                for i in range(args.n_nano)
            ]
            if (task, is_rt) in nano_cells:
                agg_rows.extend(rows)
            label = f"{task}{'_realtime' if is_rt else ''}"
            key = f"{mode_name}|{label}"
            results["nanoskydive"][key] = summarize_v2_episodes(rows)
            print(f"[nano] {key} -> SR={results['nanoskydive'][key]['sr']} AT={results['nanoskydive'][key]['at_score_100']} P50={results['nanoskydive'][key]['p50_latency_s']}s fast={results['nanoskydive'][key]['pregate_pct_fast']}%", flush=True)
            save_json(args.out, results)
        results["nanoskydive_aggregate"][mode_name] = summarize_v2_episodes(agg_rows)

    results["meta"]["elapsed_wall_s"] = round(time.perf_counter() - t_start, 2)
    save_json(args.out, results)
    print(f"ALL DONE in {results['meta']['elapsed_wall_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
