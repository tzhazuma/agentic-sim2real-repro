#!/usr/bin/env python3
"""Comprehensive cross-backend & optimization ablation runner on 149.

Evaluates:
1. rt_bench_v2.py scripted + blind-random latency sweep across:
   - tasks: click_grasp_moving, dexterous_sequence, drag_to_goal, multi_stage_key
   - regimes: offline, 0.25x, 1.0x, 2.0x, 4.0x
2. Live cross-backend comparison on rt_bench_v2 (offline, 0.25x, 1.0x, 2.0x, 4.0x):
   - qwen3-vl-4b-instruct (148:8000, raw_hist baseline vs RCR)
   - qwen4-basalt (149:18080, text-only Visual-to-Text Bridge + RCR)
   - h-siyuan/RoMA-27B (149:18100, concurrency=1, polite small sample)
   - Fast-4B + Slow-35B + RCR + FrameDiff (hybrid cascade)
3. Headless MuJoCo NanoSkydive-style 3D tabletop benchmark (`mj_static_pick`, `mj_moving_pick`):
   - Cross-backend + RCR + Frame-Diff + Fast-Slow ablations
   - Plus Frame-Diff high-rate polling replay test (settled vs moving MuJoCo frames).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from typing import Any, Dict, List

import numpy as np

from backend_router import BackendRouter, RouterOptions, get_preset
from mujoco_skydive_env import MuJoCoSkydiveEnv, run_mujoco_episode
from rt_bench_v2 import (
    BlindRandomAgent,
    ScriptedPixelAgentV2,
    run_episode as run_2d_episode,
    summarize_episodes,
)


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


def run_frame_diff_polling_ablation(router_no_fd: BackendRouter, router_fd: BackendRouter) -> Dict[str, Any]:
    """Evaluate Frame-Diff novelty gate on a 12-tick MuJoCo camera stream (6 settled + 6 moving ticks)."""
    env = MuJoCoSkydiveEnv(task="mj_static_pick", seed=77, regime="offline")
    router_no_fd.reset_episode()
    router_fd.reset_episode()
    try:
        frames = []
        for i in range(6):
            frames.append((env.render(), 0))
            env.advance_sim_tick(0.05)
        # Move EEF slightly across 6 frames
        for i in range(6):
            env.eef_pos[0] += 0.03
            env._sync_mujoco(0.05)
            frames.append((env.render(), 0))

        def _replay(router: BackendRouter) -> Dict[str, Any]:
            lats, ttfts, toks, skips = [], [], 0, 0
            for idx, (img, stg) in enumerate(frames):
                tel = router.predict(img, "Click the RED cube center.", sim_t=idx * 0.05, stage=stg)
                lats.append(tel.total_s)
                ttfts.append(tel.ttft_s)
                toks += tel.total_tokens
                if tel.skipped_by_frame_diff:
                    skips += 1
                router.record_outcome(idx * 0.05, stg, tel.parsed_action or {"kind": "noop"}, True, img=img)
            return {
                "ticks": len(frames),
                "calls_sent": len(frames) - skips,
                "frame_diff_skips": skips,
                "skip_rate": round(skips / len(frames), 4),
                "total_tokens": toks,
                "mean_latency_s": round(float(np.mean(lats)), 4),
                "mean_ttft_s": round(float(np.mean(ttfts)), 4),
            }

        return {"without_frame_diff": _replay(router_no_fd), "with_frame_diff": _replay(router_fd)}
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/tangzh/skydive_lab/p3_multi_backend/results.json")
    ap.add_argument("--sweep-episodes", type=int, default=15)
    ap.add_argument("--vlm-episodes", type=int, default=4)
    ap.add_argument("--roma-episodes", type=int, default=2)
    ap.add_argument("--mj-episodes", type=int, default=4)
    ap.add_argument("--skip-roma", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    roma_live = (not args.skip_roma) and probe_endpoint("http://127.0.0.1:18100/v1", timeout_s=3.0)
    results: Dict[str, Any] = {
        "meta": {
            "started_unix": time.time(),
            "args": vars(args),
            "endpoint_reachability": {
                "qwen3-vl-4b (148:8000)": probe_endpoint("http://10.19.138.148:8000/v1", timeout_s=3.0),
                "qwen4-basalt (149:18080)": probe_endpoint("http://127.0.0.1:18080/v1", timeout_s=3.0),
                "roma-27b (149:18100)": roma_live,
            },
        },
        "rt_bench_v2_scripted_sweep": {},
        "rt_bench_v2_blind_sanity": {},
        "rt_bench_v2_backends": {},
        "rcr_token_ablation": {},
        "mujoco_skydive": {},
        "frame_diff_polling_ablation": {},
    }
    print("[endpoints]", results["meta"]["endpoint_reachability"], flush=True)

    # ------------------------------------------------------------------
    # 1. rt_bench_v2 Scripted + Blind-Random Latency Sweep
    # ------------------------------------------------------------------
    tasks_2d = ["click_grasp_moving", "dexterous_sequence", "drag_to_goal", "multi_stage_key"]
    regimes_2d = ["offline", "0.25x", "1.0x", "2.0x", "4.0x"]
    lats_2d = [0.0, 0.25, 0.5, 1.0, 2.0]

    for task in tasks_2d:
        blind_rows = [
            run_2d_episode(task, seed=900 + i, regime="1.0x", agent=BlindRandomAgent(seed=900 + i), latency_s=0.5, nonperiodic=True)
            for i in range(20)
        ]
        results["rt_bench_v2_blind_sanity"][task] = summarize_episodes(blind_rows)
        print(f"[blind] {task}: SR={results['rt_bench_v2_blind_sanity'][task]['sr']}", flush=True)

        for reg in regimes_2d:
            for lat in lats_2d:
                if reg == "offline" and lat not in (0.0, 1.0):
                    continue
                rows = [
                    run_2d_episode(task, seed=1000 + i, regime=reg, agent=ScriptedPixelAgentV2(), latency_s=lat, nonperiodic=True)
                    for i in range(args.sweep_episodes)
                ]
                key = f"{task}|{reg}|{lat}"
                results["rt_bench_v2_scripted_sweep"][key] = summarize_episodes(rows)
    save_json(args.out, results)

    # ------------------------------------------------------------------
    # 2. Live Cross-Backend Benchmark on rt_bench_v2
    # ------------------------------------------------------------------
    backend_configs = [
        ("qwen3-vl-4b_raw_hist", get_preset("qwen3-vl-4b"), None, RouterOptions(enable_rcr=False, enable_frame_diff=False, enable_fast_slow=False)),
        ("qwen3-vl-4b_rcr", get_preset("qwen3-vl-4b"), None, RouterOptions(enable_rcr=True, enable_frame_diff=False, enable_fast_slow=False)),
        ("qwen4-basalt_bridge_rcr", get_preset("qwen4-basalt"), None, RouterOptions(enable_rcr=True, enable_frame_diff=False, enable_fast_slow=False)),
        (
            "fast4b_slow35b_rcr_fdiff",
            get_preset("qwen3-vl-4b"),
            get_preset("qwen4-basalt"),
            RouterOptions(enable_rcr=True, enable_frame_diff=True, enable_fast_slow=True, conf_threshold=0.70, escalate_on_miss_streak=1),
        ),
    ]

    eval_tasks = ["click_grasp_moving", "drag_to_goal", "multi_stage_key", "dexterous_sequence"]
    eval_regimes = ["offline", "0.25x", "1.0x", "2.0x", "4.0x"]

    for bname, pri, slow, opts in backend_configs:
        router = BackendRouter(primary=pri, slow=slow, options=opts)
        for task in eval_tasks:
            for reg in eval_regimes:
                if bname == "qwen3-vl-4b_raw_hist" and (task not in ("click_grasp_moving", "dexterous_sequence") or reg not in ("offline", "1.0x")):
                    continue
                rows = [run_2d_episode(task, seed=2000 + i, regime=reg, agent=router, nonperiodic=True) for i in range(args.vlm_episodes)]
                key = f"{bname}|{task}|{reg}"
                results["rt_bench_v2_backends"][key] = summarize_episodes(rows)
                print(f"[2D] {key} -> {results['rt_bench_v2_backends'][key]}", flush=True)
        save_json(args.out, results)

    # Polite small-sample RoMA-27B check (concurrency=1) if endpoint is reachable
    if roma_live:
        roma_router = BackendRouter(
            primary=get_preset("roma-27b"),
            options=RouterOptions(enable_rcr=True, enable_frame_diff=False, enable_fast_slow=False),
        )
        for task in ("click_grasp_moving", "drag_to_goal"):
            for reg in ("offline", "1.0x"):
                rows = [run_2d_episode(task, seed=2000 + i, regime=reg, agent=roma_router, nonperiodic=True) for i in range(args.roma_episodes)]
                key = f"roma-27b_rcr|{task}|{reg}"
                results["rt_bench_v2_backends"][key] = summarize_episodes(rows)
                print(f"[2D-RoMA] {key} -> {results['rt_bench_v2_backends'][key]}", flush=True)
        save_json(args.out, results)

    # Summarize RCR vs Raw History token reduction on matched tasks/regimes
    for task in ("click_grasp_moving", "dexterous_sequence"):
        for reg in ("offline", "1.0x"):
            raw_s = results["rt_bench_v2_backends"].get(f"qwen3-vl-4b_raw_hist|{task}|{reg}")
            rcr_s = results["rt_bench_v2_backends"].get(f"qwen3-vl-4b_rcr|{task}|{reg}")
            if raw_s and rcr_s and raw_s["mean_prompt_tokens"] > 0:
                ep_red = 1.0 - (rcr_s["mean_prompt_tokens"] / raw_s["mean_prompt_tokens"])
                step_red = 1.0 - (rcr_s["mean_prompt_tokens_per_step"] / raw_s["mean_prompt_tokens_per_step"])
                results["rcr_token_ablation"][f"{task}|{reg}"] = {
                    "raw_prompt_tokens": raw_s["mean_prompt_tokens"],
                    "rcr_prompt_tokens": rcr_s["mean_prompt_tokens"],
                    "episode_token_reduction_pct": round(ep_red * 100.0, 2),
                    "raw_prompt_tokens_per_step": raw_s["mean_prompt_tokens_per_step"],
                    "rcr_prompt_tokens_per_step": rcr_s["mean_prompt_tokens_per_step"],
                    "per_step_token_reduction_pct": round(step_red * 100.0, 2),
                    "raw_p50_latency_s": raw_s["p50_latency_s"],
                    "rcr_p50_latency_s": rcr_s["p50_latency_s"],
                    "raw_sr": raw_s["sr"],
                    "rcr_sr": rcr_s["sr"],
                }

    # ------------------------------------------------------------------
    # 3. Headless MuJoCo NanoSkydive-Style 3D Benchmark + Ablations
    # ------------------------------------------------------------------
    mj_tasks = ["mj_static_pick", "mj_moving_pick"]
    mj_regimes = ["offline", "0.25x", "1.0x", "2.0x"]
    mj_configs = [
        ("qwen3-vl-4b_raw_hist", get_preset("qwen3-vl-4b"), None, RouterOptions(enable_rcr=False, enable_frame_diff=False, enable_fast_slow=False)),
        ("qwen3-vl-4b_rcr", get_preset("qwen3-vl-4b"), None, RouterOptions(enable_rcr=True, enable_frame_diff=False, enable_fast_slow=False)),
        ("qwen4-basalt_bridge_rcr", get_preset("qwen4-basalt"), None, RouterOptions(enable_rcr=True, enable_frame_diff=False, enable_fast_slow=False)),
        (
            "fast4b_slow35b_rcr_fdiff",
            get_preset("qwen3-vl-4b"),
            get_preset("qwen4-basalt"),
            RouterOptions(enable_rcr=True, enable_frame_diff=True, enable_fast_slow=True, conf_threshold=0.70, escalate_on_miss_streak=1),
        ),
    ]
    for bname, pri, slow, opts in mj_configs:
        router = BackendRouter(primary=pri, slow=slow, options=opts)
        for task in mj_tasks:
            for reg in mj_regimes:
                if bname == "qwen3-vl-4b_raw_hist" and reg not in ("offline", "1.0x"):
                    continue
                rows = [run_mujoco_episode(task, seed=3000 + i, regime=reg, router=router) for i in range(args.mj_episodes)]
                key = f"{bname}|{task}|{reg}"
                results["mujoco_skydive"][key] = summarize_episodes(rows)
                print(f"[MJ] {key} -> {results['mujoco_skydive'][key]}", flush=True)
        save_json(args.out, results)

    if roma_live:
        roma_mj = BackendRouter(primary=get_preset("roma-27b"), options=RouterOptions(enable_rcr=True))
        for task in ("mj_static_pick", "mj_moving_pick"):
            for reg in ("offline", "1.0x"):
                rows = [run_mujoco_episode(task, seed=3000 + i, regime=reg, router=roma_mj) for i in range(args.roma_episodes)]
                key = f"roma-27b_rcr|{task}|{reg}"
                results["mujoco_skydive"][key] = summarize_episodes(rows)
                print(f"[MJ-RoMA] {key} -> {results['mujoco_skydive'][key]}", flush=True)
        save_json(args.out, results)

    # Frame-Diff Polling Ablation
    r_no_fd = BackendRouter(primary=get_preset("qwen3-vl-4b"), options=RouterOptions(enable_rcr=True, enable_frame_diff=False))
    r_fd = BackendRouter(primary=get_preset("qwen3-vl-4b"), options=RouterOptions(enable_rcr=True, enable_frame_diff=True))
    results["frame_diff_polling_ablation"] = run_frame_diff_polling_ablation(r_no_fd, r_fd)
    print("[FrameDiff Polling]", results["frame_diff_polling_ablation"], flush=True)

    results["meta"]["elapsed_wall_s"] = round(time.perf_counter() - t_start, 2)
    save_json(args.out, results)
    print(f"ALL DONE in {results['meta']['elapsed_wall_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
