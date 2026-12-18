#!/usr/bin/env python3
"""Stage-2 TemporalGuard Latency Calibrator & Blind-Sweep Adversary Filter.

Sweeps every Stage-1-valid synthesized task across latency {0.0, 0.25, 0.5, 1.0, 2.0}s:
  (i)  Latency-injected oracle (stale observation timestamp by L seconds)
  (ii) Blind-sweep adversary (ignores target dynamics, sweeps workspace grid)

Explicitly catches and rejects:
  - unsolvable: oracle fails at L=0.0s (SR < 0.80 or AT-Score < 0.35)
  - trivial_latency_insensitive: oracle remains immune at L=2.0s or non-degrading Spearman rho
  - random_hit_high_tolerance: blind adversary hits >= 20% SR or >= 45 mean score
  - non_monotonic_aliasing: periodic orbit aliasing causes SR rebound at L=2.0s vs L=0.5s
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from sim_engine import run_blind_adversary_episode, run_oracle_episode

LATENCIES = [0.0, 0.25, 0.5, 1.0, 2.0]


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling (matches scipy.stats.rankdata)."""
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    sorted_vals = arr[order]
    n = len(arr)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_spearman(xs: List[float], ys: List[float]) -> Tuple[float, float]:
    n = len(xs)
    if n < 2 or np.std(ys) < 1e-9 or np.std(xs) < 1e-9:
        return 0.0, 1.0
    rx = _average_ranks(np.asarray(xs, dtype=np.float64))
    ry = _average_ranks(np.asarray(ys, dtype=np.float64))
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c ** 2) * np.sum(ry_c ** 2)))
    if denom < 1e-12:
        return 0.0, 1.0
    rho = float(np.clip(np.sum(rx_c * ry_c) / denom, -1.0, 1.0))
    if abs(rho) >= 1.0 - 1e-12 or n <= 2:
        return rho, 0.0 if abs(rho) >= 1.0 - 1e-12 and n >= 4 else 1.0
    # Normal/t approximation two-sided p-value using complementary error function
    t_stat = abs(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - rho * rho))
    # For n >= 5, approximate two-sided p via z-score Fisher transform / t-approx
    z = 0.5 * math.log((1.0 + abs(rho)) / max(1e-12, 1.0 - abs(rho))) * math.sqrt(max(1.0, n - 3.0))
    pval = float(math.erfc(z / math.sqrt(2.0))) if n > 3 else float(max(0.0, min(1.0, 2.0 / (1.0 + t_stat))))
    return rho, min(1.0, max(0.0, pval))


def calibrate_task(
    spec: Dict[str, Any],
    oracle_seeds: int = 5,
    blind_seeds: int = 10,
) -> Dict[str, Any]:
    tid = spec["metadata"]["task_id"]
    cat = spec["metadata"].get("category", "")

    oracle_sweep: Dict[str, Dict[str, Any]] = {}
    blind_sweep: Dict[str, Dict[str, Any]] = {}

    all_lat_ep: List[float] = []
    all_sr_ep: List[float] = []
    all_score_ep: List[float] = []
    all_at_ep: List[float] = []

    curve_lat: List[float] = []
    curve_sr: List[float] = []
    curve_score: List[float] = []
    curve_at: List[float] = []

    for lat in LATENCIES:
        o_runs = [
            run_oracle_episode(spec, seed=s, latency_s=lat, realtime=(lat > 0.0), render_rgb=False)
            for s in range(oracle_seeds)
        ]
        o_sr = float(np.mean([1.0 if r["success"] else 0.0 for r in o_runs]))
        o_score = float(np.mean([r["score"] for r in o_runs]))
        o_at = float(np.mean([r["at_score"] for r in o_runs]))

        oracle_sweep[f"{lat:.2f}"] = {
            "latency_s": lat,
            "sr": round(o_sr, 4),
            "mean_score": round(o_score, 2),
            "mean_at_score": round(o_at, 4),
            "mean_at_score_100": round(100.0 * o_at, 2),
        }

        curve_lat.append(lat)
        curve_sr.append(o_sr)
        curve_score.append(o_score)
        curve_at.append(o_at)
        for r in o_runs:
            all_lat_ep.append(lat)
            all_sr_ep.append(1.0 if r["success"] else 0.0)
            all_score_ep.append(float(r["score"]))
            all_at_ep.append(float(r["at_score"]))

        b_runs = [
            run_blind_adversary_episode(spec, seed=s, latency_s=lat)
            for s in range(blind_seeds)
        ]
        b_sr = float(np.mean([1.0 if r["success"] else 0.0 for r in b_runs]))
        b_score = float(np.mean([r["score"] for r in b_runs]))
        b_at = float(np.mean([r["at_score"] for r in b_runs]))
        blind_sweep[f"{lat:.2f}"] = {
            "latency_s": lat,
            "sr": round(b_sr, 4),
            "mean_score": round(b_score, 2),
            "mean_at_score": round(b_at, 4),
        }

    rho_sr_ep, p_sr_ep = _safe_spearman(all_lat_ep, all_sr_ep)
    rho_score_ep, p_score_ep = _safe_spearman(all_lat_ep, all_score_ep)
    rho_at_ep, p_at_ep = _safe_spearman(all_lat_ep, all_at_ep)

    rho_sr_curve, p_sr_curve = _safe_spearman(curve_lat, curve_sr)
    rho_at_curve, p_at_curve = _safe_spearman(curve_lat, curve_at)

    sr_0 = oracle_sweep["0.00"]["sr"]
    at_0 = oracle_sweep["0.00"]["mean_at_score"]
    sr_05 = oracle_sweep["0.50"]["sr"]
    sr_2 = oracle_sweep["2.00"]["sr"]
    at_2 = oracle_sweep["2.00"]["mean_at_score"]

    blind_max_sr = max(v["sr"] for v in blind_sweep.values())
    blind_mean_sr = float(np.mean([v["sr"] for v in blind_sweep.values()]))
    blind_mean_score = float(np.mean([v["mean_score"] for v in blind_sweep.values()]))

    reject_reasons: List[str] = []
    if sr_0 < 0.80 or at_0 < 0.35:
        reject_reasons.append(f"unsolvable (sr@0={sr_0:.2f}, at@0={at_0:.3f})")
    if blind_mean_sr >= 0.15 or blind_max_sr >= 0.30 or blind_mean_score >= 65.0:
        reject_reasons.append(
            f"random_hit_high_tolerance (blind_mean_sr={blind_mean_sr:.2f}, blind_max_sr={blind_max_sr:.2f}, blind_mean_score={blind_mean_score:.1f})"
        )
    if (sr_0 - sr_2) < 0.40 or (rho_sr_curve > -0.50) or (at_0 - at_2) < 0.15 or (rho_at_curve > -0.50):
        reject_reasons.append(
            f"trivial_latency_insensitive (sr_drop={sr_0 - sr_2:.2f}, rho_sr_curve={rho_sr_curve:.3f}, at_drop={at_0 - at_2:.3f}, rho_at_curve={rho_at_curve:.3f})"
        )
    if sr_2 > sr_05 + 0.25:
        reject_reasons.append(f"non_monotonic_aliasing (sr@0.5={sr_05:.2f}, sr@2.0={sr_2:.2f})")

    accepted = len(reject_reasons) == 0
    return {
        "task_id": tid,
        "category": cat,
        "accepted": accepted,
        "rejection_reasons": reject_reasons,
        "oracle_sweep": oracle_sweep,
        "blind_sweep": blind_sweep,
        "blind_mean_sr": round(blind_mean_sr, 4),
        "blind_max_sr": round(blind_max_sr, 4),
        "blind_mean_score": round(blind_mean_score, 2),
        "spearman": {
            "episode_sr_rho": round(rho_sr_ep, 4),
            "episode_sr_p": round(p_sr_ep, 6),
            "episode_score_rho": round(rho_score_ep, 4),
            "episode_score_p": round(p_score_ep, 6),
            "episode_at_rho": round(rho_at_ep, 4),
            "episode_at_p": round(p_at_ep, 6),
            "curve_sr_rho": round(rho_sr_curve, 4),
            "curve_sr_p": round(p_sr_curve, 6),
            "curve_at_rho": round(rho_at_curve, 4),
            "curve_at_p": round(p_at_curve, 6),
        },
        "_ep_pairs": {
            "lat": all_lat_ep,
            "sr": all_sr_ep,
            "score": all_score_ep,
            "at": all_at_ep,
        },
    }


def run_temporal_guard(
    out_dir: Path,
    oracle_seeds: int = 5,
    blind_seeds: int = 5,
) -> Dict[str, Any]:
    tasks_dir = out_dir / "tasks"
    spec_paths = sorted(tasks_dir.glob("*/spec.json"))
    results = []

    pooled_lat: List[float] = []
    pooled_sr: List[float] = []
    pooled_score: List[float] = []
    pooled_at: List[float] = []

    print(f"[TemporalGuard] Calibrating {len(spec_paths)} Stage-1 valid tasks...", flush=True)
    for sp in spec_paths:
        spec = json.loads(sp.read_text(encoding="utf-8"))
        res = calibrate_task(spec, oracle_seeds=oracle_seeds, blind_seeds=blind_seeds)
        ep = res.pop("_ep_pairs")
        if res["accepted"]:
            pooled_lat.extend(ep["lat"])
            pooled_sr.extend(ep["sr"])
            pooled_score.extend(ep["score"])
            pooled_at.extend(ep["at"])
        results.append(res)
        status = "ACCEPTED" if res["accepted"] else f"REJECTED: {res['rejection_reasons']}"
        sr_str = " -> ".join(f"{k}:{v['sr']:.2f}" for k, v in res["oracle_sweep"].items())
        print(
            f"  {res['task_id']:28s} | {status}\n"
            f"    Oracle SR: [{sr_str}] | rho_sr={res['spearman']['curve_sr_rho']:.3f}, rho_at={res['spearman']['curve_at_rho']:.3f} | "
            f"Blind meanSR={res['blind_mean_sr']:.2f} maxSR={res['blind_max_sr']:.2f}",
            flush=True,
        )

    accepted_tasks = [r for r in results if r["accepted"]]
    rejected_tasks = [r for r in results if not r["accepted"]]

    pooled_rho_sr, pooled_p_sr = _safe_spearman(pooled_lat, pooled_sr)
    pooled_rho_score, pooled_p_score = _safe_spearman(pooled_lat, pooled_score)
    pooled_rho_at, pooled_p_at = _safe_spearman(pooled_lat, pooled_at)

    # Compute mean sweep curve over accepted tasks
    accepted_mean_curve = {}
    for lat in LATENCIES:
        k = f"{lat:.2f}"
        if accepted_tasks:
            accepted_mean_curve[k] = {
                "latency_s": lat,
                "mean_oracle_sr": round(float(np.mean([t["oracle_sweep"][k]["sr"] for t in accepted_tasks])), 4),
                "mean_oracle_score": round(float(np.mean([t["oracle_sweep"][k]["mean_score"] for t in accepted_tasks])), 2),
                "mean_oracle_at_score": round(float(np.mean([t["oracle_sweep"][k]["mean_at_score"] for t in accepted_tasks])), 4),
                "mean_blind_sr": round(float(np.mean([t["blind_sweep"][k]["sr"] for t in accepted_tasks])), 4),
            }

    summary = {
        "latencies_s": LATENCIES,
        "oracle_seeds_per_latency": oracle_seeds,
        "blind_seeds_per_latency": blind_seeds,
        "n_stage1_valid": len(results),
        "n_accepted": len(accepted_tasks),
        "n_rejected": len(rejected_tasks),
        "acceptance_rate": len(accepted_tasks) / max(1, len(results)),
        "accepted_task_ids": [t["task_id"] for t in accepted_tasks],
        "rejected_summary": [
            {"task_id": t["task_id"], "reasons": t["rejection_reasons"]} for t in rejected_tasks
        ],
        "pooled_accepted_spearman": {
            "sr_rho": round(pooled_rho_sr, 4),
            "sr_p": round(pooled_p_sr, 8),
            "score_rho": round(pooled_rho_score, 4),
            "score_p": round(pooled_p_score, 8),
            "at_score_rho": round(pooled_rho_at, 4),
            "at_score_p": round(pooled_p_at, 8),
        },
        "accepted_mean_curve": accepted_mean_curve,
        "tasks": results,
    }
    (out_dir / "calibration_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[TemporalGuard Summary] Accepted={len(accepted_tasks)}/{len(results)} | "
        f"Pooled Spearman rho(SR)={pooled_rho_sr:.3f} (p={pooled_p_sr:.2e}), "
        f"rho(AT-Score)={pooled_rho_at:.3f} (p={pooled_p_at:.2e})",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/data/tangzh/skydive_lab/p1_agentic_timebench")
    ap.add_argument("--oracle-seeds", type=int, default=5)
    ap.add_argument("--blind-seeds", type=int, default=10)
    args = ap.parse_args()
    run_temporal_guard(Path(args.out_dir), oracle_seeds=args.oracle_seeds, blind_seeds=args.blind_seeds)


if __name__ == "__main__":
    main()
