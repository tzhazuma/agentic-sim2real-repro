#!/usr/bin/env python3
"""Stage-2 TemporalGuard v2: Latency Calibrator, Adversary Filter & Closed-Loop Repair.

Sweeps every Stage-1-valid synthesized task across latency {0.0, 0.25, 0.5, 1.0, 2.0}s:
  (i)  Latency-injected oracle (stale observation timestamp by L seconds)
  (ii) Blind-sweep adversary (ignores target dynamics, sweeps workspace grid)

Hardened v2 Closed-Loop Stage-2 Feedback Repair:
  - Computes Stage-2 acceptance BEFORE repair.
  - When Stage-2 rejects a non-stress task (`non_monotonic_aliasing`,
    `trivial_latency_insensitive`, `random_hit_high_tolerance`, `unsolvable`),
    feeds the full latency sweep curve + rejection reasons back to `qwen4-basalt`
    for up to 2 Stage-2 calibration repair rounds (re-verifying Stage-1 invariants
    at every candidate).
  - Keeps intentional negative stress controls (`t11_stress_quasi_static`,
    `t12_stress_wide_tolerance`) UN-REPAIRED so TemporalGuard demonstrates catching them.
  - Computes Stage-2 acceptance AFTER repair and pooled Spearman rho(SR), rho(AT-Score).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sim_engine_v2 import run_blind_adversary_episode, run_oracle_episode
from synthesizer_v2 import (
    DEFAULT_SYNTH_MODEL,
    DEFAULT_SYNTH_URL,
    SYSTEM_PROMPT,
    call_basalt,
    extract_json_object,
    verify_stage1,
)

LATENCIES = [0.0, 0.25, 0.5, 1.0, 2.0]


def _is_stress_control(task_id: str, category: str) -> bool:
    return "stress_" in task_id or "stress_" in category


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling."""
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
    t_stat = abs(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - rho * rho))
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
        "is_stress_control": _is_stress_control(tid, cat),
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


def _build_stage2_repair_guidance(res: Dict[str, Any]) -> str:
    reasons_text = " | ".join(res["rejection_reasons"])
    tips: List[str] = []
    if "non_monotonic_aliasing" in reasons_text:
        tips.append(
            "- NON-MONOTONIC ALIASING DETECTED: `sr@2.0` rebounded above `sr@0.5`! "
            "Fix this by: (1) breaking periodic phase recurrence — e.g., increase chirp acceleration (`+ 0.45*t*t`), "
            "use non-repeating/irrational frequencies or damped/accelerating motion, OR increase angular/linear speed; "
            "(2) tightening `grasp_radius` (e.g. 0.042-0.050) and/or `max_sim_time_s` (e.g. 5.5-6.5s) so stale 2.0s predictions "
            "do NOT accidentally land back near the target at a later cycle, ensuring SR decreases monotonically from L=0.0 -> 0.5 -> 2.0!"
        )
    if "trivial_latency_insensitive" in reasons_text:
        tips.append(
            "- TRIVIAL / LATENCY INSENSITIVE: Oracle did not degrade sharply enough at L=2.0s. "
            "Increase target/bin velocity/angular speed (e.g. 1.5x faster), tighten `grasp_radius` (~0.045-0.052) and "
            "`place_radius` (~0.055-0.062), and/or tighten any deadline so L=0.0s achieves SR>=0.80 while L=2.0s drops by >=0.40 SR and rho <= -0.50."
        )
    if "random_hit_high_tolerance" in reasons_text:
        tips.append(
            "- RANDOM HIT / HIGH TOLERANCE: Blind grid adversary succeeded too often. "
            "Reduce `grasp_radius` (<=0.055) and `place_radius` (<=0.065), enlarge motion amplitude, and keep target/bin away from fixed grid centers."
        )
    if "unsolvable" in reasons_text:
        tips.append(
            "- UNSOLVABLE AT L=0.0s: Ensure `oracle_policy` accurately leads motion at `t_arr = sim_t + dist / eef_speed`, "
            "respects `requires_switch` / `gate_closed_blocking` / `obstacle_collision`, and `max_actions` & `max_sim_time_s` give enough budget."
        )
    return "\n".join(tips)


def _repair_task_stage2(
    spec: Dict[str, Any],
    initial_res: Dict[str, Any],
    base_url: str,
    model: str,
    max_stage2_rounds: int,
    oracle_seeds: int,
    blind_seeds: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run up to `max_stage2_rounds` closed-loop Stage-2 calibration repair rounds."""
    tid = spec["metadata"]["task_id"]
    cat = spec["metadata"].get("category", "")
    current_spec = spec
    current_res = initial_res

    repair_log: Dict[str, Any] = {
        "task_id": tid,
        "initial_reasons": list(initial_res["rejection_reasons"]),
        "rounds": [],
        "repaired": False,
        "accepted_round": None,
    }

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task `{tid}` (category `{cat}`) PASSED Stage-1 physics/solvability checks, "
                f"but FAILED Stage-2 TemporalGuard latency calibration!\n\n"
                f"Rejection reasons:\n{json.dumps(current_res['rejection_reasons'], indent=2)}\n\n"
                f"Oracle latency sweep:\n{json.dumps(current_res['oracle_sweep'], indent=2)}\n\n"
                f"Blind adversary stats: mean_sr={current_res['blind_mean_sr']}, "
                f"max_sr={current_res['blind_max_sr']}, mean_score={current_res['blind_mean_score']}\n"
                f"Spearman: {json.dumps(current_res['spearman'])}\n\n"
                f"Calibration Repair Guidance:\n{_build_stage2_repair_guidance(current_res)}\n\n"
                f"Current failing spec.json:\n{json.dumps(current_spec, indent=2)}\n\n"
                "Return the COMPLETE repaired JSON object (preserving task_id, category, and Stage-1 invariants including Typed MJCF Helpers & no self-occlusion)."
            ),
        },
    ]

    for r in range(1, max_stage2_rounds + 1):
        round_rec: Dict[str, Any] = {"stage2_round": r, "stage1_ok": False, "stage2_ok": False}
        raw_text = ""
        cand_spec: Optional[Dict[str, Any]] = None
        s1_ok = False
        s1_diag: Dict[str, Any] = {}

        # Up to 1 Stage-1 inner fix if candidate breaks Stage-1 syntax/solvability
        for inner in range(2):
            try:
                raw_text, llm_dt = call_basalt(messages, base_url=base_url, model=model)
                cand_spec = extract_json_object(raw_text)
                cand_spec.setdefault("metadata", {})
                cand_spec["metadata"]["task_id"] = tid
                cand_spec["metadata"]["category"] = cat
                s1_ok, s1_diag = verify_stage1(cand_spec)
                round_rec["llm_latency_s"] = round(llm_dt, 3)
            except Exception as e:
                s1_ok = False
                s1_diag = {"error_stage": "llm_or_json_parse", "error_detail": f"{type(e).__name__}: {e}"}

            if s1_ok:
                break
            if inner == 0:
                messages.append({"role": "assistant", "content": raw_text[:12000] if raw_text else "{}"})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your Stage-2 repair candidate broke Stage-1 verification:\n"
                        f"{json.dumps(s1_diag, indent=2)}\n"
                        "Fix the Stage-1 issue while keeping the Stage-2 calibration fix, and return complete JSON."
                    ),
                })

        round_rec["stage1_ok"] = s1_ok
        round_rec["stage1_error"] = None if s1_ok else s1_diag.get("error_detail")

        if not s1_ok or cand_spec is None:
            print(f"    [Stage-2 Repair r={r}] Stage-1 failed: {str(s1_diag.get('error_detail'))[:120]}", flush=True)
            repair_log["rounds"].append(round_rec)
            continue

        cand_res = calibrate_task(cand_spec, oracle_seeds=oracle_seeds, blind_seeds=blind_seeds)
        round_rec["stage2_ok"] = cand_res["accepted"]
        round_rec["rejection_reasons"] = cand_res["rejection_reasons"]
        round_rec["oracle_sweep"] = cand_res["oracle_sweep"]
        round_rec["spearman"] = cand_res["spearman"]
        repair_log["rounds"].append(round_rec)

        sr_str = " -> ".join(f"{k}:{v['sr']:.2f}" for k, v in cand_res["oracle_sweep"].items())
        print(
            f"    [Stage-2 Repair r={r}] accepted={cand_res['accepted']} | "
            f"Oracle SR=[{sr_str}] | rho_sr={cand_res['spearman']['curve_sr_rho']:.3f} | "
            f"reasons={cand_res['rejection_reasons']}",
            flush=True,
        )

        if cand_res["accepted"]:
            current_spec = cand_spec
            current_res = cand_res
            repair_log["repaired"] = True
            repair_log["accepted_round"] = r
            break

        # Keep latest valid Stage-1 candidate for feedback on next round
        current_spec = cand_spec
        current_res = cand_res
        if r < max_stage2_rounds:
            messages.append({"role": "assistant", "content": raw_text[:12000] if raw_text else "{}"})
            messages.append({
                "role": "user",
                "content": (
                    f"Stage-2 calibration round {r} STILL REJECTED:\n"
                    f"Reasons: {json.dumps(cand_res['rejection_reasons'])}\n"
                    f"Oracle sweep: {json.dumps(cand_res['oracle_sweep'], indent=2)}\n"
                    f"Spearman: {json.dumps(cand_res['spearman'])}\n\n"
                    f"Additional guidance:\n{_build_stage2_repair_guidance(cand_res)}\n\n"
                    "Make a stronger parameter/trajectory adjustment and return the complete JSON."
                ),
            })

    return current_spec, current_res, repair_log


def _summarize_pool(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    pooled_lat: List[float] = []
    pooled_sr: List[float] = []
    pooled_score: List[float] = []
    pooled_at: List[float] = []

    for r in results:
        if r["accepted"]:
            ep = r["_ep_pairs"]
            pooled_lat.extend(ep["lat"])
            pooled_sr.extend(ep["sr"])
            pooled_score.extend(ep["score"])
            pooled_at.extend(ep["at"])

    accepted_tasks = [r for r in results if r["accepted"]]
    rejected_tasks = [r for r in results if not r["accepted"]]
    real_tasks = [r for r in results if not r.get("is_stress_control", False)]
    real_accepted = [r for r in real_tasks if r["accepted"]]

    rho_sr, p_sr = _safe_spearman(pooled_lat, pooled_sr)
    rho_score, p_score = _safe_spearman(pooled_lat, pooled_score)
    rho_at, p_at = _safe_spearman(pooled_lat, pooled_at)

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

    return {
        "n_stage1_valid": len(results),
        "n_accepted": len(accepted_tasks),
        "n_rejected": len(rejected_tasks),
        "acceptance_rate": len(accepted_tasks) / max(1, len(results)),
        "n_real_tasks": len(real_tasks),
        "n_real_accepted": len(real_accepted),
        "real_tasks_acceptance_rate": len(real_accepted) / max(1, len(real_tasks)),
        "accepted_task_ids": [t["task_id"] for t in accepted_tasks],
        "rejected_summary": [
            {"task_id": t["task_id"], "is_stress_control": t.get("is_stress_control", False), "reasons": t["rejection_reasons"]}
            for t in rejected_tasks
        ],
        "pooled_accepted_spearman": {
            "sr_rho": round(rho_sr, 4),
            "sr_p": round(p_sr, 8),
            "score_rho": round(rho_score, 4),
            "score_p": round(p_score, 8),
            "at_score_rho": round(rho_at, 4),
            "at_score_p": round(p_at, 8),
        },
        "accepted_mean_curve": accepted_mean_curve,
    }


def run_temporal_guard(
    out_dir: Path,
    oracle_seeds: int = 5,
    blind_seeds: int = 10,
    max_stage2_repairs: int = 2,
    base_url: str = DEFAULT_SYNTH_URL,
    model: str = DEFAULT_SYNTH_MODEL,
) -> Dict[str, Any]:
    tasks_dir = out_dir / "tasks"
    spec_paths = sorted(tasks_dir.glob("*/spec.json"))
    specs: Dict[str, Dict[str, Any]] = {}
    initial_results: List[Dict[str, Any]] = []

    print(f"[TemporalGuard v2] Initial sweep across {len(spec_paths)} Stage-1 valid tasks...", flush=True)
    for sp in spec_paths:
        spec = json.loads(sp.read_text(encoding="utf-8"))
        tid = spec["metadata"]["task_id"]
        specs[tid] = spec
        res = calibrate_task(spec, oracle_seeds=oracle_seeds, blind_seeds=blind_seeds)
        initial_results.append(res)
        status = "ACCEPTED" if res["accepted"] else f"REJECTED: {res['rejection_reasons']}"
        sr_str = " -> ".join(f"{k}:{v['sr']:.2f}" for k, v in res["oracle_sweep"].items())
        print(
            f"  [Before] {tid:30s} | {status}\n"
            f"    Oracle SR: [{sr_str}] | rho_sr={res['spearman']['curve_sr_rho']:.3f}, rho_at={res['spearman']['curve_at_rho']:.3f} | "
            f"Blind meanSR={res['blind_mean_sr']:.2f} maxSR={res['blind_max_sr']:.2f}",
            flush=True,
        )

    before_summary = _summarize_pool(initial_results)
    print(
        f"\n[TemporalGuard v2 Before-Repair] Accepted={before_summary['n_accepted']}/{before_summary['n_stage1_valid']} "
        f"({before_summary['acceptance_rate']:.1%}) | RealTasks={before_summary['n_real_accepted']}/{before_summary['n_real_tasks']} "
        f"({before_summary['real_tasks_acceptance_rate']:.1%})",
        flush=True,
    )

    # Closed-loop Stage-2 Feedback Repair for non-stress rejected tasks
    final_results: List[Dict[str, Any]] = []
    repair_history: List[Dict[str, Any]] = []
    repairs_attempted = 0
    repairs_succeeded = 0

    for res in initial_results:
        tid = res["task_id"]
        if res["accepted"]:
            res["repaired_in_stage2"] = False
            final_results.append(res)
            continue

        if res["is_stress_control"]:
            print(f"\n[TemporalGuard v2] Skipping repair for intentional stress control: {tid}", flush=True)
            res["repaired_in_stage2"] = False
            res["repair_skipped_stress_control"] = True
            final_results.append(res)
            continue

        if max_stage2_repairs <= 0:
            res["repaired_in_stage2"] = False
            final_results.append(res)
            continue

        print(f"\n[TemporalGuard v2] Running closed-loop Stage-2 repair (up to {max_stage2_repairs} rounds) for {tid}...", flush=True)
        repairs_attempted += 1
        new_spec, new_res, rlog = _repair_task_stage2(
            specs[tid],
            res,
            base_url=base_url,
            model=model,
            max_stage2_rounds=max_stage2_repairs,
            oracle_seeds=oracle_seeds,
            blind_seeds=blind_seeds,
        )
        repair_history.append(rlog)
        if new_res["accepted"]:
            repairs_succeeded += 1
            tdir = tasks_dir / tid
            (tdir / "spec.json").write_text(json.dumps(new_spec, indent=2), encoding="utf-8")
            (tdir / "scene.xml").write_text(new_spec["mjcf_xml"], encoding="utf-8")
            new_res["repaired_in_stage2"] = True
            new_res["stage2_repair_round"] = rlog["accepted_round"]
            final_results.append(new_res)
        else:
            res["repaired_in_stage2"] = False
            final_results.append(res)

    after_summary = _summarize_pool(final_results)

    # Strip internal _ep_pairs before saving JSON
    clean_before = [{k: v for k, v in r.items() if k != "_ep_pairs"} for r in initial_results]
    clean_final = [{k: v for k, v in r.items() if k != "_ep_pairs"} for r in final_results]

    summary = {
        "pipeline_version": "v2",
        "latencies_s": LATENCIES,
        "oracle_seeds_per_latency": oracle_seeds,
        "blind_seeds_per_latency": blind_seeds,
        "max_stage2_repairs": max_stage2_repairs,
        "before_repair": {
            **before_summary,
            "tasks": clean_before,
        },
        "stage2_repairs_attempted": repairs_attempted,
        "stage2_repairs_succeeded": repairs_succeeded,
        "stage2_repair_history": repair_history,
        **after_summary,
        "tasks": clean_final,
    }
    (out_dir / "calibration_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[TemporalGuard v2 After-Repair] Accepted={after_summary['n_accepted']}/{after_summary['n_stage1_valid']} "
        f"({after_summary['acceptance_rate']:.1%}) | RealTasks={after_summary['n_real_accepted']}/{after_summary['n_real_tasks']} "
        f"({after_summary['real_tasks_acceptance_rate']:.1%}) | "
        f"Repairs={repairs_succeeded}/{repairs_attempted} | "
        f"Pooled Spearman rho(SR)={after_summary['pooled_accepted_spearman']['sr_rho']:.3f} "
        f"(p={after_summary['pooled_accepted_spearman']['sr_p']:.2e}), "
        f"rho(AT-Score)={after_summary['pooled_accepted_spearman']['at_score_rho']:.3f} "
        f"(p={after_summary['pooled_accepted_spearman']['at_score_p']:.2e})",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/data/tangzh/skydive_lab/p1_agentic_timebench/v2")
    ap.add_argument("--oracle-seeds", type=int, default=5)
    ap.add_argument("--blind-seeds", type=int, default=10)
    ap.add_argument("--max-stage2-repairs", type=int, default=2)
    ap.add_argument("--base-url", default=DEFAULT_SYNTH_URL)
    ap.add_argument("--model", default=DEFAULT_SYNTH_MODEL)
    args = ap.parse_args()
    run_temporal_guard(
        Path(args.out_dir),
        oracle_seeds=args.oracle_seeds,
        blind_seeds=args.blind_seeds,
        max_stage2_repairs=args.max_stage2_repairs,
        base_url=args.base_url,
        model=args.model,
    )


if __name__ == "__main__":
    main()
