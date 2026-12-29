"""Collect F1D RUABench run outputs into a single f1d_results.json."""

import glob
import json
import os
import sys

ROOT = "/data/tangzh/f1d_ruabench"
RUNS = os.path.join(ROOT, "runs")
LOGS = os.path.join(ROOT, "logs")


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def summarize_stats(d):
    if not isinstance(d, dict) or not d:
        return None
    return {
        "count": d.get("count"),
        "mean_s": d.get("mean"),
        "p95_s": d.get("p95"),
        "max_s": d.get("max"),
    }


def policy_label(tag):
    if "slow" in tag:
        return "servo_slow"
    if "servo" in tag:
        return "servo"
    if "_btn_" in tag:
        return "button_servo"
    if "zero" in tag:
        return "zero"
    return "unknown"


def collect_one(run_dir):
    tag = os.path.basename(run_dir)
    res = load_json(os.path.join(run_dir, "result.json"))
    if res is None:
        return {
            "tag": tag,
            "incomplete": True,
            "files": sorted(os.listdir(run_dir)) if os.path.isdir(run_dir) else [],
        }
    envs = res.get("environments") or [{}]
    env = envs[0]
    tr = env.get("task_result") or res.get("task_result") or {}
    metrics = tr.get("metrics") or {}
    em_paths = glob.glob(os.path.join(run_dir, "env_0", "episodes", "*", "episode_metrics.json"))
    em = load_json(em_paths[0], {}) if em_paths else {}
    ap = em.get("anytime_progress") or {}
    stats_path = os.path.join(LOGS, f"tagstats_{tag}.json")
    policy_stats = load_json(stats_path)
    diff = res.get("difficulty") or env.get("difficulty") or {}
    if isinstance(diff, dict):
        preset = diff.get("preset")
        time_scale = diff.get("time_scale")
        timing_mode = diff.get("timing_mode")
    else:
        preset = diff
        time_scale = None
        timing_mode = None
    rc = res.get("resolved_config") if isinstance(res.get("resolved_config"), dict) else {}
    run_cfg = rc.get("run") if isinstance(rc.get("run"), dict) else {}
    subtasks = {k: v for k, v in metrics.items() if k.startswith("subtask_")}
    sub_scores = {k: v for k, v in metrics.items() if k.startswith("score_")}
    extra_metrics = {
        k: v
        for k, v in metrics.items()
        if k
        in (
            "inside",
            "basket_supported",
            "all_other_parcels_returned",
            "target_on_belt",
            "dwell_s",
            "button_triggered",
            "release_time_reached",
            "ball_manipulated",
        )
    }
    out = {
        "tag": tag,
        "policy_label": policy_label(tag),
        "task_id": res.get("task_id") or env.get("task_id"),
        "policy_factory": res.get("policy") or env.get("policy"),
        "evaluation_method": run_cfg.get("evaluation_method"),
        "protocol": preset,
        "timing_mode": timing_mode,
        "time_scale": time_scale,
        "seed": res.get("seed") if res.get("seed") is not None else env.get("seed"),
        "valid": res.get("valid"),
        "outcome": res.get("outcome") or env.get("outcome"),
        "terminal_outcome": env.get("terminal_outcome"),
        "task_status": tr.get("status"),
        "task_reason": tr.get("reason"),
        "score": tr.get("score"),
        "subtasks": subtasks,
        "subtask_scores": sub_scores,
        "extra_metrics": extra_metrics,
        "at_score": ap.get("at_score") if ap else None,
        "at_source": "env_0/episodes/<episode_id>/episode_metrics.json:anytime_progress.at_score "
        "(official ruabench.anytime-progress.v1, at_score = area_wall_s / t_max_wall_s, "
        "t_max_wall_s = budget.max_sim_time_s / execution.time_scale)",
        "at_t_max_wall_s": ap.get("t_max_wall_s") if ap else None,
        "at_area_wall_s": ap.get("area_wall_s") if ap else None,
        "at_events": len(ap.get("events") or []) if ap else None,
        "at_final_progress": (ap.get("events") or [{}])[-1].get("progress")
        if ap and ap.get("events")
        else None,
        "sim_time_s": res.get("sim_time_s"),
        "wall_time_s": res.get("wall_time_s"),
        "rtf": res.get("rtf"),
        "target_rtf": res.get("target_rtf"),
        "pace_ratio": res.get("pace_ratio"),
        "physics_steps": res.get("physics_steps"),
        "max_env_steps": res.get("max_env_steps"),
        "startup_and_execution_s": res.get("startup_and_execution_s"),
        "max_lag_s": res.get("max_lag_s"),
        "max_lag_budget_s": res.get("max_lag_budget_s"),
        "image_age_s": summarize_stats(res.get("image_age_s")),
        "image_age_over_500ms_count": res.get("image_age_over_500ms_count"),
        "out_of_limit_count": env.get("out_of_limit_count"),
        "max_limit_violation": env.get("max_limit_violation"),
        "inference_s": summarize_stats(env.get("inference_s")),
        "model_inference_s": summarize_stats(env.get("model_inference_s")),
        "rejected_replies": env.get("rejected_replies"),
        "policy_local_stats": {
            "calls": (policy_stats or {}).get("calls"),
            "mean_s": (policy_stats or {}).get("mean_s"),
            "p50_s": (policy_stats or {}).get("p50_s"),
            "p95_s": (policy_stats or {}).get("p95_s"),
            "max_s": (policy_stats or {}).get("max_s"),
        }
        if policy_stats
        else None,
        "policy_phases": (policy_stats or {}).get("phases") if policy_stats else None,
        "episode_timing": {
            k: em.get("timing", {}).get(k)
            for k in ("run_s", "stop_s", "success_s", "observed_s", "terminal_sim_s", "success_sim_s")
        }
        if em
        else None,
        "episode_execution": em.get("execution"),
        "em_status": em.get("status"),
        "em_native_verdict": em.get("native_verdict"),
        "run_config": {
            k: run_cfg.get(k)
            for k in (
                "mode",
                "difficulty",
                "time_scale",
                "max_env_steps",
                "control_hz",
                "seed",
                "evaluation_method_kind",
                "evaluation_method",
            )
            if k in run_cfg
        },
    }
    if "anytime_progress" not in em and em:
        out["at_source"] = "episode_metrics.json has no anytime_progress (episode invalid or not tracked)"
    return out


def main():
    include_all = "--all" in sys.argv
    records = []
    for run_dir in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.isdir(run_dir):
            continue
        tag = os.path.basename(run_dir)
        if not include_all and not tag.startswith("f1d_"):
            continue
        records.append(collect_one(run_dir))
    out_path = os.path.join(ROOT, "f1d_results.json")
    with open(out_path, "w") as f:
        json.dump(
            {"runs_root": RUNS, "count": len(records), "runs": records},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print("WROTE", out_path, len(records))
    for r in records:
        if r.get("incomplete"):
            print("INCOMPLETE", r["tag"])
            continue
        print(
            r["tag"],
            r.get("task_id"),
            r.get("protocol"),
            r.get("seed"),
            "valid=" + str(r.get("valid")),
            r.get("outcome"),
            "score=" + str(r.get("score")),
            "at=" + str(r.get("at_score")),
            "sim=" + str(r.get("sim_time_s")),
            "wall=" + str(r.get("wall_time_s")),
        )


if __name__ == "__main__":
    main()
