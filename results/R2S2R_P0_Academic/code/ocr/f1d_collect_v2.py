"""Collect F1D-v2 RUABench run outputs into f1d_v2_results.json."""

import glob
import json
import os
import re
import sys

ROOT = "/data/tangzh/f1d_ruabench_v2"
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
    if "ocr" in tag:
        return "ocr_servo"
    if "servo" in tag:
        return "servo"
    if "zero" in tag:
        return "zero"
    return "unknown"


def find_instruction(run_dir, res):
    # policy-events metadata carries the exact instruction passed to the policy
    pe = os.path.join(run_dir, "env_0", "policy-events.jsonl")
    if os.path.exists(pe):
        try:
            with open(pe) as f:
                for line in f:
                    if "policy_metadata" in line:
                        d = json.loads(line)
                        ins = d.get("metadata", {}).get("instruction")
                        if ins:
                            return ins
        except Exception:
            pass
    # fallback: search result.json
    if isinstance(res, dict):
        s = json.dumps(res)
        m = re.search(r'"instruction"\s*:\s*"([^"]+)"', s)
        if m:
            return m.group(1)
    return None


def parse_target_number(instruction):
    if not instruction:
        return None
    m = re.search(r"(?:parcel|package)\s*(\d+)", instruction, re.I)
    return int(m.group(1)) if m else None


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
        preset, time_scale, timing_mode = diff, None, None
    rc = res.get("resolved_config") if isinstance(res.get("resolved_config"), dict) else {}
    run_cfg = rc.get("run") if isinstance(rc.get("run"), dict) else {}
    instruction = find_instruction(run_dir, res)
    target_num = parse_target_number(instruction)
    subtasks = {k: v for k, v in metrics.items() if k.startswith("subtask_")}
    sub_scores = {k: v for k, v in metrics.items() if k.startswith("score_")}
    extra_metrics = {
        k: v
        for k, v in metrics.items()
        if k in (
            "inside",
            "basket_supported",
            "all_other_parcels_returned",
            "target_on_belt",
            "dwell_s",
        )
    }
    ps = policy_stats or {}
    reco_events = ps.get("reco_events") or []
    accepted = [e for e in reco_events if e.get("accepted")]
    tracks = ps.get("tracks") or []
    # dedupe accepted recognitions by (track_id, digit)
    uniq = {}
    for e in accepted:
        key = (e.get("track_id"), e.get("digit"))
        if key not in uniq or e.get("conf", 0) > uniq[key].get("conf", 0):
            uniq[key] = e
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
        "infrastructure_reason": res.get("infrastructure_reason") or env.get("infrastructure_reason"),
        "terminal_outcome": env.get("terminal_outcome"),
        "task_status": tr.get("status"),
        "task_reason": tr.get("reason"),
        "score": tr.get("score"),
        "subtasks": subtasks,
        "subtask_scores": sub_scores,
        "extra_metrics": extra_metrics,
        "instruction": instruction,
        "target_number": target_num,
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
        "rejected_replies": env.get("rejected_replies"),
        "policy_local_stats": {
            "calls": ps.get("calls"),
            "mean_s": ps.get("mean_s"),
            "p50_s": ps.get("p50_s"),
            "p95_s": ps.get("p95_s"),
            "max_s": ps.get("max_s"),
            "target_num": ps.get("target_num"),
            "final_phase": ps.get("final_phase"),
            "fallback_used": ps.get("fallback_used"),
            "grab_label_num": ps.get("grab_label_num"),
            "grab_label_conf": ps.get("grab_label_conf"),
            "grab_started_t": ps.get("grab_started_t"),
            "attempts": ps.get("attempts"),
            "reco_event_count": len(reco_events),
            "reco_accepted_count": len(accepted),
            "reco_unique": [
                {"track_id": e.get("track_id"), "digit": e.get("digit"), "conf": e.get("conf"),
                 "sim_s": e.get("sim_s"), "world_y": e.get("world_y")}
                for e in sorted(uniq.values(), key=lambda x: (x.get("sim_s") or 0))
            ],
            "reco_events": reco_events,
            "resolved_tracks": [
                {"id": t.get("id"), "num": t.get("num"), "conf": t.get("conf"), "src": t.get("src"),
                 "y_last": None if t.get("y_last") is None else round(t.get("y_last"), 3)}
                for t in tracks
            ],
        }
        if policy_stats
        else None,
        "policy_phases": ps.get("phases") if policy_stats else None,
        "episode_timing": {
            k: em.get("timing", {}).get(k)
            for k in ("run_s", "stop_s", "success_s", "observed_s", "terminal_sim_s", "success_sim_s")
        }
        if em
        else None,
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
        if not include_all and not tag.startswith("f1d_v2_"):
            continue
        records.append(collect_one(run_dir))
    out_path = os.path.join(ROOT, "f1d_v2_results.json")
    with open(out_path, "w") as f:
        json.dump({"runs_root": RUNS, "count": len(records), "runs": records}, f, indent=2, ensure_ascii=False)
    print("WROTE", out_path, len(records))
    for r in records:
        if r.get("incomplete"):
            print("INCOMPLETE", r["tag"])
            continue
        print(
            r["tag"], r.get("task_id"), r.get("policy_label"), r.get("protocol"), r.get("seed"),
            "valid=" + str(r.get("valid")), r.get("outcome"), "score=" + str(r.get("score")),
            "at=" + str(r.get("at_score")), "sim=" + str(r.get("sim_time_s")), "wall=" + str(r.get("wall_time_s")),
            "tgt=" + str(r.get("target_number")),
        )


if __name__ == "__main__":
    main()
