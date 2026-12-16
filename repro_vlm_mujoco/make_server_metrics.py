#!/usr/bin/env python3
"""Aggregate server-side results into metrics_server.json (pure stdlib)."""
import json
import os
import statistics as st

BASE = os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def p95(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    rank = 0.95 * (len(xs) - 1)
    lo = int(rank)
    hi = min(len(xs) - 1, lo + 1)
    frac = rank - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


mj = load("mujoco_grounding_server.json")
mj_local = load("mujoco_grounding.json")
lib = load("libero_grounding_server.json")
t4 = load("text_qwen3vl4b_server.json")
tq4 = load("text_qwen4_35b_server.json")
cl_obj = load("libero_object_closed_loop_server.json")
cl_sp = load("libero_closed_loop_server.json")

# first 10 scenes (40 rows) of server run for direct comparison with local run (10 scenes, same seed)
rows10 = [r for r in mj["rows"] if r["scene"] < 10]
mj_first10 = {
    "n": len(rows10),
    "vlm_hit_rate": mean([1.0 if r.get("vlm_hit") else 0.0 for r in rows10]),
    "vlm_mean_err_px": mean([r.get("vlm_err") for r in rows10]),
    "vlm_median_err_px": median([r.get("vlm_err") for r in rows10]),
    "color_hit_rate": mean([1.0 if r.get("color_hit") else 0.0 for r in rows10]),
    "vlm_latency_mean_s": mean([r.get("vlm_latency_s") for r in rows10]),
    "vlm_latency_p50_s": median([r.get("vlm_latency_s") for r in rows10]),
}


def text_summary(t):
    rows = t["rows"]
    out = {"model": t["model"], "endpoint": t["endpoint"], "queries": t["queries"],
           "wall_time_s": t["wall_time_s"], "request_errors": t["request_errors"],
           "max_tokens": t["config"].get("max_tokens")}
    for key in ("projection", "selection", "planning"):
        sub = [r for r in rows if r["type"] == key]
        lats = [r["latency_s"] for r in sub]
        acc_key = "hit" if key == "projection" else "correct"
        errs = [r.get("err_px") for r in sub if r.get("err_px") is not None]
        out[key] = {
            "n": len(sub),
            "accuracy": mean([1.0 if r[acc_key] else 0.0 for r in sub]),
            "parse_rate": mean([1.0 if r.get("parse_ok") else 0.0 for r in sub]),
            "mean_err_px": mean(errs) if key == "projection" else None,
            "median_err_px": median(errs) if key == "projection" else None,
            "latency_mean_s": mean(lats),
            "latency_p50_s": median(lats),
            "latency_p95_s": p95(lats),
        }
    return out


metrics = {
    "source": "server 148 /dev/shm/tangzh_vlm_mini, 2026-12-16",
    "server_env": {
        "host": "10.19.138.148",
        "python": "/dev/shm/tangzh_spar/libero_venv/bin/python (3.12.3, mujoco 3.2.3, robosuite 1.4.0, PIL 13.0.0, numpy 2.5.5, matplotlib 3.11.2)",
        "gl": "MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device",
        "LIBERO": "/dev/shm/tangzh_spar/LIBERO (read-only reuse), LIBERO_CONFIG_PATH=/dev/shm/tangzh_spar/libero_cfg",
        "endpoints": {
            "qwen3_vl_4b": "http://127.0.0.1:8000/v1 model qwen3-vl-4b-instruct (image+text)",
            "qwen3_5_4b": "http://127.0.0.1:18200/v1 NOT AVAILABLE: vLLM process crashed at startup (EngineCore initialization failed in /dev/shm/tangzh_other_official/vllm_18200.log); port not listening",
            "qwen4_35b_a3b": "http://10.19.138.148:18000/v1 model qwen4-5090/q4-quality (llama-swap GGUF, text-only reasoning model; API key read from /proc/545126/environ in-shell, not stored)",
            "qwen3_5_9b": "not attempted: no local cache and no free/non-reserved GPU allowed for starting a new heavy service",
        },
        "gpu_policy": "did not touch GPU2/GaP or GPU3/SPAR; no model service started by this task",
    },
    "mujoco_grounding_server": {
        "queries": mj["queries"], "scenes": mj["config"]["scenes"], "seed": mj["config"]["seed"],
        "hit_px": mj["hit_threshold_px"], "wall_time_s": mj["wall_time_s"],
        "color_baseline": mj["color_baseline"], "vlm": mj["vlm"],
        "vlm_latency_s": mj["vlm_latency_s"], "vlm_parse_errors": mj["vlm_parse_errors"],
        "by_view": mj["by_view"], "by_target": mj["by_target"],
        "first10_scenes_subset": mj_first10,
    },
    "mujoco_grounding_local_reference": {
        "queries": mj_local["queries"],
        "color_baseline": mj_local["color_baseline"],
        "vlm": mj_local["vlm"],
        "vlm_latency_s": mj_local["vlm_latency_s"],
        "vlm_parse_errors": mj_local["vlm_parse_errors"],
    },
    "libero_grounding_server": {
        "suite": lib["config"]["suite"], "tasks": lib["config"]["tasks"],
        "states_per_task": lib["config"]["states_per_task"], "size": lib["config"]["size"],
        "hit_px": lib["config"]["hit_px"], "queries": lib["queries"],
        "gt_method": "analytic pinhole projection of object body center through robosuite camera extrinsics (vertical axis adjusted to match agentview image orientation; overlays manually checked)",
        "vlm": lib["vlm"], "center_baseline": lib["center_baseline"],
        "vlm_latency_s": lib["vlm_latency_s"], "vlm_parse_errors": lib["vlm_parse_errors"],
        "vlm_request_errors": lib["vlm_request_errors"], "by_task": lib["by_task"],
        "wall_time_s": lib["wall_time_s"],
    },
    "text_policy_qwen3_vl_4b_server": text_summary(t4),
    "text_policy_qwen4_35b_server": text_summary(tq4),
    "qwen4_notes": "reasoning model: max_tokens=160/512/2048 truncated reasoning for many queries (empty content); final run used max_tokens=4096, still 4/20 projection queries returned empty content (parse_rate 0.80). First request warm-up/load took 36s; subsequent per-request latency includes reasoning tokens.",
    "libero_object_closed_loop_server": {
        "task": cl_obj["task_name"], "language": cl_obj["language"],
        "by_mode": cl_obj["by_mode"], "trials": cl_obj["trials"],
        "target_obj": cl_obj["target_obj"], "place_obj": cl_obj["place_obj"],
    },
    "libero_spatial_closed_loop_server": {
        "task": cl_sp["task_name"], "language": cl_sp["language"],
        "by_mode": cl_sp["by_mode"], "trials": cl_sp["trials"],
        "target_obj": cl_sp["target_obj"], "place_obj": cl_sp["place_obj"],
        "note": "oracle also 0/3: top-down center grasp fails because bowl diameter (geom radius 0.056) exceeds gripper opening; mechanical limitation of the simple scripted controller, not grounding.",
    },
    "blocked": {
        "qwen3_5_4b_18200": "vLLM service started by another agent (GaP) crashed during EngineCore init before this task queried it; not restarted to respect GPU2 ownership and no-heavy-service constraint.",
        "qwen3_5_9b": "not attempted (no cache, no allowed free GPU, time budget).",
    },
}

with open(os.path.join(BASE, "metrics_server.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print(json.dumps(metrics, ensure_ascii=False, indent=2)[:3000])
