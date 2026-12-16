import glob
import json
import os
import re
import statistics
from pathlib import Path

base = Path("/data/tangzh/roma_libero_pro")
rows = [json.loads(l) for l in open(base / "runs/libero_pro_6cells/episodes.jsonl") if l.strip()]

sim_by_key = {}
for p in glob.glob(str(base / "logs/sim/*.jsonl")):
    lines = [json.loads(l) for l in open(p) if l.strip()]
    if not lines or lines[0].get("event") != "reset":
        continue
    r0 = lines[0]
    key = (r0["spec"], int(r0["seed"]))
    steps = [l for l in lines if l.get("event") == "step"]
    sim_by_key[key] = {"file": os.path.basename(p), "reset": r0, "steps": steps}

episodes = []
all_turn_llm = []
all_step_s = []
total_cmds = 0
ok_cmds = 0
invalid_turns = 0
all_turns = 0
for row in rows:
    key = (row["spec"], row["seed"])
    sim = sim_by_key.get(key, {})
    traj = row.get("trajectory", [])
    llm_turns = [float(t.get("llm_seconds", 0.0)) for t in traj]
    all_turn_llm.extend(llm_turns)
    steps = sim.get("steps", [])
    step_s = [float(s.get("step_s", 0.0)) for s in steps]
    all_step_s.extend(step_s)
    cmds = 0
    cmds_ok = 0
    for s in steps:
        for f in s.get("info", {}).get("feedback", []):
            cmds += 1
            if f.get("ok"):
                cmds_ok += 1
    total_cmds += cmds
    ok_cmds += cmds_ok
    valid_turns = sum(1 for t in traj if t.get("valid"))
    all_turns += len(traj)
    invalid_turns += len(traj) - valid_turns
    last_info = steps[-1].get("info", {}) if steps else {}
    episodes.append({
        "spec": row["spec"],
        "cell": row.get("cell"),
        "seed": row["seed"],
        "success": row["success"],
        "outcome": row["outcome"],
        "turns": row["turns"],
        "valid_turns": valid_turns,
        "llm_seconds": row["llm_seconds"],
        "total_seconds": row["total_seconds"],
        "reset_s": sim.get("reset", {}).get("reset_s"),
        "sim_steps_total": last_info.get("steps_used"),
        "sim_step_s_sum": round(sum(step_s), 3),
        "sim_step_s_mean": round(statistics.mean(step_s), 3) if step_s else None,
        "commands": cmds,
        "commands_ok": cmds_ok,
        "sim_log": sim.get("file"),
        "task": sim.get("reset", {}).get("task"),
    })

def st(vals):
    if not vals:
        return None
    s = sorted(vals)
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "p90": round(s[min(len(s) - 1, int(0.9 * (len(s) - 1)))], 3),
        "sum": round(sum(vals), 3),
    }

smoke_log = base / "logs/smoke_ep1.log"
smoke = json.loads(smoke_log.read_text()) if smoke_log.exists() else None
smoke_json = None
smoke_json_path = base / "runs/smoke1/episode.json"
if smoke_json_path.exists():
    smoke_json = json.loads(smoke_json_path.read_text())

vllm_lines = []
vllm_log = base / "logs/vllm_23.log"
if vllm_log.exists():
    for line in vllm_log.read_text(errors="replace").splitlines():
        if "loggers.py" in line:
            continue
        if any(k in line for k in (
            "non-default args", "Model loading took", "Available KV cache", "GPU KV cache",
            "Application startup complete", "Application startup failed", "Initializing a V1 LLM engine",
            "Using max model len",
        )):
            vllm_lines.append(line[:500])

out = {
    "overall": {
        "episodes": len(rows),
        "successes": sum(1 for r in rows if r["success"]),
        "success_rate": sum(1 for r in rows if r["success"]) / len(rows) if rows else 0.0,
        "errors": 0,
        "mean_turns": statistics.mean([r["turns"] for r in rows]) if rows else 0.0,
        "mean_solved_turns": statistics.mean([r["turns"] for r in rows if r["success"]]) if any(r["success"] for r in rows) else 0.0,
    },
    "episodes": episodes,
    "latency": {
        "per_turn_llm_seconds": st(all_turn_llm),
        "per_turn_sim_step_seconds": st(all_step_s),
        "episode_total_seconds_solved": st([r["total_seconds"] for r in rows if r["success"]]),
        "episode_total_seconds_all": st([r["total_seconds"] for r in rows]),
        "episode_llm_seconds_all": st([r["llm_seconds"] for r in rows]),
    },
    "actions": {
        "total_turns": all_turns,
        "invalid_turns": invalid_turns,
        "parser_valid_rate": (all_turns - invalid_turns) / all_turns if all_turns else None,
        "commands_total": total_cmds,
        "commands_ok": ok_cmds,
        "commands_ok_rate": ok_cmds / total_cmds if total_cmds else None,
    },
    "smoke": {
        "runner_log": smoke,
        "episode_json_exists": smoke_json is not None,
    },
    "vllm_log_key_lines": vllm_lines,
}
(base / "runs/libero_pro_6cells/stats.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(out["overall"], indent=2))
print("latency", json.dumps(out["latency"], indent=2))
print("actions", json.dumps(out["actions"], indent=2))
for e in episodes:
    print(e["cell"], e["success"], e["outcome"], "turns", e["turns"], "llm_s", e["llm_seconds"], "total_s", e["total_seconds"], "reset_s", e["reset_s"], "sim_steps", e["sim_steps_total"], "step_s_sum", e["sim_step_s_sum"], "cmds", e["commands"], e["commands_ok"])
for l in vllm_lines:
    print("VLLM:", l)
