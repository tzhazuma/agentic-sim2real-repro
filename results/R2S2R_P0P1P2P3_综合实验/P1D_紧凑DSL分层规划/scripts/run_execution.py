# -*- coding: utf-8 -*-
"""Parse VLM outputs, execute in MuJoCo (single process), and write final results + summary."""
import os, sys, json, time, math, argparse, statistics
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsl_core as core
import parsers

ROOT = core.ROOT
RAW_PATH = os.path.join(ROOT, "logs", "vlm_raw.jsonl")
OUT_JSON = os.path.join(ROOT, "dsl_experiment_results.json")


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(statistics.median(xs)), 4) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(sum(xs) / len(xs)), 4) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW_PATH)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--only-exec", action="store_true")
    args = ap.parse_args()
    tasks = core.build_tasks()
    rows = {}
    n_raw = 0
    for line in open(args.raw, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        rows[(r["task_id"], r["group"])] = r
        n_raw += 1
    print(f"loaded raw rows={n_raw}, unique={len(rows)}, tasks={len(tasks)}", flush=True)

    results = []
    t0 = time.time()
    for ti, task in enumerate(tasks):
        for group in ("A", "B", "C"):
            raw = rows.get((task["id"], group))
            if raw is None:
                results.append({"task_id": task["id"], "category": task["category"], "group": group,
                                "missing": True, "parse_ok": False, "end_to_end_success": False})
                continue
            text = raw.get("text") or ""
            if group == "A":
                parsed = parsers.parse_a_output(text)
            elif group == "B":
                parsed = parsers.parse_b_output(text)
            else:
                parsed = parsers.parse_c_output(text)
            parse_ok = bool(parsed["ok"])
            ex = None
            if parse_ok:
                try:
                    if group in ("A", "B"):
                        ex = core.execute_semantic_steps(task, parsed["steps"])
                    else:
                        ex = core.execute_joint_waypoints(task, parsed["waypoints"])
                except Exception as e:
                    ex = {"execution_type": "error", "exec_error": f"{type(e).__name__}: {e}",
                          "success": False, "goal_checks": [], "exec_wall_s": None, "exec_sim_s": None}
            e2e = bool(parse_ok and ex and ex.get("success"))
            strict_json = None
            if group in ("A", "C"):
                try:
                    import json as _json
                    _json.loads(text.strip())
                    strict_json = True
                except Exception:
                    strict_json = False
            usage = raw.get("usage") or {}
            completion_tokens = usage.get("completion_tokens")
            prompt_tokens = usage.get("prompt_tokens")
            first_exec_s = raw.get("first_exec_s")
            fe_derived = False
            if first_exec_s is None and parse_ok and raw.get("total_s") is not None:
                # Tolerant parser (JSON auto-close / reference inference) can make an output executable;
                # such output only becomes parseable at stream end, so TTFE == total generation time.
                first_exec_s = raw["total_s"]
                fe_derived = True
            row = {
                "task_id": task["id"], "category": task["category"], "instruction": task["instruction"],
                "group": group, "parse_ok": parse_ok,
                "parse_error": parsed.get("error"), "parse_warnings": parsed.get("warnings", []),
                "parsed_steps": parsed.get("steps") if group in ("A", "B") else None,
                "parsed_waypoints": parsed.get("waypoints") if group == "C" else None,
                "raw_output": text, "chars": len(text),
                "whitespace_tokens": len([w for w in text.replace("\n", " ").split(" ") if w]),
                "completion_tokens_server": completion_tokens,
                "prompt_tokens_server": prompt_tokens,
                "est_tokens_len_over_1p5": round(len(text) / 1.5, 1),
                "ttft_s": raw.get("ttft_s"), "total_gen_s": raw.get("total_s"),
                "first_exec_s": first_exec_s, "first_exec_derived_from_total": fe_derived,
                "ttft_to_first_exec_s": (round(first_exec_s - raw["ttft_s"], 4)
                                         if first_exec_s is not None and raw.get("ttft_s") is not None else None),
                "first_exec_line": raw.get("first_exec_line"),
                "finish_reason": raw.get("finish_reason"), "stream_ok": raw.get("stream_ok"),
                "fallback_nonstream": raw.get("fallback_nonstream"), "stream_error": raw.get("stream_error"),
                "json_mode": raw.get("json_mode"),
                "strict_json_valid": strict_json,
                "parser_needed_tolerance": bool(parsed.get("warnings")),
                "exec_attempted": bool(parse_ok),
                "exec_success": bool(ex.get("success")) if ex else False,
                "end_to_end_success": e2e,
                "exec_error": ex.get("exec_error") if ex else None,
                "goal_checks": ex.get("goal_checks") if ex else None,
                "order_ok": ex.get("order_ok") if ex else None,
                "executed_objects": ex.get("executed_objects") if ex else None,
                "expected_objects": ex.get("expected_objects") if ex else None,
                "exec_wall_s": ex.get("exec_wall_s") if ex else None,
                "exec_sim_s": ex.get("exec_sim_s") if ex else None,
                "exec_log": ex.get("exec_log") if ex else None,
                "waypoint_log": ex.get("waypoint_log") if ex else None,
            }
            results.append(row)
            print(f"[{ti+1}/{len(tasks)}] {task['id']} {group} parse={parse_ok} e2e={e2e} "
                  f"chars={len(text)} tok={completion_tokens} total={raw.get('total_s')} fe={first_exec_s} "
                  f"exec={None if ex is None else ex.get('success')} err={(parsed.get('error') or (ex or {}).get('exec_error') or '')[:70]}", flush=True)

    def aggregate(rs):
        rs = [r for r in rs if not r.get("missing")]
        n = len(rs)
        if not n:
            return {}
        out = {
            "n": n,
            "parse_success_rate": round(sum(r["parse_ok"] for r in rs) / n, 4),
            "exec_success_given_parse_rate": round(sum(r["exec_success"] for r in rs if r["parse_ok"]) / max(1, sum(r["parse_ok"] for r in rs)), 4),
            "end_to_end_success_rate": round(sum(r["end_to_end_success"] for r in rs) / n, 4),
            "avg_chars": round(mean([r["chars"] for r in rs]), 1),
            "avg_est_tokens_len_over_1p5": round(mean([r["est_tokens_len_over_1p5"] for r in rs]), 1),
            "avg_completion_tokens_server": round(mean([r["completion_tokens_server"] for r in rs]), 1),
            "avg_ttft_s": mean([r["ttft_s"] for r in rs]),
            "median_ttft_s": med([r["ttft_s"] for r in rs]),
            "avg_total_gen_s": mean([r["total_gen_s"] for r in rs]),
            "median_total_gen_s": med([r["total_gen_s"] for r in rs]),
            "avg_first_exec_s": mean([r["first_exec_s"] for r in rs]),
            "median_first_exec_s": med([r["first_exec_s"] for r in rs]),
            "avg_ttft_to_first_exec_s": mean([r["ttft_to_first_exec_s"] for r in rs]),
            "median_ttft_to_first_exec_s": med([r["ttft_to_first_exec_s"] for r in rs]),
            "avg_exec_wall_s_parse_ok": mean([r["exec_wall_s"] for r in rs if r["parse_ok"]]),
            "avg_exec_sim_s_parse_ok": mean([r["exec_sim_s"] for r in rs if r["parse_ok"]]),
            "stream_ok_count": sum(bool(r.get("stream_ok")) for r in rs),
        }
        sj = [r.get("strict_json_valid") for r in rs if r.get("strict_json_valid") is not None]
        if sj:
            out["strict_json_valid_rate"] = round(sum(bool(x) for x in sj) / len(sj), 4)
            out["strict_json_n"] = len(sj)
        if any(r["group"] == "A" for r in rs):
            out["A_parser_tolerance_needed_rate"] = round(sum(bool(r.get("parser_needed_tolerance")) for r in rs) / n, 4)
        return out

    summary = {"overall": aggregate(results)}
    for g in ("A", "B", "C"):
        summary[f"group_{g}"] = aggregate([r for r in results if r["group"] == g])
    for g in ("A", "B", "C"):
        for cat in ("simple", "medium", "relative"):
            summary[f"{g}_{cat}"] = aggregate([r for r in results if r["group"] == g and r["category"] == cat])

    # Diagnostics: initial-state goal satisfaction (to flag no-op "successes") and parser tolerance counts.
    initial_ok = []; initial_partial = {}
    for task in tasks:
        m0, d0, ik0 = core.load_env(task)
        init0 = {k: list(map(float, ik0.body_pos(k))) for k in core.SIZES}
        checks0, ok0 = core.evaluate_task_state(ik0, task, init0)
        if ok0:
            initial_ok.append(task["id"])
        elif any(c["achieved"] for c in checks0):
            initial_partial[task["id"]] = [(c["goal"]["object"], c["goal"]["kind"], c["achieved"], c.get("error_cm")) for c in checks0]
    a_warn = {r["task_id"]: r["parse_warnings"] for r in results if r["group"] == "A" and r.get("parse_warnings")}
    c_succ = [r["task_id"] for r in results if r["group"] == "C" and r.get("end_to_end_success")]
    diagnostics = {
        "tasks_with_all_goals_already_satisfied_at_initial_state": initial_ok,
        "tasks_with_partial_goals_satisfied_at_initial_state": initial_partial,
        "A_tasks_needing_parser_tolerance": a_warn,
        "A_strict_json_valid_count": sum(1 for r in results if r["group"] == "A" and r.get("strict_json_valid")),
        "A_strict_json_total": 28,
        "A_strict_json_and_schema_valid_count": sum(1 for r in results if r["group"] == "A" and r.get("parse_ok") and not r.get("parser_needed_tolerance")),
        "C_end_to_end_success_tasks": c_succ,
        "C_success_noop_note": ("R02 is the only C 'success'; its initial yellow_block is already within 1.57 cm of the left-8cm relative target, "
                                "and its 4 waypoints stay at the home joint angles (only the left gripper is commanded closed), so the block is untouched." if c_succ == ["R02"] else None),
    }

    meta = {
        "experiment": "P1D compact language action primitives (DSL) + rule-engine/IK decoder vs long JSON and raw joint targets",
        "vlm": {"endpoint": "http://10.19.138.148:8000/v1/chat/completions", "model": "qwen3-vl-4b-instruct",
                "temperature": 0.0, "stream": True, "stream_concurrency_workers": 4,
                "json_mode_groups": ["A", "C"], "json_mode_workaround": "none needed (server accepted response_format=json_object)",
                "request_order": "all B first, then all A, then all C; 4 concurrent HTTP streams"},
        "token_estimation": "主报服务端 usage.completion_tokens（流式 include_usage=true 实测）；另给 len(text)/1.5 粗估与按空白切分计数，便于复核。",
        "ttft_definition": "从发出请求到 SSE 收到第一个非空 content delta 的时间",
        "ttfe_definition": "Time-To-First-Executable：流式累计文本首次可被后端解析为可执行动作/轨迹的时间。B 组为第一条完整 DSL 命令行（含换行符）到达时间；A/C 组为完整 JSON 首次可解析成功时间（通常等于生成结束）。",
        "execution": {"sim": "MuJoCo 4.1.0, single process serial, fresh model/data per task-group trial",
                      "A/B": "语义计划经规则引擎几何解码（容器内部安全投放点、相对位置偏移由解析器计算）后调用 DualPiperIK",
                      "C": "14维关节角 waypoints 裁剪到关节限位后线性插值下发 position actuator（每 waypoint 20~120 ticks，0.03s/tick）",
                      "table_drop_z_m": core.TABLE_DROP_Z, "basket_drop_z_m": core.BASKET_DROP_Z},
        "success_definition": "端到端成功 = 输出可被后端解析 且 仿真最终物理状态满足全部任务目标（A/B 还要求执行对象顺序与指令顺序一致）；inside 判据为积木中心落在白篮内腔（距外壁 1.5cm 边距）且 z<篮沿+0.5cm；absolute/relative 判据为最终中心与目标点误差 <3cm，涉及白篮时还要求篮子位移 <0.5cm（不碰篮）。",
        "task_count": len(tasks),
        "task_counts": {c: sum(1 for t in tasks if t["category"] == c) for c in ("simple", "medium", "relative")},
        "raw_calls": n_raw,
        "execution_wall_s": round(time.time() - t0, 1),
    }
    out = {"meta": meta, "diagnostics": diagnostics, "summary": summary, "tasks": tasks, "results": results}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    for k in ("overall", "group_A", "group_B", "group_C"):
        print(k, json.dumps(summary[k], ensure_ascii=False), flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
