# -*- coding: utf-8 -*-
"""Run VLM calls for all tasks × A/B/C with streaming timings (concurrent HTTP, max_workers=4)."""
import os, sys, json, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsl_core as core
import prompts
import parsers
import vlm_client

ROOT = core.ROOT
LOG_DIR = os.path.join(ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOCK = threading.Lock()


def run_one(task, group, max_tokens_map):
    prompt = {"A": prompts.build_prompt_a, "B": prompts.build_prompt_b, "C": prompts.build_prompt_c}[group](task)
    messages = [{"role": "user", "content": prompt}]
    state = {"first_exec_s": None, "first_exec_line": None}
    json_mode = group in ("A", "C")

    if group == "B":
        def check(cum, t_rel, final):
            if state["first_exec_s"] is None:
                ln = parsers.b_first_complete_command(cum, final=final)
                if ln is not None:
                    state["first_exec_s"] = t_rel
                    state["first_exec_line"] = ln
    elif group == "A":
        def check(cum, t_rel, final):
            if state["first_exec_s"] is None and parsers.a_is_executable(cum):
                state["first_exec_s"] = t_rel
    else:
        def check(cum, t_rel, final):
            if state["first_exec_s"] is None and parsers.c_is_executable(cum):
                state["first_exec_s"] = t_rel

    res = vlm_client.chat(messages, max_tokens=max_tokens_map[group], json_mode=json_mode, exec_check=check)
    first_exec = state["first_exec_s"]
    if first_exec is None:
        # If not detected during streaming, fall back to total time only when output is actually executable
        if group == "B":
            ok = parsers.b_first_complete_command(res["text"], final=True) is not None
            if ok:
                first_exec = res["total_s"]
                state["first_exec_line"] = parsers.b_first_complete_command(res["text"], final=True)
        elif group == "A":
            if parsers.parse_a_output(res["text"])["ok"]:
                first_exec = res["total_s"]
        else:
            if parsers.parse_c_output(res["text"])["ok"]:
                first_exec = res["total_s"]
    row = {
        "task_id": task["id"], "category": task["category"], "group": group,
        "prompt_chars": len(prompt), "text": res["text"],
        "chars": len(res["text"]),
        "ttft_s": None if res["ttft_s"] is None else round(res["ttft_s"], 4),
        "total_s": None if res["total_s"] is None else round(res["total_s"], 4),
        "first_exec_s": None if first_exec is None else round(first_exec, 4),
        "first_exec_line": state["first_exec_line"],
        "usage": res.get("usage") or {},
        "finish_reason": res.get("finish_reason"),
        "stream_ok": res.get("stream_ok"),
        "fallback_nonstream": res.get("fallback_nonstream"),
        "stream_error": res.get("stream_error"),
        "error": res.get("error"),
        "json_mode": json_mode,
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="", help="comma separated task ids; empty = all")
    ap.add_argument("--groups", default="A,B,C")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(LOG_DIR, "vlm_raw.jsonl"))
    ap.add_argument("--max-a", type=int, default=900)
    ap.add_argument("--max-b", type=int, default=260)
    ap.add_argument("--max-c", type=int, default=600)
    args = ap.parse_args()
    tasks = core.build_tasks()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    groups = args.groups.split(",")
    mts = {"A": args.max_a, "B": args.max_b, "C": args.max_c}
    rank = {"B": 0, "A": 1, "C": 2}
    groups = sorted(groups, key=lambda g: rank.get(g, 9))
    jobs = [(t, g) for g in groups for t in tasks]
    print(f"Running {len(jobs)} VLM calls with workers={args.workers} -> {args.out}", flush=True)
    rows = []
    t_all = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, t, g, mts): (t["id"], g) for t, g in jobs}
        for fut in as_completed(futs):
            tid, g = futs[fut]
            try:
                row = fut.result()
            except Exception as e:
                row = {"task_id": tid, "group": g, "error": f"{type(e).__name__}: {e}", "text": ""}
            with LOCK:
                rows.append(row)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{len(rows)}/{len(jobs)}] {tid} {g} chars={len(row.get('text',''))} "
                      f"ttft={row.get('ttft_s')} total={row.get('total_s')} fe={row.get('first_exec_s')} "
                      f"finish={row.get('finish_reason')} err={row.get('error') or row.get('stream_error')}", flush=True)
    print(f"Done {len(rows)} calls in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
