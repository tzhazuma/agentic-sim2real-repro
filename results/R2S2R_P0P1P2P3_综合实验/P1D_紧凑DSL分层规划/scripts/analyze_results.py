# -*- coding: utf-8 -*-
"""Print compact markdown tables and case summaries from dsl_experiment_results.json."""
import os, sys, json, argparse
from collections import defaultdict

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1D_紧凑DSL分层规划"
DEFAULT = os.path.join(ROOT, "dsl_experiment_results.json")


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT)
    ap.add_argument("--mode", default="summary", choices=["summary", "errors", "cases", "pertask"])
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    data = json.load(open(args.json, encoding="utf-8"))
    s = data["summary"]; rs = data["results"]
    if args.mode == "summary":
        print("## overall")
        for k in ("group_A", "group_B", "group_C"):
            v = s[k]
            print(k, {x: v[x] for x in ("n", "parse_success_rate", "end_to_end_success_rate", "avg_chars",
                                        "avg_completion_tokens_server", "avg_est_tokens_len_over_1p5",
                                        "avg_ttft_s", "median_ttft_s", "avg_total_gen_s", "median_total_gen_s",
                                        "avg_first_exec_s", "median_first_exec_s", "avg_ttft_to_first_exec_s",
                                        "median_ttft_to_first_exec_s", "avg_exec_wall_s_parse_ok",
                                        "avg_exec_sim_s_parse_ok", "stream_ok_count")})
        print("\n## category")
        for g in ("A", "B", "C"):
            for c in ("simple", "medium", "relative"):
                v = s[f"{g}_{c}"]
                print(f"{g} {c:8s} n={v['n']:2d} parse={v['parse_success_rate']:.3f} e2e={v['end_to_end_success_rate']:.3f} "
                      f"tok={v['avg_completion_tokens_server']} ttft={v['avg_ttft_s']} total={v['avg_total_gen_s']} fe={v['avg_first_exec_s']}")
    elif args.mode == "errors":
        for r in rs:
            if not r.get("parse_ok") or not r.get("exec_success"):
                print(f"{r['task_id']} {r['group']} parse={r.get('parse_ok')} e2e={r.get('end_to_end_success')} "
                      f"parse_err={str(r.get('parse_error'))[:140]} exec_err={str(r.get('exec_error'))[:80]} "
                      f"goals={[(c['goal']['object'], c['achieved'], c.get('error_cm'), c.get('detail')) for c in (r.get('goal_checks') or [])]}")
    elif args.mode == "pertask":
        for t in data["tasks"]:
            rr = {r["group"]: r for r in rs if r["task_id"] == t["id"]}
            print(f"{t['id']} [{t['category']}] {t['instruction']}")
            for g in "ABC":
                r = rr[g]
                print(f"   {g}: parse={r['parse_ok']} e2e={r['end_to_end_success']} tok={r.get('completion_tokens_server')} "
                      f"ttft={r.get('ttft_s')} fe={r.get('first_exec_s')} total={r.get('total_gen_s')} chars={r.get('chars')} err={str(r.get('parse_error'))[:60]}")
    elif args.mode == "cases":
        # one-line raw output preview for B and A and C
        for t in data["tasks"][:args.n]:
            print("=" * 20, t["id"], t["instruction"])
            for g in "ABC":
                r = [x for x in rs if x["task_id"] == t["id"] and x["group"] == g][0]
                txt = (r.get("raw_output") or "").replace("\n", "\\n")
                print(f"  {g} e2e={r['end_to_end_success']} parse={r['parse_ok']} raw[:300]={txt[:300]}")


if __name__ == "__main__":
    main()
