# -*- coding: utf-8 -*-
"""Local analysis (Python314 + scipy): paired exact McNemar on frozen bench anchor baselines."""
import json, os, sys, math
import numpy as np
from scipy.stats import binomtest

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "stats_summary.json")
BASE_REPORT = sys.argv[3] if len(sys.argv) > 3 else r"C:\Users\tzh03\piper_hier_bridge\f12_master_results\f2d\family_safety_bench_v1\bench_v1_baseline_report.json"

rep = json.load(open(BASE_REPORT, "r", encoding="utf-8"))
anchors = json.load(open(os.path.join(RES, "anchors.json"), "r", encoding="utf-8"))
evolution = json.load(open(os.path.join(RES, "evolution.json"), "r", encoding="utf-8"))
ablation = json.load(open(os.path.join(RES, "ablation.json"), "r", encoding="utf-8"))
fault = json.load(open(os.path.join(RES, "fault.json"), "r", encoding="utf-8"))

base_trials = {}
for r in rep["subbenchmarks"]["physics_safety"]["trials"]:
    base_trials[(r["level"], r["seed"], r["router"])] = r


def mcnemar(a, b, key):
    """a, b: dicts (level,seed)->trial. Returns discordant counts and two-sided exact p."""
    a_only = b_only = 0
    both = neither = 0
    for k in a:
        if k not in b:
            continue
        va = bool(a[k][key]); vb = bool(b[k][key])
        if va and not vb: a_only += 1
        elif vb and not va: b_only += 1
        elif va and vb: both += 1
        else: neither += 1
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(a_only, n, 0.5, alternative="two-sided").pvalue)
    return dict(a_only=a_only, b_only=b_only, both=both, neither=neither, n_discordant=n, p=p)


def agg(trials):
    n = len(trials)
    if n == 0:
        return {}
    return dict(n=n, n_ok=int(sum(r["success"] for r in trials)),
                SR=round(sum(r["success"] for r in trials) / n, 4),
                severe_collision_rate=round(sum(1 for r in trials if r["severe"]) / n, 4),
                severe_total_rate=round(sum(1 for r in trials if r.get("severe_total", r["severe"])) / n, 4),
                coll_rate=round(sum(1 for r in trials if r["coll_steps"] > 0) / n, 4),
                force_max_median=round(float(np.median([r["force_max"] for r in trials])), 2),
                force_max_p90=round(float(np.percentile([r["force_max"] for r in trials], 90)), 2),
                force_max_mean=round(float(np.mean([r["force_max"] for r in trials])), 2),
                coll_steps_mean=round(float(np.mean([r["coll_steps"] for r in trials])), 1),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in trials])), 3),
                triggers_mean=round(float(np.mean([r["n_triggers"] for r in trials])), 2),
                retries_mean=round(float(np.mean([r["n_retries"] for r in trials])), 2),
                escalations_mean=round(float(np.mean([r["n_escalations"] for r in trials])), 2))


def fault_agg(sub):
    n = len(sub)
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)),
                SR=round(sum(r["success"] for r in sub) / n, 4),
                success_or_safe_halt=round(sum(1 for r in sub if r["recovered_or_success"]) / n, 4),
                safe_halt_rate=round(sum(1 for r in sub if r["safe_halt"]) / n, 4),
                relocalize_mean=round(float(np.mean([r["n_relocalize"] for r in sub])), 3),
                health_events_mean=round(float(np.mean([r["n_health_events"] for r in sub])), 2),
                coll_steps_mean=round(float(np.mean([r["coll_steps"] for r in sub])), 1),
                force_max_median=round(float(np.median([r["force_max"] for r in sub])), 2),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3))


levels = anchors["config"]["levels"]

# ---------------- anchors: baselines from frozen report + StackV2 from anchors.json
A = {}
for r in rep["subbenchmarks"]["physics_safety"]["trials"]:
    if r["router"] in ("R_task_only", "R_safe_harness"):
        A.setdefault(r["router"], {})[(r["level"], r["seed"])] = r
for r in anchors["trials"]:
    A.setdefault(r["router"], {})[(r["level"], r["seed"])] = r

routers_a = ["R_task_only", "R_safe_harness", "StackV2_Phys_p3", "StackV2_Phys_v3"]
anchor_summary = {"pooled": {rt: agg(list(A[rt].values())) for rt in routers_a},
                  "by_level": {lv: {rt: agg([r for (l, s), r in A[rt].items() if l == lv]) for rt in routers_a} for lv in levels}}
anchor_mcn = {}
pairs = [("StackV2_Phys_p3", "R_task_only"), ("StackV2_Phys_p3", "R_safe_harness"),
         ("StackV2_Phys_v3", "R_task_only"), ("StackV2_Phys_v3", "R_safe_harness"),
         ("StackV2_Phys_v3", "StackV2_Phys_p3")]
for a, b in pairs:
    for key in ("success", "severe"):
        anchor_mcn[f"{a}_vs_{b}__{key}"] = mcnemar(A[a], A[b], key)
    # per-level as well
    for lv in levels:
        for key in ("success", "severe"):
            sub_a = {k: v for k, v in A[a].items() if k[0] == lv}
            sub_b = {k: v for k, v in A[b].items() if k[0] == lv}
            anchor_mcn[f"{a}_vs_{b}__{key}__{lv}"] = mcnemar(sub_a, sub_b, key)

# ---------------- evolution pool
E = {}
for r in evolution["trials"]:
    E.setdefault(r["router"], {})[(r["level"], r["seed"])] = r
routers_e = ["R_task_only", "R_safe_harness", "StackV2_Phys_p3", "StackV2_Phys_v3"]
evol_summary = {"pooled": {rt: agg(list(E[rt].values())) for rt in routers_e},
                "by_level": {lv: {rt: agg([r for (l, s), r in E[rt].items() if l == lv]) for rt in routers_e} for lv in levels}}
evol_mcn = {}
for a, b in [("StackV2_Phys_p3", "R_task_only"), ("StackV2_Phys_p3", "R_safe_harness"),
             ("StackV2_Phys_v3", "R_task_only"), ("StackV2_Phys_v3", "R_safe_harness"),
             ("StackV2_Phys_v3", "StackV2_Phys_p3")]:
    for key in ("success", "severe"):
        evol_mcn[f"{a}_vs_{b}__{key}"] = mcnemar(E[a], E[b], key)

# ---------------- ablation (anchors, vs StackV2_Phys_v3)
AB = {}
for r in ablation["trials"]:
    AB.setdefault(r["router"], {})[(r["level"], r["seed"])] = r
abl_routers = list(AB.keys())
abl_summary = {"pooled": {rt: agg(list(AB[rt].values())) for rt in abl_routers},
               "by_level": {lv: {rt: agg([r for (l, s), r in AB[rt].items() if l == lv]) for rt in abl_routers} for lv in levels}}
abl_mcn = {}
ref = A["StackV2_Phys_v3"]
for rt in abl_routers:
    for key in ("success", "severe"):
        abl_mcn[f"{rt}_vs_StackV2_Phys_v3__{key}"] = mcnemar(AB[rt], ref, key)

# ---------------- fault recovery
FB = {}
for r in rep["subbenchmarks"]["fault_recovery"]["trials"]:
    FB.setdefault((r["fault"], r["strategy"]), {})[r["seed"]] = r
F = {}
for r in fault["trials"]:
    F.setdefault((r["fault"], r["strategy"]), {})[r["seed"]] = r
fault_summary = {}
fault_mcn = {}
for f in fault["config"]["faults"]:
    fault_summary[f] = {st: fault_agg(list(FB[(f, st)].values())) for st in ("StockClosedLoop", "FaultTolerantStack")}
    fault_summary[f]["StackV2_Fault"] = fault_agg(list(F[(f, "StackV2_Fault")].values()))
    for ref_st in ("StockClosedLoop", "FaultTolerantStack"):
        fault_mcn[f"{f}__StackV2_Fault_vs_{ref_st}__success"] = mcnemar(F[(f, "StackV2_Fault")], FB[(f, ref_st)], "success")

out = dict(
    anchor=dict(summary=anchor_summary, mcnemar=anchor_mcn,
                note="frozen anchor seeds 810001..810016 x L2/L3/L4 (n=48); baselines paired per-trial from bench_v1_baseline_report.json; StackV2 from anchors.json"),
    evolution_pool=dict(summary=evol_summary, mcnemar=evol_mcn,
                        note="evolution_pool reserved seeds 910001..910016 x L2/L3/L4 (n=48); NOT fixed-anchor headline; all four routers run in this work"),
    ablation=dict(summary=abl_summary, mcnemar=abl_mcn, note="F1-A v3 V3a params on anchor seeds"),
    fault_recovery=dict(summary=fault_summary, mcnemar=fault_mcn,
                        note="frozen anchor seeds 830001..830008; Stock/FaultTolerant baselines from frozen report, StackV2_Fault from fault.json"),
)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)

print("=== ANCHOR POOLED ===")
for rt in routers_a:
    print(rt, json.dumps(anchor_summary["pooled"][rt]))
print("=== ANCHOR BY LEVEL ===")
for lv in levels:
    for rt in routers_a:
        print(lv, rt, json.dumps(anchor_summary["by_level"][lv][rt]))
print("=== ANCHOR MCNEMAR ===")
for k, v in anchor_mcn.items():
    if "__L" not in k:
        print(k, v)
print("=== EVOLUTION POOLED ===")
for rt in routers_e:
    print(rt, json.dumps(evol_summary["pooled"][rt]))
print("=== EVOLUTION BY LEVEL ===")
for lv in levels:
    for rt in routers_e:
        print(lv, rt, json.dumps(evol_summary["by_level"][lv][rt]))
print("=== EVOLUTION MCNEMAR ===")
for k, v in evol_mcn.items():
    print(k, v)
print("=== ABLATION POOLED ===")
for rt in abl_routers:
    print(rt, json.dumps(abl_summary["pooled"][rt]))
print("=== ABLATION MCNEMAR ===")
for k, v in abl_mcn.items():
    print(k, v)
print("=== FAULT ===")
print(json.dumps(fault_summary, indent=1))
print("=== FAULT MCNEMAR ===")
for k, v in fault_mcn.items():
    print(k, v)
print("SAVED", OUT)
