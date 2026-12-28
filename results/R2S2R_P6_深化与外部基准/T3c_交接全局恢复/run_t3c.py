import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))

AG = None
RAW = {}

def init_worker():
    global AG, RAW
    from hierarchical_agent import HierarchicalAgent
    AG = HierarchicalAgent(
        use_wrist_basket_fit=True, use_handoff_retry=True, use_self_ref_refresh=True,
        use_robust_obs=True, use_relocate_retry=True,
        use_global_recovery=True, max_global_recoveries=1,
    )
    vlm = json.load(open(os.path.join(HERE, "dsl_outputs", "vlm_outputs_148.json"), encoding="utf-8"))
    RAW.update({r["id"]: r["raw"] for r in vlm["lora"]["results"]})

def run_one(job):
    t, cond, seed = job
    t0 = time.time()
    try:
        r = AG.run_instruction(t["instruction"], t, use_closed_loop=True, planner=None,
                               condition=cond, episode_seed=seed,
                               teacher_dsl=t["teacher_dsl"], raw_dsl=RAW[t["id"]])
        u = (r.get("units") or [{}])[0]
        rec = dict(config="H_global", condition=cond, id=t["id"], category=t.get("category"),
                   success=bool(r.get("success")), stage=r.get("stage"),
                   retries=r.get("retries", 0), handoff_retries=r.get("handoff_retries", 0),
                   global_recoveries=u.get("global_recoveries", 0),
                   recovery_actions=u.get("recovery_actions"),
                   final_positions_cm=r.get("final_positions_cm"), goals=r.get("goals"),
                   sim_time_s=r.get("sim_time_s"), wall_time_s=round(time.time() - t0, 2))
    except Exception as ex:
        rec = dict(config="H_global", condition=cond, id=t["id"], category=t.get("category"),
                   success=False, stage="crash", error=repr(ex), retries=0,
                   sim_time_s=0.0, wall_time_s=round(time.time() - t0, 2))
    return rec

def main():
    tasks = json.load(open(os.path.join(HERE, "testset.json"), encoding="utf-8"))
    jobs = [(t, cond, ti) for ti, t in enumerate(tasks) for cond in ("clean", "disturbed", "severe")]
    out_path = os.path.join(HERE, "data", "t3c_results.json")
    recs = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs)):
            recs.append(fu.result())
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{i+1}/{len(jobs)}] elapsed={time.time()-t0:.0f}s last={recs[-1]['id']} {recs[-1]['condition']} ok={recs[-1]['success']}", flush=True)
                tmp = out_path + ".tmp"
                json.dump(recs, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                os.replace(tmp, out_path)
    summary = {}
    for cond in ("clean", "disturbed", "severe"):
        sub = [r for r in recs if r["condition"] == cond]
        summary[cond] = dict(n=len(sub), n_ok=sum(r["success"] for r in sub),
                             sr=round(sum(r["success"] for r in sub) / len(sub), 4),
                             mean_retries=round(sum(r["retries"] for r in sub) / len(sub), 3),
                             mean_sim_time_s=round(sum(r["sim_time_s"] for r in sub) / len(sub), 2),
                             n_global_recoveries=sum(r.get("global_recoveries", 0) for r in sub),
                             failures=[r["id"] for r in sub if not r["success"]])
    p5 = json.load(open(os.path.join(HERE, "..", "..", "P5_双臂栈残余失败修复", "data", "stack_fix_results.json"), encoding="utf-8"))
    p5_recs = p5["raw_records"]
    def mcnemar(b, c):
        from scipy.stats import binomtest
        return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    comp = {}
    for cfg in ("H_prev", "H_fix"):
        comp[cfg] = {}
        for cond in ("clean", "disturbed", "severe"):
            r_ref = {r["id"]: r for r in p5_recs if r["config"] == cfg and r["condition"] == cond}
            r_new = {r["id"]: r for r in recs if r["condition"] == cond}
            common = sorted(set(r_ref) & set(r_new))
            b = sum(1 for k in common if r_new[k]["success"] and not r_ref[k]["success"])
            c = sum(1 for k in common if (not r_new[k]["success"]) and r_ref[k]["success"])
            comp[cfg][cond] = dict(sr_ref=round(sum(r_ref[k]["success"] for k in common) / len(common), 4),
                                  sr_new=summary[cond]["sr"], n_discord_new_only=b, n_discord_ref_only=c,
                                  mcnemar_p=mcnemar(b, c))
    json.dump({"summary": summary, "paired_vs_p5": comp, "results": recs},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("T3C DONE", json.dumps(summary, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
