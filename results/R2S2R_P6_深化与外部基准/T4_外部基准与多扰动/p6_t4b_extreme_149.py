import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json, time, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_scene as S
import p5_bench as B
import p6_t2_v3_149 as T2

EXTRA_LEVELS = {
    "X1_lowmu_heavy": dict(bias=(0.02, 0.02), noise=8.0, occ=dict(f=(0.30, 0.50), hmax=0.33), n_clutter=3,
                           mu=(0.30, 0.50), mass=(1.4, 2.0)),
    "X2_bias7cm": dict(bias=(0.06, 0.08), noise=8.0, occ=dict(f=(0.30, 0.50), hmax=0.33), n_clutter=3,
                        mu=(0.6, 1.3), mass=(0.8, 1.3)),
}

def job_one(args):
    lv, seed, rt = args
    B.LEVELS[lv] = EXTRA_LEVELS[lv]
    # run_router builds cfg via B.build_cfg(level, seed, base) which reads B.LEVELS[level] (patches LEVELS global in process)
    params = (75.0, 25.0, 0.18)
    r = T2.run_router(lv, seed, rt, params)
    return r

def summ(sub):
    n = len(sub)
    return dict(n=n, sr=round(sum(r["success"] for r in sub)/n, 4),
                sev_cont=round(sum(1 for r in sub if r["severe"])/n, 4),
                sev_p5=round(sum(1 for r in sub if r["severe_p5"])/n, 4),
                fmed=round(float(np.median([r["force_max"] for r in sub])), 2),
                simt=round(float(np.mean([r["sim_time_s"] for r in sub])), 3))

if __name__ == "__main__":
    ts = json.load(open("/data/tangzh/p6_t2_router/scripts/p5_testset_seeds.json"))
    seeds = [t["seed"] for t in ts["trials"][:30]]
    rts = ["R_task_only", "R_highClear_nogate", "R_safe_harness"]
    jobs = [(lv, s, rt) for lv in EXTRA_LEVELS for s in seeds for rt in rts]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(job_one, jobs, chunksize=3):
            res.append(r)
    summary = {lv: {rt: summ([r for r in res if r["level"]==lv and r["router"]==rt]) for rt in rts} for lv in EXTRA_LEVELS}
    json.dump({"summary": summary, "results": res, "levels_cfg": EXTRA_LEVELS}, open("/data/tangzh/t4b_extreme_results.json", "w"), indent=2)
    print(json.dumps(summary), flush=True)
    print("T4B DONE wall_s=", round(time.time()-t0,1), flush=True)
