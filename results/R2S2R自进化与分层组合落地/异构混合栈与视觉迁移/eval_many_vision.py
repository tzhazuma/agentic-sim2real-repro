# -*- coding: utf-8 -*-
"""Incremental, resumable strict-vision evaluation matrix across many checkpoints (4 workers, 1 runner per worker)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor

BRIDGE = r"C:\Users\tzh03\piper_hier_bridge"
sys.path.insert(0, BRIDGE)
from eval_vision_sets import build_sets, _run_chunk


def run_jobs(jobs_spec, out_path, workers=4):
    # jobs_spec: list of dicts {ckpt, label, sets: {sname: n}}
    sets = build_sets()
    all_res = {}
    if os.path.exists(out_path):
        all_res = json.load(open(out_path)).get("results_by_ckpt", {})
    t0 = time.time()
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        for spec in jobs_spec:
            label = spec["label"]
            res = all_res.get(label, {})
            for sname, n in spec["sets"].items():
                key = f"{sname}|vision_clean"
                if key in res and res[key]["n"] == n:
                    continue
                params_list = sets[sname][:n]
                cname = "vision_clean"; bias = (0.0, 0.0); glare = False; noise = 0.0
                chunk_sz = max(5, math.ceil(n / (workers * 4)))
                futs = []
                for st in range(0, n, chunk_sz):
                    items = [(i, params_list[i], bias, glare, noise) for i in range(st, min(n, st + chunk_sz))]
                    futs.append(ex.submit(_run_chunk, (spec["ckpt"], cname, items)))
                collected = {}
                for f in futs:
                    for idx, ok, steps, oob in f.result():
                        collected[idx] = (ok, steps, oob)
                arr = [collected[i] for i in range(n)]
                oks = [a[0] for a in arr]
                res[key] = {"n": n, "n_ok": int(sum(oks)), "success_rate": round(sum(oks) / n, 5),
                            "avg_steps": round(float(np.mean([a[1] for a in arr])), 2),
                            "trials": [bool(a[0]) for a in arr]}
                all_res[label] = res
                json.dump({"results_by_ckpt": all_res}, open(out_path, "w"), indent=2)
            done_str = " ".join(f"{s}={res[k]['success_rate']:.3f}" for s, k in (("E_mid", "E_mid|vision_clean"), ("E_hard", "E_hard|vision_clean"), ("E_ood", "E_ood|vision_clean")) if k in res)
            print(f"[{label}] {done_str} t={time.time()-t0:.0f}s", flush=True)
    finally:
        ex.shutdown(wait=True)
    return all_res


if __name__ == "__main__":
    out = os.path.join(BRIDGE, "vision_all_ckpts_matrix.json")
    all_res = {}
    if os.path.exists(out):
        all_res = json.load(open(out)).get("results_by_ckpt", {})
    # preload exact bc_init subsets from full-set run
    full_bc = json.load(open(os.path.join(BRIDGE, "bc_strict_vision_clean_e1sets.json")))["results"]
    bcr = {}
    for sname, n in (("E_mid", 150), ("E_hard", 120), ("E_ood", 80)):
        tr = full_bc[f"{sname}|vision_clean"]["trials"][:n]
        bcr[f"{sname}|vision_clean"] = {"n": n, "n_ok": int(sum(tr)), "success_rate": round(sum(tr) / n, 5), "trials": tr}
    all_res["bc_init"] = bcr
    json.dump({"results_by_ckpt": all_res}, open(out, "w"), indent=2)

    specs = []
    for fn in sorted(os.listdir(os.path.join(BRIDGE, "obsft_ckpts"))):
        if fn.endswith(".pt"):
            specs.append({"ckpt": os.path.join(BRIDGE, "obsft_ckpts", fn), "label": fn[:-3],
                          "sets": {"E_mid": 150, "E_hard": 120, "E_ood": 80}})
    for s in range(5):
        for g in ("E", "U"):
            p = os.path.join(BRIDGE, "evo_ckpts", f"seed{s}_{g}_r3.pt")
            if os.path.exists(p):
                specs.append({"ckpt": p, "label": f"seed{s}_{g}_r3", "sets": {"E_hard": 120, "E_ood": 80}})
    run_jobs(specs, out, workers=4)
