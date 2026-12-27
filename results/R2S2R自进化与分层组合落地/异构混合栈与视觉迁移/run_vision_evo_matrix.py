# -*- coding: utf-8 -*-
"""Evaluate multiple checkpoints sequentially on E1 fixed sets (clean + optional bias2cm_glare) with one shared worker pool."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from concurrent.futures import ProcessPoolExecutor
from eval_vision_sets import build_sets, _run_chunk
import numpy as np
import math


def run_matrix(ckpt_list, out_path, max_hard=150, max_ood=80, workers=4, conds=None):
    sets = build_sets()
    if conds is None:
        conds = [("vision_clean", (0.0, 0.0), False, 0.0)]
    all_res = {}
    if os.path.exists(out_path):
        try:
            all_res = json.load(open(out_path)).get("results_by_ckpt", {})
        except Exception:
            all_res = {}
    ex = ProcessPoolExecutor(max_workers=workers)
    t0 = time.time()
    try:
        for ckpt, label in ckpt_list:
            if label in all_res and all(k in all_res[label] for k in [f"{s}|{c[0]}" for s in ("E_hard", "E_ood") for c in conds]):
                print(f"skip already done {label}", flush=True)
                continue
            res = {}
            for sname, cap in (("E_mid", max_hard * 2), ("E_hard", max_hard), ("E_ood", max_ood)):
                params_list = sets[sname][:cap]
                for cname, bias, glare, noise in conds:
                    key = f"{sname}|{cname}"
                    n = len(params_list)
                    chunk_sz = max(5, math.ceil(n / (workers * 4)))
                    futs = []
                    for st in range(0, n, chunk_sz):
                        items = [(i, params_list[i], bias, glare, noise) for i in range(st, min(n, st + chunk_sz))]
                        futs.append(ex.submit(_run_chunk, (ckpt, cname, items)))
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
            json.dump({"ckpt_list": ckpt_list, "results_by_ckpt": all_res}, open(out_path, "w"), indent=2)
            print(f"[{label}] E_mid={res['E_mid|vision_clean']['success_rate']:.3f} "
                  f"E_hard={res['E_hard|vision_clean']['success_rate']:.3f} "
                  f"E_ood={res['E_ood|vision_clean']['success_rate']:.3f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    finally:
        ex.shutdown(wait=True)
    return all_res


if __name__ == "__main__":
    import glob
    ckdir = r"C:\Users\tzh03\piper_hier_bridge\evo_ckpts"
    out = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\tzh03\piper_hier_bridge\vision_evo_matrix.json"
    max_hard = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    max_ood = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    bc = r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\ckpt\bc.pt"
    ckpts = [(bc, "bc_init")]
    for s in range(5):
        for g in ("U", "E"):
            p = os.path.join(ckdir, f"seed{s}_{g}_r3.pt")
            if os.path.exists(p):
                ckpts.append((p, f"seed{s}_{g}_r3"))
    run_matrix(ckpts, out, max_hard=max_hard, max_ood=max_ood, workers=workers)
