# -*- coding: utf-8 -*-
"""Strict vision-only (no GT block pos, basket pos, or block yaw fed to policy) parallel evaluator on E1 fixed test sets."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor

BRIDGE = r"C:\Users\tzh03\piper_hier_bridge"
T1_SCRIPTS = r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\scripts"
XML_W = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"

D0 = {"bx": (-0.25, -0.13), "by": (-0.07, 0.09), "yaw": (-20.0, 20.0), "tx": (0.03, 0.09), "ty": (-0.03, 0.04)}
D1 = {"bx": (-0.34, -0.085), "by": (-0.17, 0.17), "yaw": (-40.0, 40.0), "tx": (-0.005, 0.13), "ty": (-0.075, 0.075)}
D_OOD = {"bx": (-0.37, -0.06), "by": (-0.20, 0.20), "yaw": (-45.0, 45.0), "tx": (-0.02, 0.15), "ty": (-0.09, 0.09)}

def bounds_at(s):
    out = {}
    for k in D0:
        lo0, hi0 = D0[k]; lo1, hi1 = D1[k]
        out[k] = (lo0 + (lo1 - lo0) * s, hi0 + (hi1 - hi0) * s)
    return out

def sample_from_bounds(rng, bounds):
    bx = rng.uniform(*bounds["bx"])
    by = rng.uniform(*bounds["by"])
    yaw = rng.uniform(*bounds["yaw"])
    ty = rng.uniform(*bounds["ty"])
    lo = max(bounds["tx"][0], bx + 0.205)
    hi = max(bounds["tx"][1], lo + 1e-6)
    tx = rng.uniform(lo, hi)
    return [float(bx), float(by), float(yaw), float(tx), float(ty)]

def build_sets():
    sets = {}
    for name, seed, n, b in [
        ("E_mid", 50001, 300, bounds_at(0.5)),
        ("E_hard", 50002, 500, bounds_at(1.0)),
        ("E_ood", 50003, 300, D_OOD),
    ]:
        r = np.random.default_rng(seed)
        sets[name] = [sample_from_bounds(r, b) for _ in range(n)]
    return sets

_CACHE = {}
def _get_runner(ckpt, mode):
    if "runner" not in _CACHE:
        sys.path.insert(0, BRIDGE)
        sys.path.insert(0, T1_SCRIPTS)
        from vision_policy_runner import VisionPolicyRunner
        _CACHE["runner"] = VisionPolicyRunner(XML_W)
        _CACHE["weights"] = {}
    runner = _CACHE["runner"]
    if ckpt not in _CACHE["weights"]:
        if len(_CACHE["weights"]) > 4:
            _CACHE["weights"].clear()
        sys.path.insert(0, T1_SCRIPTS)
        from nets import load_actor, actor_to_numpy
        _CACHE["weights"][ckpt] = actor_to_numpy(load_actor(ckpt)[0])
    return runner, _CACHE["weights"][ckpt]

def _run_chunk(args):
    ckpt, mode, items = args
    runner, w = _get_runner(ckpt, mode)
    from nets import numpy_actor_det
    out = []
    for idx, params, bias, glare, noise in items:
        runner.global_bias = np.array(bias, dtype=float)
        runner.topcam_glare = glare
        runner.topcam_noise = noise
        runner.env.perception_mode = "custom"
        o = runner.reset(params)
        done = False
        info = {"success": False}
        steps = 0
        for t in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, r, done, info = runner.step(a)
            steps = t + 1
            if done:
                break
        out.append((idx, bool(info["success"]), steps, bool(info.get("oob", False))))
    return out

def eval_ckpt(ckpt, set_names=("E_mid", "E_hard", "E_ood"), conds=None, max_per_set=None, workers=4, out_path=None):
    sets = build_sets()
    if conds is None:
        conds = [
            ("vision_clean", (0.0, 0.0), False, 0.0),
            ("vision_bias2cm_glare", (0.02, -0.015), True, 8.0),
        ]
    summary = {}
    t0 = time.time()
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        for sname in set_names:
            params_list = sets[sname][:max_per_set] if max_per_set else sets[sname]
            for cname, bias, glare, noise in conds:
                key = f"{sname}|{cname}"
                n = len(params_list)
                chunk_sz = max(6, math.ceil(n / (workers * 4)))
                jobs = []
                for st in range(0, n, chunk_sz):
                    items = [(i, params_list[i], bias, glare, noise) for i in range(st, min(n, st + chunk_sz))]
                    jobs.append(ex.submit(_run_chunk, (ckpt, cname, items)))
                collected = {}
                for fut in jobs:
                    for idx, ok, steps, oob in fut.result():
                        collected[idx] = (ok, steps, oob)
                arr = [collected[i] for i in range(n)]
                oks = [a[0] for a in arr]
                summary[key] = {
                    "set": sname, "cond": cname, "n": n, "n_ok": int(sum(oks)),
                    "success_rate": float(sum(oks) / n),
                    "avg_steps": float(np.mean([a[1] for a in arr])),
                    "avg_steps_success": float(np.mean([a[1] for a in arr if a[0]])) if any(oks) else None,
                    "trials": [bool(a[0]) for a in arr],
                }
                print(f"{os.path.basename(ckpt)} {key}: {sum(oks)}/{n} ({100*sum(oks)/n:.2f}%) avg_steps={summary[key]['avg_steps']:.1f} t={time.time()-t0:.0f}s", flush=True)
                if out_path:
                    json.dump({"ckpt": ckpt, "strict_vision": True, "partial": True, "results": summary}, open(out_path + ".partial.json", "w"), indent=2)
    finally:
        ex.shutdown(wait=True)
    return summary

if __name__ == "__main__":
    ckpt = sys.argv[1]
    out = sys.argv[2]
    max_per_set = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) > 0 else None
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    s = eval_ckpt(ckpt, max_per_set=max_per_set, workers=workers, out_path=out)
    json.dump({"ckpt": ckpt, "strict_vision": True, "partial": False, "results": s}, open(out, "w"), indent=2)
    print("SAVED", out, flush=True)
