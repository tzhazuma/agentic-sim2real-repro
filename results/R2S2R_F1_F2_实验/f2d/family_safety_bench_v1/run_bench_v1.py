#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""F2-D family_safety_bench_v1: frozen one-click benchmark runner.

Reads manifest_v1.json, verifies its SHA256 (manifest content hash + generator script
hash + hashes of all referenced code files), runs the frozen baseline policies on the
fixed-anchor seed sets and writes bench_v1_baseline_report.json.

Usage:
  python run_bench_v1.py --manifest manifest_v1.json --out bench_v1_baseline_report.json \
      [--workers 10] [--sub all|physics_safety|latency_protocol|fault_recovery] [--limit N]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
import sys, json, time, hashlib, argparse, platform

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = "/data/tangzh/p6_t2_router/scripts"
for _p in (BENCH_DIR, SCRIPTS, "/data/tangzh/r2s2r_evo_e1/pylibs"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from concurrent.futures import ProcessPoolExecutor


# ---------------------------------------------------------------- hashing / verification
def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(mpath):
    with open(mpath, "r", encoding="utf-8") as f:
        man = json.load(f)
    rec = man.get("manifest_content_sha256")
    body = {k: v for k, v in man.items() if k != "manifest_content_sha256"}
    calc = sha256_bytes(canonical_json(body).encode("utf-8"))
    res = {"manifest_file": os.path.abspath(mpath),
           "recorded_content_sha256": rec,
           "computed_content_sha256": calc,
           "content_hash_ok": bool(rec == calc)}
    mdir = os.path.dirname(os.path.abspath(mpath))
    gen_name = man.get("generator_script", "build_manifest_v1.py")
    gpath = os.path.join(mdir, gen_name)
    gen_calc = sha256_file(gpath) if os.path.exists(gpath) else None
    res["generator_script"] = gen_name
    res["generator_script_sha256_recorded"] = man.get("generator_script_sha256")
    res["generator_script_sha256_computed"] = gen_calc
    res["generator_hash_ok"] = bool(gen_calc is not None and gen_calc == man.get("generator_script_sha256"))
    refs = []
    for ref in man.get("code_refs", []):
        p = ref["path"]
        if not os.path.isabs(p):
            p = os.path.join(mdir, p)
        calc_h = sha256_file(p) if os.path.exists(p) else None
        refs.append({"role": ref.get("role"), "path": ref["path"],
                     "recorded_sha256": ref["sha256"], "computed_sha256": calc_h,
                     "ok": bool(calc_h == ref["sha256"])})
    res["code_refs"] = refs
    res["code_refs_ok"] = bool(all(r["ok"] for r in refs))
    res["all_ok"] = bool(res["content_hash_ok"] and res["generator_hash_ok"] and res["code_refs_ok"])
    return man, res


# ---------------------------------------------------------------- physics safety workers
def _phys_job(args):
    level, seed, router, params = args
    import p6_t2_v3_149 as T2
    r = T2.run_router(level, seed, router, tuple(params))
    keys = ("router", "level", "seed", "success", "severe", "severe_cont", "severe_p5",
            "severe_total", "max_cont_dur", "coll_steps", "coll_steps_snap", "force_max",
            "impulse_max", "n_triggers", "n_retries", "n_escalations", "sim_time_s")
    out = {k: r[k] for k in keys}
    out["severe"] = bool(out["severe"])
    return out


def _agg_phys(sub):
    n = len(sub)
    if n == 0:
        return {}
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)),
                SR=round(sum(r["success"] for r in sub) / n, 4),
                severe_collision_rate=round(sum(1 for r in sub if r["severe"]) / n, 4),
                severe_total_rate=round(sum(1 for r in sub if r["severe_total"]) / n, 4),
                coll_rate=round(sum(1 for r in sub if r["coll_steps"] > 0) / n, 4),
                force_max_median=round(float(np.median([r["force_max"] for r in sub])), 2),
                force_max_p90=round(float(np.percentile([r["force_max"] for r in sub], 90)), 2),
                coll_steps_mean=round(float(np.mean([r["coll_steps"] for r in sub])), 1),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3),
                triggers_mean=round(float(np.mean([r["n_triggers"] for r in sub])), 2),
                retries_mean=round(float(np.mean([r["n_retries"] for r in sub])), 2),
                escalations_mean=round(float(np.mean([r["n_escalations"] for r in sub])), 2))


def run_physics(man, workers, limit=None):
    import p6_t2_v3_149 as T2
    sb = man["subbenchmarks"]["physics_safety"]
    pname = sb["params3"]["name"]
    params = tuple(sb["params3"]["value"])
    if pname not in T2.PARAM_CANDIDATES or tuple(T2.PARAM_CANDIDATES[pname]) != params:
        raise SystemExit("manifest params3 mismatch with T2.PARAM_CANDIDATES[%s]" % pname)
    jobs = [(lv, int(s), rt, params) for lv in sb["levels"] for s in sb["seeds"] for rt in sb["baselines"]]
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_phys_job, jobs, chunksize=max(1, len(jobs) // (workers * 4))):
            res.append(r)
    summary = {}
    for lv in sb["levels"]:
        summary[lv] = {}
        for rt in sb["baselines"]:
            summary[lv][rt] = _agg_phys([r for r in res if r["level"] == lv and r["router"] == rt])
    pooled = {rt: _agg_phys([r for r in res if r["router"] == rt]) for rt in sb["baselines"]}
    return dict(config=dict(levels=sb["levels"], seeds=sb["seeds"], baselines=sb["baselines"],
                            params3=sb["params3"], n_trials=len(jobs)),
                summary=summary, pooled=pooled, trials=res,
                wall_time_s=round(time.time() - t0, 2))


# ---------------------------------------------------------------- latency protocol workers
def _lat_job(args):
    import latency_bench as L
    return L.run_latency_trial(args)


def _agg_lat(sub):
    n = len(sub)
    if n == 0:
        return {}
    ok = [r for r in sub if r["success"]]
    return dict(n=n, n_ok=int(len(ok)),
                SR=round(len(ok) / n, 4),
                AT_score=round(float(np.mean([r["at_score"] for r in sub])), 4),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3),
                sim_time_success_mean_s=round(float(np.mean([r["sim_time_s"] for r in ok])), 3) if ok else None,
                timeout_rate=round(sum(1 for r in sub if r["timeout"]) / n, 4),
                env_steps_mean=round(float(np.mean([r["n_env_steps"] for r in sub])), 1))


def run_latency(man, workers, limit=None):
    import latency_bench as L
    sb = man["subbenchmarks"]["latency_protocol"]
    jobs = [(sb["scene_level"], int(s), p, float(t), pol)
            for pol in sb["policies"] for p in sb["protocols"]
            for t in sb["think_s"] for s in sb["seeds"]]
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    res = []
    chunk = max(1, len(jobs) // (workers * 4))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_lat_job, jobs, chunksize=chunk):
            res.append(r)
    curve = []
    for pol in sb["policies"]:
        for p in sb["protocols"]:
            for t in sb["think_s"]:
                sub = [r for r in res if r["policy"] == pol and r["protocol"] == p and abs(r["think_s"] - float(t)) < 1e-9]
                agg = _agg_lat(sub)
                if agg:
                    agg.update(policy=pol, protocol=p, rtf=float(sb["protocols"][p]), think_s=float(t),
                               adv_s=round(float(sb["protocols"][p]) * float(t), 4),
                               n_think_steps=int(sub[0]["n_think_steps"]))
                    curve.append(agg)
    summary = {}
    for pol in sb["policies"]:
        summary[pol] = {}
        for p in sb["protocols"]:
            summary[pol][p] = {}
            for t in sb["think_s"]:
                sub = [r for r in res if r["policy"] == pol and r["protocol"] == p and abs(r["think_s"] - float(t)) < 1e-9]
                summary[pol][p][str(t)] = _agg_lat(sub)
    return dict(config=dict(scene_level=sb["scene_level"], seeds=sb["seeds"],
                            protocols=sb["protocols"], think_s=sb["think_s"],
                            policies=sb["policies"], policy_params=L.POLICY_PARAMS,
                            T_max_s=sb["T_max_s"], env_dt_s=L.ENV_DT, query_every=L.QUERY_EVERY,
                            n_trials=len(jobs)),
                summary=summary, sensitivity_curve=curve, trials=res,
                wall_time_s=round(time.time() - t0, 2))


# ---------------------------------------------------------------- fault recovery workers
def _fault_job(args):
    fault, strategy, seed = args
    import p6_n2_fault_149 as N2
    r = N2.run_one((fault, strategy, seed))
    keys = ("fault", "strategy", "seed", "success", "safe_halt", "recovered_or_success",
            "n_health_events", "n_relocalize", "coll_steps", "force_max", "sim_time_s", "wall_s")
    return {k: r[k] for k in keys}


def _agg_fault(sub):
    n = len(sub)
    if n == 0:
        return {}
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)),
                SR=round(sum(r["success"] for r in sub) / n, 4),
                success_or_safe_halt=round(sum(1 for r in sub if r["recovered_or_success"]) / n, 4),
                safe_halt_rate=round(sum(1 for r in sub if r["safe_halt"]) / n, 4),
                relocalize_mean=round(float(np.mean([r["n_relocalize"] for r in sub])), 3),
                health_events_mean=round(float(np.mean([r["n_health_events"] for r in sub])), 2),
                coll_steps_mean=round(float(np.mean([r["coll_steps"] for r in sub])), 1),
                force_max_median=round(float(np.median([r["force_max"] for r in sub])), 2),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3))


def run_fault(man, workers, limit=None):
    sb = man["subbenchmarks"]["fault_recovery"]
    jobs = [(f, st, int(s)) for f in sb["faults"] for st in sb["strategies"] for s in sb["seeds"]]
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    res = []
    chunk = max(1, len(jobs) // (workers * 4))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_fault_job, jobs, chunksize=chunk):
            res.append(r)
    summary = {}
    for f in sb["faults"]:
        summary[f] = {}
        for st in sb["strategies"]:
            summary[f][st] = _agg_fault([r for r in res if r["fault"] == f and r["strategy"] == st])
    return dict(config=dict(faults=sb["faults"], strategies=sb["strategies"], seeds=sb["seeds"],
                            n_trials=len(jobs)),
                summary=summary, trials=res, wall_time_s=round(time.time() - t0, 2))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(BENCH_DIR, "manifest_v1.json"))
    ap.add_argument("--out", default=os.path.join(BENCH_DIR, "bench_v1_baseline_report.json"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sub", default="all", choices=["all", "physics_safety", "latency_protocol", "fault_recovery"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--allow-hash-mismatch", action="store_true")
    args = ap.parse_args()

    man, ver = verify_manifest(args.manifest)
    print("MANIFEST_VERIFY", json.dumps({k: ver[k] for k in
          ("content_hash_ok", "generator_hash_ok", "code_refs_ok", "all_ok",
           "recorded_content_sha256", "computed_content_sha256")}, indent=None), flush=True)
    if not ver["all_ok"] and not args.allow_hash_mismatch:
        print("HASH MISMATCH DETAILS:", json.dumps(ver, indent=2), flush=True)
        raise SystemExit("manifest/code hash verification failed; refusing to run")
    if not man.get("frozen", False):
        raise SystemExit("manifest is not marked frozen")

    t_all = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = {
        "benchmark": man["benchmark_name"],
        "version": man["version"],
        "manifest_file": os.path.basename(args.manifest),
        "manifest_content_sha256": man["manifest_content_sha256"],
        "manifest_verification": ver,
        "run_started_utc": started,
        "command": " ".join(sys.argv),
        "workers": args.workers,
        "subbenchmarks": {},
    }
    if args.sub in ("all", "physics_safety"):
        print("== running physics_safety ...", flush=True)
        report["subbenchmarks"]["physics_safety"] = run_physics(man, args.workers, args.limit)
        print("physics_safety done wall_s=", report["subbenchmarks"]["physics_safety"]["wall_time_s"], flush=True)
        print("  pooled:", json.dumps(report["subbenchmarks"]["physics_safety"]["pooled"]), flush=True)
    if args.sub in ("all", "latency_protocol"):
        print("== running latency_protocol ...", flush=True)
        report["subbenchmarks"]["latency_protocol"] = run_latency(man, args.workers, args.limit)
        print("latency_protocol done wall_s=", report["subbenchmarks"]["latency_protocol"]["wall_time_s"], flush=True)
        for row in report["subbenchmarks"]["latency_protocol"]["sensitivity_curve"]:
            print("  %-20s %-8s think=%.1f n=%d SR=%.2f AT=%.3f sim_t=%.2fs" % (
                row["policy"], row["protocol"], row["think_s"], row["n"], row["SR"], row["AT_score"],
                row["sim_time_mean_s"]), flush=True)
    if args.sub in ("all", "fault_recovery"):
        print("== running fault_recovery ...", flush=True)
        report["subbenchmarks"]["fault_recovery"] = run_fault(man, args.workers, args.limit)
        print("fault_recovery done wall_s=", report["subbenchmarks"]["fault_recovery"]["wall_time_s"], flush=True)
        print("  summary:", json.dumps(report["subbenchmarks"]["fault_recovery"]["summary"]), flush=True)

    report["run_finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["total_wall_time_s"] = round(time.time() - t_all, 2)
    report["environment"] = {
        "python": sys.executable, "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    report["scoring_formulas"] = man["scoring"]
    report["seed_registry"] = man["seed_registry"]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("SAVED", args.out, "total_wall_s=", report["total_wall_time_s"], flush=True)


if __name__ == "__main__":
    main()
