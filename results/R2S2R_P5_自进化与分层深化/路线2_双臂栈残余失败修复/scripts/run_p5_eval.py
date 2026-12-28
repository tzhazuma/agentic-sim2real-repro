# -*- coding: utf-8 -*-
"""P5 paired evaluation driver: {H_prev, H_fix} x {clean, disturbed, severe} x 50 tasks.

H_prev = E2 closed-loop stack (all fix switches False).
H_fix  = full fix stack (wrist basket fit, self-ref refresh, robust multi-frame
         wrist observation, handoff retry, placement relocate retry).

Checkpoints cumulative raw records to data/p5_results_partial.json after every
10 finished episodes (atomic replace) and skips already-finished
(config, condition, id) triples on startup, so the script can be invoked
repeatedly until all 300 episodes are complete.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

CONFIGS = {
    "H_prev": dict(use_wrist_basket_fit=False, use_handoff_retry=False,
                   use_self_ref_refresh=False, use_robust_obs=False,
                   use_relocate_retry=False),
    "H_fix": dict(use_wrist_basket_fit=True, use_handoff_retry=True,
                  use_self_ref_refresh=True, use_robust_obs=True,
                  use_relocate_retry=True),
}

_AGENTS = {}


def _init():
    from hierarchical_agent import HierarchicalAgent
    for name, kw in CONFIGS.items():
        _AGENTS[name] = HierarchicalAgent(**kw)


def _slim_record(r, cfg_name, task, cond):
    units = []
    for u in r.get("units", []):
        bf = u.get("basket_fit")
        bf_s = None
        if bf:
            bf_s = dict(fit_ok=bool(bf.get("fit_ok")), prior_cm=bf.get("prior_cm"),
                        used_cm=bf.get("used_cm"), score=bf.get("score"),
                        npts=bf.get("npts"),
                        frames=[dict(frame=f.get("frame"), cx_cm=f.get("cx_cm"),
                                     cy_cm=f.get("cy_cm"), score=f.get("score"))
                                for f in bf.get("frames", [])])
        ho = u.get("handoff_attempts") or []
        rel = u.get("relocate_logs") or []
        picks = []
        for o in (u.get("last_pick") or {}).get("obs", []):
            picks.append(dict(found=bool(o.get("found")), area=o.get("area"),
                              frame=o.get("frame"), fallback_partial=o.get("fallback_partial"),
                              world_m=o.get("world_m")))
        units.append(dict(
            unit=u.get("unit"), obj=u.get("obj"), arm_pick=u.get("arm_pick"),
            arm_place=u.get("arm_place"), handoff=bool(u.get("handoff")),
            ok=bool(u.get("ok")), stage=u.get("stage"),
            target_xy_cm=u.get("target_xy_cm"), kind=u.get("kind"),
            retries=u.get("retries"), pick_retries=u.get("pick_retries"),
            place_retries=u.get("place_retries"), handoff_retries=u.get("handoff_retries"),
            place_check=u.get("place_check"),
            n_handoff_attempts=len(ho),
            handoff_held=[bool(a.get("dst_held")) if "dst_held" in a else None for a in ho],
            relocate=[dict(stage=x.get("stage"), found=bool(x.get("found")),
                           used_topcam=bool(x.get("used_topcam")),
                           n_candidates=x.get("n_candidates"), n_frames=x.get("n_frames"),
                           world_m=x.get("world_m")) for x in rel],
            basket_fit=bf_s, pick_obs=picks,
        ))
    return dict(
        config=cfg_name, condition=cond, id=task["id"], category=task["category"],
        instruction=task.get("instruction", ""), raw_dsl=r.get("raw_dsl"),
        parsed_ok=r.get("parsed_ok"), semantic_ok=r.get("semantic_ok"),
        success=bool(r.get("success")), goals_ok=r.get("goals_ok"), stage=r.get("stage"),
        retries=r.get("retries", 0), pick_retries=r.get("pick_retries", 0),
        place_retries=r.get("place_retries", 0), handoff_retries=r.get("handoff_retries", 0),
        n_basket_fits=r.get("n_basket_fits", 0), n_obs=r.get("n_obs"),
        fix_flags=r.get("fix_flags"),
        perception_init=dict(
            biases_cm=r.get("perception_init", {}).get("biases_cm"),
            est_basket_cm=r.get("perception_init", {}).get("est_basket_cm"),
            basket_err_mm=r.get("perception_init", {}).get("basket_err_mm"),
            est_objects_cm=r.get("perception_init", {}).get("est_objects_cm"),
            err_mm=r.get("perception_init", {}).get("err_mm"),
            misses=r.get("perception_init", {}).get("misses"),
        ),
        goals=r.get("goals", []), units=units,
        final_positions_cm=r.get("final_positions_cm"),
        sim_time_s=r.get("sim_time_s"), wall_time_s=r.get("wall_time_s"),
    )


def _run(job):
    task, cfg_name, cond, raw_dsl, seed = job
    agent = _AGENTS[cfg_name]
    t0 = time.time()
    try:
        r = agent.run_instruction(task["instruction"], task, use_closed_loop=True,
                                  planner=None, condition=cond, episode_seed=seed,
                                  teacher_dsl=task["teacher_dsl"], raw_dsl=raw_dsl)
        rec = _slim_record(r, cfg_name, task, cond)
    except Exception as exc:  # keep the sweep alive; record the crash
        rec = dict(config=cfg_name, condition=cond, id=task["id"],
                   category=task["category"], success=False, stage="crash",
                   error=repr(exc), goals=[], units=[], retries=0,
                   n_basket_fits=0, n_obs=0, sim_time_s=0.0,
                   wall_time_s=round(time.time() - t0, 2))
    rec["worker_wall_s"] = round(time.time() - t0, 2)
    return rec


def _atomic_dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--conds", default="clean,disturbed,severe")
    ap.add_argument("--configs", default="H_prev,H_fix")
    ap.add_argument("--ids", default="", help="optional comma-separated task ids filter")
    ap.add_argument("--max-seconds", type=float, default=230.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "p5_results_partial.json"))
    args = ap.parse_args()
    if args.workers > 3:
        args.workers = 3

    tasks = json.load(open(os.path.join(ROOT, "testset.json"), encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    vlm = json.load(open(os.path.join(ROOT, "dsl_outputs", "vlm_outputs_148.json"),
                         encoding="utf-8"))
    lora_raw = {r["id"]: r["raw"] for r in vlm["lora"]["results"]}

    existing = []
    if os.path.exists(args.out):
        try:
            existing = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            existing = []
    done_keys = {(r["config"], r["condition"], r["id"]) for r in existing}

    jobs = []
    for ti, t in enumerate(tasks):
        raw = lora_raw[t["id"]]
        for cond in args.conds.split(","):
            for cfg in args.configs.split(","):
                if (cfg, cond, t["id"]) in done_keys:
                    continue
                jobs.append((t, cfg, cond, raw, ti))
    print("total existing:", len(existing), "pending jobs:", len(jobs), flush=True)
    if not jobs:
        print("ALL DONE", flush=True)
        return

    t_start = time.time()
    recs = list(existing)
    n_new = 0
    pending_dump = []
    last_dump = len(recs)

    def flush(force=False):
        nonlocal last_dump
        if force or len(recs) - last_dump >= 10:
            _atomic_dump(args.out, recs)
            last_dump = len(recs)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as exc:
                print("future error:", repr(exc), flush=True)
                continue
            recs.append(rec)
            n_new += 1
            print("[%d/%d] %.0fs %s %-9s %-8s %-14s succ=%s stage=%s ret=%s bfit=%s sim=%s" % (
                len(recs), len(existing) + len(jobs), time.time() - t_start,
                rec["config"], rec["condition"], rec.get("category", "")[:8],
                rec["id"], rec["success"], rec.get("stage"), rec.get("retries", 0),
                rec.get("n_basket_fits", 0), rec.get("sim_time_s")), flush=True)
            flush()
            if time.time() - t_start > args.max_seconds:
                for f in futs:
                    f.cancel()
                break
    flush(force=True)
    print("saved", args.out, "n_total=", len(recs), "new=", n_new,
          "elapsed=%.1fs" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
