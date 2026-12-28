# -*- coding: utf-8 -*-
"""P6 Task 3b: extended streaming execution (L1 prealign -> L2 prefix-skill -> L3 token-triggered)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json, math, time
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

HERE = r"C:\Users\tzh03\piper_hier_bridge"
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import stream_prealign_sim as SP

DATA_ROOT = r"C:\Users\tzh03\Downloads\复现结果\P5_DSL紧凑Token与流式预对齐"
OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准\T3b_流式预对齐扩展"


def idle_until(ex, t_target_rel, t0):
    need = float(t_target_rel) - (float(ex.d.time) - t0)
    if need <= 0:
        return
    dt = float(ex.m.opt.timestep)
    nsub = max(1, int(round(need / dt)))
    for _ in range(nsub):
        mujoco.mj_step(ex.m, ex.d)


def run_gen_until(gen, ex, t0, stop_rel=None):
    while True:
        if stop_rel is not None and (float(ex.d.time) - t0) >= stop_rel - 1e-6:
            return False
        try:
            next(gen)
        except StopIteration:
            return True


def c_transport_gen(ex, dst_xy):
    """C without release: move to hover above dst then down to drop height; yields after hover move and after drop."""
    yield from SP._move_gen(ex, [float(dst_xy[0]), float(dst_xy[1]), 0.22], substeps=15)
    yield from SP._move_gen(ex, [float(dst_xy[0]), float(dst_xy[1]), 0.135], substeps=15)
    ex.d.ctrl[ex.env.aL[6]] = 0.035; ex.d.ctrl[ex.env.aL[7]] = -0.035
    yield from SP._yield_ticks(ex, 10, substeps=20)
    yield from SP._move_gen(ex, [float(dst_xy[0]), float(dst_xy[1]), 0.20], substeps=15)
    yield from SP._move_gen(ex, [-0.20, 0.01, 0.18], grip_open=1.0, substeps=15)
    yield from SP._yield_ticks(ex, 15, substeps=20)


def sim_episode(params, times, mode, revise_offset=None):
    ex = SP.SteppableExecutor()
    ex.reset_scene(params)
    d = ex.d; m = ex.m
    t0 = float(d.time)
    tf, ton, tdst = float(times["t_full"]), float(times["tau_onset"]), float(times["tau_dst"])
    blk_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
    dst0 = (float(ex.est_bas[0]), float(ex.est_bas[1]))
    rev_dst = None if revise_offset is None else (0.5 * (float(ex.est_blk[0]) + dst0[0]) + float(revise_offset[0]), 0.5 * (float(ex.est_blk[1]) + dst0[1]) + float(revise_offset[1]))

    marks = {}
    first_motion = None
    if mode in ("bpe_nonstream", "comp_nonstream"):
        idle_until(ex, tf, t0)
        first_motion = float(d.time) - t0
        run_gen_until(SP._phaseA_gen(ex), ex, t0)
        marks["prealign_done_s"] = round(float(d.time) - t0, 4)
        run_gen_until(SP._phaseB_gen(ex), ex, t0)
        marks["grasp_done_s"] = round(float(d.time) - t0, 4)
        dst_use = rev_dst if rev_dst is not None else dst0
        run_gen_until(c_transport_gen(ex, dst_use), ex, t0)
    elif mode in ("L1_prealign", "L2_prefix_skill"):
        idle_until(ex, ton, t0)
        first_motion = float(d.time) - t0
        if mode == "L1_prealign":
            g_pre = SP._phaseA_gen(ex)
            run_gen_until(g_pre, ex, t0, stop_rel=tf)
            marks["prealign_done_partial_s"] = round(float(d.time) - t0, 4)
            idle_until(ex, tf, t0)
            run_gen_until(g_pre, ex, t0)
            marks["prealign_done_s"] = round(float(d.time) - t0, 4)
            run_gen_until(SP._phaseB_gen(ex), ex, t0)
            marks["grasp_done_s"] = round(float(d.time) - t0, 4)
        else:
            # L2: pre-execute A+B within [ton, tf]; after t_full finish remaining A+B then C
            gAB = chain(SP._phaseA_gen(ex), SP._phaseB_gen(ex))
            run_gen_until(gAB, ex, t0, stop_rel=tf)
            marks["grasp_pre_overlap_done_s"] = round(float(d.time) - t0, 4)
            idle_until(ex, tf, t0)
            run_gen_until(gAB, ex, t0)
            marks["grasp_done_s"] = round(float(d.time) - t0, 4)
        dst_use = rev_dst if rev_dst is not None else dst0
        run_gen_until(c_transport_gen(ex, dst_use), ex, t0)
    elif mode == "L3_token_commit":
        # token-triggered: object tokens at tau_onset -> run A+B without waiting for t_full.
        # destination tokens at tau_dst -> C starts after B done and tau_dst.
        idle_until(ex, ton, t0)
        first_motion = float(d.time) - t0
        run_gen_until(SP._phaseA_gen(ex), ex, t0)
        marks["prealign_done_s"] = round(float(d.time) - t0, 4)
        run_gen_until(SP._phaseB_gen(ex), ex, t0)
        marks["grasp_done_s"] = round(float(d.time) - t0, 4)
        if rev_rel_is_none(rev_dst):
            idle_until(ex, tdst, t0)
            run_gen_until(c_transport_gen(ex, dst0), ex, t0)
        else:
            # revision arrives at t_rev midway through tail tokens after destination token.
            # L3 knows initial destination at tdst and starts C once B done & tdst reached;
            # redirect at first sub-move boundary at/after t_rev without waiting for t_full.
            t_rev = tdst + 0.5 * (tf - tdst)
            t_start_c = max(float(d.time) - t0, tdst)
            idle_until(ex, t_start_c, t0)
            # high transit to dst0 hover or until t_rev
            c1 = SP._move_gen(ex, [dst0[0], dst0[1], 0.22], substeps=15)
            done_c1 = run_gen_until(c1, ex, t0, stop_rel=t_rev)
            # check current time relative to t_rev and whether block already released (it hasn't: drop happens after c1)
            # always redirect to rev_dst hover then drop & park
            if not done_c1:
                run_gen_until(SP._move_gen(ex, [rev_dst[0], rev_dst[1], 0.22], substeps=15), ex, t0)
            else:
                run_gen_until(SP._move_gen(ex, [rev_dst[0], rev_dst[1], 0.22], substeps=15), ex, t0)
            run_gen_until(drop_and_park_gen(ex, rev_dst), ex, t0)
    else:
        raise ValueError(mode)

    t_total = float(d.time) - t0
    blk_end = np.array(d.xpos[blk_bid], dtype=float)
    if rev_dst is not None:
        ok = bool(math.hypot(blk_end[0] - rev_dst[0], blk_end[1] - rev_dst[1]) < 0.07)
    else:
        ok = bool(ex.env._reward(1.0)[2]["success"])
    out = dict(mode=mode, success=ok, t_total_s=round(t_total, 4),
               first_motion_t_s=round(first_motion, 4),
               t_full=round(tf, 4), tau_onset=round(ton, 4), tau_dst=round(tdst, 4),
               blk_final_xy=[round(float(blk_end[0]), 4), round(float(blk_end[1]), 4)])
    out.update(marks)
    return out


def rev_rel_is_none(r):
    return r is None


def drop_and_park_gen(ex, dst_xy):
    yield from SP._move_gen(ex, [float(dst_xy[0]), float(dst_xy[1]), 0.135], substeps=15)
    ex.d.ctrl[ex.env.aL[6]] = 0.035; ex.d.ctrl[ex.env.aL[7]] = -0.035
    yield from SP._yield_ticks(ex, 10, substeps=20)
    yield from SP._move_gen(ex, [float(dst_xy[0]), float(dst_xy[1]), 0.20], substeps=15)
    yield from SP._move_gen(ex, [-0.20, 0.01, 0.18], grip_open=1.0, substeps=15)
    yield from SP._yield_ticks(ex, 15, substeps=20)


def job_worker(args):
    kind, idx, params, times, mode, rev_off, scale = args
    r = sim_episode(params, times, mode, revise_offset=rev_off)
    r.update(kind=kind, idx=idx, scale=scale)
    return r


def summarize(rows):
    out = {}
    for mode in sorted(set(r["mode"] for r in rows)):
        sub = [r for r in rows if r["mode"] == mode]
        out[mode] = dict(
            n=len(sub), n_ok=int(sum(r["success"] for r in sub)),
            sr=round(sum(r["success"] for r in sub) / len(sub), 4),
            first_motion_mean_s=round(float(np.mean([r["first_motion_t_s"] for r in sub])), 4),
            grasp_done_mean_s=round(float(np.mean([r.get("grasp_done_s", 0.0) for r in sub])), 4),
            t_total_mean_s=round(float(np.mean([r["t_total_s"] for r in sub])), 4),
            t_total_median_s=round(float(np.median([r["t_total_s"] for r in sub])), 4),
        )
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    comp = json.load(open(os.path.join(DATA_ROOT, "stream_bench_compact.json"), encoding="utf-8"))["rows"]
    bpe = json.load(open(os.path.join(DATA_ROOT, "stream_bench_bpe.json"), encoding="utf-8"))["rows"]
    # compact rows 40 paired with bpe rows by id
    bpe_map = {r["id"]: r for r in bpe}
    tasks = []
    for i, r in enumerate(comp):
        params = r["phys_params"]
        taus = r["tau_list"]
        tdst = taus[min(5, len(taus) - 1)]
        # times relative to generation start (t=0 instruction issue)
        t_c = dict(t_full=r["t_full_s"], tau_onset=r["tau_onset_s"], tau_dst=tdst)
        rb = bpe_map[r["id"]]
        t_b = dict(t_full=rb["t_full_s"], tau_onset=rb["tau_onset_s"], tau_dst=rb["tau_list"][min(5, len(rb["tau_list"])-1)])
        tasks.append((i, r["id"], params, t_c, t_b))

    jobs = []
    for (i, tid, params, t_c, t_b) in tasks:
        jobs.append(("main", i, params, t_b, "bpe_nonstream", None, 1.0))
        jobs.append(("main", i, params, t_c, "comp_nonstream", None, 1.0))
        jobs.append(("main", i, params, t_c, "L1_prealign", None, 1.0))
        jobs.append(("main", i, params, t_c, "L2_prefix_skill", None, 1.0))
        jobs.append(("main", i, params, t_c, "L3_token_commit", None, 1.0))

    # latency scaling on 16 stratified tasks: scale post-onset decode interval by s (onset/prefill fixed)
    scale_idx = [int(round(k * 39 / 15)) for k in range(16)]
    for s in (0.5, 1.0, 2.0, 4.0, 8.0):
        for i in scale_idx:
            _, tid, params, t_c, _ = tasks[i]
            ton = t_c["tau_onset"]
            ts = dict(t_full=ton + s * (t_c["t_full"] - ton),
                      tau_onset=ton,
                      tau_dst=ton + s * (t_c["tau_dst"] - ton))
            for m in ("L1_prealign", "L2_prefix_skill", "L3_token_commit"):
                jobs.append(("scale", i, params, ts, m, None, s))

    # revision stress test on 24 tasks with offset (-0.06, -0.18) relative to perceived basket center
    for i in [int(round(k * 39 / 23)) for k in range(24)]:
        _, tid, params, t_c, _ = tasks[i]
        for m in ("comp_nonstream", "L1_prealign", "L2_prefix_skill", "L3_token_commit"):
            jobs.append(("revise", i, params, t_c, m, [-0.06, -0.18], 1.0))

    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for k, r in enumerate(ex.map(job_worker, jobs, chunksize=1)):
            res.append(r)
            if (k + 1) % 20 == 0:
                print(f"done {k+1}/{len(jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
                json.dump({"partial": True, "results": res}, open(os.path.join(OUT_DIR, "t3b_streaming_results.json"), "w"))

    summary = {"main": summarize([r for r in res if r["kind"] == "main"]),
               "scale": {}, "revise": summarize([r for r in res if r["kind"] == "revise"])}
    for s in (0.5, 1.0, 2.0, 4.0, 8.0):
        summary["scale"][str(s)] = summarize([r for r in res if r["kind"] == "scale" and r["scale"] == s])
    out = {"summary": summary, "results": res, "partial": False}
    json.dump(out, open(os.path.join(OUT_DIR, "t3b_streaming_results.json"), "w"), indent=2)
    print("MAIN SUMMARY", json.dumps(summary["main"], ensure_ascii=False), flush=True)
    for s, v in summary["scale"].items():
        print("SCALE", s, {m: (v[m]["t_total_mean_s"], v[m]["grasp_done_mean_s"], v[m]["sr"]) for m in v}, flush=True)
    print("REVISE SUMMARY", json.dumps(summary["revise"], ensure_ascii=False), flush=True)
    print("T3B DONE wall_s=", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
