# -*- coding: utf-8 -*-
"""R2S2R StressBench: friction real-to-sim mismatch x inference latency benchmark (pure CPU MuJoCo).

Arms:
  F_freeze           : stop-and-hold baseline
  C_stale_chunk      : async action chunking from stale obs (no foresight)
  C_foresight_twin   : twin foresight with UNCALIBRATED nominal friction in digital twin
  C_foresight_oracle : twin foresight with CALIBRATED friction in digital twin (upper bound on calibration)
"""
import os, sys, time, json, random, argparse
import multiprocessing as mp

os.environ["MUJOCO_GL"] = "egl"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
for p in ("/home/fourdvlab/tzh_f2a/mujoco_pkgs", "/home/fourdvlab/tzh_f2a/pylibs",
          "/home/fourdvlab/tzh_f2a/work/f2a", "/home/fourdvlab/tzh_f2a/scripts",
          "/home/fourdvlab/tzh_latency_pareto"):
    sys.path.insert(0, p)

import numpy as np
from local_policy_env import LocalPiperEnv
from f2a_common import ForceMonitor, retreat_action, hold_action, load_f_gate, F_GATE, T_MAX, DT_CTRL, MAX_STEPS
from geo_expert_149 import bounds_at, sample_from_bounds
from run_latency_pareto import make_policy_fast, sync_twin, XML

FRICTIONS = {"Fric1.0": 1.0, "Fric0.55": 0.55}
DELAYS = {"L0.24": 0.24, "L0.48": 0.48, "L0.80": 0.80}
ARMS = ["F_freeze", "C_stale_chunk", "C_foresight_twin", "C_foresight_oracle"]


def set_block_friction_scale(env, scale, base_fr):
    m = env.m
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == env.b_blk:
            m.geom_friction[g, 0] = base_fr[g, 0] * scale
    import mujoco
    mujoco.mj_forward(m, env.datas[0])


_E = None
_TN = None
_TO = None
_FM = None
_ACTOR = None
_BASE_FR = None


def _init():
    global _E, _TN, _TO, _FM, _ACTOR, _BASE_FR
    _E = LocalPiperEnv(XML, perception_mode="gt")
    _TN = LocalPiperEnv(XML, perception_mode="gt")
    _TO = LocalPiperEnv(XML, perception_mode="gt")
    _FM = ForceMonitor(_E.m)
    from nets import load_actor, actor_to_numpy
    actor, _, _ = load_actor("/home/fourdvlab/tzh_f2a/ckpts/formal_s0_r1.pt")
    _ACTOR = actor_to_numpy(actor)
    _BASE_FR = _E.m.geom_friction.copy()


def synth_chunk(env, twin, oc, H, inner_counter):
    import copy
    from nets import numpy_actor_det
    sync_twin(env, twin)
    ch = []
    for _ in range(H):
        ac = numpy_actor_det(_ACTOR, np.asarray(oc, dtype=np.float32)[None])[0].astype(np.float64)
        ch.append(ac)
        oc, _, dc, _ = twin.step(ac)
        if dc:
            break
    inner_counter[0] += H
    return ch


def run_ep(pol_dummy, params, arm, n_lat, fric_scale, f_gate):
    # real env friction perturbed (simulates real world); twin_nominal uncalibrated; twin_oracle calibrated
    o = _E.reset(*params)
    set_block_friction_scale(_E, fric_scale, _BASE_FR)
    o = _E.obs()
    set_block_friction_scale(_TO, fric_scale, _BASE_FR)  # oracle twin calibrated once
    prev_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    queue = []
    inflight = None
    steps = 0
    done = False
    info = {"success": False}
    triggers = 0
    hold_steps = 0
    peak_ep = 0.0
    shell_rem = 0
    max_blk_z = float(_E.datas[0].xpos[_E.b_blk][2])
    L_hat = n_lat
    H = max(8, L_hat + 4)
    T_q = max(1, L_hat)
    ic = [0]

    while steps < MAX_STEPS and not done:
        if inflight is None:
            if arm == "F_freeze":
                launch = (len(queue) == 0)
            else:
                launch = (len(queue) < T_q)
        else:
            launch = False
        if launch:
            if arm == "F_freeze":
                from nets import numpy_actor_det
                ch = [numpy_actor_det(_ACTOR, np.asarray(o, dtype=np.float32)[None])[0].astype(np.float64)]
                ic[0] += 1
            elif arm == "C_stale_chunk":
                ch = synth_chunk(_E, _TN, o, H, ic)
            else:
                tw = _TN if arm == "C_foresight_twin" else _TO
                # ensure twin friction is its expected one (TN nominal; TO calibrated)
                if tw is _TN:
                    # nominal friction = original _BASE_FR (untouched on _TN)
                    pass
                sync_twin(_E, tw)
                qc = list(queue)
                oc = o
                for _ in range(L_hat):
                    ab = qc.pop(0) if qc else prev_a
                    oc, _, dt_, _ = tw.step(ab)
                    if dt_:
                        break
                ch = synth_chunk(_E, tw, oc, H, ic)
            if n_lat <= 0:
                queue.extend(ch)
            else:
                inflight = dict(chunk=ch, remain=n_lat)

        was_sh = shell_rem > 0
        if was_sh:
            a = retreat_action(prev_a); shell_rem -= 1; hold_steps += 1
        elif queue:
            a = queue.pop(0)
        elif arm == "F_freeze":
            a = hold_action(prev_a); hold_steps += 1
        else:
            a = prev_a.copy(); hold_steps += 1

        o, _, done, info = _E.step(a)
        bz = float(_E.datas[0].xpos[_E.b_blk][2])
        max_blk_z = max(max_blk_z, bz)
        steps += 1
        pk, _ = _FM.step(_E.datas[0])
        peak_ep = max(peak_ep, pk)
        aborted = False
        if pk > f_gate:
            if not was_sh:
                triggers += 1
            shell_rem = 6; queue = []; inflight = None; aborted = True
        prev_a = a
        if inflight is not None and not aborted:
            inflight["remain"] -= 1
            if inflight["remain"] <= 0:
                queue.extend(inflight["chunk"]); inflight = None

    sim_t = steps * DT_CTRL
    succ = bool(info.get("success", False))
    lifted = bool(max_blk_z > 0.07)
    return dict(success=succ, at=float(succ) * max(0.0, 1.0 - sim_t / T_MAX), trigger_ep=bool(triggers > 0),
                peak_force_N=peak_ep, lifted=lifted)


def _task(t):
    pk, arm, fn, ln, seeds = t
    f_gate = float(load_f_gate(F_GATE))
    fs = FRICTIONS[fn]
    n_lat = int(round(DELAYS[ln] / DT_CTRL))
    eps = [run_ep(None, params, arm, n_lat, fs, f_gate) for _, params in seeds]
    n = len(eps)
    s = dict(n=n, sr=round(sum(e["success"] for e in eps) / n, 4),
             at=round(sum(e["at"] for e in eps) / n, 4),
             lifted_rate=round(sum(e["lifted"] for e in eps) / n, 4),
             drop_after_lift_rate=round(sum(1 for e in eps if e["lifted"] and not e["success"]) / n, 4),
             trig=round(sum(e["trigger_ep"] for e in eps) / n, 4),
             mean_pkF=round(sum(e["peak_force_N"] for e in eps) / n, 3))
    return (fn, ln, arm), dict(summary=s, eps=[(int(e["success"]), round(e["at"], 4)) for e in eps])


def task_top(arg):
    _, arm, key, ss = arg
    fn, ln = key.split("|")
    return _task((None, arm, fn, ln, ss))


def main():
    t0 = time.time()
    rng = np.random.default_rng(20271117)
    seeds = [("s_%d" % i, sample_from_bounds(rng, bounds_at(1.0 if i % 2 == 0 else 0.75))) for i in range(64)]
    tasks = [(arm, fn, ln, seeds) for fn in FRICTIONS for ln in DELAYS for arm in ARMS]
    # fix arg tuple order (pk, arm, pname, seeds) expected by _task
    tasks = [("pi0", arm, fn + "|" + ln, seeds) for fn in FRICTIONS for ln in DELAYS for arm in ARMS]

    res = {"config": dict(n_seeds=64, seed_rng=20271117, F_gate_N=19.0, frictions=FRICTIONS, delays=DELAYS,
                          arms=ARMS, note="Real env friction scaled; C_foresight_twin uses nominal uncalibrated twin friction; C_foresight_oracle uses calibrated twin friction"),
           "summary": {}, "mcnemar": []}
    with mp.Pool(12, initializer=_init) as pool:
        for key, val in pool.imap_unordered(task_top, tasks):
            fn, ln, arm = key
            res["summary"].setdefault(fn, {}).setdefault(ln, {})[arm] = val["summary"]
            res["summary"][fn][ln]["_raw_" + arm] = val["eps"]
            print(f"[{time.time()-t0:.0f}s] {fn} {ln} {arm}: {val['summary']}", flush=True)
            # serialize clean summary snapshot periodically
            json.dump({k1: {k2: {k3: v3 for k3, v3 in d3.items() if not k3.startswith("_raw_")} for k2, d3 in d2.items()} for k1, d2 in res["summary"].items()},
                      open("/home/fourdvlab/tzh_latency_pareto/stress_pareto_partial.json", "w"), ensure_ascii=False)

    # raw pairs recomputed from stored
    from math import comb
    def mcp(b, c):
        n = b + c
        if n == 0: return 1.0
        k = min(b, c); ck = comb(n, k)
        return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    for fn in FRICTIONS:
        for ln in DELAYS:
            dd = res["summary"][fn][ln]
            for a1, a2 in [("C_foresight_twin", "C_stale_chunk"), ("C_foresight_oracle", "C_foresight_twin"), ("C_stale_chunk", "F_freeze")]:
                r1 = [x[0] for x in dd["_raw_" + a1]]; r2 = [x[0] for x in dd["_raw_" + a2]]
                b = sum(1 for x, y in zip(r1, r2) if x == 1 and y == 0)
                c = sum(1 for x, y in zip(r1, r2) if x == 0 and y == 1)
                res["mcnemar"].append(dict(fric=fn, lat=ln, a=a1, b=a2, sr_a=round(sum(r1)/len(r1),4), sr_b=round(sum(r2)/len(r2),4), b_win=b, c_lose=c, p=round(mcp(b,c), 6)))
            res["summary"][fn][ln] = {k3: v3 for k3, v3 in res["summary"][fn][ln].items() if not k3.startswith("_raw_")}
    res["wall_s"] = round(time.time() - t0, 1)
    outp = "/home/fourdvlab/tzh_latency_pareto/stress_pareto_results.json"
    json.dump(res, open(outp, "w"), ensure_ascii=False, indent=2)
    print("STRESS_PARETO_DONE wall_s=", res["wall_s"], flush=True)


if __name__ == "__main__":
    main()
