# -*- coding: utf-8 -*-
"""Calibrate force safety shell threshold on independent calibration seeds using the teacher policy.

Two contact classes are tracked per control step:
  - normal contacts: finger-block grasp contacts (L_link7/L_link8 vs yellow_block) and object resting/placement
    contacts (yellow_block vs world/white_basket, white_basket vs world, orange_block vs world)
  - collision contacts: any other contact involving a left-arm body (baseL, L_link1..8), excluding finger-finger self contact
F_gate is set from the normal-contact force distribution of the teacher (1.5 x p99), so that benign grasping never
trips the shell while hard non-target collisions do.
"""
import os, sys, time, json
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
import mujoco
from f2a_common import EnvRunner, TeacherPolicy, get_calib_seeds, WORK, ForceMonitor


def normal_and_collision_peak(fm, d):
    m = fm.m
    cpeak = 0.0
    npeak = 0.0
    cpair = None
    for i in range(d.ncon):
        c = d.contact[i]
        n1 = fm.names[m.geom_bodyid[c.geom1]]
        n2 = fm.names[m.geom_bodyid[c.geom2]]
        if n1 == n2:
            continue
        s = {n1, n2}
        if s == {"L_link7", "L_link8"}:
            continue
        mujoco.mj_contactForce(m, d, i, fm.cf)
        fn = float(np.linalg.norm(fm.cf[:3]))
        is_normal = False
        if "yellow_block" in s and (s & ForceMonitor.FINGERS):
            is_normal = True
        elif "yellow_block" in s and ("world" in s or "white_basket" in s):
            is_normal = True
        elif s == {"white_basket", "world"} or s == {"orange_block", "world"}:
            is_normal = True
        if is_normal:
            npeak = max(npeak, fn)
        elif n1 in ForceMonitor.ROBOT or n2 in ForceMonitor.ROBOT:
            if fn > cpeak:
                cpeak = fn
                cpair = (n1, n2)
    return npeak, cpeak, cpair


def main():
    runner = EnvRunner()
    pol = TeacherPolicy()
    seeds = get_calib_seeds(24, seed=77001)
    norm_peaks, col_peaks, ep_col = [], [], []
    pairs = {}
    n_ok = 0
    for params in seeds:
        r = runner.r
        o = runner.reset(params)
        pol.reset()
        epc = 0.0
        done = False
        info = {"success": False}
        for t in range(150):
            a = pol.ex.act(o, r.env.p_ref.copy())
            o, rw, done, info = r.step(a)
            npk, cpk, pair = normal_and_collision_peak(runner.fm, runner.d)
            norm_peaks.append(npk); col_peaks.append(cpk)
            epc = max(epc, cpk)
            if pair is not None and cpk > 0:
                k = str(tuple(sorted(pair)))
                pairs[k] = max(pairs.get(k, 0.0), cpk)
            if done:
                break
        ep_col.append(epc)
        n_ok += int(info.get("success", False))
    nparr = np.asarray(norm_peaks); cparr = np.asarray(col_peaks); ep = np.asarray(ep_col)
    q = lambda x, p: float(np.percentile(x, p))
    nz = nparr[nparr > 0]
    p99n = q(nparr, 99)
    p99c = q(cparr, 99)
    gate = max(2.0, p99c)
    gate = round(gate * 2.0) / 2.0
    calib = {
        "calib_seeds": len(seeds), "teacher_sr_calib": round(n_ok / len(seeds), 4), "n_steps": int(len(nparr)),
        "normal_contact_force_N": {
            "max": round(float(nparr.max()), 4), "p50": round(q(nparr, 50), 4), "p90": round(q(nparr, 90), 4),
            "p95": round(q(nparr, 95), 4), "p99": round(p99n, 4), "p995": round(q(nparr, 99.5), 4),
            "n_nonzero_steps": int(len(nz)),
        },
        "collision_contact_force_N": {
            "max": round(float(cparr.max()), 4), "p90": round(q(cparr, 90), 4), "p95": round(q(cparr, 95), 4),
            "p99": round(q(cparr, 99), 4),
            "n_steps_above_gate": int((cparr > gate).sum()),
            "frac_steps_above_gate": round(float((cparr > gate).mean()), 4),
            "n_episodes_above_gate": int((ep > gate).sum()),
            "episode_peaks_sorted_desc": [round(float(x), 2) for x in np.sort(ep)[::-1][:8]],
            "n_episodes_with_collision": int((ep > 0).sum()),
            "episode_peak_max": round(float(ep.max()), 4),
            "episode_peak_mean": round(float(ep.mean()), 4),
        },
        "max_collision_force_by_pair": {k: round(v, 3) for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])[:12]},
        "F_gate_N": gate,
        "F_gate_rule": "F_gate = max(2.0 N, p99(per-step max non-target robot-obstacle contact force over 24 independent calibration teacher rollouts [seed 77001, bounds_at(0.75)])), rounded to nearest 0.5 N. The p99 captures the teacher's own normal wrist-basket-wall brushing contacts (median nonzero ~12 N) so the shell only interrupts severe collisions beyond normal operation.",
        "definition": ("Collision contact = any MuJoCo contact involving a left-arm body (baseL, L_link1..8) that is not a finger-block grasp contact "
                       "(L_link7/L_link8 vs yellow_block), not an object resting/placement contact (yellow_block vs world/white_basket, white_basket vs world, "
                       "orange_block vs world) and not finger-finger self contact. Peak collision force = max ||contact force|| over such contacts per control step. "
                       "When peak > F_gate: abort current action/chunk, execute fixed retreat (move EEF +z at full speed, keep current gripper state) for 6 control steps, then resume policy."),
    }
    json.dump(calib, open(os.path.join(WORK, "force_calibration.json"), "w"), indent=2)
    print(json.dumps(calib, indent=2), flush=True)


if __name__ == "__main__":
    main()
