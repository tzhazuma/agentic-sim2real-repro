# -*- coding: utf-8 -*-
"""Continuous (zero-dwell) Cartesian line variant to test the dwell-induced sustained-contact hypothesis."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["MUJOCO_EGL_DEVICE_ID"] = "1"

import sys, json, math, time, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "/data/tangzh/f_p01_stackv2")
sys.path.insert(0, "/data/tangzh/f12_work/f1a")
sys.path.insert(0, "/data/tangzh/p6_t2_router/scripts")
sys.path.insert(0, "/data/tangzh/r2s2r_evo_e1/pylibs")

import p5_bench as B
import p5_scene as S
import p6_t2_v3_149 as T2
import p01_stackv2 as P01


class ContinuousLineSkill(P01.StackV2Physics):
    def _cart_line(self, pos, jaw_deg=0.0, grip_open=None, step=0.028):
        if not self.sv2.get("cont_line", True):
            return super()._cart_line(pos, jaw_deg=jaw_deg, grip_open=grip_open, step=step)
        if self._abort and not self._in_safety_move:
            return False
        pos = np.asarray(pos, dtype=float)
        cur = np.asarray(self.d.site_xpos[self.env.tcp], dtype=float).copy()
        d3 = float(np.linalg.norm(pos - cur))
        n = max(3, int(math.ceil(d3 / step)))
        wps = [cur * (1 - k / n) + pos * (k / n) for k in range(1, n + 1)]
        q_wps = [np.array(self.env._fast_ik(wp, jaw_deg), dtype=float) for wp in wps]
        q0 = np.array([self.d.qpos[a] for a in self.env.qL], dtype=float)
        q_chain = [q0] + q_wps
        seg_lens = [float(np.max(np.abs(q_chain[k + 1] - q_chain[k]))) for k in range(len(q_chain) - 1)]
        cum = np.cumsum([0.0] + seg_lens)
        total_rad = max(1e-6, cum[-1])
        deg_per_tick = 6.5 / max(0.5, getattr(self, "_speed_mult", 1.0))
        total_ticks = max(6, int(math.ceil(math.degrees(total_rad) / deg_per_tick)))
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        for tk in range(1, total_ticks + 1):
            target_s = total_rad * tk / total_ticks
            # find segment containing target_s
            seg_i = int(np.searchsorted(cum, target_s, side="right") - 1)
            seg_i = min(max(seg_i, 0), len(seg_lens) - 1)
            sl = seg_lens[seg_i]
            alpha = (target_s - cum[seg_i]) / sl if sl > 1e-9 else 1.0
            qk = q_chain[seg_i] * (1 - alpha) + q_chain[seg_i + 1] * alpha
            for i in range(6):
                self.d.ctrl[self.env.aL[i]] = qk[i]
            for _ in range(12):
                self._mon_step()
                if self._abort and not self._in_safety_move:
                    return False
        return True


def run_cont_trial(job):
    _, level, seed, tag, params = job
    globals()["_CONT_PARAMS"] = params
    if "_SM_C" not in globals():
        _sm = B.SceneManager(S.XML_DERIVED)
        globals()["_SM_C"] = _sm
    sm = globals()["_SM_C"]
    if "_SK_C" not in globals():
        globals()["_SK_C"] = ContinuousLineSkill(sm)
    skill = globals()["_SK_C"]
    skill.sv2 = dict(P01.DEFAULT_OPTS)
    skill.sv2["cont_line"] = True
    base = B.raw_candidate(seed)
    cfg = B.build_cfg(level, seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.begin_trial(cfg)
    skill.F_hs, skill.F_ss, skill.T_ss, skill.F_hc, skill.F_sc, skill.T_sc = P01.expand_params(params)
    skill.adaptive_decel = True
    skill.gate_enabled = True

    bias_state = {}
    hc_seq = [0.54, 0.56, 0.58, 0.58, 0.58]
    jaw_seq = [0.0, 18.0, -18.0, 32.0, -32.0]
    n_retries = 0
    n_escalations = 0
    for attempt in range(5):
        if attempt > 0:
            n_escalations += 1
        skill._abort = False
        skill._recorded_abort = False
        ok = skill.run_v3_attempt(hc_seq[attempt], jaw_seq[attempt], attempt, bias_state)
        skill._abort = False
        if skill._score_phys("PLACE_IN", None):
            break
        skill._up_escape(hc_seq[min(attempt + 1, 4)])
        if skill.holding_flag and skill.d.site_xpos[skill.env.tcp][2] > 0.45:
            eb_t, bas_t = skill.obs_top()
            dst = np.asarray(bas_t, float) - bias_state["bias"] if (bas_t is not None and "bias" in bias_state) else np.array([0.07, 0.01])
            skill._cart_line([dst[0], dst[1], 0.54], 0.0, step=0.06)
            skill._cart_line([dst[0], dst[1], 0.15], 0.0, step=0.03)
            skill.ik.set_gripper("L", 1.0)
            skill.ik.step_ticks(18, substeps=20)
            skill.holding_flag = False
            if skill._score_phys("PLACE_IN", None):
                break
        n_retries += 1
    skill._park_end()
    ct = skill._active_coll
    skill._flush_cont_ep()
    severe_cont = bool(any(d_ >= 0.5 and f_ >= 50.0 for (d_, f_) in skill._cont_episodes))
    severe_total = bool(ct["steps"] >= 250 and ct["force_max"] >= 50.0)
    return dict(router=tag, level=level, seed=int(seed), success=bool(skill._score_phys("PLACE_IN", None)),
                severe=severe_cont, severe_cont=severe_cont, severe_total=severe_total,
                force_max=round(float(ct["force_max"]), 2),
                n_triggers=len(skill.triggers), n_retries=int(n_retries),
                n_escalations=int(n_escalations),
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3))


def summarize(rows):
    n = max(1, len(rows))
    return dict(n=len(rows), sr=round(sum(r["success"] for r in rows) / n, 4),
                severe_cont=round(sum(r["severe_cont"] for r in rows) / n, 4),
                force_max_med=round(float(np.median([r["force_max"] for r in rows])), 2),
                sim_time_mean=round(float(np.mean([r["sim_time_s"] for r in rows])), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    levels = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"]
    seeds_a = list(range(810001, 810017))
    seeds_e = list(range(910001, 910017))
    P3 = (75.0, 25.0, 0.18)
    V3 = (60.0, 20.0, 0.12, 140.0, 45.0, 0.25)

    jobs = []
    for lv in levels:
        for sd in seeds_a:
            jobs.append(("anchor", lv, sd, "Cont_p3", P3))
            jobs.append(("anchor", lv, sd, "Cont_v3", V3))
    out_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_cont_trial, jobs, chunksize=2)):
            out_rows.append(r)
            if (i + 1) % 16 == 0:
                print(f"[CONT] {i+1}/{len(jobs)} elapsed={time.time()-t0:.0f}s", flush=True)

    # summarize anchor
    summ = {}
    for tag in ("Cont_p3", "Cont_v3"):
        sub = [r for r in out_rows if r["router"] == tag]
        summ[tag] = summarize(sub)

    # evolution pool runs for Cont_p3 and Cont_v3 too (fast with cont_line -> less retries)
    jobs_e = []
    for lv in levels:
        for sd in seeds_e:
            jobs_e.append(("evo", lv, sd, "Cont_p3", P3))
            jobs_e.append(("evo", lv, sd, "Cont_v3", V3))
    evo_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_cont_trial, jobs_e, chunksize=2):
            evo_rows.append(r)
    for tag in ("Cont_p3", "Cont_v3"):
        summ[tag + "_evo"] = summarize([r for r in evo_rows if r["router"] == tag])

    json.dump(dict(anchor_summary=summ, anchor_rows=out_rows, evo_rows=evo_rows, wall_s=round(time.time() - t0, 1)),
              open("/data/tangzh/f_p01_stackv2/cont_fix_results.json", "w"), ensure_ascii=False, indent=2)
    print("CONT_FIX SUMMARY:", json.dumps(summ), flush=True)
    print("CONT_FIX DONE", flush=True)


if __name__ == "__main__":
    main()
