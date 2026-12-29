# -*- coding: utf-8 -*-
"""F1-A: collision-object-graded force gate (static pillar vs movable clutter) + adaptive pre-contact deceleration
+ wide-radius wrist ring localization for large calibration bias, with pre-drop basket refresh.

Formal protocol:
  Calibration: separate calibration seeds 900101..900120 only.
  Formal test: L2/L3/L4 on P5 test seeds[:40] (same as P6) and X2_bias7cm on test seeds[:30] (same as P6 t4b).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import sys, json, math, time
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor

SCRIPTS = "/data/tangzh/p6_t2_router/scripts"
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import p5_scene as S
import p5_bench as B
import p6_t2_v3_149 as T2

HERE = os.path.dirname(os.path.abspath(__file__))

EXTRA_LEVELS = {
    "X2_bias7cm": dict(bias=(0.06, 0.08), noise=8.0, occ=dict(f=(0.30, 0.50), hmax=0.33), n_clutter=3,
                       mu=(0.6, 1.3), mass=(0.8, 1.3)),
}
B.LEVELS.update(EXTRA_LEVELS)


class DualGateSkill(T2.GateSkill):
    def __init__(self, sm):
        super().__init__(sm)
        self.F_hs, self.F_ss, self.T_ss = 65.0, 22.0, 0.12
        self.F_hc, self.F_sc, self.T_sc = 130.0, 45.0, 0.25
        self._sust_occ = 0.0
        self._sust_clut = 0.0
        self.adaptive_decel = True
        self._speed_mult = 1.0
        self._caution = 0

    def begin_trial(self, cfg):
        super().begin_trial(cfg)
        self._sust_occ = 0.0
        self._sust_clut = 0.0
        self._speed_mult = 1.0
        self._caution = 0
        self._ep_dur = 0.0; self._ep_f = 0.0; self._gap_s = 0.0
        self._cont_episodes = []

    def _flush_cont_ep(self):
        if self._ep_dur > 0:
            self._cont_episodes.append((self._ep_dur, self._ep_f))
        self._ep_dur = 0.0; self._ep_f = 0.0; self._gap_s = 0.0

    def _split_forces(self):
        d = self.d
        fo, fc = 0.0, 0.0
        for ci in range(d.ncon):
            g1 = int(d.contact.geom1[ci]); g2 = int(d.contact.geom2[ci])
            is_occl = (self._is_occl[g1] and self._is_arm[g2]) or (self._is_occl[g2] and self._is_arm[g1])
            is_clut = ((self._is_obs[g1] and not self._is_occl[g1]) and self._is_arm[g2]) or \
                      ((self._is_obs[g2] and not self._is_occl[g2]) and self._is_arm[g1])
            if is_occl or is_clut:
                try:
                    mujoco.mj_contactForce(self.m, self.d, ci, self._cf)
                    v = abs(float(self._cf[0]))
                    if is_occl and v > fo:
                        fo = v
                    if is_clut and v > fc:
                        fc = v
                except Exception:
                    pass
        return fo, fc

    def _mon_step(self):
        B.P5Skill._mon_step(self)
        fo, fc = self._split_forces()
        fmax = max(fo, fc)
        self._sust_occ = (self._sust_occ + self.dt) if fo > self.F_ss else max(0.0, self._sust_occ - 2.0 * self.dt)
        self._sust_clut = (self._sust_clut + self.dt) if fc > self.F_sc else max(0.0, self._sust_clut - 2.0 * self.dt)

        if fmax > 0.5:
            if self._ep_dur > 0 and self._gap_s <= 0.05:
                self._ep_dur += self._gap_s
            self._gap_s = 0.0
            self._ep_dur += self.dt
            self._ep_f = max(self._ep_f, fmax)
        else:
            if self._ep_dur > 0:
                self._gap_s += self.dt
                if self._gap_s > 0.05:
                    self._flush_cont_ep()

        if self.gate_enabled and (not self._in_safety_move) and (not self._abort):
            reason = None
            if fo > self.F_hs:
                reason = "instant_static"
            elif self._sust_occ >= self.T_ss:
                reason = "sust_static"
            elif fc > self.F_hc:
                reason = "instant_clutter"
            elif self._sust_clut >= self.T_sc:
                reason = "sust_clutter"
            if reason is not None:
                self._abort = True
                if self.adaptive_decel:
                    self._caution = min(3, self._caution + 1)
                    self._speed_mult = 1.0 + 0.35 * self._caution
                self.triggers.append(dict(reason=reason, f_occl=round(fo, 1), f_clut=round(fc, 1),
                                          sim_t=round(float(self.d.time), 3)))

    def _ik_move(self, pos, jaw_deg=0.0, grip_open=None, substeps=15):
        if self._abort and not self._in_safety_move:
            return -1.0
        q_goal = self.env._fast_ik(np.asarray(pos, dtype=float), jaw_deg)
        q_start = np.array([self.d.qpos[a] for a in self.env.qL])
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        deg_per_tick = 4.5 / max(0.5, self._speed_mult)
        n_ticks = max(5, int(math.ceil(math.degrees(max_dj) / deg_per_tick)))
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        for k in range(1, n_ticks + 1):
            if self._abort and not self._in_safety_move:
                return -1.0
            a = k / n_ticks
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                self.d.ctrl[self.env.aL[i]] = qk[i]
            for _ in range(substeps):
                self._mon_step()
                if self._abort and not self._in_safety_move:
                    return -1.0
        if not (self._abort and not self._in_safety_move):
            for _ in range(6 * substeps):
                self._mon_step()
        return float(np.linalg.norm(np.array(pos) - self.d.site_xpos[self.env.tcp]))

    def wrist_wide_ring(self, center_xy, jaw_deg):
        c = np.asarray(center_xy, dtype=float)
        cands = [(float(c[0]), float(c[1]))]
        for r, n in ((0.05, 8), (0.095, 12)):
            for k in range(n):
                th = 2 * math.pi * k / n
                cands.append((float(c[0] + r * math.cos(th)), float(c[1] + r * math.sin(th))))
        for (px, py) in cands:
            if self._abort:
                return False
            self._ik_move([px, py, B.HOVER_Z], jaw_deg, grip_open=1.0)
            if self._abort:
                return False
            w, _ = self.obs_wrist_block((px, py))
            if w is not None:
                if float(np.linalg.norm(w - np.array([px, py]))) > 0.004:
                    self._ik_move([w[0], w[1], B.HOVER_Z], jaw_deg, grip_open=1.0)
                    if self._abort:
                        return False
                w2, _ = self.obs_wrist_block(w)
                self.est_blk_refined = np.asarray(w2 if w2 is not None else w, dtype=float)
                return True
        return False

    def run_dual_attempt(self, hc, jaw_deg, attempt):
        est_blk, est_bas = self.obs_top()
        reliable, _ = self._top_reliable()
        top_gate = (not reliable) or (est_blk is None)
        if est_bas is None:
            est_bas = np.array([0.07, 0.01]) + self.global_bias
        if est_blk is None:
            est_blk = np.array([-0.20, 0.0]) + self.global_bias
        self.est_blk_refined = None

        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        if tcp0[2] < hc - 0.20:
            self._ik_move_hi([tcp0[0], tcp0[1], hc], jaw_deg, grip_open=1.0, w_rot=0.02)
            if self._abort: return False
        self._ik_move_hi([est_blk[0], est_blk[1], hc], jaw_deg, grip_open=1.0, w_rot=0.01)
        if self._abort: return False
        self._ik_move([est_blk[0], est_blk[1], B.HOVER_Z], jaw_deg, grip_open=1.0)
        if self._abort: return False

        got_block = False
        if not top_gate and attempt == 0:
            wpos, _ = self.obs_wrist_block(est_blk)
            if wpos is not None:
                est_blk = np.asarray(wpos, dtype=float)
                self._ik_move([est_blk[0], est_blk[1], B.HOVER_Z], jaw_deg, grip_open=1.0)
                if self._abort: return False
                w2, _ = self.obs_wrist_block(est_blk)
                if w2 is not None:
                    est_blk = np.asarray(w2, dtype=float)
                got_block = True
        if not got_block:
            if not self.wrist_wide_ring(est_blk, jaw_deg):
                if self._abort:
                    return False
                return False
            est_blk = self.est_blk_refined

        self._ik_move([est_blk[0], est_blk[1], B.GRASP_Z + 0.05], jaw_deg, grip_open=1.0)
        if self._abort: return False
        self._ik_move([est_blk[0], est_blk[1], B.GRASP_Z], jaw_deg, grip_open=1.0)
        if self._abort: return False
        self.ik.set_gripper("L", 0.0)
        self.ik.step_ticks(25, substeps=20)
        if self._abort: return False

        self._ik_move_hi([est_blk[0], est_blk[1], 0.17], jaw_deg, w_rot=0.05)
        if self._abort: return False
        self._ik_move_hi([est_blk[0], est_blk[1], 0.25], jaw_deg, w_rot=0.02)
        if self._abort: return False
        self._ik_move_hi([est_blk[0], est_blk[1], hc], jaw_deg, w_rot=0.01)
        if self._abort: return False
        grasped = float(self.d.qpos[self.env.sL7]) > 0.008
        if not grasped:
            self.ik.set_gripper("L", 1.0)
            self._ik_move_hi([est_blk[0], est_blk[1], hc], jaw_deg, grip_open=1.0, w_rot=0.01)
            return False

        # basket refresh at high hover before descending (est_bas re-observed from cameras)
        dst = est_bas
        self._ik_move_hi([dst[0], dst[1], hc], jaw_deg, w_rot=0.01)
        if self._abort: return False
        eb_new, bas_new = self.obs_top()
        if bas_new is not None and float(np.linalg.norm(bas_new - dst)) < 0.20:
            dst = np.asarray(bas_new, dtype=float)
        self._ik_move([dst[0], dst[1], 0.22], jaw_deg)
        if self._abort: return False
        self._ik_move([dst[0], dst[1], 0.135], jaw_deg)
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self._ik_move([dst[0], dst[1], 0.20], jaw_deg)
        return True


def run_dual_trial(level, seed, params, adaptive):
    global _DSM, _DSK
    if "_DSM" not in globals():
        globals()["_DSM"] = B.SceneManager(S.XML_DERIVED)
        globals()["_DSK"] = DualGateSkill(globals()["_DSM"])
    sm = globals()["_DSM"]; skill = globals()["_DSK"]
    base = B.raw_candidate(seed)
    cfg = B.build_cfg(level, seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.begin_trial(cfg)
    skill.F_hs, skill.F_ss, skill.T_ss, skill.F_hc, skill.F_sc, skill.T_sc = params
    skill.adaptive_decel = adaptive
    skill.gate_enabled = True

    eb0, _ = skill.obs_top()
    rel0, _ = skill._top_reliable()
    hc_seq = [0.54 if (not rel0 or eb0 is None) else 0.50, 0.54, 0.56, 0.56]
    jaw_seq = [0.0, 20.0, -20.0, 35.0]
    n_retries = 0
    for attempt in range(4):
        skill._abort = False
        ok = skill.run_dual_attempt(hc_seq[attempt], jaw_seq[attempt], attempt)
        if not skill._abort and (ok or skill._score_phys("PLACE_IN", None)):
            break
        if skill._abort:
            holding = skill.safe_retreat()
            if holding:
                _, eb = skill.obs_top()
                dst = eb if eb is not None else np.array([0.07, 0.01]) + skill.global_bias
                skill.place_held_safely(dst)
                if skill._score_phys("PLACE_IN", None):
                    break
                if skill._abort:
                    skill.safe_retreat()
        n_retries += 1
    skill._park_end()

    ct = skill._active_coll
    snap = skill._release_snap or ct
    skill._flush_cont_ep()
    severe_cont = bool(any(d_ >= 0.5 and f_ >= 50.0 for (d_, f_) in skill._cont_episodes))
    severe_snap = bool(snap["steps"] >= 250 and snap["force_max"] >= 50.0)
    return dict(router="F1_dual_decel" if adaptive else "F1_dual_fixed", level=level, seed=seed,
                success=bool(skill._score_phys("PLACE_IN", None)),
                severe=severe_cont, severe_p5=severe_snap,
                force_max=round(float(ct["force_max"]), 2), coll_steps=int(ct["steps"]),
                n_triggers=len(skill.triggers), n_retries=n_retries,
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3))


def summ(sub):
    n = len(sub)
    if n == 0:
        return dict(n=0, sr=0.0, severe_cont=1.0, severe_p5=1.0, fmed=0.0, simt=0.0, n_ok=0, triggers_mean=0.0)
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)),
                sr=round(sum(r["success"] for r in sub) / n, 4),
                severe_cont=round(sum(1 for r in sub if r["severe"]) / n, 4),
                severe_p5=round(sum(1 for r in sub if r["severe_p5"]) / n, 4),
                fmed=round(float(np.median([r["force_max"] for r in sub])), 2),
                triggers_mean=round(float(np.mean([r["n_triggers"] for r in sub])), 2),
                simt=round(float(np.mean([r["sim_time_s"] for r in sub])), 3))


def job_worker(job):
    kind, lv, seed, rt, params = job[:5]
    tag = job[5] if len(job) > 5 else None
    if rt.startswith("F1_dual"):
        r = run_dual_trial(lv, seed, params, adaptive=(rt == "F1_dual_decel"))
    else:
        p3 = params if (isinstance(params, tuple) and len(params) == 3) else T2.PARAM_CANDIDATES['g1(75,25,0.18)']
        r = T2.run_router(lv, seed, rt, p3)
    r["router"] = rt
    if tag is not None:
        r["tag"] = tag
    return r


PARAM_CANDS = {
    "D1": (65.0, 22.0, 0.12, 130.0, 45.0, 0.25),
    "D2": (55.0, 18.0, 0.12, 115.0, 40.0, 0.25),
    "D3": (75.0, 26.0, 0.15, 150.0, 55.0, 0.30),
    "D4": (50.0, 16.0, 0.10, 105.0, 35.0, 0.20),
    "D5": (85.0, 28.0, 0.10, 140.0, 50.0, 0.25),
    "D6": (95.0, 32.0, 0.10, 160.0, 60.0, 0.28),
}


def main():
    t0 = time.time()
    ts = json.load(open(os.path.join(SCRIPTS, "p5_testset_seeds.json")))
    seeds40 = [t["seed"] for t in ts["trials"][:40]]
    seeds30 = seeds40[:30]
    levels_main = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"]

    if "--smoke" in sys.argv:
        jobs = []
        for lv in ("L4_severe_physics", "X2_bias7cm"):
            for s in seeds40[:4]:
                for rt in ("R_task_only", "R_safe_harness", "F1_dual_fixed", "F1_dual_decel"):
                    p = T2.PARAM_CANDIDATES["g1(75,25,0.18)"] if rt == "R_safe_harness" else (None if rt == "R_task_only" else PARAM_CANDS["D1"])
                    jobs.append(("smoke", lv, s, rt, p))
        out = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for r in ex.map(job_worker, jobs):
                out.append(r)
        for lv in ("L4_severe_physics", "X2_bias7cm"):
            for rt in ("R_task_only", "R_safe_harness", "F1_dual_fixed", "F1_dual_decel"):
                print(lv, rt, summ([r for r in out if r["level"] == lv and r["router"] == rt]), flush=True)
        return

    # Stage 1 calibration on independent seeds 900101..900120 across L3, L4, X2
    cal_seeds = [900101 + i for i in range(20)]
    cal_jobs = [("cal", lv, s, "F1_dual_decel", PARAM_CANDS[k], k) for k in PARAM_CANDS for lv in ("L3_clutter_friction", "L4_severe_physics", "X2_bias7cm") for s in cal_seeds]
    cal_res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(job_worker, cal_jobs, chunksize=4)):
            cal_res.append(r)
            if (i + 1) % 80 == 0:
                print(f"cal {i+1}/{len(cal_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
    for r in cal_res:
        r["cand"] = r.get("tag")
    cal_sum = {}
    for k in PARAM_CANDS:
        sub = [r for r in cal_res if r.get("cand") == k]
        by_lv = {lv: summ([r for r in sub if r["level"] == lv]) for lv in ("L3_clutter_friction", "L4_severe_physics", "X2_bias7cm")}
        cal_sum[k] = by_lv
        print(f"[CAL {k}] L4={by_lv['L4_severe_physics']} X2={by_lv['X2_bias7cm']}", flush=True)
    # choose candidate: X2 sr and L4 sr with penalty on L4 severe_cont
    best_k = max(PARAM_CANDS.keys(), key=lambda k: (0.6 * cal_sum[k]["L4_severe_physics"]["sr"] + 0.4 * cal_sum[k]["X2_bias7cm"]["sr"])
                 - 1.5 * cal_sum[k]["L4_severe_physics"]["severe_cont"] - 0.5 * cal_sum[k]["X2_bias7cm"]["severe_cont"])
    best_params = PARAM_CANDS[best_k]
    print(f"[SELECT] best cand {best_k} params={best_params}", flush=True)

    # Stage 2 formal paired eval on 40 seeds (L2-L4) and 30 seeds (X2)
    rts = [("R_task_only", None), ("R_safe_harness", T2.PARAM_CANDIDATES["g1(75,25,0.18)"]),
           ("F1_dual_fixed", best_params), ("F1_dual_decel", best_params)]
    ev_jobs = []
    for lv in levels_main:
        for s in seeds40:
            for rt, p in rts:
                ev_jobs.append(("formal", lv, s, rt, p, rt))
    for s in seeds30:
        for rt, p in rts:
            ev_jobs.append(("formal", "X2_bias7cm", s, rt, p))
    # also X2 highClear reference
    for s in seeds30:
        ev_jobs.append(("formal", "X2_bias7cm", s, "R_highClear_nogate", None, "R_highClear_nogate"))
    # tag router name cleanly (F1 jobs overwrite router in run_dual_trial, set again after job_worker by mapping)
    ev_res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for i, (r, j) in enumerate(zip(ex.map(job_worker, ev_jobs, chunksize=4), ev_jobs)):
            r["router"] = j[3]
            ev_res.append(r)
            if (i + 1) % 120 == 0:
                print(f"formal {i+1}/{len(ev_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
                json.dump({"partial": True, "results": ev_res}, open(os.path.join(HERE, "f1a_results.json"), "w"))

    f_sum = {}
    rts_all = ["R_task_only", "R_safe_harness", "R_highClear_nogate", "F1_dual_fixed", "F1_dual_decel"]
    for lv in levels_main + ["X2_bias7cm"]:
        f_sum[lv] = {}
        for rt in rts_all:
            sub = [r for r in ev_res if r["level"] == lv and r["router"] == rt]
            if sub:
                f_sum[lv][rt] = summ(sub)

    from scipy.stats import binomtest
    def mcnemar(b, c):
        return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    mcn = {}
    for rt in ("F1_dual_fixed", "F1_dual_decel"):
        for ref in ("R_task_only", "R_safe_harness"):
            for key in ("success", "severe"):
                b = sum(1 for r in ev_res if r["router"] == rt and r[key] and not any(q["router"] == ref and q["level"] == r["level"] and q["seed"] == r["seed"] and q[key] for q in ev_res if q["level"] == r["level"] and q["seed"] == r["seed"] and q["router"] == ref))
                # compute cleanly with lookup map
    lookup = {(r["level"], r["seed"], r["router"]): r for r in ev_res}
    for rt in ("F1_dual_fixed", "F1_dual_decel"):
        for ref in ("R_task_only", "R_safe_harness"):
            for key in ("success", "severe"):
                b = c = 0
                for (lv, sd, rr), r in lookup.items():
                    if rr != rt or (lv, sd, ref) not in lookup:
                        continue
                    r0 = lookup[(lv, sd, ref)]
                    if r[key] and not r0[key]: b += 1
                    elif not r[key] and r0[key]: c += 1
                mcn[f"{rt}_vs_{ref}_{key}"] = dict(a_only=b, b_only=c, p=mcnemar(b, c))

    out = {"selected_cand": best_k, "selected_params": best_params, "cal_summary": cal_sum,
           "formal_summary": f_sum, "mcnemar": mcn, "results": ev_res, "partial": False,
           "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(HERE, "f1a_results.json"), "w"), indent=2)
    print("F1A DONE wall_s=", round(time.time() - t0, 1), json.dumps(f_sum), flush=True)


if __name__ == "__main__":
    main()
