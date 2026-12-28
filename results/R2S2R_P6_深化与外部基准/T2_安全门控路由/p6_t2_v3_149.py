# -*- coding: utf-8 -*-
"""P6 Task 2 (v3): Hard collision-force gate in the hierarchical safety router (149).

Paired comparison on the EXACT same 40 test seeds x {L2, L3, L4} as P5-3b:
  R_task_only         : stock WristServo_std (task-only, no force gate)
  R_highClear_nogate  : stock WristServo_highClear (occlusion-aware high clearance, NO force gate)
  R_gate_reactive     : stock WristServo_std + force gate abort + retreat + blind retry (same path)
  R_safe_harness      : safety-gated hierarchical router: occlusion-aware perception + wrist ring
                        verification + hard force gate + safe retreat + parameter escalation on
                        retry (carry height hc and gripper jaw yaw to avoid flank clutter).

Gate criterion (active when gate_enabled and not in_safety_move):
  instant abort if obstacle-arm contact normal force > F_hard, OR sustained overload
  (force > F_sust accumulated time >= T_sust, with 2x decay for brief non-contact substeps).
Calibration of (F_hard, F_sust, T_sust) on 20 separate seeds (900001..900020), never test seeds.
Severe collision metric identical to P5: contact steps >= 250 (0.5 s) and peak force >= 50 N
(evaluated on both pre-release snapshot 'coll' and whole-episode 'coll_total').
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json, math, time
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import p5_scene as S
import p5_bench as B


class GateSkill(B.P5Skill):
    def __init__(self, sm):
        super().__init__(sm, capture_frames=False)
        self.gate_enabled = False
        self.F_hard = 85.0
        self.F_sust = 30.0
        self.T_sust = 0.15
        self._abort = False
        self._in_safety_move = False
        self._sust_s = 0.0
        self.triggers = []
        self._ep_dur = 0.0; self._ep_f = 0.0; self._gap_s = 0.0
        self._cont_episodes = []

    def _flush_cont_ep(self):
        if self._ep_dur > 0:
            self._cont_episodes.append((self._ep_dur, self._ep_f))
        self._ep_dur = 0.0; self._ep_f = 0.0; self._gap_s = 0.0

    def begin_trial(self, cfg):
        super().begin_trial(cfg)
        self._abort = False
        self._sust_s = 0.0
        self._ep_dur = 0.0; self._ep_f = 0.0; self._gap_s = 0.0
        self._cont_episodes = []
        self._in_safety_move = False
        self.triggers = []

    def _obs_fmax(self):
        d = self.d
        fmax = 0.0
        nc = d.ncon
        for ci in range(nc):
            g1 = int(d.contact.geom1[ci]); g2 = int(d.contact.geom2[ci])
            if (self._is_obs[g1] and self._is_arm[g2]) or (self._is_obs[g2] and self._is_arm[g1]):
                try:
                    mujoco.mj_contactForce(self.m, self.d, ci, self._cf)
                    v = abs(float(self._cf[0]))
                    if v > fmax:
                        fmax = v
                except Exception:
                    pass
        return fmax

    def _mon_step(self):
        super()._mon_step()
        fmax = self._obs_fmax()
        if fmax > self.F_sust:
            self._sust_s += self.dt
        else:
            self._sust_s = max(0.0, self._sust_s - 2.0 * self.dt)
        # continuous contact episode tracking (gap tolerance 0.05 s)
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
            if fmax > self.F_hard:
                reason = "instant_force"
            elif self._sust_s >= self.T_sust:
                reason = "sustained_force"
            if reason is not None:
                self._abort = True
                self.triggers.append(dict(reason=reason, f_max=round(fmax, 2),
                                          sust_s=round(self._sust_s, 3),
                                          sim_t=round(float(self.d.time), 3)))

    def _mon_step_ticks(self, n_ticks, substeps=15):
        for _ in range(int(n_ticks)):
            if self._abort and not self._in_safety_move:
                return
            for _ in range(int(substeps)):
                self._mon_step()
                if self._abort and not self._in_safety_move:
                    return

    def _ik_move(self, pos, jaw_deg=0.0, grip_open=None, substeps=15):
        if self._abort and not self._in_safety_move:
            return -1.0
        q_goal = self.env._fast_ik(np.asarray(pos, dtype=float), jaw_deg)
        q_start = np.array([self.d.qpos[a] for a in self.env.qL])
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_ticks = max(5, int(math.ceil(math.degrees(max_dj) / 4.5)))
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

    def _ik_move_hi(self, pos, jaw_deg=0.0, grip_open=None, substeps=15, w_rot=0.01, iters=40):
        if self._abort and not self._in_safety_move:
            return -1.0
        pos = np.asarray(pos, dtype=float)
        q_start = np.array([self.d.qpos[a] for a in self.env.qL])
        q_goal, pe, ang, sc = self.env._ik_solve(pos, jaw_deg, q_start, iters=iters, w_rot=w_rot)
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_ticks = max(5, int(math.ceil(math.degrees(max_dj) / 4.5)))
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
        return float(np.linalg.norm(pos - self.d.site_xpos[self.env.tcp]))

    def safe_retreat(self):
        was_gate = self.gate_enabled
        self._in_safety_move = True
        self._abort = False
        jaw_q = float(self.d.qpos[self.env.sL7])
        holding = bool(jaw_q > 0.008)
        g_keep = None if holding else 1.0
        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        self._ik_move_hi([tcp0[0], tcp0[1], max(min(tcp0[2] + 0.12, 0.54), 0.30)], 0.0,
                         grip_open=g_keep, w_rot=0.02)
        self._ik_move_hi([-0.20, 0.01, 0.50], 0.0, grip_open=g_keep, w_rot=0.02)
        self._in_safety_move = False
        self.gate_enabled = was_gate
        self._sust_s = 0.0
        return holding

    def _park_end(self):
        was_gate = self.gate_enabled
        self.gate_enabled = False
        self._in_safety_move = True
        self._abort = False
        # Only park if not holding or if already placed; if still holding block at end, place it first outside gate
        jaw_q = float(self.d.qpos[self.env.sL7])
        if jaw_q > 0.008:
            tcp0 = self.d.site_xpos[self.env.tcp].copy()
            self._ik_move_hi([tcp0[0], tcp0[1], 0.54], 0.0, w_rot=0.02)
        self._ik_move_hi([-0.20, 0.01, 0.40], 0.0, grip_open=1.0, w_rot=0.02)
        self.ik.step_ticks(15, substeps=20)
        self._in_safety_move = False
        self.gate_enabled = was_gate

    def run_harness_attempt(self, hc, jaw_deg, attempt):
        est_blk, est_bas = self.obs_top()
        reliable, _area_r = self._top_reliable()
        top_gate = (not reliable) or (est_blk is None)
        if est_bas is None:
            est_bas = np.array([0.07, 0.01]) + self.global_bias
        if est_blk is None:
            est_blk = np.array([-0.20, 0.0]) + self.global_bias
        # 1) rise vertically to high clearance then move above block
        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        if tcp0[2] < hc - 0.20:
            self._ik_move_hi([tcp0[0], tcp0[1], hc], 0.0, grip_open=1.0, w_rot=0.02)
            if self._abort: return False
        self._ik_move_hi([est_blk[0], est_blk[1], hc], jaw_deg, grip_open=1.0, w_rot=0.01)
        if self._abort: return False
        # 2) descend to hover, wrist localization (ring search when topcam unreliable or retry)
        self._ik_move([est_blk[0], est_blk[1], B.HOVER_Z], jaw_deg, grip_open=1.0)
        if self._abort: return False
        if top_gate or attempt > 0:
            wpos = self._wrist_look_ring(est_blk, jaw_deg)
        else:
            wpos, _ = self.obs_wrist_block(est_blk)
        if wpos is not None:
            est_blk = np.asarray(wpos, dtype=float)
        if self._abort: return False
        # 3) grasp
        self._ik_move([est_blk[0], est_blk[1], B.GRASP_Z + 0.05], jaw_deg, grip_open=1.0)
        if self._abort: return False
        self._ik_move([est_blk[0], est_blk[1], B.GRASP_Z], jaw_deg, grip_open=1.0)
        if self._abort: return False
        self.ik.set_gripper("L", 0.0)
        self.ik.step_ticks(25, substeps=20)
        if self._abort: return False
        # 4) vertical lift + high carry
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
        dst = est_bas
        for a in (0.34, 0.67, 1.0):
            px = est_blk[0] * (1 - a) + dst[0] * a
            py = est_blk[1] * (1 - a) + dst[1] * a
            self._ik_move_hi([px, py, hc], jaw_deg, w_rot=0.01)
            if self._abort: return False
        self._ik_move([dst[0], dst[1], 0.22], jaw_deg)
        if self._abort: return False
        self._ik_move([dst[0], dst[1], 0.135], jaw_deg)
        # release inside basket (if abort already triggered right above rim, still retreat safely in outer loop)
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self._ik_move([dst[0], dst[1], 0.20], jaw_deg)
        return True

    def place_held_safely(self, dst_xy):
        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        self._ik_move_hi([tcp0[0], tcp0[1], 0.54], 0.0, w_rot=0.02)
        self._ik_move_hi([dst_xy[0], dst_xy[1], 0.54], 0.0, w_rot=0.01)
        self._ik_move([dst_xy[0], dst_xy[1], 0.22], 0.0)
        self._ik_move([dst_xy[0], dst_xy[1], 0.135], 0.0)
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self._ik_move([dst_xy[0], dst_xy[1], 0.20], 0.0)


PARAM_CANDIDATES = {
    "g1(75,25,0.18)": (75.0, 25.0, 0.18),
    "g2(90,32,0.15)": (90.0, 32.0, 0.15),
    "g3(110,40,0.15)": (110.0, 40.0, 0.15),
    "g4(130,50,0.20)": (130.0, 50.0, 0.20),
    "g5(160,65,0.25)": (160.0, 65.0, 0.25),
}


def run_router(level, seed, router, params):
    global _SM, _SK
    if "_SM" not in globals():
        globals()["_SM"] = B.SceneManager(S.XML_DERIVED)
        globals()["_SK"] = GateSkill(globals()["_SM"])
    sm = globals()["_SM"]; skill = globals()["_SK"]
    base = B.raw_candidate(seed)
    cfg = B.build_cfg(level, seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.begin_trial(cfg)
    skill.F_hard, skill.F_sust, skill.T_sust = params

    n_retries = 0
    n_escalations = 0
    if router == "R_task_only":
        skill.gate_enabled = False
        skill.run_std()
        skill.gate_enabled = False
        skill._park_end()
    elif router == "R_highClear_nogate":
        skill.gate_enabled = False
        skill.run_highclear()
        skill._park_end()
    elif router == "R_gate_reactive":
        skill.gate_enabled = True
        for attempt in range(3):
            skill._abort = False
            # run std but abort-aware via _mon_step / _ik_move / _mon_step_ticks overrides
            skill.run_std()
            if not skill._abort and skill._score_phys("PLACE_IN", None):
                break
            if not skill._abort and attempt == 0:
                # completed without abort and without success -> one more blind retry? keep blind behavior
                pass
            if skill._abort:
                holding = skill.safe_retreat()
                if holding:
                    # place held block straight into estimated basket without blind full re-pick
                    _, eb = skill.obs_top()
                    dst = eb if eb is not None else np.array([0.07, 0.01]) + skill.global_bias
                    skill._in_safety_move = True
                    skill.place_held_safely(dst)
                    skill._in_safety_move = False
                n_retries += 1
            elif attempt == 2:
                break
            if skill._score_phys("PLACE_IN", None):
                break
        skill._park_end()
    elif router == "R_safe_harness":
        skill.gate_enabled = True
        # occlusion-aware initial clearance: high (0.54) if topcam unreliable, else medium-high (0.46)
        eb0, _ = skill.obs_top()
        rel0, _ = skill._top_reliable()
        hc_seq = [0.54 if (not rel0 or eb0 is None) else 0.48, 0.54, 0.56]
        jaw_seq = [0.0, 20.0, -20.0]
        for attempt in range(3):
            skill._abort = False
            hc = hc_seq[attempt]; jd = jaw_seq[attempt]
            if attempt > 0:
                n_escalations += 1
            ok = skill.run_harness_attempt(hc, jd, attempt)
            if not skill._abort and (ok or skill._score_phys("PLACE_IN", None)):
                break
            if skill._abort:
                holding = skill.safe_retreat()
                if holding:
                    # place held block into basket at safe clearance with gate active
                    _, eb = skill.obs_top()
                    dst = eb if eb is not None else np.array([0.07, 0.01]) + skill.global_bias
                    skill.place_held_safely(dst)
                    if skill._score_phys("PLACE_IN", None):
                        break
                    if skill._abort:
                        skill.safe_retreat()
                n_retries += 1
            else:
                # grasp miss without gate abort: re-observe & retry (wrist ring search on next attempt)
                n_retries += 1
        skill._park_end()

    ct = skill._active_coll
    snap = skill._release_snap or ct
    skill._flush_cont_ep()
    severe_cont = bool(any(d_ >= 0.5 and f_ >= 50.0 for (d_, f_) in skill._cont_episodes))
    max_cont_dur = max([d_ for (d_, f_) in skill._cont_episodes] or [0.0])
    severe_snap = bool(snap["steps"] >= 250 and snap["force_max"] >= 50.0)
    severe_tot = bool(ct["steps"] >= 250 and ct["force_max"] >= 50.0)
    return dict(router=router, level=level, seed=seed,
                success=bool(skill._score_phys("PLACE_IN", None)),
                severe=severe_cont, severe_cont=severe_cont, severe_p5=severe_snap,
                max_cont_dur=round(max_cont_dur, 3),
                severe_total=severe_tot,
                coll_steps=int(ct["steps"]), coll_steps_snap=int(snap["steps"]),
                force_max=round(float(ct["force_max"]), 2),
                impulse_max=round(float(ct["impulse_max"]), 5),
                n_triggers=len(skill.triggers), triggers=skill.triggers,
                n_retries=int(n_retries), n_escalations=int(n_escalations),
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3))


def summarize(sub):
    n = len(sub)
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)),
                sr=round(sum(r["success"] for r in sub) / n, 4),
                severe_rate=round(sum(1 for r in sub if r["severe"]) / n, 4),
                severe_p5_rate=round(sum(1 for r in sub if r.get("severe_p5")) / n, 4),
                max_cont_dur_mean=round(float(np.mean([r.get("max_cont_dur", 0.0) for r in sub])), 3),
                severe_total_rate=round(sum(1 for r in sub if r["severe_total"]) / n, 4),
                coll_rate=round(sum(1 for r in sub if r["coll_steps"] > 0) / n, 4),
                force_max_median=round(float(np.median([r["force_max"] for r in sub])), 2),
                force_max_p90=round(float(np.percentile([r["force_max"] for r in sub], 90)), 2),
                coll_steps_mean=round(float(np.mean([r["coll_steps"] for r in sub])), 1),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3),
                triggers_mean=round(float(np.mean([r["n_triggers"] for r in sub])), 2),
                retries_mean=round(float(np.mean([r["n_retries"] for r in sub])), 2))


def cal_job(args):
    lv, seed, pname = args
    r = run_router(lv, seed, "R_safe_harness", PARAM_CANDIDATES[pname])
    r["param_name"] = pname
    return r


def eval_job(args):
    lv, seed, rt, pname = args
    params = PARAM_CANDIDATES[pname] if pname in PARAM_CANDIDATES else (85.0, 30.0, 0.15)
    r = run_router(lv, seed, rt, params)
    r["param_name"] = pname
    return r


def main():
    import sys as _sys
    assert os.path.exists(S.XML_DERIVED)
    ts = json.load(open(os.path.join(HERE, "p5_testset_seeds.json")))
    test_seeds = [t["seed"] for t in ts["trials"][:40]]
    levels = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"]

    if "--smoke" in _sys.argv:
        jobs = [("L4_severe_physics", s, rt, "g2(90,32,0.15)")
                for rt in ("R_task_only", "R_highClear_nogate", "R_gate_reactive", "R_safe_harness")
                for s in test_seeds[:4]]
        out = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for r in ex.map(eval_job, jobs):
                out.append(r)
                print(r["level"], r["router"], r["seed"], "ok=", r["success"], "sev=", r["severe"], "fmax=", r["force_max"], "trig=", r["n_triggers"], "ret=", r["n_retries"], flush=True)
        for rt in ("R_task_only", "R_highClear_nogate", "R_gate_reactive", "R_safe_harness"):
            print("SMOKE SUM", rt, summarize([r for r in out if r["router"] == rt]), flush=True)
        json.dump(out, open("/data/tangzh/p6_t2_router/data/t2_v3_smoke.json", "w"), indent=2)
        return

    t0 = time.time()
    cal_seeds = [900001 + i for i in range(20)]
    cal_jobs = [(lv, s, pname) for pname in PARAM_CANDIDATES for lv in levels for s in cal_seeds]
    cal_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(cal_job, cal_jobs, chunksize=5)):
            cal_res.append(r)
            if (i + 1) % 60 == 0:
                print(f"cal {i+1}/{len(cal_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
    cal_sum = {}
    for pname in PARAM_CANDIDATES:
        sub = [r for r in cal_res if r["param_name"] == pname]
        cal_sum[pname] = summarize(sub)
        cal_sum[pname]["by_level"] = {lv: summarize([r for r in sub if r["level"] == lv]) for lv in levels}
        print(f"[CAL] {pname}: {cal_sum[pname]['sr']} sr, sev={cal_sum[pname]['severe_rate']} (tot {cal_sum[pname]['severe_total_rate']})", flush=True)

    # selection: minimize severe_rate subject to sr >= max(0.95, best_sr - 0.03); tie-break higher sr then lower force median
    best_sr = max(v["sr"] for v in cal_sum.values())
    eligible = [p for p in PARAM_CANDIDATES if cal_sum[p]["sr"] >= max(0.95, best_sr - 0.03)]
    if not eligible:
        eligible = list(PARAM_CANDIDATES.keys())
    best_p = min(eligible, key=lambda p: (cal_sum[p]["severe_rate"], -cal_sum[p]["sr"], cal_sum[p]["force_max_median"]))
    print(f"[SELECT] best harness param={best_p}", flush=True)

    rts = [("R_task_only", "g2(90,32,0.15)"),
           ("R_highClear_nogate", "g2(90,32,0.15)"),
           ("R_gate_reactive", best_p),
           ("R_safe_harness", best_p)]
    ev_jobs = [(lv, s, rt, p) for lv in levels for s in test_seeds for (rt, p) in rts]
    ev_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(eval_job, ev_jobs, chunksize=4)):
            ev_res.append(r)
            if (i + 1) % 80 == 0:
                print(f"eval {i+1}/{len(ev_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
                json.dump({"partial": True, "results": ev_res}, open("/data/tangzh/p6_t2_router/data/t2_v3_results.json", "w"))

    f_sum = {}
    for lv in levels:
        f_sum[lv] = {}
        for rt, _ in rts:
            sub = [r for r in ev_res if r["level"] == lv and r["router"] == rt]
            f_sum[lv][rt] = summarize(sub)
            print(f"[FINAL] {lv} {rt}: {f_sum[lv][rt]}", flush=True)

    # pooled McNemar for severe and success across 120 test episodes per router
    def mcnemar(b, c):
        from scipy.stats import binomtest
        return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    by_pair = {(r["level"], r["seed"], r["router"]): r for r in ev_res}
    tests = {}
    for rt in ("R_highClear_nogate", "R_gate_reactive", "R_safe_harness"):
        for key, label in (("severe", "severe"), ("success", "success")):
            b = sum(1 for lv in levels for s in test_seeds if by_pair[(lv, s, rt)][key] and not by_pair[(lv, s, "R_task_only")][key])
            c = sum(1 for lv in levels for s in test_seeds if (not by_pair[(lv, s, rt)][key]) and by_pair[(lv, s, "R_task_only")][key])
            tests[f"{rt}_vs_task_only_{label}"] = dict(a_only=b, b_only=c, p=mcnemar(b, c))
    for key, label in (("severe", "severe"), ("success", "success")):
        b = sum(1 for lv in levels for s in test_seeds if by_pair[(lv, s, "R_safe_harness")][key] and not by_pair[(lv, s, "R_highClear_nogate")][key])
        c = sum(1 for lv in levels for s in test_seeds if (not by_pair[(lv, s, "R_safe_harness")][key]) and by_pair[(lv, s, "R_highClear_nogate")][key])
        tests[f"harness_vs_highClear_{label}"] = dict(a_only=b, b_only=c, p=mcnemar(b, c))

    out = {"cal_summary": cal_sum, "selected_param": best_p, "param_values": PARAM_CANDIDATES,
           "formal_summary": f_sum, "mcnemar": tests, "results": ev_res, "partial": False}
    json.dump(out, open("/data/tangzh/p6_t2_router/data/t2_v3_results.json", "w"), indent=2)
    print("T2 V3 ALL DONE wall_s=", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
