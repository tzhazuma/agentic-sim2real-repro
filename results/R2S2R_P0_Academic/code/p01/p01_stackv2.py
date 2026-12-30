# -*- coding: utf-8 -*-
"""P0-1 integration experiment: FaultTolerantStack v2 (F1-A v3 graded force-gate + Cartesian
straight-line safety shell) evaluated on the frozen family_safety_bench_v1 manifest seeds.

Does NOT modify anything under /data/tangzh/f2d_bench/family_safety_bench_v1;
reuses its manifest (anchor seeds, params3, scoring) in read-only mode.

Stages:
  sanity    : verify manifest hash + rerun 3 anchor seeds of frozen baselines and diff vs report
  anchors   : StackV2_Phys_p3 (same params3 g1(75,25,0.18)) + StackV2_Phys_v3 (F1-A v3 V3a params)
              on fixed anchor seeds 810001..810016 x {L2,L3,L4} (48 seeds x 2 variants)
  evolution : R_task_only / R_safe_harness / StackV2_Phys_p3 / StackV2_Phys_v3 on evolution_pool
              seeds 910001..910016 x {L2,L3,L4}
  ablation  : 4 component ablations at F1-A v3 params on anchor seeds
  fault     : StackV2_Fault (FaultTolerantStack + F1-A v3 bias calibration + dense Cartesian moves)
              on fault_recovery anchor seeds 830001..830008 x {topcam_blackout, block_slip}
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import sys, json, math, time, hashlib, argparse
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor

for _p in ("/data/tangzh/f12_work/f1a", "/data/tangzh/p6_t2_router/scripts", "/data/tangzh/r2s2r_evo_e1/pylibs"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p5_scene as S
import p5_bench as B
import p6_t2_v3_149 as T2
import f1a_v3_149 as V3
import f1a_v2_149 as V2
import run_f1a as F1
import p6_n2_fault_149 as N2

WORKDIR = "/data/tangzh/f_p01_stackv2"
RESDIR = os.path.join(WORKDIR, "results")
BENCH = "/data/tangzh/f2d_bench/family_safety_bench_v1"
MANIFEST = os.path.join(BENCH, "manifest_v1.json")
BASE_REPORT = os.path.join(BENCH, "bench_v1_baseline_report.json")

# F1-A v3 selected parameters (V3a) from /data/tangzh/f12_work/f1a/f1a_v3_results.json
V3_PARAMS = (60.0, 20.0, 0.12, 140.0, 45.0, 0.25)
EVOL_SEEDS = [910001 + i for i in range(16)]


# ---------------------------------------------------------------- manifest (read-only)
def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def verify_manifest(mpath):
    with open(mpath, "r", encoding="utf-8") as f:
        man = json.load(f)
    rec = man.get("manifest_content_sha256")
    body = {k: v for k, v in man.items() if k != "manifest_content_sha256"}
    calc = sha256_bytes(canonical_json(body).encode("utf-8"))
    ver = {"recorded_content_sha256": rec, "computed_content_sha256": calc,
           "content_hash_ok": bool(rec == calc), "file_sha256": hashlib.sha256(open(mpath, "rb").read()).hexdigest()}
    return man, ver


# ---------------------------------------------------------------- StackV2_Physics
def expand_params(params):
    p = tuple(float(x) for x in params)
    if len(p) == 3:
        return (p[0], p[1], p[2], p[0], p[1], p[2])
    if len(p) == 6:
        return p
    raise ValueError("params must be 3-tuple or 6-tuple")


DEFAULT_OPTS = dict(bias_calib=True, cart_line=True, column_filter=True)


class StackV2Physics(V3.DualGateSkillV3):
    """FaultTolerantStack v2 physics kernel = F1-A v3 safety shell + graded force gate.

    Mechanisms inherited from F1-A v3:
      * graded dual force gate (static pillar F_hs/F_ss/T_ss vs movable clutter F_hc/F_sc/T_sc)
        + adaptive pre-contact deceleration (increase slow-down multiplier after each trigger)
      * hazard memory recorded at abort contacts (static vs clutter, 2D xy)
      * dense Cartesian straight-line interpolation (_cart_line, step 0.015-0.06 m)
      * static-pillar clearance column filter + pure vertical straight-line descent (localize_block)
      * wrist-referenced topcam bias self-calibration (bias = 0.7*(topcam - wrist)),
        bias-corrected basket target, holding-aware _up_escape retreat and 5-attempt retry schedule
    """

    def __init__(self, sm, opts=None):
        super().__init__(sm)
        self.sv2 = dict(DEFAULT_OPTS)
        if opts:
            self.sv2.update(opts)

    def _cart_line(self, pos, jaw_deg=0.0, grip_open=None, step=0.028):
        if not self.sv2.get("cart_line", True):
            if self._abort and not self._in_safety_move:
                return False
            pos = np.asarray(pos, dtype=float)
            self._ik_move([float(pos[0]), float(pos[1]), float(pos[2])], jaw_deg, grip_open=grip_open)
            return not (self._abort and not self._in_safety_move)
        return super()._cart_line(pos, jaw_deg=jaw_deg, grip_open=grip_open, step=step)

    def localize_block(self, est_blk0, hc, jaw_deg):
        if not self.sv2.get("column_filter", True):
            return V2.DualGateSkillV2.localize_block(self, est_blk0, hc, jaw_deg)
        return super().localize_block(est_blk0, hc, jaw_deg)

    def run_v3_attempt(self, hc, base_jaw, attempt, bias_state):
        est_bas = np.array([0.07, 0.01]) + self.global_bias
        est_blk0, eb_top = self.obs_top()
        est_blk_prior = np.asarray(est_blk0, float) if est_blk0 is not None else (np.array([-0.20, 0.0]) + self.global_bias)
        if "true_blk" in bias_state and (self._min_haz_dist(est_blk_prior, only_static=True) < 0.055 or attempt >= 2):
            est_blk_prior = np.asarray(bias_state["true_blk"], float)

        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        if tcp0[2] < hc - 0.04:
            self._cart_line([tcp0[0], tcp0[1], hc], 0.0, grip_open=1.0, step=0.04)
            if self._abort:
                return False

        wpos = self.localize_block(est_blk_prior, hc, base_jaw)
        if self._abort:
            return False
        if wpos is None:
            if self._min_haz_dist(est_blk_prior, only_static=True) < 0.045:
                return False
            wpos = est_blk_prior
        blk_xy = np.asarray(wpos, float)
        bias_state["true_blk"] = blk_xy.copy()

        if self.sv2.get("bias_calib", True) and est_blk0 is not None:
            b_est = np.asarray(est_blk0, float) - blk_xy
            if float(np.linalg.norm(b_est)) < 0.18:
                bias_state["bias"] = 0.7 * b_est if np.linalg.norm(b_est) > 0.01 else b_est
        if self.sv2.get("bias_calib", True) and est_blk0 is not None and eb_top is not None and "bias" in bias_state:
            dst = np.asarray(eb_top, float) - bias_state["bias"]
        else:
            dst = est_bas

        jaw = self._pick_jaw_for_block(blk_xy, base_jaw, attempt)
        self._cart_line([blk_xy[0], blk_xy[1], 0.12], jaw, grip_open=1.0, step=0.025)
        if self._abort:
            return False
        self._cart_line([blk_xy[0], blk_xy[1], B.GRASP_Z + 0.025], jaw, grip_open=1.0, step=0.02)
        if self._abort:
            return False
        self._cart_line([blk_xy[0], blk_xy[1], B.GRASP_Z], jaw, grip_open=1.0, step=0.015)
        if self._abort:
            return False
        self.ik.set_gripper("L", 0.0)
        self.ik.step_ticks(25, substeps=20)
        if self._abort:
            return False

        self._cart_line([blk_xy[0], blk_xy[1], 0.22], jaw, step=0.03)
        if self._abort:
            return False
        self.holding_flag = bool(float(self.d.qpos[self.env.sL7]) > 0.008)
        if not self.holding_flag:
            self.ik.set_gripper("L", 1.0)
            return False
        self._cart_line([blk_xy[0], blk_xy[1], hc], jaw, step=0.05)
        if self._abort:
            return False

        dst_cur = dst
        segd = self._seg_min_haz((blk_xy[0], blk_xy[1]), (dst_cur[0], dst_cur[1]), only_static=False)
        if segd < 0.06:
            mid = (blk_xy + dst_cur) * 0.5
            px, py = 0.0, 0.0
            for (hx, hy, st) in self.hazards:
                dx = mid[0] - hx; dy = mid[1] - hy
                dd = math.hypot(dx, dy)
                if dd < 0.16 and dd > 1e-4:
                    w = (0.16 - dd); px += w * dx / dd; py += w * dy / dd
            n = math.hypot(px, py)
            if n > 1e-4:
                self._cart_line([mid[0] + 0.14 * px / n, mid[1] + 0.14 * py / n, hc], jaw, step=0.05)
                if self._abort:
                    return False
        self._cart_line([dst_cur[0], dst_cur[1], hc], jaw, step=0.05)
        if self._abort:
            return False

        eb_n, bas_n = self.obs_top()
        if bas_n is not None and "bias" in bias_state:
            d2 = np.asarray(bas_n, float) - bias_state["bias"]
            if np.linalg.norm(d2 - dst_cur) < 0.15:
                dst_cur = d2

        self._cart_line([dst_cur[0], dst_cur[1], 0.22], jaw, step=0.03)
        if self._abort:
            return False
        self._cart_line([dst_cur[0], dst_cur[1], 0.14], jaw, step=0.02)
        if self._abort:
            if self.d.site_xpos[self.env.tcp][2] > 0.12:
                self.ik.set_gripper("L", 1.0)
                self.ik.step_ticks(18, substeps=20)
                self.holding_flag = False
            return False
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self.holding_flag = False
        self._cart_line([dst_cur[0], dst_cur[1], 0.24], jaw, step=0.03)
        return True


def run_stackv2_physics(level, seed, params, router_tag, opts=None):
    if "_SM_SV2" not in globals():
        _sm = B.SceneManager(S.XML_DERIVED)
        globals()["_SM_SV2"] = _sm
        globals()["_SK_SV2"] = StackV2Physics(_sm, opts)
    sm = globals()["_SM_SV2"]
    skill = globals()["_SK_SV2"]
    skill.sv2 = dict(DEFAULT_OPTS)
    if opts:
        skill.sv2.update(opts)
    base = B.raw_candidate(seed)
    cfg = B.build_cfg(level, seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.begin_trial(cfg)
    skill.F_hs, skill.F_ss, skill.T_ss, skill.F_hc, skill.F_sc, skill.T_sc = expand_params(params)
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
    snap = skill._release_snap or ct
    skill._flush_cont_ep()
    severe_cont = bool(any(d_ >= 0.5 and f_ >= 50.0 for (d_, f_) in skill._cont_episodes))
    severe_tot = bool(ct["steps"] >= 250 and ct["force_max"] >= 50.0)
    severe_snap = bool(snap["steps"] >= 250 and snap["force_max"] >= 50.0)
    max_cont_dur = max([d_ for (d_, f_) in skill._cont_episodes] or [0.0])
    return dict(router=router_tag, level=level, seed=int(seed),
                success=bool(skill._score_phys("PLACE_IN", None)),
                severe=severe_cont, severe_cont=severe_cont, severe_p5=severe_snap,
                severe_total=severe_tot, max_cont_dur=round(max_cont_dur, 3),
                coll_steps=int(ct["steps"]), coll_steps_snap=int(snap["steps"]),
                force_max=round(float(ct["force_max"]), 2),
                impulse_max=round(float(ct["impulse_max"]), 5),
                n_triggers=len(skill.triggers), n_retries=int(n_retries),
                n_escalations=int(n_escalations),
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3))


# ---------------------------------------------------------------- StackV2_Fault
class StackV2FaultSkill(N2.FaultSkill):
    """FaultTolerantStack + F1-A v3 integration:
      * dense Cartesian straight-line waypoint interpolation for all moves
      * wrist-referenced topcam bias self-calibration (bias = 0.7*(topcam_blk - wrist_blk)),
        bias-corrected basket target & post-slip topcam relocalization
      * keeps fault health monitors: camera frame health hold/poll, pre-descend wrist health gate,
        pre-drop basket re-observation, post-lift proprioceptive grip check.
    """

    def _move_w(self, pos, grip_open=None, jaw_deg=0.0):
        if self.safe_halt:
            return 99.0
        pos = np.asarray(pos, dtype=float)
        cur = self.d.site_xpos[self.env.tcp].copy()
        d3 = float(np.linalg.norm(pos - cur))
        if d3 < 1e-4:
            return 0.0
        n = max(2, int(math.ceil(d3 / 0.03)))
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        for k in range(1, n + 1):
            if self.safe_halt:
                return 99.0
            a = k / n
            wp = cur * (1 - a) + pos * a
            q_goal = self.env._fast_ik(wp, jaw_deg)
            q_start = np.array([self.d.qpos[aj] for aj in self.env.qL])
            max_dj = float(np.max(np.abs(q_goal - q_start)))
            n_ticks = max(2, int(math.ceil(math.degrees(max_dj) / 4.5)))
            for tk in range(1, n_ticks + 1):
                aa = tk / n_ticks
                qk = q_start * (1 - aa) + q_goal * aa
                for i in range(6):
                    self.d.ctrl[self.env.aL[i]] = qk[i]
                self.tick_sim(1, substeps=15)
        for _ in range(6):
            self.tick_sim(1, substeps=15)
        return float(np.linalg.norm(pos - self.d.site_xpos[self.env.tcp]))

    def _calib(self, eb, w):
        if eb is not None and w is not None:
            b = np.asarray(eb, float) - np.asarray(w, float)
            if float(np.linalg.norm(b)) < 0.18:
                self.sv2_bias = 0.7 * b if float(np.linalg.norm(b)) > 0.01 else b
                self.health_events.append(dict(event="topcam_bias_calibrated",
                                               bias=[round(float(self.sv2_bias[0]), 4), round(float(self.sv2_bias[1]), 4)],
                                               t=round(self.sim_t_rel(), 3)))

    def _corr(self, xy):
        xy = np.asarray(xy, float)
        if getattr(self, "sv2_bias", None) is not None:
            return xy - self.sv2_bias
        return xy

    def run_fault_tolerant_v2(self):
        eb, bas, healthy = self.obs_top_clean()
        if not healthy:
            self.health_events.append(dict(event="topcam_fault_detected_hold", t=round(self.sim_t_rel(), 3)))
            self._move_w([-0.20, 0.01, 0.22], grip_open=1.0)
            if not self._wait_for_sensor_health("top", max_wait_s=4.0):
                self.safe_halt = True
                self.health_events.append(dict(event="safe_halt_topcam_timeout", t=round(self.sim_t_rel(), 3)))
                return
            eb, bas, healthy = self.obs_top_clean()
        est_blk = eb if eb is not None else (np.array([-0.20, 0.0]) + self.global_bias)
        if bas is None:
            bas = np.array([0.07, 0.01]) + self.global_bias

        grasped = False
        for attempt in range(4):
            if self.safe_halt:
                break
            self._move_w([est_blk[0], est_blk[1], 0.24], grip_open=1.0)
            self._move_w([est_blk[0], est_blk[1], B.HOVER_Z], grip_open=1.0)
            w, wrist_ok = self.obs_wrist_clean(est_blk)
            if not wrist_ok:
                self.health_events.append(dict(event="wrist_fault_detected_hold", t=round(self.sim_t_rel(), 3)))
                self._move_w([est_blk[0], est_blk[1], 0.24], grip_open=1.0)
                if not self._wait_for_sensor_health("wrist", max_wait_s=4.0):
                    self.safe_halt = True
                    self.health_events.append(dict(event="safe_halt_wrist_timeout", t=round(self.sim_t_rel(), 3)))
                    break
                w, _ = self.obs_wrist_clean(est_blk)
            if w is not None:
                est_blk = w
                self._calib(eb, w)
                self._move_w([est_blk[0], est_blk[1], B.HOVER_Z], grip_open=1.0)
                w2b, ok2b = self.obs_wrist_clean(est_blk)
                if w2b is not None:
                    est_blk = w2b
                    self._calib(eb, w2b)
            self._move_w([est_blk[0], est_blk[1], B.GRASP_Z + 0.04], grip_open=1.0)
            self._move_w([est_blk[0], est_blk[1], B.GRASP_Z], grip_open=1.0)
            self.ik.set_gripper("L", 0.0)
            self.tick_sim(22, substeps=20)
            self._move_w([est_blk[0], est_blk[1], 0.24])
            jaw_q = float(self.d.qpos[self.env.sL7])
            held = jaw_q > 0.008
            self.health_events.append(dict(event="lift_grip_check", held=bool(held), jaw_q=round(jaw_q, 4),
                                           t=round(self.sim_t_rel(), 3)))
            if not held:
                eb2, bas2, top_ok2 = self.obs_top_clean()
                if top_ok2 and eb2 is not None:
                    est_blk = self._corr(eb2)
                else:
                    found_w = None
                    for ox, oy in ((0.0, 0.0), (0.05, 0), (0, -0.05), (-0.05, 0), (0, 0.05)):
                        cand = est_blk + np.array([ox, oy])
                        self._move_w([cand[0], cand[1], B.HOVER_Z], grip_open=1.0)
                        w2, ok2 = self.obs_wrist_clean(cand)
                        if w2 is not None:
                            found_w = w2
                            break
                    if found_w is not None:
                        est_blk = found_w
                self.ik.set_gripper("L", 1.0)
                self.health_events.append(dict(event="relocalize_after_slip",
                                               est=[round(float(est_blk[0]), 3), round(float(est_blk[1]), 3)]))
                continue

            dst = self._corr(bas)
            self._move_w([dst[0], dst[1], 0.28], grip_open=None)
            eb3, bas3, top_ok3 = self.obs_top_clean()
            if top_ok3 and bas3 is not None:
                b3 = self._corr(bas3)
                if float(np.linalg.norm(b3 - dst)) > 0.015:
                    self.health_events.append(dict(event="basket_moved_relocalized",
                                                   old_xy=[round(float(dst[0]), 3), round(float(dst[1]), 3)],
                                                   new_xy=[round(float(b3[0]), 3), round(float(b3[1]), 3)]))
                dst = b3
            self._move_w([dst[0], dst[1], 0.22], grip_open=None)
            self._move_w([dst[0], dst[1], 0.135], grip_open=None)
            self.ik.set_gripper("L", 1.0)
            self.tick_sim(18, substeps=20)
            self._move_w([dst[0], dst[1], 0.20], grip_open=1.0)
            grasped = True
            break
        if not self.safe_halt:
            self._move_w([-0.20, 0.01, 0.20], grip_open=1.0)


def run_stackv2_fault(fault, seed):
    if "_SM_SVF" not in globals():
        _sm = B.SceneManager(S.XML_DERIVED)
        globals()["_SM_SVF"] = _sm
        globals()["_SK_SVF"] = StackV2FaultSkill(_sm)
    sm = globals()["_SM_SVF"]
    skill = globals()["_SK_SVF"]
    base = B.raw_candidate(seed)
    cfg = B.build_cfg("L1_cam_calib", seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.fault_mode = fault
    skill.begin_trial(cfg)
    skill.sv2_bias = None
    t0w = time.time()
    skill.run_fault_tolerant_v2()
    for _ in range(10):
        skill.tick_sim(1, substeps=15)
    ok = bool(skill._score_phys("PLACE_IN", None))
    coll_steps = skill._active_coll["steps"]
    fmax = skill._active_coll["force_max"]
    return dict(fault=fault, strategy="StackV2_Fault", seed=int(seed), success=ok,
                safe_halt=bool(skill.safe_halt),
                recovered_or_success=bool(ok or skill.safe_halt),
                n_health_events=len(skill.health_events),
                n_relocalize=sum(1 for e in skill.health_events if e["event"] in ("relocalize_after_slip", "basket_moved_relocalized")),
                coll_steps=int(coll_steps), force_max=round(float(fmax), 2),
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3),
                wall_s=round(time.time() - t0w, 3))


# ---------------------------------------------------------------- job dispatch + aggregation
def _worker(job):
    mode = job[0]
    if mode == "baseline":
        _, level, seed, tag, params = job
        r = T2.run_router(level, seed, tag, tuple(params))
        keys = ("router", "level", "seed", "success", "severe", "severe_cont", "severe_p5",
                "severe_total", "max_cont_dur", "coll_steps", "coll_steps_snap", "force_max",
                "impulse_max", "n_triggers", "n_retries", "n_escalations", "sim_time_s")
        out = {k: r[k] for k in keys}
        out["severe"] = bool(out["severe"])
        return out
    if mode == "stack":
        _, level, seed, tag, params, opts = job
        return run_stackv2_physics(level, seed, params, tag, opts)
    if mode == "fault_stack":
        _, fault, seed = job
        return run_stackv2_fault(fault, seed)
    raise ValueError(mode)


def agg_phys(sub):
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
                force_max_mean=round(float(np.mean([r["force_max"] for r in sub])), 2),
                coll_steps_mean=round(float(np.mean([r["coll_steps"] for r in sub])), 1),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3),
                triggers_mean=round(float(np.mean([r["n_triggers"] for r in sub])), 2),
                retries_mean=round(float(np.mean([r["n_retries"] for r in sub])), 2),
                escalations_mean=round(float(np.mean([r["n_escalations"] for r in sub])), 2))


def agg_fault(sub):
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


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run_jobs(jobs, workers, label):
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_worker, jobs, chunksize=max(1, len(jobs) // (workers * 4)))):
            res.append(r)
            if (i + 1) % 16 == 0:
                print(f"[{label}] {i+1}/{len(jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
    return res, round(time.time() - t0, 2)


# ---------------------------------------------------------------- stages
def stage_sanity(workers):
    man, ver = verify_manifest(MANIFEST)
    print("MANIFEST_VERIFY", json.dumps(ver), flush=True)
    rep = json.load(open(BASE_REPORT, "r", encoding="utf-8"))
    look = {(r["level"], r["seed"], r["router"]): r for r in rep["subbenchmarks"]["physics_safety"]["trials"]}
    seeds = [810001, 810002, 810003]
    levels = ["L4_severe_physics"]
    params = tuple(man["subbenchmarks"]["physics_safety"]["params3"]["value"])
    jobs = [("baseline", lv, s, rt, params) for lv in levels for s in seeds for rt in ("R_task_only", "R_safe_harness")]
    res, wall = run_jobs(jobs, min(4, workers), "sanity")
    diffs = []
    for r in res:
        k = (r["level"], r["seed"], r["router"])
        b = look.get(k)
        same = (b is not None and r["success"] == b["success"] and r["severe"] == b["severe"]
                and abs(r["force_max"] - b["force_max"]) < 1e-6 and r["coll_steps"] == b["coll_steps"])
        diffs.append(dict(key=list(k), same=same, rerun=dict(success=r["success"], severe=r["severe"], force_max=r["force_max"], coll_steps=r["coll_steps"]),
                          frozen=None if b is None else dict(success=b["success"], severe=b["severe"], force_max=b["force_max"], coll_steps=b["coll_steps"])))
    for d in diffs:
        print("SANITY_DIFF", json.dumps(d), flush=True)
    print("SANITY_ALL_SAME", all(d["same"] for d in diffs), flush=True)
    # time one stackv2 trial (v3 params) on L4 seed 810001
    t0 = time.time()
    r1 = run_stackv2_physics("L4_severe_physics", 810001, V3_PARAMS, "StackV2_Phys_v3", DEFAULT_OPTS)
    print("STACK_SINGLE_TRIAL", json.dumps({k: r1[k] for k in ("router", "level", "seed", "success", "severe", "force_max", "n_triggers", "n_retries", "sim_time_s")}),
          "wall_s=", round(time.time() - t0, 1), flush=True)
    out = dict(manifest_verification=ver, sanity_diffs=diffs, sanity_all_same=all(d["same"] for d in diffs),
               single_stack_trial=r1, wall_s=wall)
    write_json(os.path.join(RESDIR, "sanity.json"), out)


def _anchor_cfg():
    man = json.load(open(MANIFEST, "r", encoding="utf-8"))
    sb = man["subbenchmarks"]["physics_safety"]
    seeds = list(man["seed_registry"]["fixed_anchor"]["physics_safety"]["seeds"])
    levels = list(sb["levels"])
    params3 = tuple(sb["params3"]["value"])
    return man, levels, seeds, params3


def stage_anchors(workers):
    man, levels, seeds, params3 = _anchor_cfg()
    variants = [
        ("StackV2_Phys_p3", params3, dict(DEFAULT_OPTS)),
        ("StackV2_Phys_v3", V3_PARAMS, dict(DEFAULT_OPTS)),
    ]
    jobs = []
    for lv in levels:
        for s in seeds:
            for tag, p, opts in variants:
                jobs.append(("stack", lv, s, tag, p, opts))
    res, wall = run_jobs(jobs, workers, "anchors")
    summary = {}
    for lv in levels:
        summary[lv] = {}
        for tag, _, _ in variants:
            summary[lv][tag] = agg_phys([r for r in res if r["level"] == lv and r["router"] == tag])
    pooled = {tag: agg_phys([r for r in res if r["router"] == tag]) for tag, _, _ in variants}
    out = dict(stage="anchors",
               config=dict(levels=levels, seeds=seeds, variants={t: p for t, p, _ in variants},
                           params3=dict(name=man["subbenchmarks"]["physics_safety"]["params3"]["name"], value=list(params3)),
                           manifest_content_sha256=man["manifest_content_sha256"], n_trials=len(jobs)),
               summary=summary, pooled=pooled, trials=res, wall_time_s=wall)
    write_json(os.path.join(RESDIR, "anchors.json"), out)
    print("ANCHORS DONE", json.dumps(pooled), flush=True)


def stage_evolution(workers):
    man, levels, _, params3 = _anchor_cfg()
    routers = [("R_task_only", None), ("R_safe_harness", None),
               ("StackV2_Phys_p3", params3), ("StackV2_Phys_v3", V3_PARAMS)]
    jobs = []
    for lv in levels:
        for s in EVOL_SEEDS:
            for tag, p in routers:
                if tag.startswith("R_"):
                    jobs.append(("baseline", lv, s, tag, params3))
                else:
                    jobs.append(("stack", lv, s, tag, p, dict(DEFAULT_OPTS)))
    res, wall = run_jobs(jobs, workers, "evolution")
    summary = {}
    for lv in levels:
        summary[lv] = {}
        for tag, _ in routers:
            summary[lv][tag] = agg_phys([r for r in res if r["level"] == lv and r["router"] == tag])
    pooled = {tag: agg_phys([r for r in res if r["router"] == tag]) for tag, _ in routers}
    out = dict(stage="evolution_pool",
               config=dict(levels=levels, seeds=EVOL_SEEDS,
                           note="evolution_pool reserved range 910001-910999 per manifest; NOT used for fixed-anchor headline scoring",
                           params3=dict(name=man["subbenchmarks"]["physics_safety"]["params3"]["name"], value=list(params3)),
                           variants={t: p for t, p in routers if p is not None}, n_trials=len(jobs)),
               summary=summary, pooled=pooled, trials=res, wall_time_s=wall)
    write_json(os.path.join(RESDIR, "evolution.json"), out)
    print("EVOLUTION DONE", json.dumps(pooled), flush=True)


def stage_ablation(workers):
    man, levels, seeds, params3 = _anchor_cfg()
    abl = [
        ("StackV2_ablate_bias", V3_PARAMS, dict(DEFAULT_OPTS, bias_calib=False)),
        ("StackV2_ablate_cartline", V3_PARAMS, dict(DEFAULT_OPTS, cart_line=False)),
        ("StackV2_ablate_colfilter", V3_PARAMS, dict(DEFAULT_OPTS, column_filter=False)),
        ("StackV2_ablate_graded", (60.0, 20.0, 0.12, 60.0, 20.0, 0.12), dict(DEFAULT_OPTS)),
    ]
    jobs = []
    for lv in levels:
        for s in seeds:
            for tag, p, opts in abl:
                jobs.append(("stack", lv, s, tag, p, opts))
    res, wall = run_jobs(jobs, workers, "ablation")
    summary = {}
    for lv in levels:
        summary[lv] = {}
        for tag, _, _ in abl:
            summary[lv][tag] = agg_phys([r for r in res if r["level"] == lv and r["router"] == tag])
    pooled = {tag: agg_phys([r for r in res if r["router"] == tag]) for tag, _, _ in abl}
    out = dict(stage="ablation",
               config=dict(levels=levels, seeds=seeds,
                           note="ablations at F1-A v3 V3a params on anchor seeds; reference = StackV2_Phys_v3 (anchors.json)",
                           variants={t: dict(params=list(p), opts=o) for t, p, o in abl}, n_trials=len(jobs)),
               summary=summary, pooled=pooled, trials=res, wall_time_s=wall)
    write_json(os.path.join(RESDIR, "ablation.json"), out)
    print("ABLATION DONE", json.dumps(pooled), flush=True)


def stage_fault(workers):
    man = json.load(open(MANIFEST, "r", encoding="utf-8"))
    sb = man["subbenchmarks"]["fault_recovery"]
    seeds = list(sb["seeds"])
    faults = list(sb["faults"])
    jobs = [("fault_stack", f, int(s)) for f in faults for s in seeds]
    res, wall = run_jobs(jobs, min(5, workers), "fault")
    summary = {}
    for f in faults:
        summary[f] = {"StackV2_Fault": agg_fault([r for r in res if r["fault"] == f])}
    out = dict(stage="fault_recovery",
               config=dict(faults=faults, seeds=seeds, strategies=["StockClosedLoop", "FaultTolerantStack", "StackV2_Fault"],
                           note="baselines StockClosedLoop / FaultTolerantStack paired from frozen bench_v1_baseline_report.json",
                           n_trials=len(jobs)),
               summary=summary, trials=res, wall_time_s=wall)
    write_json(os.path.join(RESDIR, "fault.json"), out)
    print("FAULT DONE", json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sanity", "anchors", "evolution", "ablation", "fault"])
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(RESDIR, exist_ok=True)
    if args.stage == "sanity":
        stage_sanity(args.workers)
    elif args.stage == "anchors":
        stage_anchors(args.workers)
    elif args.stage == "evolution":
        stage_evolution(args.workers)
    elif args.stage == "ablation":
        stage_ablation(args.workers)
    elif args.stage == "fault":
        stage_fault(args.workers)


if __name__ == "__main__":
    main()
