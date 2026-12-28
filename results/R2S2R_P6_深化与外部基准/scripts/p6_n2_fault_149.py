# -*- coding: utf-8 -*-
"""P6 N2 (new no-real-robot experiment): Runtime sensor/actuator fault injection & hierarchical degradation.

Scene: PiPER L-arm tabletop pick yellow block into white basket, L1 calibration disturbance
(bias 2.5-3.5cm, pixel noise 8) without large occluders so sensor faults are the isolated variable.

5 conditions (paired seeds):
  no_fault, topcam_blackout, wrist_blackout, basket_shift, block_slip

3 strategies:
  OpenLoop            : single topcam observation then open-loop IK script (P5Skill.run_openloop)
  StockClosedLoop     : stock closed-loop wrist servo protocol (P5Skill.run_std) with NO fault detector
  FaultTolerantStack  : closed-loop skill + layered fault detectors & recovery (pure images + proprioception):
      1) camera frame health monitor (mean pixel intensity / std of rendered RGB): black frame (<8 mean)
         -> camera offline; hold safe hover, poll until frame healthy (up to 3.0s sim), else safe protective halt;
      2) pre-descend wrist health gate: never descend to grasp on black/missing wrist frames (the failure mode
         that makes stock servo descend to stale biased estimate and miss);
      3) pre-drop basket re-observation from high hover via topcam (fresh basket detection updates target xy);
      4) post-lift proprioceptive grip check (jaw aperture > 0.008 m) + topcam/wrist re-localization & re-grasp
         if block slipped out of jaws.

Fault injections at physics/sensor driver level (policy code never reads GT):
  topcam_blackout  : topcam rendered frames forced to 0 for sim t in [0.0, 1.3s]
  wrist_blackout   : wrist camera rendered frames forced to 0 for sim t in [0.35, 1.9s]
  basket_shift     : white basket free-joint xy translated by (-0.07, -0.09) m at sim t crossing 2.2s (during pick/lift)
  block_slip       : when block first lifted above z=0.14 m while gripper closed, block displaced on tabletop by
                     (+0.045, -0.035) m at rest (simulates slip out of jaws back onto table)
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
import perception_p1c as perc

SIM_DT_TICK = 15 * 0.002  # 1 tick = 0.03s at dt=0.002; compute exact dt from model below


class FaultSkill(B.P5Skill):
    def __init__(self, sm):
        super().__init__(sm, capture_frames=False)
        self.fault_mode = "no_fault"
        self.fault_enabled_render = True
        self.topcam_bid = self.m.camera("topcam").id if hasattr(self.m.camera("topcam"), "id") else int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "topcam"))
        self.bas_qa = None
        self._init_fault_state()
        self.health_events = []
        self.safe_halt = False

    def _init_fault_state(self):
        self.fault_t0 = 0.0
        self._shift_done = False
        self._slip_done = False
        self._fault_triggered_time = None
        self.health_events = []
        self.safe_halt = False

    def begin_trial(self, cfg):
        super().begin_trial(cfg)
        self._init_fault_state()
        self.d = self.env.datas[0]
        self.ik.d = self.d

    def dt(self):
        return float(self.m.opt.timestep)

    def sim_t_rel(self):
        return float(self.d.time) - float(self._start_time)

    def tick_sim(self, n_ticks=1, substeps=15):
        for _ in range(n_ticks):
            self._apply_physics_faults()
            for _ in range(substeps):
                mujoco.mj_step(self.m, self.d)
            self._apply_physics_faults()

    def _apply_physics_faults(self):
        t = self.sim_t_rel()
        d = self.d
        if self.fault_mode == "basket_shift" and (not self._shift_done) and t >= 2.2:
            # basket body free joint qposadr
            bid = self.env.b_bas
            jadr = self.m.body_jntadr[bid]
            qa = self.m.jnt_qposadr[jadr]
            d.qpos[qa + 0] -= 0.15
            d.qpos[qa + 1] -= 0.13
            d.qvel[:] = 0.0 if hasattr(d, "qvel") else None
            mujoco.mj_forward(self.m, d)
            self._shift_done = True
            self.health_events.append(dict(event="basket_shift_injected", t=round(t, 3)))
        if self.fault_mode == "block_slip" and (not self._slip_done):
            bid = self.env.b_blk
            jaw_q = float(d.qpos[self.env.sL7])
            if d.xpos[bid][2] > 0.13 and jaw_q > 0.008 and t > 0.8:
                # block slips out of jaws and lands on table offset from current block xy (clamped to clean table area)
                bx, by = float(d.xpos[bid][0]), float(d.xpos[bid][1])
                nx = max(-0.32, min(-0.10, bx + 0.05))
                ny = max(-0.16, min(0.16, by - 0.05))
                jadr = self.m.body_jntadr[bid]
                qa = self.m.jnt_qposadr[jadr]
                d.qpos[qa:qa + 3] = [nx, ny, 0.028]
                d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
                # zero block joint velocity only (find dof adr)
                da = self.m.jnt_dofadr[jadr]
                d.qvel[da:da + 6] = 0.0
                mujoco.mj_forward(self.m, d)
                self._slip_done = True
                self.health_events.append(dict(event="block_slip_injected", t=round(t, 3),
                                               new_xy=[round(nx, 3), round(ny, 3)]))

    # ---- wrapped movement with physics-fault-aware stepping ----
    def _move_w(self, pos, grip_open=None, jaw_deg=0.0):
        if self.safe_halt:
            return 99.0
        # use P5Skill._ik_move with monitor stepping, temporarily route _mon_step to our physics-fault step
        q_goal = self.env._fast_ik(np.asarray(pos, dtype=float), jaw_deg)
        q_start = np.array([self.d.qpos[a] for a in self.env.qL])
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_ticks = max(5, int(math.ceil(math.degrees(max_dj) / 4.5)))
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        for k in range(1, n_ticks + 1):
            a = k / n_ticks
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                self.d.ctrl[self.env.aL[i]] = qk[i]
            self.tick_sim(1, substeps=15)
        for _ in range(6):
            self.tick_sim(1, substeps=15)
        return float(np.linalg.norm(np.array(pos) - self.d.site_xpos[self.env.tcp]))

    # ---- sensor driver wrappers returning black frames during blackout windows ----
    def render_top(self):
        self.r_top.update_scene(self.d, camera=self.topcam_id)
        im = self.r_top.render()
        t = self.sim_t_rel()
        if self.fault_mode == "topcam_blackout" and t < 1.3:
            return np.zeros_like(im)
        return im

    def render_wrist(self):
        self.r_wrist.update_scene(self.d, camera=self.wrist_id)
        im = self.r_wrist.render()
        t = self.sim_t_rel()
        if self.fault_mode == "wrist_blackout" and 0.35 <= t < 1.9:
            return np.zeros_like(im)
        return im

    @staticmethod
    def frame_healthy(im):
        a = np.asarray(im, dtype=np.float32)
        return float(a.mean()) > 8.0 and float(a.std()) > 2.0

    # ---- perception methods using wrapped renders (no GT positions) ----
    def obs_top_clean(self):
        im = self.render_top()
        if not self.frame_healthy(im):
            return None, None, False
        td = perc.detect_topcam(im)
        est_blk = None; est_bas = None
        if td.get("yellow"):
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id], self.d.cam_xmat[self.topcam_id].reshape(3, 3),
                                     self.fovy_t, td["yellow"]["u"], td["yellow"]["v"], perc.Z_TOP["yellow"])
            est_blk = np.array([p[0] + self.global_bias[0], p[1] + self.global_bias[1]])
        if td.get("basket"):
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id], self.d.cam_xmat[self.topcam_id].reshape(3, 3),
                                     self.fovy_t, td["basket"]["u"], td["basket"]["v"], 0.005)
            est_bas = np.array([p[0] + self.global_bias[0], p[1] + self.global_bias[1]])
        return est_blk, est_bas, True

    def obs_wrist_clean(self, prior_xy):
        im = self.render_wrist()
        if not self.frame_healthy(im):
            return None, False
        wd = perc.detect_wrist(im, "yellow", self.d.cam_xpos[self.wrist_id],
                               self.d.cam_xmat[self.wrist_id].reshape(3, 3), self.fovy_w,
                               np.asarray(prior_xy, float), denoise=True, roi_half=330, min_area=500)
        if wd["found"]:
            return np.array(wd["world"][:2]), True
        return None, True

    def run_openloop_like(self):
        # stock open-loop baseline: initial topcam obs (if topcam black at start, stock fails to see yellow and uses prior default)
        eb, est_bas, healthy = self.obs_top_clean()
        est_blk = eb if eb is not None else (np.array([-0.20, 0.0]) + self.global_bias)
        bas = est_bas if est_bas is not None else np.array([0.07, 0.01])
        self._move_w([est_blk[0], est_blk[1], 0.15], grip_open=1.0)
        self._move_w([est_blk[0], est_blk[1], B.GRASP_Z], grip_open=1.0)
        self.ik.set_gripper("L", 0.0)
        self.tick_sim(18, substeps=20)
        self._move_w([est_blk[0], est_blk[1], 0.22])
        self._move_w([bas[0], bas[1], 0.22])
        self._move_w([bas[0], bas[1], 0.135])
        self.ik.set_gripper("L", 1.0)
        self.tick_sim(18, substeps=20)
        self._move_w([bas[0], bas[1], 0.20], grip_open=1.0)

    def run_stock_closed(self):
        # Stock closed-loop without fault health checks: initial topcam once, wrist servo at hover, grasp, carry to cached basket
        eb, bas, _ = self.obs_top_clean()
        est_blk = eb if eb is not None else (np.array([-0.20, 0.0]) + self.global_bias)
        if bas is None:
            bas = np.array([0.07, 0.01]) + self.global_bias
        self._move_w([est_blk[0], est_blk[1], B.HOVER_Z], grip_open=1.0)
        w, ok = self.obs_wrist_clean(est_blk)
        if w is not None:
            est_blk = w
        self._move_w([est_blk[0], est_blk[1], B.GRASP_Z + 0.04], grip_open=1.0)
        self._move_w([est_blk[0], est_blk[1], B.GRASP_Z], grip_open=1.0)
        self.ik.set_gripper("L", 0.0)
        self.tick_sim(20, substeps=20)
        self._move_w([est_blk[0], est_blk[1], 0.25])
        # during lift blackouts/slip/shift physics faults apply via _move_w -> tick_sim
        self._move_w([bas[0], bas[1], 0.25])
        self._move_w([bas[0], bas[1], 0.135])
        self.ik.set_gripper("L", 1.0)
        self.tick_sim(18, substeps=20)
        self._move_w([bas[0], bas[1], 0.20], grip_open=1.0)
        self._move_w([-0.20, 0.01, 0.20], grip_open=1.0)

    def _wait_for_sensor_health(self, which, max_wait_s=3.5):
        t0 = self.sim_t_rel()
        while self.sim_t_rel() - t0 < max_wait_s:
            ok = self.frame_healthy(self.render_top() if which == "top" else self.render_wrist())
            if ok:
                self.health_events.append(dict(event=f"recovered_{which}_stream", t=round(self.sim_t_rel(), 3),
                                               waited_s=round(self.sim_t_rel() - t0, 3)))
                return True
            self.tick_sim(3, substeps=15)  # advance 0.09s sim holding current safe pose
        return False

    def run_fault_tolerant(self):
        # 1) topcam health gate at start (topcam blackout -> hold safe ready pose and wait for reconnect)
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
            # 2) high safe approach to hover above est_blk, then wrist health gate BEFORE descending
            self._move_w([est_blk[0], est_blk[1], 0.24], grip_open=1.0)
            self._move_w([est_blk[0], est_blk[1], B.HOVER_Z], grip_open=1.0)
            w, wrist_ok = self.obs_wrist_clean(est_blk)
            if not wrist_ok:
                # wrist camera black/missing -> do NOT descend; lift slightly and wait for recovery
                self.health_events.append(dict(event="wrist_fault_detected_hold", t=round(self.sim_t_rel(), 3)))
                self._move_w([est_blk[0], est_blk[1], 0.24], grip_open=1.0)
                if not self._wait_for_sensor_health("wrist", max_wait_s=4.0):
                    self.safe_halt = True
                    self.health_events.append(dict(event="safe_halt_wrist_timeout", t=round(self.sim_t_rel(), 3)))
                    break
                w, _ = self.obs_wrist_clean(est_blk)
            if w is not None:
                est_blk = w
                self._move_w([est_blk[0], est_blk[1], B.HOVER_Z], grip_open=1.0)
                w2b, ok2b = self.obs_wrist_clean(est_blk)
                if w2b is not None:
                    est_blk = w2b
            # descend and grasp
            self._move_w([est_blk[0], est_blk[1], B.GRASP_Z + 0.04], grip_open=1.0)
            self._move_w([est_blk[0], est_blk[1], B.GRASP_Z], grip_open=1.0)
            self.ik.set_gripper("L", 0.0)
            self.tick_sim(22, substeps=20)
            self._move_w([est_blk[0], est_blk[1], 0.24])
            jaw_q = float(self.d.qpos[self.env.sL7])
            # 4) proprioceptive grasp/slip check (jaw aperture)
            held = jaw_q > 0.008
            self.health_events.append(dict(event="lift_grip_check", held=bool(held), jaw_q=round(jaw_q, 4),
                                           t=round(self.sim_t_rel(), 3)))
            if not held:
                # block slipped or missed: re-localize from fresh topcam (or wrist hover ring)
                eb2, bas2, top_ok2 = self.obs_top_clean()
                if top_ok2 and eb2 is not None:
                    est_blk = eb2
                else:
                    # wrist hover local search around previous est_blk
                    found_w = None
                    for ox, oy in ((0.0, 0.0), (0.05, 0), (0, -0.05), (-0.05, 0), (0, 0.05)):
                        cand = est_blk + np.array([ox, oy])
                        self._move_w([cand[0], cand[1], B.HOVER_Z], grip_open=1.0)
                        w2, ok2 = self.obs_wrist_clean(cand)
                        if w2 is not None:
                            found_w = w2; break
                    if found_w is not None:
                        est_blk = found_w
                self.ik.set_gripper("L", 1.0)
                self.health_events.append(dict(event="relocalize_after_slip", est=[round(float(est_blk[0]), 3), round(float(est_blk[1]), 3)]))
                continue

            # 3) pre-drop basket re-observation from high hover via topcam (basket shift detector)
            dst = bas.copy()
            self._move_w([bas[0], bas[1], 0.28], grip_open=None)
            eb3, bas3, top_ok3 = self.obs_top_clean()
            if top_ok3 and bas3 is not None:
                if float(np.linalg.norm(bas3 - bas)) > 0.015:
                    self.health_events.append(dict(event="basket_moved_relocalized",
                                                   old_xy=[round(float(bas[0]), 3), round(float(bas[1]), 3)],
                                                   new_xy=[round(float(bas3[0]), 3), round(float(bas3[1]), 3)]))
                dst = bas3
            self._move_w([dst[0], dst[1], 0.22], grip_open=None)
            self._move_w([dst[0], dst[1], 0.135], grip_open=None)
            self.ik.set_gripper("L", 1.0)
            self.tick_sim(18, substeps=20)
            self._move_w([dst[0], dst[1], 0.20], grip_open=1.0)
            grasped = True
            break
        if not self.safe_halt:
            self._move_w([-0.20, 0.01, 0.20], grip_open=1.0)


def run_one(args):
    fault, strategy, seed = args
    global _SM, _SK
    if "_SM" not in globals():
        globals()["_SM"] = B.SceneManager(S.XML_DERIVED)
        globals()["_SK"] = FaultSkill(globals()["_SM"])
    sm = globals()["_SM"]; skill = globals()["_SK"]
    base = B.raw_candidate(seed)
    cfg = B.build_cfg("L1_cam_calib", seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.fault_mode = fault
    skill.begin_trial(cfg)
    # reset initial ready pose cleanly (L1 reset already places arm at ready pose)
    t0w = time.time()
    if strategy == "OpenLoop":
        skill.run_openloop_like()
    elif strategy == "StockClosedLoop":
        skill.run_stock_closed()
    elif strategy == "FaultTolerantStack":
        skill.run_fault_tolerant()
    else:
        raise ValueError(strategy)
    # settle 10 ticks then score
    for _ in range(10):
        skill.tick_sim(1, substeps=15)
    ok = bool(skill._score_phys("PLACE_IN", None))
    # safety: basket not knocked over, block still on table/basket (z > -0.05) and no severe obstacle contact
    coll_steps = skill._active_coll["steps"]
    fmax = skill._active_coll["force_max"]
    return dict(fault=fault, strategy=strategy, seed=seed, success=ok,
                safe_halt=bool(skill.safe_halt),
                recovered_or_success=bool(ok or skill.safe_halt),
                n_health_events=len(skill.health_events),
                n_relocalize=sum(1 for e in skill.health_events if e["event"] in ("relocalize_after_slip", "basket_moved_relocalized")),
                coll_steps=int(coll_steps), force_max=round(float(fmax), 2),
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3),
                wall_s=round(time.time() - t0w, 3))


def summarize(sub):
    n = len(sub)
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)), sr=round(sum(r["success"] for r in sub) / n, 4),
                safe_halt_rate=round(sum(1 for r in sub if r["safe_halt"]) / n, 4),
                success_or_safe_halt=round(sum(1 for r in sub if r["success"] or r["safe_halt"]) / n, 4),
                relocalize_mean=round(float(np.mean([r["n_relocalize"] for r in sub])), 3),
                sim_time_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub])), 3))


def main():
    import sys as _sys
    from scipy.stats import binomtest
    faults = ["no_fault", "topcam_blackout", "wrist_blackout", "basket_shift", "block_slip"]
    strategies = ["OpenLoop", "StockClosedLoop", "FaultTolerantStack"]
    seeds = [300001 + i for i in range(30)]
    jobs = [(f, st, s) for f in faults for st in strategies for s in seeds]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(run_one, jobs, chunksize=3)):
            res.append(r)
            if (i + 1) % 30 == 0:
                print(f"done {i+1}/{len(jobs)} elapsed={time.time()-t0:.0f}s {r['fault']} {r['strategy']} ok={r['success']}", flush=True)
                json.dump({"partial": True, "results": res}, open("/data/tangzh/n2_fault_results.json", "w"))
    summary = {}
    for f in faults:
        summary[f] = {}
        for st in strategies:
            summary[f][st] = summarize([r for r in res if r["fault"] == f and r["strategy"] == st])
        print("SUMMARY", f, json.dumps(summary[f]), flush=True)
    mcn = {}
    for f in faults:
        for pair_name, sa, sb in [("FT_vs_Stock", "FaultTolerantStack", "StockClosedLoop"),
                                  ("FT_vs_OpenLoop", "FaultTolerantStack", "OpenLoop")]:
            ra = {r["seed"]: r for r in res if r["fault"] == f and r["strategy"] == sa}
            rb = {r["seed"]: r for r in res if r["fault"] == f and r["strategy"] == sb}
            b = sum(1 for s in seeds if ra[s]["success"] and not rb[s]["success"])
            c = sum(1 for s in seeds if not ra[s]["success"] and rb[s]["success"])
            mcn[f"{f}|{pair_name}"] = dict(a_only=b, b_only=c,
                                          p=1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue))
    json.dump({"summary": summary, "mcnemar": mcn, "results": res, "partial": False},
              open("/data/tangzh/n2_fault_results.json", "w"), indent=2)
    print("N2 DONE wall_s=", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
