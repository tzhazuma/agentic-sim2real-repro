# -*- coding: utf-8 -*-
"""Unified hierarchical stack: DSL planner output -> rule engine -> {neural policy skill | closed-loop IK visual servo} with vision-based monitor and fallback.

Strict separation:
- Controller / policy / monitor NEVER read ground-truth object positions (block pos, basket pos, block yaw come from rendered images + encoder FK).
- Ground-truth physical positions are used ONLY by the offline evaluator functions (`score_phys_offline`, `phys_at_step`) to score outcomes.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, math
import numpy as np
import mujoco

BRIDGE = r"C:\Users\tzh03\piper_hier_bridge"
sys.path.insert(0, BRIDGE)
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scripts")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148VLM蒸馏\scripts")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\scripts")

import perception_p1c as perc
import dsl_parser as P
from vision_policy_runner import VisionPolicyRunner
from ik_servo_skill import IKServoSkill
from nets import numpy_actor_det

XML_W = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"


def resolve_intended_goal(row):
    """Offline evaluator's intended physical goal from teacher DSL (never given to controller)."""
    pr = P.parse_dsl(row["teacher_dsl"])
    mode = row["mode"]
    if mode == "PLACE_IN":
        return {"mode": "PLACE_IN", "target_xy": None}
    t = pr["steps"][1][3]
    tx_cm, ty_cm, _ = P.resolve_target_xy_cm("L", "yellow_block", t, {})
    return {"mode": "PLACE_AT", "target_xy": [tx_cm / 100.0, ty_cm / 100.0]}


def score_phys_offline(ik, mode, target_xy):
    return ik._score_phys(mode, target_xy)


class HybridStack:
    def __init__(self):
        self.vp = VisionPolicyRunner(XML_W)
        self.vp.env.perception_mode = "custom"
        self.ik = IKServoSkill(XML_W, env=self.vp.env, top_renderer=self.vp.perc.renderer_top)
        self._top_cam = self.vp.perc.top_id

    def set_disturbance(self, bias=(0.0, 0.0), glare=False, noise=0.0):
        b = np.array(bias, dtype=float)
        self.vp.global_bias = b; self.vp.topcam_glare = glare; self.vp.topcam_noise = noise
        self.ik.global_bias = b; self.ik.topcam_glare = glare; self.ik.topcam_noise = noise

    def rule_decode(self, dsl_text, ik_est_bas):
        """Rule engine parses predicted DSL and resolves target using perception (never GT positions)."""
        res = P.parse_dsl(dsl_text)
        used_lenient = False
        if not res["ok"]:
            lr = P.lenient_extract(dsl_text)
            if lr is not None:
                res = lr; used_lenient = True
        if not res["ok"]:
            return {"valid": False, "error": res.get("error"), "lenient": used_lenient}
        steps = res["steps"]
        pick = steps[0]
        place = steps[1]
        arm, obj = pick[1], pick[2]
        if place[0] == "PLACE_IN":
            cont = place[2]
            exec_mode = "PLACE_IN"
            if cont == "white_basket":
                goal_xy = np.asarray(ik_est_bas, dtype=float).copy()
            else:
                cx, cy = P.CONTAINER_POS_CM.get(cont, (7.08, 1.04))
                goal_xy = np.array([cx / 100.0, cy / 100.0])
        else:
            exec_mode = "PLACE_AT"
            try:
                init_cm = {obj: [0.0, 0.0]} if obj != "yellow_block" else {}
                tx_cm, ty_cm, _ = P.resolve_target_xy_cm(arm, obj, place[3], init_cm)
            except Exception as e:
                return {"valid": False, "error": str(e), "lenient": used_lenient}
            goal_xy = np.array([tx_cm / 100.0, ty_cm / 100.0])
        return {"valid": True, "exec_mode": exec_mode, "goal_xy": goal_xy.tolist(),
                "arm": arm, "obj": obj, "n_steps_dsl": len(steps), "lenient": used_lenient}

    def _vision_monitor(self, mode_for_check, goal_xy_decoded):
        """Vision-only verification after parking arm at q_ready so topcam view is unoccluded."""
        vp = self.vp
        self.ik.obs_top()  # parks nothing, renders; arm parked by caller before calling
        im = self.vp.perc.top_im(self.vp.env.datas[0])
        if vp.topcam_glare:
            im = self.ik._add_glare(im)
        td = perc.detect_topcam(im, denoise=False)
        cid = vp.perc.top_id
        d = vp.env.datas[0]
        if not td.get("yellow"):
            return False, {"found_blk": False, "found_bas": bool(td.get("basket"))}
        bp = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), vp.perc.fovy_t,
                                  td["yellow"]["u"], td["yellow"]["v"], 0.0514)
        if mode_for_check == "PLACE_IN":
            if not td.get("basket"):
                return False, {"found_blk": True, "found_bas": False}
            basp = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), vp.perc.fovy_t,
                                        td["basket"]["u"], td["basket"]["v"], 0.005)
            ok = bool(abs(bp[0] - basp[0]) < 0.125 and abs(bp[1] - basp[1]) < 0.145)
            return ok, {"found_blk": True, "found_bas": True, "rel_mm": round(float(np.linalg.norm(bp[:2] - basp[:2])) * 1000, 1)}
        else:
            est_b = np.array([bp[0] + vp.global_bias[0], bp[1] + vp.global_bias[1]])
            ok = bool(np.linalg.norm(est_b - np.asarray(goal_xy_decoded)) < 0.03)
            return ok, {"found_blk": True, "dist_to_goal_mm": round(float(np.linalg.norm(est_b - np.asarray(goal_xy_decoded))) * 1000, 1)}

    def _park_for_obs(self):
        d = self.vp.env.datas[0]; m = self.vp.env.m
        q_start = np.array([d.qpos[a] for a in self.vp.env.qL])
        q_goal = self.vp.env.q_ready
        for k in range(1, 11):
            a = k / 10.0
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                d.ctrl[self.vp.env.aL[i]] = qk[i]
            d.ctrl[self.vp.env.aL[6]] = 0.035; d.ctrl[self.vp.env.aL[7]] = -0.035
            for _ in range(40):
                mujoco.mj_step(m, d)
        self.vp.held_rel = None
        self.vp.grip_cmd_override = None

    def run_policy_skill(self, params, goal_xy_decoded, exec_mode, intended_goal, w, max_steps=100):
        vp = self.vp
        t0_wall = time.time()
        vp.use_wrist_basket = (exec_mode == "PLACE_IN")
        o = vp.reset(params)
        if exec_mode == "PLACE_AT":
            vp.est_bas[:] = np.asarray(goal_xy_decoded)
            o = vp._current_obs()
        t_sim0 = float(vp.env.datas[0].time)
        infer_ms = []
        first_phys_step = None
        n_steps_run = 0
        for t in range(max_steps):
            ti = time.perf_counter()
            a = numpy_actor_det(w, o[None])[0]
            infer_ms.append((time.perf_counter() - ti) * 1000.0)
            o, r, done, info = vp.step(a)  # ignore GT done for termination (fixed horizon policy rollout)
            n_steps_run = t + 1
            # offline tracking of physical task completion (evaluator only)
            if first_phys_step is None and vp.env.grip_cmd > 0.5 and score_phys_offline(self.ik, intended_goal["mode"], intended_goal["target_xy"]):
                first_phys_step = t + 1
        # park to observe visually (part of controller loop: vision verification)
        self._park_for_obs()
        vis_ok, vis_dbg = self._vision_monitor(exec_mode, goal_xy_decoded)
        phys_after = score_phys_offline(self.ik, intended_goal["mode"], intended_goal["target_xy"])
        sim_time = float(vp.env.datas[0].time) - t_sim0
        return {
            "phys_after_policy": bool(phys_after),
            "vis_ok": bool(vis_ok), "vis_dbg": vis_dbg,
            "sim_time_policy_s": round(sim_time, 3),
            "first_phys_step": first_phys_step,
            "infer_ms_mean": round(float(np.mean(infer_ms)), 3),
            "wall_time_policy_s": round(time.time() - t0_wall, 3),
        }

    def run_ik_skill(self, params=None, goal_xy_decoded=None, exec_mode="PLACE_IN", intended_goal=None, open_loop=False, reset=True):
        ik = self.ik
        if reset and params is not None:
            ik.reset_scene(params)
            # sync IK internal state
            ik.d = self.vp.env.datas[0]; ik.ik.d = ik.d
        t0 = float(ik.d.time)
        r = ik.execute(mode=exec_mode, target_xy=goal_xy_decoded, open_loop=open_loop)
        r["sim_time_s"] = round(float(ik.d.time) - t0, 3)
        r["success"] = score_phys_offline(ik, intended_goal["mode"], intended_goal["target_xy"])
        # run vision monitor at end (arm already returned to home by ik.execute)
        vis_ok, vis_dbg = self._vision_monitor(exec_mode, goal_xy_decoded)
        r["vis_ok_final"] = bool(vis_ok)
        return r
