# -*- coding: utf-8 -*-
"""Closed-loop eye-in-hand visual-servo IK pick-and-place skill (rule-engine low-level executor)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, math, time
import numpy as np
import mujoco

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scripts")
import perception_p1c as perc
from ik_controller import DualPiperIK
from local_policy_env import LocalPiperEnv, Q_HOME_R, GRIP_MAX

XML_W = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"


class IKServoSkill:
    def __init__(self, xml_path=XML_W, env=None, top_renderer=None):
        self.env = env if env is not None else LocalPiperEnv(xml_path, perception_mode="gt")
        self.m = self.env.m
        self.d = self.env.datas[0]
        self.ik = DualPiperIK(self.m, self.d)
        self.r_top = top_renderer if top_renderer is not None else mujoco.Renderer(self.m, width=640, height=480)
        self.r_wrist = mujoco.Renderer(self.m, width=640, height=480)
        self.topcam_id = self.m.camera("topcam").id
        self.wrist_id = self.m.camera("L_wristcam").id
        self.fovy_t = float(self.m.cam_fovy[self.topcam_id])
        self.fovy_w = float(self.m.cam_fovy[self.wrist_id])
        self.global_bias = np.zeros(2)
        self.topcam_glare = False
        self.topcam_noise = 0.0
        self.max_pick_retries = 2

    def _add_glare(self, im):
        out = im.copy()
        h, w = out.shape[:2]
        # place glare near actual topcam projection of target region (nuisance lighting patches)
        for (dx, dy, ww, hh) in [(-25, -18, 60, 45), (18, 15, 72, 52)]:
            u0, v0 = 320 + dx, 240 + dy
            x0 = int(np.clip(u0, 0, w-10)); y0 = int(np.clip(v0, 0, h-10))
            out[y0:min(y1 := min(y0+hh, h), h), x0:min(x0+ww, w)] = (236, 228, 200)
        return out

    def obs_top(self):
        self.r_top.update_scene(self.d, camera=self.topcam_id)
        im = self.r_top.render()
        if self.topcam_glare:
            # render glare near block's topcam pixel region so it genuinely occludes topcam view
            # use rough nominal pixel region (like P1C disturbance patches) - shift with last est block
            u = int(np.clip(getattr(self, "_last_uv", (200, 240))[0], 40, 600))
            v = int(np.clip(getattr(self, "_last_uv", (200, 240))[1], 40, 440))
            im = self._add_glare_near(im, (u, v))
        if self.topcam_noise > 0:
            rng = np.random.default_rng(1234)
            im = np.clip(im.astype(np.float32) + rng.normal(0, self.topcam_noise, im.shape), 0, 255).astype(np.uint8)
        td = perc.detect_topcam(im)
        est_blk = None; est_bas = None
        if td.get("yellow"):
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id], self.d.cam_xmat[self.topcam_id].reshape(3,3),
                                     self.fovy_t, td["yellow"]["u"], td["yellow"]["v"], perc.Z_TOP["yellow"])
            est_blk = np.array([p[0] + self.global_bias[0], p[1] + self.global_bias[1]])
            self._last_uv = (td["yellow"]["u"], td["yellow"]["v"])
        if td.get("basket"):
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id], self.d.cam_xmat[self.topcam_id].reshape(3,3),
                                     self.fovy_t, td["basket"]["u"], td["basket"]["v"], 0.005)
            est_bas = np.array([p[0] + self.global_bias[0], p[1] + self.global_bias[1]])
        return est_blk, est_bas

    def _add_glare_near(self, im, uv):
        out = im.copy()
        h, w = out.shape[:2]
        for (dx, dy, ww, hh) in [(-20, -14, 46, 34), (14, 10, 50, 38)]:
            x0 = int(np.clip(uv[0] + dx - ww/2, 0, w-10)); y0 = int(np.clip(uv[1] + dy - hh/2, 0, h-10))
            out[y0:min(y0+hh, h), x0:min(x0+ww, w)] = (236, 228, 200)
        return out

    def obs_wrist_block(self, prior_xy, min_area=900):
        self.r_wrist.update_scene(self.d, camera=self.wrist_id)
        im = self.r_wrist.render()
        wd = perc.detect_wrist(im, "yellow", self.d.cam_xpos[self.wrist_id],
                               self.d.cam_xmat[self.wrist_id].reshape(3, 3), self.fovy_w,
                               prior_xy, denoise=True, roi_half=220, min_area=min_area)
        if wd["found"]:
            x0, y0, x1, y1 = wd["bbox"]
            if x0 > 6 and y0 > 6 and x1 < 633 and y1 < 473:
                return np.array(wd["world"]), wd["area"]
        return None, 0

    def wrist_search(self, cur_est, jaw_deg):
        # try current position, then two rings of 8 offsets (r=4cm, 8cm) like E3 local recovery search
        offsets = [(0.0, 0.0)]
        for rad in (0.04, 0.08):
            for k in range(8):
                ang = math.radians(45 * k)
                offsets.append((rad * math.cos(ang), rad * math.sin(ang)))
        hover_z = 0.15
        for ox, oy in offsets:
            if ox != 0.0 or oy != 0.0:
                self._ik_move([cur_est[0] + ox, cur_est[1] + oy, hover_z], jaw_deg, grip_open=1.0, substeps=12)
            wpos, area = self.obs_wrist_block(cur_est)
            if wpos is not None:
                return wpos
        return None

    def reset_scene(self, params):
        self.env.reset(*params)
        self.d = self.env.datas[0]
        self.ik.d = self.d
        # sync ctrl of R arm as in LocalPiperEnv.reset (already done by env.reset)
        for i in range(6):
            self.ik.qadr["L"]  # ensure exists
        return True

    def _ik_move(self, pos, jaw_deg=0.0, grip_open=None, substeps=15):
        # local branch-stable DLS IK seeded from current joint state (same solver family as policy env)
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
            for _ in range(substeps):
                mujoco.mj_step(self.m, self.d)
        for _ in range(6 * substeps):
            mujoco.mj_step(self.m, self.d)
        err = float(np.linalg.norm(np.array(pos) - self.d.site_xpos[self.env.tcp]))
        return err

    def _score_phys(self, mode, target_xy):
        blk = self.d.xpos[self.env.b_blk].copy()
        bas = self.d.xpos[self.env.b_bas].copy()
        bvel = float(np.linalg.norm(self.d.cvel[self.env.b_blk][3:6]))
        up = self.d.xmat[self.env.b_bas][8] > 0.9
        in_basket = abs(blk[0]-bas[0]) < 0.135 and abs(blk[1]-bas[1]) < 0.155 and 0.0 < blk[2] < 0.085 and up and bvel < 0.2
        if mode == "PLACE_IN":
            return bool(in_basket)
        return bool(np.linalg.norm(blk[:2] - np.asarray(target_xy)) < 0.03 and 0.012 < blk[2] < 0.04 and bvel < 0.2)

    def _ik_openloop(self, est_blk, dst, mode, jaw_deg=0.0):
        # single-shot open-loop execution from topcam estimate: no wrist re-observation
        grasp_z = 0.048
        self._ik_move([est_blk[0], est_blk[1], 0.18], jaw_deg, grip_open=1.0)
        self._ik_move([est_blk[0], est_blk[1], grasp_z], jaw_deg, grip_open=1.0)
        self.ik.set_gripper("L", 0.0)
        self.ik.step_ticks(25, substeps=20)
        self._ik_move([est_blk[0], est_blk[1], 0.20], jaw_deg)
        drop_z = 0.135 if mode == "PLACE_IN" else 0.065
        self._ik_move([dst[0], dst[1], 0.20], jaw_deg)
        self._ik_move([dst[0], dst[1], drop_z], jaw_deg)
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self._ik_move([-0.20, 0.01, 0.18], 0.0, grip_open=1.0)
        self.ik.step_ticks(20, substeps=20)

    def execute(self, mode="PLACE_IN", target_xy=None, jaw_deg=0.0, open_loop=False):
        t_start = float(self.d.time)
        t0_wall = time.time()
        est_blk, est_bas = self.obs_top()
        if est_bas is None:
            est_bas = np.array([0.07, 0.01]) + self.global_bias
        if est_blk is None:
            est_blk = np.array([-0.20, 0.0]) + self.global_bias
        if open_loop:
            dst = est_bas if mode == "PLACE_IN" else np.asarray(target_xy, dtype=float)
            self._ik_openloop(est_blk, dst, mode, jaw_deg)
            return {
                "success": self._score_phys(mode, target_xy),
                "n_retries": 0,
                "sim_time_s": round(float(self.d.time) - t_start, 3),
                "wall_time_s": round(time.time() - t0_wall, 3),
            }
        # place into fresh basket estimate when in fallback after policy disturbed basket
        hover_z = 0.15
        placed_ok = False
        n_retries = 0
        grasped = False
        for attempt in range(self.max_pick_retries + 1):
            cur_est = est_blk.copy()
            wpos = self.wrist_search(cur_est, jaw_deg)
            if wpos is not None:
                est_blk = wpos
                cur_est = est_blk.copy()
                self._ik_move([est_blk[0], est_blk[1], 0.15], jaw_deg, grip_open=1.0)
                wpos2, _ = self.obs_wrist_block(cur_est)
                if wpos2 is not None:
                    est_blk = wpos2
            grasp_z = 0.048
            self._ik_move([est_blk[0], est_blk[1], grasp_z + 0.05], jaw_deg, grip_open=1.0)
            self._ik_move([est_blk[0], est_blk[1], grasp_z], jaw_deg, grip_open=1.0)
            self.ik.set_gripper("L", 0.0)
            self.ik.step_ticks(25, substeps=20)
            self._ik_move([est_blk[0], est_blk[1], 0.19], jaw_deg)
            jaw_q_lift = float(self.d.qpos[self.env.sL7])
            grasped = (jaw_q_lift > 0.008)
            if grasped:
                if mode == "PLACE_IN":
                    dst = est_bas
                    self._ik_move([dst[0], dst[1], 0.22], jaw_deg)
                    drop_z = 0.135
                else:
                    dst = np.asarray(target_xy, dtype=float)
                    self._ik_move([dst[0], dst[1], 0.20], jaw_deg)
                    drop_z = 0.065
                self._ik_move([dst[0], dst[1], drop_z], jaw_deg)
                self.ik.set_gripper("L", 1.0)
                self.ik.step_ticks(18, substeps=20)
                self._ik_move([dst[0], dst[1], 0.20], jaw_deg)
                placed_ok = True
                break
            else:
                n_retries += 1
                self.ik.set_gripper("L", 1.0)
                self._ik_move([est_blk[0], est_blk[1], hover_z], jaw_deg, grip_open=1.0)
        self._ik_move([-0.20, 0.01, 0.18], 0.0, grip_open=1.0)
        self.ik.step_ticks(20, substeps=20)
        sim_time = float(self.d.time) - t_start
        return {
            "success": self._score_phys(mode, target_xy),
            "grasped_proprio": bool(grasped) if placed_ok else False,
            "n_retries": n_retries,
            "sim_time_s": round(sim_time, 3),
            "wall_time_s": round(time.time() - t0_wall, 3),
        }


if __name__ == "__main__":
    from eval_vision_sets import bounds_at, sample_from_bounds
    skill = IKServoSkill()
    for cond, bias, glare, noise in [("clean", (0,0), False, 0.0), ("bias2cm_glare", (0.02,-0.015), True, 8.0)]:
        r = np.random.default_rng(777)
        b = bounds_at(1.0)
        oks = 0; times = []; sims = []; rets = 0
        N = 20
        for i in range(N):
            params = sample_from_bounds(r, b)
            skill.global_bias = np.array(bias, dtype=float)
            skill.topcam_glare = glare; skill.topcam_noise = noise
            skill.reset_scene(params)
            res = skill.execute("PLACE_IN")
            oks += int(res["success"]); times.append(res["wall_time_s"]); sims.append(res["sim_time_s"]); rets += res["n_retries"]
        print(f"{cond}: {oks}/{N} ({100*oks/N:.1f}%), avg sim_time={np.mean(sims):.2f}s, avg wall={np.mean(times):.2f}s, retries={rets}", flush=True)
