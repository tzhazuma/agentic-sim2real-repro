# -*- coding: utf-8 -*-
"""Generalized vision-driven neural pick-and-place skill (object-color agnostic policy, works for any tracked block color)."""
import sys, math
import numpy as np
import mujoco

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from vision_policy_runner import VisionPolicyRunner
import perception_p1c as perc

class GeneralSkillRunner(VisionPolicyRunner):
    def __init__(self, xml_wrist_cam_path, block_kind="yellow", block_body_name="yellow_blocl"):
        super().__init__(xml_wrist_cam_path)
        self.block_kind = block_kind  # "yellow" or "orange"
        # patch b_blk in env to chosen body name
        self.set_block_body(block_body_name)

    def set_block_body(self, name):
        m = self.env.m
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        self.env.b_blk = bid
        self.env.blk_q = m.jnt_qposadr[m.body_jntadr[bid]]
        self.env.blk_d = m.jnt_dofadr[m.body_jntadr[bid]]

    def _top_obs_init(self):
        # wrist camera observation of target block (kind-specific)
        m, d = self.env.m, self.env.datas[0]
        wim = self.perc.wrist_im(d)
        wcam_pos = d.cam_xpos[self.perc.wrist_id]
        wcam_R = d.cam_xmat[self.perc.wrist_id].reshape(3, 3)
        bd = self.perc.detect_block_wrist(wim, wcam_pos, wcam_R, self.block_kind)
        if bd is not None and self.use_wrist_block:
            self.est_blk = bd["world"].copy(); self.est_blk[2] = 0.026
        # basket from topcam (white basket large gray blob; basket unaffected by glare patches)
        tim = self.perc.top_im(d).copy()
        if self.topcam_glare:
            # glare near the target block's nominal pixel position (project actual block top or nominal hint)
            u0 = int(np.clip(320 + (self.block_init_hint[0] - 0.0) / 1.0, 20, 600))
            # compute exact projection of hint xy at z=0.05 to place glare near target
            fy = 240.0 / math.tan(math.radians(self.perc.fovy_t)/2.0)
            cid = self.perc.top_id
            q = m.cam_quat[cid]
            w, x, y, z = q
            cam_R = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
            pc = cam_R.T @ (np.array([self.block_init_hint[0], self.block_init_hint[1], 0.05]) - d.cam_xpos[cid])
            uu = 320 + fy*pc[0]/(-pc[2]); vv = 240 - fy*(-0)/(-pc[2]) if False else 240 - fy*pc[1]/(-pc[2])
            tim = self._add_glare(tim, (uu, vv))
        if self.topcam_noise > 0:
            rng = np.random.default_rng(self._step_count + 777)
            tim = np.clip(tim.astype(np.float32) + rng.normal(0, self.topcam_noise, tim.shape), 0, 255).astype(np.uint8)
        td = perc.detect_topcam(tim)
        cid = self.perc.top_id
        if td.get("basket"):
            bp = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3,3), self.perc.fovy_t, td["basket"]["u"], td["basket"]["v"], 0.005)
            self.est_bas = bp[:2] + self.global_bias
        # fallback block if wrist missed at ready pose: use topcam detection for this kind + global_bias (only topcam suffers global_bias)
        if bd is None and self.use_wrist_block:
            key = "yellow" if self.block_kind == "yellow" else "orange"
            if td.get(key):
                ztop = perc.Z_TOP[key]
                bp_y = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3,3), self.perc.fovy_t, td[key]["u"], td[key]["v"], ztop)
                self.est_blk = np.array([bp_y[0] + self.global_bias[0], bp_y[1] + self.global_bias[1], 0.026])
            else:
                self.est_blk = np.array([self.block_init_hint[0], self.block_init_hint[1], 0.026])

    def _current_obs(self):
        m, d = self.env.m, self.env.datas[0]
        do_wrist = (self._step_count % 2 == 0) or (self._step_count <= 2)
        tcp_now = d.site_xpos[self.env.tcp].copy()

        if self.held_rel is not None:
            if self.env.grip_cmd < 0.5:
                self.est_blk = tcp_now + self.held_rel
            else:
                self.est_blk[2] = 0.026
                self.held_rel = None

        if do_wrist:
            wim = self.perc.wrist_im(d)
            wcam_pos = d.cam_xpos[self.perc.wrist_id]
            wcam_R = d.cam_xmat[self.perc.wrist_id].reshape(3, 3)
        else:
            wim = None

        if self.held_rel is None and self.use_wrist_block and do_wrist and tcp_now[2] > 0.085 and wim is not None:
            self.perc.cur_z_plane = 0.054 if self.block_kind == "orange" else 0.0514
            bd = self.perc.detect_block_wrist(wim, wcam_pos, wcam_R, self.block_kind)
            if bd is not None and np.linalg.norm(bd["world"][:2] - self.est_blk[:2]) < 0.12:
                self.est_blk = bd["world"].copy()
                self.est_blk[2] = 0.0275 if self.block_kind == "orange" else 0.026

        # ALSO refresh basket from wrist camera when visible (removes topcam global bias effect on basket)
        if self.use_wrist_basket and do_wrist and wim is not None and tcp_now[2] > 0.09:
            bsd = self.perc.detect_basket_wrist(wim, wcam_pos, wcam_R)
            if bsd is not None and np.linalg.norm(bsd[:2] - self.est_bas) < 0.22:
                self.est_bas = 0.5*self.est_bas + 0.5*bsd[:2]

        if self.held_rel is None and self.env.grip_cmd < 0.3:
            self.close_ticks = getattr(self, "close_ticks", 0) + 1
            if self.close_ticks >= 8 and float(np.linalg.norm((self.est_blk - tcp_now)[:2])) < 0.03 and tcp_now[2] < 0.08:
                rel = self.est_blk - tcp_now
                rel[2] = 0.027 - float(tcp_now[2])
                self.held_rel = rel
        else:
            self.close_ticks = 0

        # override o[24] block yaw from perceived yaw when not held (use env.obs then replace block z/yaw already handled in env.obs via est_blk & ground yaw?
        # env.obs uses ground-truth byaw -> replace o[24] with perceived yaw when not held for strict vision purity):
        o = self.env.obs()
        # square block has 90-deg symmetry; wrap perceived orientation into [-45, 45] deg matching policy training range
        yaw_deg = math.degrees(self.est_yaw)
        yaw_wrapped = ((yaw_deg + 45.0) % 90.0) - 45.0
        o[24] = 0.0 if self.held_rel is not None else math.radians(yaw_wrapped)
        return o
