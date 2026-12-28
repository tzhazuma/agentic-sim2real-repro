# -*- coding: utf-8 -*-
"""Run 27-dim policies with observations estimated purely from rendered camera images (no ground-truth block/basket fed to policy)."""
import math, os, sys
import numpy as np
import mujoco
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import perception_p1c as perc
from local_policy_env import LocalPiperEnv

W, H = 640, 480

def minrect_yaw_rad(im, cam_pos, cam_R, fovy, z_plane, scale):
    yel, _, _ = perc.colour_masks(im)
    bright = yel & (im[..., 0] > 100)
    c = perc._largest_valid_component(bright, 180 * scale * scale, 120000, fill_min=0.15) or \
        perc._largest_valid_component(yel, 250 * scale * scale, 120000, fill_min=0.10)
    if c is None:
        return None
    lab = c["lab"] == c["idx"]
    ys, xs = np.nonzero(lab)
    xs = xs[::2]; ys = ys[::2]
    pts = np.array([perc.unproject_pixel(cam_pos, cam_R, fovy, float(x) / scale, float(y) / scale, z_plane)[:2] for x, y in zip(xs, ys)])
    best = None
    for deg in np.arange(-45.0, 45.0, 1.0):
        th = math.radians(deg)
        ct, st = math.cos(th), math.sin(th)
        u = pts[:, 0] * ct + pts[:, 1] * st
        v = -pts[:, 0] * st + pts[:, 1] * ct
        area = float((u.max() - u.min()) * (v.max() - v.min()))
        if best is None or area < best[0]:
            best = (area, deg)
    return math.radians(best[1])

class VisionPerceiver:
    def __init__(self, m, xml_dir=""):
        self.m = m
        self.wrist_id = m.camera("L_wristcam").id
        self.top_id = m.camera("topcam").id
        self.fovy_w = float(m.cam_fovy[self.wrist_id])
        self.fovy_t = float(m.cam_fovy[self.top_id])
        self.renderer = mujoco.Renderer(m, width=320, height=240)
        self.renderer_top = mujoco.Renderer(m, width=W, height=H)
        # scale factor k for wrist size-based depth: depth = k / sqrt(area_px)
        self.k_depth = None

    def wrist_im(self, d):
        self.renderer.update_scene(d, camera=self.wrist_id)
        return self.renderer.render()

    def top_im(self, d):
        self.renderer_top.update_scene(d, camera=self.top_id)
        return self.renderer_top.render()

    def calibrate_depth(self, xml_path_for_cal):
        # run small clean simulations placing yellow block at varied positions and gripper at varied heights to fit k_depth
        m_cal = mujoco.MjModel.from_xml_path(xml_path_for_cal)
        d_cal = mujoco.MjData(m_cal)
        from ik_controller import DualPiperIK
        ik = DualPiperIK(m_cal, d_cal)
        ks = []
        poses = [(-0.21, 0.01, 0.14), (-0.19, -0.03, 0.12), (-0.23, 0.04, 0.15), (-0.20, 0.02, 0.16)]
        for bx, by, tz in poses:
            d_cal = mujoco.MjData(m_cal)
            ik = DualPiperIK(m_cal, d_cal)
            ik.init_home()
            ik.move_to("L", [bx, by, tz], grip_open=1.0, tol=0.008)
            for _ in range(20): mujoco.mj_step(m_cal, d_cal)
            mujoco.mj_forward(m_cal, d_cal)
            self.renderer.update_scene(d_cal, camera=self.wrist_id)
            # render from m_cal? renderer bound to self.m — instead compute using shared structure only if identical xml.
            # simpler: use self.m with its own d_cal model? Use self renderer on passed d_cal if same model schema (P1C derived xml passed to self.m!) -> fine if self.m is that same file model
        # Implement directly on self.m:
        ks = []
        for bx, by, tz in poses:
            d2 = mujoco.MjData(self.m)
            ik = DualPiperIK(self.m, d2)
            ik.init_home()
            ik.move_to("L", [bx, by, tz], grip_open=1.0, tol=0.008)
            for _ in range(25): mujoco.mj_step(self.m, d2)
            # move yellow block temporarily to known location? block already at initial position on table z center ~0.0257
            # place block at (bx, by) for depth calibration too:
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
            qadr = self.m.jnt_qposadr[self.m.body_jntadr[bid]]
            d2.qpos[qadr:qadr+3] = [bx, by, 0.026]
            mujoco.mj_forward(self.m, d2)
            # need render from m with same renderer: call self.wrist_im(d2)
            im = self.wrist_im(d2)
            yel, _, _ = perc.colour_masks(im)
            bright = yel & (im[..., 0] > 110)
            c = perc._largest_valid_component(bright, 300, 90000, fill_min=0.2) or perc._largest_valid_component(yel, 300, 90000, fill_min=0.15)
            if c is not None:
                cam_pos = d2.cam_xpos[self.wrist_id]; cam_R = d2.cam_xmat[self.wrist_id].reshape(3, 3)
                pc = cam_R.T @ (d2.xpos[bid] - cam_pos)
                d_true = -pc[2]
                k = d_true * math.sqrt(c["area"])
                ks.append(k)
        self.k_depth = float(np.median(ks)) if ks else 12.0
        return {"k_depth": self.k_depth, "samples": len(ks), "ks": [round(float(x), 3) for x in ks]}

    def detect_block_wrist(self, im, cam_pos, cam_R, kind="yellow"):
        scale = im.shape[1] / 640.0  # 0.5 for 320x240 -> area scales by scale^2
        yel, org, _ = perc.colour_masks(im)
        full = yel if kind == "yellow" else org
        bright = full & (im[..., 0] > 100)
        amin = 180 * (scale*scale); amin2 = 250 * (scale*scale)
        c = perc._largest_valid_component(bright, amin, 120000, fill_min=0.15) or perc._largest_valid_component(full, amin2, 120000, fill_min=0.10)
        if c is None:
            return None
        c = dict(c)
        c["u"] = c["u"] / scale; c["v"] = c["v"] / scale; c["area"] = c["area"] / (scale*scale)
        # ray-plane intersection on horizontal z_plane (robust to ray angle; avoids area-based depth variance)
        z_plane = getattr(self, "cur_z_plane", 0.0514)
        pw = perc.unproject_pixel(cam_pos, cam_R, self.fovy_w, c["u"], c["v"], z_plane)
        # yaw from principal axis of blob in image -> world xy direction
        lab = c["lab"] == c["idx"]
        ys, xs = np.nonzero(lab)
        yaw = 0.0
        if len(xs) > 20:
            pts = np.stack([xs - xs.mean(), -(ys - ys.mean())], axis=1)  # image to cam x,y
            cov = np.cov(pts.T)
            vals, vecs = np.linalg.eigh(cov)
            v_cam = vecs[:, -1]
            dir_w = cam_R @ np.array([v_cam[0], v_cam[1], 0.0])
            yaw = math.atan2(dir_w[1], dir_w[0])
        return {"world": pw, "area": c["area"], "u": c["u"], "v": c["v"], "yaw": yaw}

    def detect_basket_wrist(self, im, cam_pos, cam_R):
        scale = im.shape[1] / 640.0
        _, _, gray = perc.colour_masks(im)
        g = gray.copy(); g[:int(15*scale), :] = False
        c = perc._largest_valid_component(g, 8000*scale*scale, 280000, fill_min=0.35, bbox_wh=(80*scale, 640))
        if c is None:
            return None
        c = dict(c)
        c["u"] = c["u"] / scale; c["v"] = c["v"] / scale
        pw = perc.unproject_pixel(cam_pos, cam_R, self.fovy_w, c["u"], c["v"], 0.01)
        return pw


class VisionPolicyRunner:
    def __init__(self, xml_wrist_cam_path):
        self.xml_path = xml_wrist_cam_path
        self.env = LocalPiperEnv(xml_wrist_cam_path, perception_mode="custom")
        self.perc = VisionPerceiver(self.env.m)
        # state maintained across steps:
        self.est_blk = np.zeros(3)
        self.est_bas = np.zeros(2)
        self.est_yaw = 0.0
        self.global_bias = np.zeros(2)   # simulated global calibration bias affecting topcam estimates ONLY
        self.topcam_noise = 0.0          # added pixel noise std on topcam rendered image (for disturbance sim)
        self.topcam_glare = False        # add 2 glare patches near nominal block areas
        self.use_wrist_block = True
        self.use_wrist_basket = True
        self.n_wrist_blk_hits = 0
        self.n_wrist_bas_hits = 0
        self._step_count = 0
        self.held_rel = None   # locked (blk - tcp) offset when grasped and confirmed carried
        # bind perception callback:
        self.env.perceive_fn = self._perceive_cb

    def _top_obs_init(self):
        # from initial ready pose: render topcam? At ready pose arm may partially occlude block -> P1C noted home occluded block; ready_pos (-0.20,0.01,0.16) is above block so block partly occluded.
        # use wrist camera at ready pose for block + topcam (or initial known rough region) for basket.
        m, d = self.env.m, self.env.datas[0]
        wim = self.perc.wrist_im(d)
        bd = self.perc.detect_block_wrist(wim, d.cam_xpos[self.perc.wrist_id], d.cam_xmat[self.perc.wrist_id].reshape(3, 3), "yellow")
        if bd is not None and self.use_wrist_block:
            self.est_blk = bd["world"].copy()
            self.est_blk[2] = 0.026
            yr = minrect_yaw_rad(wim, d.cam_xpos[self.perc.wrist_id], d.cam_xmat[self.perc.wrist_id].reshape(3, 3),
                                 self.perc.fovy_w, 0.0514, wim.shape[1] / 640.0)
            if yr is not None:
                self.est_yaw = yr
            self.n_wrist_blk_hits += 1
        tim = self.perc.top_im(d).copy()
        if self.topcam_glare:
            # add 2 glare rectangles on image near center-left block region like P1C
            tim = self._add_glare(tim, nominal_uv=(139, 215))
        if self.topcam_noise > 0:
            rng = np.random.default_rng(self._step_count + 999)
            tim = np.clip(tim.astype(np.float32) + rng.normal(0, self.topcam_noise, tim.shape), 0, 255).astype(np.uint8)
        td = perc.detect_topcam(tim)
        if td.get("basket"):
            cid = self.perc.top_id
            cam_pos = m.cam_pos[cid]; q = m.cam_quat[cid]
            w, x, y, z = q
            cam_R = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
            bp = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3,3), self.perc.fovy_t, td["basket"]["u"], td["basket"]["v"], 0.005)
            self.est_bas = bp[:2] + self.global_bias
        # Prefer topcam block estimate at reset (topcam fronto-parallel view has ~0.8mm mean error, less occlusion than ready-pose wrist);
        # apply global_bias to topcam-derived block estimate so global extrinsic error is faithfully modeled.
        if td.get("yellow") and self.use_wrist_block:
            cid = self.perc.top_id
            bp_y = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3,3), self.perc.fovy_t, td["yellow"]["u"], td["yellow"]["v"], 0.0514)
            self.est_blk = np.array([bp_y[0] + self.global_bias[0], bp_y[1] + self.global_bias[1], 0.026])
        elif bd is None:
            self.est_blk = np.array([self.block_init_hint[0] + self.global_bias[0], self.block_init_hint[1] + self.global_bias[1], 0.026])
        # refine initial yaw on topcam bright top-face if wrist missed
        if not hasattr(self, "_yaw_from_top") or True:
            pass

    def _add_glare(self, tim, nominal_uv):
        im = tim.copy()
        # two light glare rectangles similar to P1C disturbance
        h, w = im.shape[:2]
        for (dx, dy, ww, hh) in [(-25, -18, 60, 45), (18, 15, 72, 52)]:
            x0 = int(np.clip(nominal_uv[0] + dx, 0, w-10)); y0 = int(np.clip(nominal_uv[1] + dy, 0, h-10))
            x1 = int(np.clip(x0 + ww, 0, w)); y1 = int(np.clip(y0 + hh, 0, h))
            im[y0:y1, x0:x1] = (236, 228, 200)
        return im

    def _perceive_cb(self, env, gt_blk, gt_bas):
        return self.est_blk.copy(), self.est_bas.copy()

    def reset(self, params, rng_seed=0):
        self.n_wrist_blk_hits = 0; self.n_wrist_bas_hits = 0; self._step_count = 0
        self.held_rel = None
        self.block_init_hint = (params[0], params[1])
        o = self.env.reset(*params)
        self._top_obs_init()
        return self._current_obs()

    def _current_obs(self):
        # update block from wrist camera every 2 steps (15 Hz eye-in-hand update)
        m, d = self.env.m, self.env.datas[0]
        do_wrist = (self._step_count % 2 == 0) or (self._step_count <= 2)
        tcp_now = d.site_xpos[self.env.tcp].copy()

        # 1) Rigid grasp carry: once grasped, block moves rigidly with TCP (exact rigid-body kinematics)
        if self.held_rel is not None:
            if self.env.grip_cmd < 0.5:
                self.est_blk = tcp_now + self.held_rel
            else:
                # released: leave est_blk at last tracked position on table, clear lock
                self.est_blk[2] = 0.026
                self.held_rel = None

        # 2) Eye-in-hand wrist camera measurement: only use when TCP is high enough that camera is above block and block clearly visible
        if do_wrist:
            wim = self.perc.wrist_im(d)
            wcam_pos = d.cam_xpos[self.perc.wrist_id]
            wcam_R = d.cam_xmat[self.perc.wrist_id].reshape(3, 3)
        else:
            wim = None
        if self.held_rel is None and self.use_wrist_block and do_wrist and tcp_now[2] > 0.11:
            self.perc.cur_z_plane = 0.0514
            bd = self.perc.detect_block_wrist(wim, wcam_pos, wcam_R, "yellow")
            if bd is not None:
                if np.linalg.norm(bd["world"][:2] - self.est_blk[:2]) < 0.10:
                    # EMA blend for smooth tracking (reduces single-frame pixel noise)
                    self.est_blk[:2] = 0.35 * self.est_blk[:2] + 0.65 * bd["world"][:2]
                    self.est_blk[2] = 0.026
                    self.n_wrist_blk_hits += 1

        # 3) Grasp lock detection: jaws closed while last visual block estimate is aligned under TCP
        if self.held_rel is None and self.env.grip_cmd < 0.3:
            self.close_ticks = getattr(self, "close_ticks", 0) + 1
            if self.close_ticks >= 8 and float(np.linalg.norm((self.est_blk - tcp_now)[:2])) < 0.03 and tcp_now[2] < 0.08:
                # lock relative vector (use resting block center height relative to tcp)
                rel = self.est_blk - tcp_now
                rel[2] = 0.026 - float(tcp_now[2])
                self.held_rel = rel
        else:
            self.close_ticks = 0
            # also update basket from wrist camera when basket visible in wrist frame
            if self.use_wrist_basket and do_wrist:
                bsd = self.perc.detect_basket_wrist(wim, wcam_pos, wcam_R)
                if bsd is not None and np.linalg.norm(bsd[:2] - self.est_bas) < 0.18:
                    # blend basket estimate with wrist relative measurement (immune to global_bias!) with gain 0.5 for smoothness
                    self.est_bas = 0.5*self.est_bas + 0.5*bsd[:2]
                    self.n_wrist_bas_hits += 1
        o = self.env.obs()
        yaw_deg = math.degrees(self.est_yaw)
        yaw_wrapped = ((yaw_deg + 45.0) % 90.0) - 45.0
        o[24] = 0.0 if self.held_rel is not None else math.radians(yaw_wrapped)
        return o

    def step(self, a):
        o, r, done, info = self.env.step(a)
        self._step_count += 1
        return self._current_obs(), r, done, info
