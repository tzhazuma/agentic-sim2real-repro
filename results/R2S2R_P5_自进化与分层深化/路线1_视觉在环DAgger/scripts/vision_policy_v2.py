# -*- coding: utf-8 -*-
"""VisionPolicyRunnerV2: uses calibrated perception_p1c.detect_wrist (640x480, bbox center, local ROI) for sub-mm hover tracking."""
import os, sys, math
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from vision_policy_runner import VisionPolicyRunner, VisionPerceiver, minrect_yaw_rad
import perception_p1c as perc


class VisionPerceiverV2(VisionPerceiver):
    def __init__(self, m):
        super().__init__(m)
        # override wrist renderer to 640x480 matching perception_p1c constants
        self.renderer.close() if hasattr(self.renderer, "close") else None
        self.renderer = mujoco.Renderer(m, width=640, height=480)
        self.prior_xy = None

    def detect_block_wrist(self, im, cam_pos, cam_R, kind="yellow"):
        prior = self.prior_xy if self.prior_xy is not None else [cam_pos[0], cam_pos[1]]
        wd = perc.detect_wrist(im, kind, cam_pos, cam_R, self.fovy_w, prior,
                               denoise=True, roi_half=220, min_area=1000, method="bbox")
        if not wd.get("found"):
            return None
        x0, y0, x1, y1 = wd["bbox"]
        # reject blob clipped by image frame
        if x0 <= 5 or y0 <= 5 or x1 >= 634 or y1 >= 474:
            return None
        pw = np.array([wd["world"][0], wd["world"][1], 0.026], dtype=float)
        # compute minrect yaw at this full-res image
        im_scale = im.shape[1] / 640.0
        yel, _, _ = perc.colour_masks(im)
        bright = yel & (im[..., 0] > 120)
        c = perc._largest_valid_component(bright, 300, 90000, fill_min=0.12)
        yr = None
        if c is not None:
            lab = c["lab"] == c["idx"]
            ys, xs = np.nonzero(lab)
            xs = xs[::3]; ys = ys[::3]
            pts = np.array([perc.unproject_pixel(cam_pos, cam_R, self.fovy_w, float(x), float(y), 0.0514)[:2] for x, y in zip(xs, ys)])
            if len(pts) > 10:
                best = None
                for deg in np.arange(-45.0, 45.0, 2.0):
                    th = math.radians(deg); ct, st = math.cos(th), math.sin(th)
                    u = pts[:, 0] * ct + pts[:, 1] * st
                    v = -pts[:, 0] * st + pts[:, 1] * ct
                    area = float((u.max() - u.min()) * (v.max() - v.min()))
                    if best is None or area < best[0]:
                        best = (area, deg)
                yr = math.radians(best[1])
        return {"world": pw, "yaw": yr if yr is not None else 0.0}


class VisionPolicyRunnerV2(VisionPolicyRunner):
    def __init__(self, xml_wrist_cam_path, wrist_lo=0.096, wrist_hi=0.22):
        super().__init__(xml_wrist_cam_path)
        self.perc = VisionPerceiverV2(self.env.m)
        self.wrist_lo = wrist_lo
        self.wrist_hi = wrist_hi
        self.env.perceive_fn = self._perceive_cb

    def _top_obs_init(self):
        m, d = self.env.m, self.env.datas[0]
        wim = self.perc.wrist_im(d)
        self.perc.prior_xy = [self.env.block_xy[0], self.env.block_xy[1]] if False else None
        # ready pose wrist detection (do not use block_init_hint GT: use topcam nominal first)
        tim = self.perc.top_im(d).copy()
        if self.topcam_glare:
            tim = self._add_glare(tim, nominal_uv=(139, 215))
        if self.topcam_noise > 0:
            rng = np.random.default_rng(self._step_count + 999)
            tim = np.clip(tim.astype(np.float32) + rng.normal(0, self.topcam_noise, tim.shape), 0, 255).astype(np.uint8)
        td = perc.detect_topcam(tim)
        cid = self.perc.top_id
        if td.get("basket"):
            bp = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), self.perc.fovy_t,
                                      td["basket"]["u"], td["basket"]["v"], 0.005)
            self.est_bas = bp[:2] + self.global_bias
        est_init = None
        if td.get("yellow"):
            bp_y = perc.unproject_pixel(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), self.perc.fovy_t,
                                        td["yellow"]["u"], td["yellow"]["v"], 0.0514)
            est_init = np.array([bp_y[0] + self.global_bias[0], bp_y[1] + self.global_bias[1], 0.026])
            # minrect yaw from topcam bright top-face if needed (keep wrist yaw too)
        # wrist observation at ready pose (prior from topcam estimate if available, else camera xy)
        prior = est_init[:2] if est_init is not None else d.cam_xpos[self.perc.wrist_id][:2]
        self.perc.prior_xy = prior
        bd = self.perc.detect_block_wrist(wim, d.cam_xpos[self.perc.wrist_id],
                                          d.cam_xmat[self.perc.wrist_id].reshape(3, 3), "yellow")
        if bd is not None and (est_init is None or np.linalg.norm(bd["world"][:2] - prior) < 0.08):
            self.est_blk = bd["world"].copy(); self.est_blk[2] = 0.026
            self.est_yaw = bd["yaw"]
        elif est_init is not None:
            self.est_blk = est_init
            self.est_yaw = 0.0
        else:
            self.est_blk = np.array([-0.2, 0.0, 0.026]); self.est_yaw = 0.0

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

        if self.held_rel is None and self.use_wrist_block and do_wrist and self.wrist_lo <= tcp_now[2] <= self.wrist_hi:
            wim = self.perc.wrist_im(d)
            self.perc.prior_xy = self.est_blk[:2].copy()
            wd = self.perc.detect_block_wrist(wim, d.cam_xpos[self.perc.wrist_id],
                                              d.cam_xmat[self.perc.wrist_id].reshape(3, 3), "yellow")
            if wd is not None and np.linalg.norm(wd["world"][:2] - self.est_blk[:2]) < 0.09:
                # high-precision wrist measurement: mostly trust new measurement
                self.est_blk[:2] = 0.2 * self.est_blk[:2] + 0.8 * wd["world"][:2]
                self.est_blk[2] = 0.026
                if wd.get("yaw") is not None:
                    self.est_yaw = wd["yaw"]
                self.n_wrist_blk_hits += 1

        if self.held_rel is None and self.env.grip_cmd < 0.3:
            self.close_ticks = getattr(self, "close_ticks", 0) + 1
            if self.close_ticks >= 8 and float(np.linalg.norm((self.est_blk - tcp_now)[:2])) < 0.03 and tcp_now[2] < 0.08:
                rel = self.est_blk - tcp_now
                rel[2] = 0.026 - float(tcp_now[2])
                self.held_rel = rel
        else:
            self.close_ticks = 0

        # basket wrist blend only when clear & unoccluded (keep V1 behavior conservatively: skip wrist basket blend to avoid noisy centroid)
        o = self.env.obs()
        yaw_deg = math.degrees(self.est_yaw)
        yaw_wrapped = ((yaw_deg + 45.0) % 90.0) - 45.0
        o[24] = 0.0 if self.held_rel is not None else math.radians(yaw_wrapped)
        return o
