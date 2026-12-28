# -*- coding: utf-8 -*-
"""VisionPolicyRunnerV3: high-accuracy wrist detect_wrist + proprioceptive grasp confirmation + encoder-tracked yaw during carry."""
import os, sys, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from vision_policy_v2 import VisionPolicyRunnerV2
from local_policy_env import quat_yaw


class VisionPolicyRunnerV3(VisionPolicyRunnerV2):
    def __init__(self, xml_wrist_cam_path):
        super().__init__(xml_wrist_cam_path, wrist_lo=0.096, wrist_hi=0.22)
        self.yaw_at_lock = None
        self.env_yaw_at_lock = 0.0
        self.close_ticks = 0

    def reset(self, params, rng_seed=0):
        self.yaw_at_lock = None; self.env_yaw_at_lock = 0.0; self.close_ticks = 0
        o = super().reset(params, rng_seed)
        return self._current_obs()

    def _current_obs(self):
        m, d = self.env.m, self.env.datas[0]
        do_wrist = (self._step_count % 2 == 0) or (self._step_count <= 2)
        tcp_now = d.site_xpos[self.env.tcp].copy()
        jaw_q = float(d.qpos[self.env.sL7])  # proprioceptive jaw position (meters)

        # release unlock
        if self.held_rel is not None:
            if self.env.grip_cmd > 0.5 or jaw_q < 0.004:
                # if jaws opened, block released; clear hold
                if self.env.grip_cmd > 0.5:
                    self.est_blk[2] = 0.026
                    self.held_rel = None
                    self.yaw_at_lock = None

        # update block position
        if self.held_rel is not None:
            # rigid carry relative position from proprioceptive encoders (holds block at fixed offset)
            self.est_blk = tcp_now + self.held_rel
        elif self.use_wrist_block and do_wrist and self.wrist_lo <= tcp_now[2] <= self.wrist_hi:
            wim = self.perc.wrist_im(d)
            self.perc.prior_xy = self.est_blk[:2].copy()
            wd = self.perc.detect_block_wrist(wim, d.cam_xpos[self.perc.wrist_id],
                                              d.cam_xmat[self.perc.wrist_id].reshape(3, 3), "yellow")
            if wd is not None and np.linalg.norm(wd["world"][:2] - self.est_blk[:2]) < 0.08:
                self.est_blk[:2] = 0.15 * self.est_blk[:2] + 0.85 * wd["world"][:2]
                self.est_blk[2] = 0.026
                if wd.get("yaw") is not None and tcp_now[2] > 0.10:
                    # blend initial yaw gently
                    dyaw = ((wd["yaw"] - self.est_yaw + math.pi/2) % math.pi) - math.pi/2
                    self.est_yaw = self.est_yaw + 0.3 * dyaw
                self.n_wrist_blk_hits += 1

        # proprioceptive grasp lock: jaws closed AND physically stalled on object (aperture > 8mm)
        if self.held_rel is None and self.env.grip_cmd < 0.35 and jaw_q > 0.008 and tcp_now[2] < 0.085:
            self.close_ticks = getattr(self, "close_ticks", 0) + 1
            if self.close_ticks >= 3:
                # lock current perceived block offset relative to TCP (est_blk was wrist-tracked down to 0.096m)
                rel = self.est_blk - tcp_now
                rel[2] = -0.022  # block center relative to TCP during grasp (~-2.2cm along tool axis)
                self.held_rel = rel
                # block yaw relative to jaw at lock: preserve perceived block yaw, then rotate with wrist yaw_ref delta
                self.yaw_at_lock = self.est_yaw
                self.env_yaw_at_lock = math.radians(self.env.yaw_ref)
        else:
            self.close_ticks = 0

        o = self.env.obs()
        if self.held_rel is not None and self.yaw_at_lock is not None:
            # rigid yaw carry from encoder/commanded wrist yaw delta
            byaw = self.yaw_at_lock + (math.radians(self.env.yaw_ref) - self.env_yaw_at_lock)
        else:
            byaw = self.est_yaw
        o[24] = byaw
        return o
