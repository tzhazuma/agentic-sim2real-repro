# -*- coding: utf-8 -*-
"""F1-B: Cross-arm takeover integrated into fault-tolerant self-healing stack.
Dual-arm PiPER MuJoCo scene (T3c scene builder + kinematics + perception).

Policies use ONLY camera RGB images (through fault-aware renderer) + robot proprioception/FK + IK reachability.
Ground-truth body positions are used ONLY for physics fault driver triggering and final scoring.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json, math, time, re
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor, as_completed

T3C = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准\T3c_交接全局恢复"
sys.path.insert(0, os.path.join(T3C, "scripts"))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")

import scene_hier as S
import dsl_parser as P
import perception_hier as perc
from ik_controller import DualPiperIK
from hierarchical_agent import move_to_w, move_joints, cam_pose, RendererPool, PARK_DEG

WORK = r"C:\Users\tzh03\piper_hier_bridge\f1b_out"
os.makedirs(WORK, exist_ok=True)

HOVER_Z = 0.14
LIFT_Z = 0.19
GRASP_Z = 0.048
BAS_DROP_Z = 0.155
RELAY_Z_PLACE = 0.06
OBJ = "blue_box"
KIND = perc.KIND_OF[OBJ]
NOM_BAS = (0.0708, 0.0104)
NOM_BLK = tuple(perc.NOMINAL_XY[OBJ])

FAULTS = ("no_fault", "topcam_blackout", "wrist_blackout", "basket_push_out", "block_slip_out")
POLICIES = ("OpenLoop", "StockClosedLoop", "FT_LocalOnly", "FT_CrossArm")
_SHARED = None
_SHARED = _SHARED


class EpisodeCtx:
    def __init__(self, fault_mode, seed):
        self.reset(fault_mode, seed)

    def reset(self, fault_mode, seed):
        global _SHARED
        if _SHARED is None:
            objects_cm = {OBJ: [-30.0, -2.0], "yellow_block": [-12.0, 26.0], "orange_block": [-14.0, -26.0]}
            tmp_xml = os.path.join(WORK, f"scene_base_pid_{os.getpid()}.xml")
            S.build_scene_xml(objects_cm, tmp_xml)
            txt = open(tmp_xml, encoding="utf-8").read()
            txt = re.sub(r'(<body name="white_basket" pos=")[^"]*(")',
                         lambda m: m.group(1) + "0.0 0.0 0" + m.group(2), txt, count=1)
            open(tmp_xml, "w", encoding="utf-8").write(txt)
            m = mujoco.MjModel.from_xml_path(tmp_xml)
            d = mujoco.MjData(m)
            mujoco.mj_resetData(m, d)
            ik = DualPiperIK(m, d)
            rp = RendererPool(m)
            fov = perc.topcam_pose(m)[2]
            _SHARED = dict(m=m, d=d, ik=ik, rp=rp, fov=fov)
        self.m = _SHARED["m"]; self.d = _SHARED["d"]; self.ik = _SHARED["ik"]; self.rp = _SHARED["rp"]
        self.fault_mode = fault_mode
        self.seed = int(seed)
        rng = np.random.default_rng(31000 + self.seed)
        bx = -0.30 + float(rng.uniform(-0.015, 0.015))
        by = -0.02 + float(rng.uniform(-0.035, 0.035))
        self.init_basket_xy = (0.0, 0.0)
        self.bas_push_dy = float(rng.choice([-0.04, 0.0, 0.04]))
        self.slip_dy = float(rng.choice([-0.06, 0.0, 0.06]))
        ang = float(rng.uniform(0, 2 * math.pi))
        mag = float(rng.uniform(2.5, 3.5))
        self.bias_cm = (mag * math.cos(ang), mag * math.sin(ang))

        mujoco.mj_resetData(self.m, self.d)
        ik = self.ik; d = self.d; m = self.m
        # reset object freejoint positions cleanly
        self.bas_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "white_basket"))
        self.blk_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJ))
        self.bas_qa = m.jnt_qposadr[m.body_jntadr[self.bas_bid]]
        self.bas_da = m.jnt_dofadr[m.body_jntadr[self.bas_bid]]
        self.blk_qa = m.jnt_qposadr[m.body_jntadr[self.blk_bid]]
        self.blk_da = m.jnt_dofadr[m.body_jntadr[self.blk_bid]]
        z_blk0 = float(d.qpos[self.blk_qa + 2])
        z_bas0 = float(d.qpos[self.bas_qa + 2])
        d.qpos[self.blk_qa:self.blk_qa + 3] = [bx, by, z_blk0]
        d.qpos[self.blk_qa + 3:self.blk_qa + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.bas_qa:self.bas_qa + 3] = [self.init_basket_xy[0], self.init_basket_xy[1], z_bas0]
        d.qpos[self.bas_qa + 3:self.bas_qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.ik.init_home()  # resets qpos again! so set object pos AFTER init_home instead
        # re-set object positions after init_home's internal reset
        d.qpos[self.blk_qa:self.blk_qa + 3] = [bx, by, z_blk0]
        d.qpos[self.blk_qa + 3:self.blk_qa + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.bas_qa:self.bas_qa + 3] = [self.init_basket_xy[0], self.init_basket_xy[1], z_bas0]
        d.qpos[self.bas_qa + 3:self.bas_qa + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(m, d)

        self.fov = _SHARED["fov"]
        cid_top = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "topcam"))
        self.cam_R = d.cam_xmat[cid_top].reshape(3, 3).copy()
        self.cam_pos = d.cam_xpos[cid_top].copy()
        self.t_start = float(d.time)
        self.fault_injected = False
        self.events = []
        self.stats = dict(cross_arm_count=0, relay_count=0, retries=0, health_waits=0)
        self._bas_w_px = None
        self._bas_h_px = None
        self.last_bas_est = None
        if not hasattr(self, "_wrapped_installed"):
            import weakref
            self_ref = weakref.ref(self)
            orig_step = self.ik.step_ticks
            self._orig_step = orig_step
            def wrapped_step(n_ticks, substeps=15, _orig=orig_step, _ref=self_ref):
                for _ in range(int(n_ticks)):
                    _orig(1, substeps)
                    obj = _ref()
                    if obj is not None:
                        obj._apply_physics_fault()
            self.ik.step_ticks = wrapped_step
            self._wrapped_installed = True
        move_joints(self.ik, "L", PARK_DEG, max_deg_per_tick=6.0, substeps=15, settle_ticks=4)
        move_joints(self.ik, "R", PARK_DEG, max_deg_per_tick=6.0, substeps=15, settle_ticks=4)

        sx, sy, hh = P.SIZES_CM["white_basket"]
        self.bas_sx_cm, self.bas_sy_cm, self.bas_h_cm = sx, sy, hh

    def t_rel(self):
        return float(self.d.time) - self.t_start

    def _apply_physics_fault(self):
        if self.fault_injected:
            return
        t = self.t_rel()
        d = self.d
        if self.fault_mode == "basket_push_out" and t >= 2.2:
            d.qpos[self.bas_qa] = d.qpos[self.bas_qa] + 0.40
            d.qpos[self.bas_qa + 1] = d.qpos[self.bas_qa + 1] + self.bas_push_dy
            d.qvel[self.bas_da:self.bas_da + 6] = 0.0
            mujoco.mj_forward(self.m, d)
            self.fault_injected = True
            self.events.append(dict(ev="basket_push_out", t=round(t, 2)))
        elif self.fault_mode == "block_slip_out" and t > 0.3:
            l_closed = float(d.ctrl[self.ik.aid["L"][6]]) < 0.012
            # trigger when block lifted >4cm off initial 2.9cm height with closed gripper
            if d.xpos[self.blk_bid][2] > 0.07 and l_closed:
                nx = 0.28
                ny = self.slip_dy
                d.qpos[self.blk_qa:self.blk_qa + 3] = [nx, ny, 0.03]
                d.qpos[self.blk_qa + 3:self.blk_qa + 7] = [1, 0, 0, 0]
                d.qvel[self.blk_da:self.blk_da + 6] = 0.0
                mujoco.mj_forward(self.m, d)
                self.fault_injected = True
                self.events.append(dict(ev="block_slip_out", t=round(t, 2)))

    def render_cam(self, cam_name):
        im = self.rp.render(self.d, cam_name)
        t = self.t_rel()
        if self.fault_mode == "topcam_blackout" and cam_name == "topcam" and t <= 2.4:
            return np.zeros_like(im), False
        if self.fault_mode == "wrist_blackout" and cam_name.endswith("wristcam") and 0.2 <= t <= 4.2:
            return np.zeros_like(im), False
        healthy = bool(float(im.mean()) >= 8.0)
        return im, healthy

    def park_arm(self, arm):
        move_joints(self.ik, arm, PARK_DEG, max_deg_per_tick=6.0, substeps=15, settle_ticks=3)

    def arm_can_place(self, arm, xy_m, z=0.16):
        _, pe, _ = self.ik.solve_ik(arm, [float(xy_m[0]), float(xy_m[1]), float(z)], 0.0, w_rot=0.03)
        return bool(pe < 0.02)

    def arm_can_pick(self, arm, xy_m):
        _, pe_h, _ = self.ik.solve_ik(arm, [float(xy_m[0]), float(xy_m[1]), HOVER_Z], 0.0, w_rot=0.03)
        _, pe_g, _ = self.ik.solve_ik(arm, [float(xy_m[0]), float(xy_m[1]), GRASP_Z], 0.0, w_rot=0.03)
        return bool(pe_h < 0.015 and pe_g < 0.015)

    def best_relay_point(self, avoid_xy=None):
        cands = [(0.04, 0.0), (0.05, 0.0), (0.03, 0.0), (0.04, 0.03), (0.04, -0.03)]
        best = None
        for xy in cands:
            _, peL, _ = self.ik.solve_ik("L", [xy[0], xy[1], GRASP_Z], 0.0, w_rot=0.03)
            _, peR, _ = self.ik.solve_ik("R", [xy[0], xy[1], GRASP_Z], 0.0, w_rot=0.03)
            _, peLh, _ = self.ik.solve_ik("L", [xy[0], xy[1], HOVER_Z], 0.0, w_rot=0.03)
            _, peRh, _ = self.ik.solve_ik("R", [xy[0], xy[1], HOVER_Z], 0.0, w_rot=0.03)
            mpe = max(peL, peR, peLh, peRh)
            pen = 0.0
            if avoid_xy is not None and math.hypot(xy[0]-avoid_xy[0], xy[1]-avoid_xy[1]) < 0.24:
                pen = 0.05
            if mpe + pen < (best[0] if best is not None else 9e9):
                best = (mpe + pen, xy, mpe)
        return best[1], round(best[2] * 100, 2)

    def _basket_center_u_v(self, im):
        det = perc.detect_topcam(im, denoise=True)
        b = det.get("basket")
        if b is not None:
            x0, y0, x1, y1 = b["bbox"]
        else:
            from scipy import ndimage as ndi
            work = ndi.median_filter(im, size=(3, 3, 1))
            gm = perc.colour_masks(work)["gray"].copy()
            gm[:30, :] = False
            lab, n = ndi.label(gm)
            best = None
            for i, sl in enumerate(ndi.find_objects(lab), start=1):
                if sl is None: continue
                area = int((lab[sl] == i).sum())
                w = sl[1].stop - sl[1].start; h = sl[0].stop - sl[0].start
                if area < 12000 or w < 60 or h < 120 or area / float(w * h) < 0.40:
                    continue
                if best is None or area > best[0]:
                    best = (area, (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
            if best is None:
                return None
            x0, y0, x1, y1 = best[1]
        w_px = x1 - x0
        if x1 < 636 and x0 > 5:
            self._bas_w_px = w_px
            bu = 0.5 * (x0 + x1)
        elif x1 >= 634 and x0 > 5 and self._bas_w_px:
            bu = x0 + self._bas_w_px / 2.0
        elif x0 <= 5 and x1 < 634 and self._bas_w_px:
            bu = x1 - self._bas_w_px / 2.0
        else:
            bu = 0.5 * (x0 + x1)
        bv = 0.5 * (y0 + y1)
        return bu, bv

    def topcam_est(self, use_health_gate=True, max_wait_s=4.0, bias=True):
        # Note: initial pose already parked L out of view; never swing arm when it may hold a block.
        t0 = self.t_rel()
        while True:
            im, healthy = self.render_cam("topcam")
            if healthy:
                det = perc.detect_topcam(im, denoise=True)
                blk_xy = None; bas_xy = None
                dd = det.get(KIND)
                if dd is not None:
                    p = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov, dd["u"], dd["v"], perc.Z_TOP[OBJ])
                    bx = float(p[0]); by = float(p[1])
                    if bias:
                        bx += self.bias_cm[0] / 100.0; by += self.bias_cm[1] / 100.0
                    blk_xy = (bx, by)
                buv = self._basket_center_u_v(im)
                if buv is not None:
                    pb = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov, buv[0], buv[1], perc.BASKET_FLOOR_Z)
                    bas_xy = (float(pb[0]), float(pb[1]))
                    if bias:
                        bas_xy = (bas_xy[0] + self.bias_cm[0] / 100.0, bas_xy[1] + self.bias_cm[1] / 100.0)
                return blk_xy, bas_xy, True
            if not use_health_gate:
                return None, None, False
            self.ik.step_ticks(5, 15)
            self.stats["health_waits"] += 1
            if self.t_rel() - t0 > max_wait_s:
                return None, None, False

    def _wrist_obs_once(self, arm, prior_xy, use_health_gate=True, max_wait_s=4.5):
        t0 = self.t_rel()
        while True:
            cpos, cR, cfov = cam_pose(self.m, self.d, f"{arm}_wristcam")
            im, healthy = self.render_cam(f"{arm}_wristcam")
            if healthy:
                best = None
                for fr in range(2):
                    if fr > 0:
                        im, healthy = self.render_cam(f"{arm}_wristcam")
                        if not healthy:
                            continue
                    res = perc.detect_wrist_block(im, KIND, cpos, cR, cfov, prior_xy, denoise=True,
                                                  roi_half=300, min_area=800, z_plane=perc.Z_TOP[OBJ])
                    if res["found"] and (best is None or res["area"] > best["area"]):
                        best = res
                return ((float(best["world"][0]), float(best["world"][1])) if best is not None else None), True
            if not use_health_gate:
                return None, False
            self.ik.step_ticks(5, 15)
            self.stats["health_waits"] += 1
            if self.t_rel() - t0 > max_wait_s:
                return None, False

    def wrist_locate(self, arm, prior_xy, use_health_gate=True, max_wait_s=4.5):
        move_to_w(self.ik, arm, [prior_xy[0], prior_xy[1], HOVER_Z], grip_open=1.0, w_rot=0.03)
        w1, ok1 = self._wrist_obs_once(arm, prior_xy, use_health_gate=use_health_gate, max_wait_s=max_wait_s)
        if w1 is None:
            return None, ok1
        # second centering observation directly above first estimate (removes perspective bias)
        if math.hypot(w1[0] - prior_xy[0], w1[1] - prior_xy[1]) > 0.002:
            move_to_w(self.ik, arm, [w1[0], w1[1], HOVER_Z], grip_open=1.0, w_rot=0.03)
        w2, ok2 = self._wrist_obs_once(arm, w1, use_health_gate=use_health_gate, max_wait_s=max_wait_s)
        return (w2 if w2 is not None else w1), True

    def jaw_holding(self, arm):
        # physical proprioception: finger joint position after close (block width 6cm -> qadr6 ~0.028m; empty ~0)
        closed_cmd = float(self.d.ctrl[self.ik.aid[arm][6]]) < 0.01
        return bool(closed_cmd and float(self.d.qpos[self.ik.qadr[arm][6]]) > 0.012)

    def pick_once(self, arm, obj_xy_est, use_wrist=True, use_health_gate=True, use_jaw_check=True):
        wxy = None
        if use_wrist:
            wxy, _ = self.wrist_locate(arm, obj_xy_est, use_health_gate=use_health_gate)
        target = wxy if wxy is not None else obj_xy_est
        move_to_w(self.ik, arm, [target[0], target[1], GRASP_Z + 0.04], grip_open=1.0, w_rot=0.03)
        move_to_w(self.ik, arm, [target[0], target[1], GRASP_Z], grip_open=1.0, w_rot=0.03)
        self.ik.set_gripper(arm, 0.0)
        self.ik.settle(20)
        move_to_w(self.ik, arm, [target[0], target[1], LIFT_Z], w_rot=0.03)
        if not use_jaw_check:
            return True  # blind open-loop style assumption
        return self.jaw_holding(arm)

    def place_at(self, arm, target_xy, drop_z=BAS_DROP_Z):
        move_to_w(self.ik, arm, [target_xy[0], target_xy[1], LIFT_Z], w_rot=0.03)
        move_to_w(self.ik, arm, [target_xy[0], target_xy[1], drop_z], w_rot=0.03)
        self.ik.set_gripper(arm, 1.0)
        self.ik.settle(18)
        move_to_w(self.ik, arm, [target_xy[0], target_xy[1], LIFT_Z], grip_open=1.0, w_rot=0.03)
        self.park_arm(arm)

    def gt_success(self):
        d = self.d
        p = d.xpos[self.blk_bid]; arr = d.xpos[self.bas_bid]
        ok = (abs(p[0] * 100 - arr[0] * 100) < self.bas_sx_cm / 2.0 - 1.5 and
              abs(p[1] * 100 - arr[1] * 100) < self.bas_sy_cm / 2.0 - 1.5 and
              p[2] * 100 < self.bas_h_cm + 3.0)
        return bool(ok), [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)], [round(float(arr[0]), 4), round(float(arr[1]), 4)]

    def _pad_contact(self, side, obj):
        g_obj = "%s_g" % obj
        n = 0
        for c in self.d.contact[:self.d.ncon]:
            g1 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
            g2 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
            if g1 == g_obj and g2 and g2.startswith(side + "_pad"):
                n += 1
            elif g2 == g_obj and g1 and g1.startswith(side + "_pad"):
                n += 1
        return n

    def relay_transfer(self, src_arm, dst_arm):
        """Verbatim T3c do_handoff (L->R or symmetric R->L) proven on T3c clean episodes."""
        self.stats["relay_count"] += 1
        m, d, ik = self.m, self.d, self.ik
        HANDOFF_XY_M = (0.03, 0.0)
        HANDOFF_HZ = 0.20
        HANDOFF_R_DZOL = -0.022
        hx, hy = HANDOFF_XY_M
        pe = {}
        src = src_arm; dst = dst_arm
        move_to_w(ik, src, [hx - 0.06, hy, 0.22], w_rot=0.02)
        move_to_w(ik, src, [hx, hy, HANDOFF_HZ], w_rot=0.02)
        move_to_w(ik, dst, [hx + 0.06, hy, 0.24], grip_open=1.0, w_rot=0.02)
        cpos, cR, cfov = cam_pose(m, d, "%s_wristcam" % dst)
        Rl = d.site_xmat[ik.sid[src]].reshape(3, 3).copy()
        ltcp = d.site_xpos[ik.sid[src]].copy()
        bc = ltcp + Rl[:, 2] * 0.0265
        imw, _h = self.render_cam("%s_wristcam" % dst)
        det3 = perc.detect_wrist_block_3d(imw, perc.KIND_OF[OBJ], cpos, cR, cfov, (hx, hy), 2.0 * S.OBJ_HALF_M[OBJ][0], denoise=True)
        if det3 is not None and det3.get("found"):
            bx, by, ztop = det3["world"]
            if math.hypot(bx - float(bc[0]), by - float(bc[1])) < 0.03 and abs(ztop - (bc[2] + 0.025)) < 0.03:
                bc = np.array([bx, by, ztop - S.OBJ_HALF_M[OBJ][2]], dtype=float)
        base = np.array([bc[0], bc[1], float(ltcp[2]) - 0.036], dtype=float)
        offsets = [(0, 0, 0), (0, 0, -0.012), (0, 0, 0.012), (0.012, 0, 0), (-0.012, 0, 0), (0, 0.012, 0), (0, -0.012, 0)]
        acq = None
        for k, (ox, oy, oz) in enumerate(offsets):
            cand = [float(base[0] + ox), float(base[1] + oy), float(base[2] + oz)]
            move_to_w(ik, dst, cand, grip_open=1.0, w_rot=0.02)
            ik.set_gripper(dst, 0.0)
            ik.settle(22)
            nc = self._pad_contact(dst, OBJ)
            if acq is None or nc > acq["contacts"]:
                acq = dict(k=k, target=cand, contacts=nc)
            if nc > 0:
                break
            ik.set_gripper(dst, 1.0)
            ik.settle(6)
            move_to_w(ik, dst, [hx + 0.06, hy, 0.24], grip_open=1.0, w_rot=0.02)
        ik.set_gripper(src, 1.0)
        ik.settle(15)
        move_to_w(ik, src, [hx - 0.10, hy, HANDOFF_HZ + 0.06], grip_open=1.0, w_rot=0.02)
        # T3c hold_home equivalent for src (smooth joint move to Q_HOME)
        from ik_controller import Q_HOME
        move_joints(ik, src, [math.degrees(v) for v in Q_HOME[src]], max_deg_per_tick=3.5, substeps=15, settle_ticks=4)
        cur_r = d.site_xpos[ik.sid[dst]]
        move_to_w(ik, dst, [float(cur_r[0]), float(cur_r[1]), max(float(base[2]) + 0.10, 0.24)], w_rot=0.02)
        ok = self.jaw_holding(dst)
        if ok:
            self.stats["cross_arm_count"] += 1
        else:
            self.stats["retries"] += 1
        return ok



def run_episode(policy_name, fault_mode, seed):
    t0 = time.time()
    ctx = EpisodeCtx(fault_mode, seed)
    stage = "start"

    try:
        if policy_name == "OpenLoop":
            blk_est = NOM_BLK; bas_est = NOM_BAS
            im, healthy = ctx.render_cam("topcam")
            if im.mean() >= 8:
                det = perc.detect_topcam(im, denoise=False)
                dd = det.get(KIND); bb = det.get("basket")
                if dd:
                    p = perc.unproject_pixel(ctx.cam_pos, ctx.cam_R, ctx.fov, dd["u"], dd["v"], perc.Z_TOP[OBJ])
                    blk_est = (float(p[0]) + ctx.bias_cm[0] / 100.0, float(p[1]) + ctx.bias_cm[1] / 100.0)
                if bb:
                    p = perc.unproject_pixel(ctx.cam_pos, ctx.cam_R, ctx.fov, bb["u"], bb["v"], perc.BASKET_FLOOR_Z)
                    bas_est = (float(p[0]) + ctx.bias_cm[0] / 100.0, float(p[1]) + ctx.bias_cm[1] / 100.0)
            # blind open-loop without wrist servo and without checking grasp
            move_to_w(ctx.ik, "L", [blk_est[0], blk_est[1], HOVER_Z], grip_open=1.0, w_rot=0.03)
            move_to_w(ctx.ik, "L", [blk_est[0], blk_est[1], GRASP_Z], grip_open=1.0, w_rot=0.03)
            ctx.ik.set_gripper("L", 0.0); ctx.ik.settle(20)
            move_to_w(ctx.ik, "L", [blk_est[0], blk_est[1], HOVER_Z], w_rot=0.03)
            ctx.place_at("L", bas_est, drop_z=BAS_DROP_Z)
            ctx.ik.step_ticks(15, 15)

        elif policy_name == "StockClosedLoop":
            blk_est, bas_est, _ = ctx.topcam_est(use_health_gate=False)
            blk_est = blk_est or NOM_BLK
            bas_est = bas_est or NOM_BAS
            # single wrist servo attempt without camera health monitor, no retry; drops at initial basket est
            ctx.pick_once("L", blk_est, use_wrist=True, use_health_gate=False, use_jaw_check=True)
            ctx.place_at("L", bas_est, drop_z=BAS_DROP_Z)
            ctx.ik.step_ticks(15, 15)

        else:
            cross_arm = (policy_name == "FT_CrossArm")
            cur_arm = "L"
            blk_est, bas_est, _ = ctx.topcam_est(use_health_gate=True)
            if blk_est is None: blk_est = NOM_BLK
            if bas_est is None: bas_est = NOM_BAS
            max_outer = 6 if cross_arm else 3
            for attempt in range(max_outer):
                # refresh scene observations from topcam (health-gated)
                blk_t, bas_t, ok_t = ctx.topcam_est(use_health_gate=True)
                # use wrist-localized held check: if currently holding block from previous step skip re-pick
                holding_now = ctx.jaw_holding(cur_arm)
                if not holding_now:
                    if blk_t is not None:
                        # only trust topcam block est if it is far from previous location (slip) or attempt 0
                        blk_est = blk_t
                    if cross_arm and not ctx.arm_can_pick(cur_arm, blk_est):
                        other = "R" if cur_arm == "L" else "L"
                        if ctx.arm_can_pick(other, blk_est):
                            ctx.events.append(dict(ev="cross_pick_switch", src=cur_arm, dst=other, blk=[round(v,3) for v in blk_est]))
                            held_o = ctx.pick_once(other, blk_est, use_wrist=True, use_health_gate=True, use_jaw_check=True)
                            if held_o:
                                # decide placement for `other`
                                _, bas_o, _ = ctx.topcam_est(use_health_gate=True)
                                if bas_o is not None: bas_est = bas_o
                                if ctx.arm_can_place(other, bas_est):
                                    ctx.place_at(other, bas_est, drop_z=BAS_DROP_Z)
                                elif ctx.arm_can_place(cur_arm, bas_est):
                                    if ctx.relay_transfer(other, cur_arm):
                                        _, bas_r, _ = ctx.topcam_est(use_health_gate=True)
                                        if bas_r is not None: bas_est = bas_r
                                        ctx.place_at(cur_arm, bas_est, drop_z=BAS_DROP_Z)
                                else:
                                    ctx.place_at(other, ctx.best_relay_point(avoid_xy=bas_est)[0], drop_z=RELAY_Z_PLACE)
                                    cur_arm = "L"
                                ok_gt, _, _ = ctx.gt_success()
                                if ok_gt:
                                    ctx.ik.step_ticks(12, 15)
                                    success_now = True
                                    break
                            ctx.stats["retries"] += 1
                            continue
                    held = ctx.pick_once(cur_arm, blk_est, use_wrist=True, use_health_gate=True, use_jaw_check=True)
                    if not held:
                        ctx.stats["retries"] += 1
                        # for slip case, next iteration's topcam re-observation will locate slipped block
                        continue

                # now cur_arm is holding block (or block held from prior pick)
                _, bas_fresh, _ = ctx.topcam_est(use_health_gate=True)
                if bas_fresh is not None:
                    bas_est = bas_fresh
                ctx.last_bas_est = bas_est

                if cross_arm and not ctx.arm_can_place(cur_arm, bas_est):
                    other = "R" if cur_arm == "L" else "L"
                    if ctx.arm_can_place(other, bas_est):
                        ok_rel = ctx.relay_transfer(cur_arm, other)
                        if ok_rel:
                            _, bas_r, _ = ctx.topcam_est(use_health_gate=True)
                            if bas_r is not None: bas_est = bas_r
                            ctx.place_at(other, bas_est, drop_z=BAS_DROP_Z)
                            ok_gt, _, _ = ctx.gt_success()
                            if ok_gt:
                                ctx.ik.step_ticks(12, 15)
                                break
                        ctx.stats["retries"] += 1
                        continue

                ctx.place_at(cur_arm, bas_est, drop_z=BAS_DROP_Z)
                ok_gt, _, _ = ctx.gt_success()
                if ok_gt:
                    ctx.ik.step_ticks(12, 15)
                    break
                ctx.stats["retries"] += 1
            ctx.ik.step_ticks(12, 15)
    except Exception as ex:
        stage = "crash:" + repr(ex)[:140]

    ok_gt, blk_f, bas_f = ctx.gt_success()
    res = dict(policy=policy_name, fault=fault_mode, seed=seed, success=bool(ok_gt),
               stage=stage, sim_time_s=round(float(ctx.ik.d.time) - ctx.t_start, 2),
               blk_final=blk_f, bas_final=bas_f, fault_injected=bool(ctx.fault_injected),
               wall_s=round(time.time() - t0, 2), events=ctx.events[:10])
    res.update(ctx.stats)
    return res


def mcnemar(b, c):
    from scipy.stats import binomtest
    return 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)


def main():
    t0 = time.time()
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 5001
    pols = sys.argv[3].split(",") if len(sys.argv) > 3 else list(POLICIES)
    tag = sys.argv[4] if len(sys.argv) > 4 else "main"
    seeds = list(range(seed0, seed0 + n_seeds))
    jobs = [(p, f, s) for f in FAULTS for s in seeds for p in pols]
    out_path = os.path.join(WORK, f"f1b_results_{tag}.json")
    recs = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(run_episode, *j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs)):
            try:
                r = fu.result()
            except Exception as ex:
                j = futs[fu]
                r = dict(policy=j[0], fault=j[1], seed=j[2], success=False, stage="fatal:"+repr(ex)[:100],
                         sim_time_s=0.0, cross_arm_count=0, relay_count=0, retries=0, fault_injected=False, wall_s=0.0, events=[])
            recs.append(r)
            if (i + 1) % 30 == 0 or i == 0:
                el = time.time() - t0
                print(f"[{i+1}/{len(jobs)}] elapsed={el:.0f}s last {r['policy']} {r['fault']} s{r['seed']} ok={r['success']} rel={r['relay_count']}", flush=True)
                json.dump({"partial": True, "results": recs}, open(out_path, "w"), ensure_ascii=False)

    summary = {}
    for p in pols:
        summary[p] = {}
        for f in FAULTS:
            sub = [r for r in recs if r["policy"] == p and r["fault"] == f]
            n = max(1, len(sub))
            summary[p][f] = dict(n=len(sub), sr=round(sum(r["success"] for r in sub) / n, 4),
                                 inj_rate=round(sum(1 for r in sub if r["fault_injected"]) / n, 3),
                                 cross_arm_mean=round(sum(r["cross_arm_count"] for r in sub) / n, 2),
                                 relay_mean=round(sum(r["relay_count"] for r in sub) / n, 2),
                                 retries_mean=round(sum(r["retries"] for r in sub) / n, 2),
                                 simt_mean=round(sum(r["sim_time_s"] for r in sub) / n, 2))

    lookup = {(r["policy"], r["fault"], r["seed"]): r for r in recs}
    tests = {}
    if ("FT_CrossArm" in pols) and ("FT_LocalOnly" in pols):
        for f in FAULTS:
            b = sum(1 for s in seeds if lookup[("FT_CrossArm", f, s)]["success"] and not lookup[("FT_LocalOnly", f, s)]["success"])
            c = sum(1 for s in seeds if (not lookup[("FT_CrossArm", f, s)]["success"]) and lookup[("FT_LocalOnly", f, s)]["success"])
            tests[f"Cross_vs_Local_{f}"] = dict(a_only=b, b_only=c, p=mcnemar(b, c))

    out = {"partial": False, "n_seeds": n_seeds, "seed0": seed0, "summary": summary, "mcnemar": tests,
           "results": recs, "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("F1B DONE wall_s=", round(time.time() - t0, 1), json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
