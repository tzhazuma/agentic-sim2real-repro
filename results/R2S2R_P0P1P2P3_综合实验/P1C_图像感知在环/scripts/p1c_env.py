# -*- coding: utf-8 -*-
"""P1C episode environment / motion primitives (single-process MuJoCo)."""
import sys, os, math, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK
from scene_p1c import build_derived_xml, DERIVED_XML

PARK_DEG = (-90.0, 0.0, -140.0, 0.0, 0.0, 0.0)

BASE_YELLOW = (-0.2066, 0.0152)
BASE_ORANGE = (0.3157, -0.0111)
BASKET_SIZE = (0.3304, 0.3897, 0.10)
# Drop points relative to the basket centre: chosen inside the basket inner
# cavity (inner half-size 0.160 x 0.190 m) AND inside each arm's reachable
# vertical-gripper workspace (IK error ~10-20 mm instead of 50-180 mm).
DROP_OFFSET_XY = {"L": (0.025, -0.050), "R": (-0.095, 0.050)}
JITTER_M = 0.02

HOVER_Z = 0.14      # highest reachable TCP height directly above both blocks (IK limit)
GRASP_Z = 0.05
LIFT_Z = 0.21
DROP_Z = 0.16
WRIST_FOVY = None   # read from model


def make_model(xml_path=None):
    return mujoco.MjModel.from_xml_path(xml_path or build_derived_xml())


def set_park(ik):
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians(PARK_DEG[i])
            ik.d.qpos[ik.qadr[s][i]] = q
            ik.d.ctrl[ik.aid[s][i]] = q
        ik.set_gripper(s, 1.0)


def reset_episode(m, d, ik, seed, rng=None):
    """Reset to the common initial state: arms parked out of the topcam FOV,
    both blocks jittered +-2 cm (xy) around their nominal base positions."""
    if rng is None:
        rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    set_park(ik)
    jitter = {}
    for name, base in (("yellow_block", BASE_YELLOW), ("orange_block", BASE_ORANGE)):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        jid = m.body_jntadr[bid]
        adr = m.jnt_qposadr[jid]
        dx, dy = rng.uniform(-JITTER_M, JITTER_M, 2)
        d.qpos[adr] = base[0] + dx
        d.qpos[adr + 1] = base[1] + dy
        # keep z (resting on table) and identity yaw from the model
        vadr = m.jnt_dofadr[jid]
        d.qvel[vadr:vadr + 6] = 0.0
        jitter[name] = (float(dx), float(dy))
    d.time = 0.0
    mujoco.mj_forward(m, d)
    return jitter


def move_joints(ik, side, qdeg, max_deg_per_tick=3.5, substeps=15, settle_ticks=4):
    q_goal = np.deg2rad(np.asarray(qdeg, dtype=float))
    q_start = np.array([ik.d.qpos[a] for a in ik.qadr[side][:6]])
    max_dj = float(np.max(np.abs(q_goal - q_start)))
    n = max(4, int(math.ceil(math.degrees(max_dj) / max_deg_per_tick)))
    for k in range(1, n + 1):
        a = k / n
        qk = q_start * (1 - a) + q_goal * a
        for i in range(6):
            ik.d.ctrl[ik.aid[side][i]] = qk[i]
        ik.step_ticks(1, substeps)
    ik.step_ticks(settle_ticks, substeps)


def park_arm(ik, side):
    move_joints(ik, side, PARK_DEG)


class RendererPool:
    """One offscreen renderer reused for topcam and both wrist cameras."""
    def __init__(self, m):
        self.r = mujoco.Renderer(m, width=640, height=480)
        self.m = m
        self.ids = {}
    def render(self, d, cam_name):
        cid = self.ids.get(cam_name)
        if cid is None:
            cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            self.ids[cam_name] = cid
        self.r.update_scene(d, camera=cid)
        return self.r.render().copy()
    def close(self):
        self.r.close()


def cam_pose(m, d, cam_name):
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name) if isinstance(cam_name, str) else cam_name
    return d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy(), float(m.cam_fovy[cid])


def in_basket(pt, bc, bsz=BASKET_SIZE, margin=0.012, rim_h=0.10):
    in_x = abs(pt[0] - bc[0]) < (bsz[0] / 2.0 - margin)
    in_y = abs(pt[1] - bc[1]) < (bsz[1] / 2.0 - margin)
    in_z = (-0.005 < pt[2] < rim_h + 0.005)
    return bool(in_x and in_y and in_z)


def execute_pick_place(ik, side, pick_xy, place_xy, hover_z=HOVER_Z, grasp_z=GRASP_Z,
                       lift_z=LIFT_Z, drop_z=DROP_Z, jaw_deg=0.0, observe_cb=None,
                       park_after=True):
    """One pick-place cycle.  observe_cb(side, pick_xy) is called at the hover
    pose (z=hover_z) and may return a refined (x, y) or None."""
    info = {}
    ok1, e1 = ik.move_to(side, [pick_xy[0], pick_xy[1], hover_z],
                         jaw_angle_deg=jaw_deg, grip_open=1.0)
    info["hover_ok"] = bool(ok1); info["hover_err"] = round(float(e1), 4)
    xy_used = (float(pick_xy[0]), float(pick_xy[1]))
    if observe_cb is not None:
        refined = observe_cb(side, xy_used)
        if refined is not None and np.all(np.isfinite(refined)):
            xy_used = (float(refined[0]), float(refined[1]))
    info["xy_used"] = xy_used
    # if the observation moved the target laterally, re-align at hover height
    # BEFORE descending so the approach stays vertical (no diagonal swipe)
    if math.hypot(xy_used[0] - pick_xy[0], xy_used[1] - pick_xy[1]) > 0.0015:
        ik.move_to(side, [xy_used[0], xy_used[1], hover_z], jaw_angle_deg=jaw_deg, grip_open=1.0)
    ok2, e2 = ik.move_to(side, [xy_used[0], xy_used[1], grasp_z],
                         jaw_angle_deg=jaw_deg, grip_open=1.0)
    info["grasp_ok"] = bool(ok2); info["grasp_err"] = round(float(e2), 4)
    ik.set_gripper(side, 0.0)
    ik.settle(18)
    ok3, e3 = ik.move_to(side, [xy_used[0], xy_used[1], lift_z], jaw_angle_deg=jaw_deg)
    info["lift_err"] = round(float(e3), 4)
    ok4, e4 = ik.move_to(side, [place_xy[0], place_xy[1], lift_z], jaw_angle_deg=jaw_deg)
    info["carry_err"] = round(float(e4), 4)
    ok5, e5 = ik.move_to(side, [place_xy[0], place_xy[1], drop_z], jaw_angle_deg=jaw_deg)
    info["drop_err"] = round(float(e5), 4)
    ik.set_gripper(side, 1.0)
    ik.settle(15)
    ik.move_to(side, [place_xy[0], place_xy[1], 0.22], jaw_angle_deg=jaw_deg)
    if park_after:
        park_arm(ik, side)
    return info
