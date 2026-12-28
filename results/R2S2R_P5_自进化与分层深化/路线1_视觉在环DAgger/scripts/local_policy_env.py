# -*- coding: utf-8 -*-
"""Local bridge to run T1-style 27-dim obs / 6-dim action policies in local MuJoCo (with optional perceived observation override)."""
import math, os, sys
import numpy as np
import mujoco

BASE_LOCAL = os.path.dirname(os.path.abspath(__file__))
if BASE_LOCAL not in sys.path:
    sys.path.insert(0, BASE_LOCAL)
from ik_controller import DualPiperIK

GRIP_MAX = 0.035
SUBSTEPS = 40
MAX_STEPS = 150
STEP_POS = 0.015
POS_LOW = np.array([-0.42, -0.22, 0.035])
POS_HIGH = np.array([0.26, 0.22, 0.30])
YAW_MAX_DEG = 45.0
READY_POS = np.array([-0.20, 0.01, 0.16])
BLOCK_HZ = 0.0257
OB_LEN = 27
Q_HOME_R = np.deg2rad(np.array([10.0, 85.0, -65.0, 0.0, 40.0, 0.0]))

TRAIN_BLOCK_X = (-0.25, -0.13)
TRAIN_BLOCK_Y = (-0.07, 0.09)
TRAIN_BASKET_X = (0.03, 0.09)
TRAIN_BASKET_Y = (-0.03, 0.04)
TRAIN_YAW_DEG = (-20.0, 20.0)
HARD_BLOCK_X = (-0.27, -0.12)
HARD_BLOCK_Y = (-0.09, 0.11)
STRESS_BLOCK_X = (-0.30, -0.11)
STRESS_BLOCK_Y = (-0.14, 0.15)

def sample_params(rng, dist="train"):
    if dist == "train":
        bx = rng.uniform(*TRAIN_BLOCK_X); by = rng.uniform(*TRAIN_BLOCK_Y); yaw = rng.uniform(*TRAIN_YAW_DEG)
        ty = rng.uniform(*TRAIN_BASKET_Y); barea = TRAIN_BASKET_X
    elif dist == "hard":
        bx = rng.uniform(*HARD_BLOCK_X); by = rng.uniform(*HARD_BLOCK_Y); yaw = rng.uniform(*TRAIN_YAW_DEG)
        ty = rng.uniform(*TRAIN_BASKET_Y); barea = TRAIN_BASKET_X
    elif dist == "stress":
        bx = rng.uniform(*STRESS_BLOCK_X); by = rng.uniform(*STRESS_BLOCK_Y); yaw = rng.uniform(-30.0, 30.0)
        ty = rng.uniform(-0.06, 0.07); barea = (-0.0, 0.11)
        # match T1 exact: STRESS_BASKET_X=(-0.11? no, T1 had (0.01, 0.11)) - keep standard T1 ranges below
        ty = rng.uniform(-0.06, 0.07); barea = (0.01, 0.11)
    else:
        raise ValueError(dist)
    lo = max(barea[0], bx + 0.205)
    hi = max(barea[1], lo + 1e-6)
    tx = rng.uniform(lo, hi)
    return float(bx), float(by), float(yaw), float(tx), float(ty)

def yaw_quat(yaw_rad):
    return np.array([math.cos(yaw_rad/2.0), 0.0, 0.0, math.sin(yaw_rad/2.0)])

def quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))

def rot_from_yaw_deg(yaw_deg):
    phi = math.radians(yaw_deg)
    cy = np.array([math.cos(phi), math.sin(phi), 0.0])
    cz = np.array([0.0, 0.0, -1.0])
    cx = np.cross(cy, cz)
    return np.column_stack([cx, cy, cz])

def rot_err(R_des, Rc):
    Re = R_des @ Rc.T
    cosang = min(1.0, max(-1.0, (float(np.trace(Re)) - 1.0)/2.0))
    ang = math.acos(cosang)
    if ang < 1e-6:
        return np.zeros(3), 0.0
    axis = np.array([Re[2,1]-Re[1,2], Re[0,2]-Re[2,0], Re[1,0]-Re[0,1]]) / (2.0*math.sin(ang) + 1e-9)
    return axis * ang, ang

_READY_CACHE = {}
def get_ready_q(xml_path):
    key = xml_path
    if key not in _READY_CACHE:
        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
        ik = DualPiperIK(m, d)
        ik.init_home()
        q, pe, ra = ik.solve_ik("L", READY_POS, 0.0)
        _READY_CACHE[key] = (np.array(q, dtype=np.float64), pe, ra)
    return _READY_CACHE[key]

class LocalPiperEnv:
    """Single or multi instance env; perception_callback(env, i, gt_blk, gt_bas) can return perceived (blk_pos3, bas_xy2) for obs()."""
    def __init__(self, xml_path, perception_mode="gt"):
        self.xml_path = xml_path
        self.perception_mode = perception_mode  # "gt" or custom via self.perceive_fn
        self.perceive_fn = None  # fn(env, i, gt_blk, gt_bas) -> (perceived_blk3, perceived_bas2)
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.datas = [mujoco.MjData(self.m)]
        self.ik_datas = [mujoco.MjData(self.m)]
        m = self.m
        self.datas[0] = mujoco.MjData(m); self.ik_datas[0] = mujoco.MjData(m)
        mujoco.mj_resetData(m, self.ik_datas[0])
        jn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        an = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
        bn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        self.qL = [m.jnt_qposadr[jn(f"L_joint{i}")] for i in range(1, 7)]
        self.dL = [m.jnt_dofadr[jn(f"L_joint{i}")] for i in range(1, 7)]
        self.sL7 = m.jnt_qposadr[jn("L_joint7")]
        self.aL = [an(f"L_act{i}") for i in range(1, 9)]
        self.qR = [m.jnt_qposadr[jn(f"R_joint{i}")] for i in range(1, 7)]
        self.sR7 = m.jnt_qposadr[jn("R_joint7")]
        self.aR = [an(f"R_act{i}") for i in range(1, 9)]
        self.qlo = np.array([m.jnt_range[jn(f"L_joint{i}")][0] for i in range(1, 7)])
        self.qhi = np.array([m.jnt_range[jn(f"L_joint{i}")][1] for i in range(1, 7)])
        self.tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "L_tcp")
        self.b_blk = bn("yellow_block")
        self.b_bas = bn("white_basket")
        self.blk_q = m.jnt_qposadr[m.body_jntadr[self.b_blk]]
        self.blk_d = m.jnt_dofadr[m.body_jntadr[self.b_blk]]
        self.bas_q = m.jnt_qposadr[m.body_jntadr[self.b_bas]]
        self.bas_d = m.jnt_dofadr[m.body_jntadr[self.b_bas]]
        q_ready, pe, ra = get_ready_q(xml_path)
        self.q_ready = q_ready
        self.p_ref = np.zeros(3)
        self.yaw_ref = 0.0
        self.grasped = False
        self.prev_phi = 0.0
        self.steps = 0
        self.block_xy = (0.0, 0.0)
        self.basket_xy = (0.0, 0.0)
        self.grip_cmd = 1.0
        self.exp_hold = 0
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

    def reset(self, bx, by, yaw_deg, tx, ty, settle=10):
        m, d = self.m, self.datas[0]
        mujoco.mj_resetData(m, d)
        for k in range(6):
            d.qpos[self.qR[k]] = Q_HOME_R[k]; d.ctrl[self.aR[k]] = Q_HOME_R[k]
        d.qpos[self.sR7] = GRIP_MAX; d.ctrl[self.aR[6]] = GRIP_MAX; d.ctrl[self.aR[7]] = -GRIP_MAX
        for k in range(6):
            d.qpos[self.qL[k]] = self.q_ready[k]; d.ctrl[self.aL[k]] = self.q_ready[k]
        d.qpos[self.sL7] = GRIP_MAX; d.ctrl[self.aL[6]] = GRIP_MAX; d.ctrl[self.aL[7]] = -GRIP_MAX
        d.qpos[self.blk_q:self.blk_q+3] = [bx, by, BLOCK_HZ + 0.0005]
        d.qpos[self.blk_q+3:self.blk_q+7] = yaw_quat(math.radians(yaw_deg))
        d.qvel[self.blk_d:self.blk_d+6] = 0.0
        d.qpos[self.bas_q:self.bas_q+3] = [tx, ty, 0.0]
        d.qpos[self.bas_q+3:self.bas_q+7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[self.bas_d:self.bas_d+6] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(settle):
            mujoco.mj_step(m, d)
        self.p_ref = d.site_xpos[self.tcp].copy()
        self.yaw_ref = 0.0; self.grasped = False; self.prev_phi = 0.0; self.steps = 0
        self.block_xy = (bx, by); self.basket_xy = (tx, ty); self.grip_cmd = 1.0; self.exp_hold = 0
        return self.obs()

    def obs(self):
        d = self.datas[0]
        tcp = d.site_xpos[self.tcp]
        gt_blk = d.xpos[self.b_blk].copy()
        gt_bas = d.xpos[self.b_bas].copy()
        if self.perception_mode != "gt" and self.perceive_fn is not None:
            blk, bas_xy = self.perceive_fn(self, gt_blk, gt_bas)
        else:
            blk, bas_xy = gt_blk, gt_bas[:2]
        q = [d.qpos[a] for a in self.qL]
        v = [d.qvel[m_j] for m_j in self.dL]
        grip_open = d.qpos[self.sL7] / GRIP_MAX
        byaw = quat_yaw(d.qpos[self.blk_q+3:self.blk_q+7])
        o = np.empty(OB_LEN, dtype=np.float32)
        o[0:6] = q; o[6:12] = np.array(v, dtype=np.float64)*0.1
        o[12:15] = tcp; o[15] = grip_open
        o[16:19] = np.asarray(blk)[:3] - tcp
        o[19:21] = np.asarray(bas_xy)[:2] - tcp[:2]
        o[21:23] = np.asarray(bas_xy)[:2]
        o[23] = (np.asarray(blk)[2] if np.ndim(blk) > 0 else 0.025)
        o[24] = byaw; o[25] = self.grip_cmd; o[26] = math.radians(self.yaw_ref)
        return o

    def _ik_solve(self, target, yaw_deg, q0, iters=22, w_rot=0.05):
        m = self.m; d = self.ik_datas[0]
        q = np.array(q0, dtype=np.float64)
        R_des = rot_from_yaw_deg(yaw_deg)
        for it in range(iters):
            for k in range(6): d.qpos[self.qL[k]] = q[k]
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            ep = target - d.site_xpos[self.tcp]
            er, ang = rot_err(R_des, d.site_xmat[self.tcp].reshape(3, 3))
            if float(np.dot(ep, ep)) < 1e-6 and ang < 0.02: break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.tcp)
            Jp = self._jacp[:, self.dL]; Jr = self._jacr[:, self.dL]
            e = np.concatenate([ep, w_rot * er])
            J = np.vstack([Jp, w_rot * Jr])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(6), e)
            dq = np.clip(dq, -0.35, 0.35)
            q = np.clip(q + dq, self.qlo, self.qhi)
        for k in range(6): d.qpos[self.qL[k]] = q[k]
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep = target - d.site_xpos[self.tcp]
        er, ang = rot_err(R_des, d.site_xmat[self.tcp].reshape(3, 3))
        return q, float(np.linalg.norm(ep)), ang, float(np.linalg.norm(ep)) + 0.02*ang

    def _fast_ik(self, target, yaw_deg):
        sd = self.datas[0]
        qcur = np.array([sd.qpos[a] for a in self.qL])
        q, pe, ang, sc = self._ik_solve(target, yaw_deg, qcur, w_rot=0.05)
        if pe > 0.006 or ang > 0.25:
            q2, pe2, ang2, sc2 = self._ik_solve(target, yaw_deg, self.q_ready, w_rot=0.05)
            if sc2 < sc: q, pe, ang, sc = q2, pe2, ang2, sc2
        return q

    def step(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        self.p_ref = np.clip(self.p_ref + a[:3]*STEP_POS, POS_LOW, POS_HIGH)
        self.yaw_ref = float(a[4]*YAW_MAX_DEG)
        grip_cmd = min(1.0, max(0.0, 0.5*float(a[3]) + 0.5))
        self.grip_cmd = grip_cmd
        d = self.datas[0]; m = self.m
        q_goal = self._fast_ik(self.p_ref, self.yaw_ref)
        for k in range(6): d.ctrl[self.aL[k]] = q_goal[k]
        d.ctrl[self.aL[6]] = grip_cmd*GRIP_MAX; d.ctrl[self.aL[7]] = -grip_cmd*GRIP_MAX
        for _ in range(SUBSTEPS): mujoco.mj_step(m, d)
        self.steps += 1
        o = self.obs()
        r, done, info = self._reward(grip_cmd)
        info["timeout"] = bool(done and not info["success"] and not info["oob"])
        return o, r, done, info

    def _reward(self, grip_cmd):
        d = self.datas[0]
        tcp = d.site_xpos[self.tcp]; blk = d.xpos[self.b_blk]; bas = d.xpos[self.b_bas]
        dist_ee = float(np.linalg.norm(blk - tcp))
        r = -1.2*min(dist_ee, 0.6) - 0.01
        if (not self.grasped) and grip_cmd < 0.3 and blk[2] > 0.06 and float(np.linalg.norm(blk[:2]-tcp[:2])) < 0.07:
            self.grasped = True; r += 2.0
        if self.grasped:
            phi = -1.5*float(np.linalg.norm(blk - np.array([bas[0], bas[1], 0.125])))
            r += phi - self.prev_phi; self.prev_phi = phi
        success = False; oob = False
        in_x = abs(blk[0]-bas[0]) < 0.135; in_y = abs(blk[1]-bas[1]) < 0.155
        up = d.xmat[self.b_bas][8] > 0.9
        released = (grip_cmd > 0.5) or (dist_ee > 0.055)
        bvel = float(np.linalg.norm(d.cvel[self.b_blk][3:6]))
        if in_x and in_y and 0.0 < blk[2] < 0.085 and up and released and bvel < 0.15:
            success = True; r += 10.0
        if blk[2] < -0.03 or abs(blk[0]) > 0.6 or abs(blk[1]) > 0.45:
            oob = True; r -= 2.0
        return float(r), bool(success or oob or self.steps >= MAX_STEPS), {"success": success, "oob": oob}
