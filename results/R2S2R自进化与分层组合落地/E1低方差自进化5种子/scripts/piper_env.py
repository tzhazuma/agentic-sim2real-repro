# -*- coding: utf-8 -*-
"""PiPER left-arm single-block pick-and-place (yellow_block -> white_basket)
Vectorized CPU physics env (shared MjModel + multiple MjData) with a
high-level action interface: delta end-effector reference + gripper + jaw yaw.
"""
import os
import math
import numpy as np
import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in os.environ.get("PYTHONPATH", "").split(":"):
    import sys
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
XML_PATH = os.environ.get("R2S2R_XML", os.path.normpath(os.path.join(_HERE, "..", "assets", "07_scene.xml")))

GRIP_MAX = 0.035
SUBSTEPS = 40          # 40 * 0.002 = 0.08 s per decision step
MAX_STEPS = 150        # 12 s sim time per episode
STEP_POS = 0.015       # max EE ref delta per step (m)
POS_LOW = np.array([-0.42, -0.22, 0.035])
POS_HIGH = np.array([0.26, 0.22, 0.30])
YAW_MAX_DEG = 45.0
READY_POS = np.array([-0.20, 0.01, 0.16])
BLOCK_HZ = 0.0257
OB_LEN = 27

Q_HOME_R = np.deg2rad(np.array([10.0, 85.0, -65.0, 0.0, 40.0, 0.0]))

# ---------------------------------------------------------------------------
# parameter-box helper
#   bounds = dict(bx=(lo,hi), by=(lo,hi), yaw=(lo,hi), tx=(lo,hi), ty=(lo,hi))
# ---------------------------------------------------------------------------
def sample_from_bounds(rng, bounds):
    bx = rng.uniform(*bounds["bx"])
    by = rng.uniform(*bounds["by"])
    yaw = rng.uniform(*bounds["yaw"])
    ty = rng.uniform(*bounds["ty"])
    lo = max(bounds["tx"][0], bx + 0.205)   # keep block outside basket footprint at reset
    hi = max(bounds["tx"][1], lo + 1e-6)
    tx = rng.uniform(lo, hi)
    return float(bx), float(by), float(yaw), float(tx), float(ty)


# default randomization ranges (training distribution, identical to P2 round)
TRAIN_BLOCK_X = (-0.25, -0.13)
TRAIN_BLOCK_Y = (-0.07, 0.09)
TRAIN_BASKET_X = (0.03, 0.09)
TRAIN_BASKET_Y = (-0.03, 0.04)
TRAIN_YAW_DEG = (-20.0, 20.0)
TRAIN_BOUNDS = {"bx": TRAIN_BLOCK_X, "by": TRAIN_BLOCK_Y, "yaw": TRAIN_YAW_DEG,
                "tx": TRAIN_BASKET_X, "ty": TRAIN_BASKET_Y}


def sample_params(rng, dist="train"):
    if dist == "train":
        return sample_from_bounds(rng, TRAIN_BOUNDS)
    raise ValueError(dist)


def yaw_quat(yaw_rad):
    return np.array([math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0)])


def quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rot_from_yaw_deg(yaw_deg):
    phi = math.radians(yaw_deg)
    cy = np.array([math.cos(phi), math.sin(phi), 0.0])
    cz = np.array([0.0, 0.0, -1.0])
    cx = np.cross(cy, cz)
    return np.column_stack([cx, cy, cz])


def rot_err(R_des, Rc):
    Re = R_des @ Rc.T
    cosang = min(1.0, max(-1.0, (float(np.trace(Re)) - 1.0) / 2.0))
    ang = math.acos(cosang)
    if ang < 1e-6:
        return np.zeros(3), 0.0
    axis = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / (2.0 * math.sin(ang) + 1e-9)
    return axis * ang, ang


_READY_CACHE = {}


def get_ready_q():
    if "q" in _READY_CACHE:
        return _READY_CACHE["q"]
    from ik_controller import DualPiperIK
    m = mujoco.MjModel.from_xml_path(XML_PATH)
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    q, pe, ra = ik.solve_ik("L", READY_POS, 0.0)
    _READY_CACHE["q"] = (np.array(q, dtype=np.float64), pe, ra)
    return _READY_CACHE["q"]


class PiperVecEnv:
    def __init__(self, n_envs=1):
        self.m = mujoco.MjModel.from_xml_path(XML_PATH)
        self.n = n_envs
        m = self.m
        self.datas = [mujoco.MjData(m) for _ in range(n_envs)]
        self.ik_datas = [mujoco.MjData(m) for _ in range(n_envs)]
        for d in self.ik_datas:
            mujoco.mj_resetData(m, d)
        jn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        an = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
        bn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        self.qL = [m.jnt_qposadr[jn(f"L_joint{i}")] for i in range(1, 7)]
        self.dL = [m.jnt_dofadr[jn(f"L_joint{i}")] for i in range(1, 7)]
        self.sL7 = m.jnt_qposadr[jn("L_joint7")]
        self.dsL7 = m.jnt_dofadr[jn("L_joint7")]
        self.aL = [an(f"L_act{i}") for i in range(1, 9)]
        self.qR = [m.jnt_qposadr[jn(f"R_joint{i}")] for i in range(1, 7)]
        self.dR = [m.jnt_dofadr[jn(f"R_joint{i}")] for i in range(1, 7)]
        self.sR7 = m.jnt_qposadr[jn("R_joint7")]
        self.aR = [an(f"R_act{i}") for i in range(1, 9)]
        self.qlo = np.array([m.jnt_range[jn(f"L_joint{i}")][0] for i in range(1, 7)])
        self.qhi = np.array([m.jnt_range[jn(f"L_joint{i}")][1] for i in range(1, 7)])
        self.tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "L_tcp")
        self.b_blk = bn("yellow_block")
        self.b_bas = bn("white_basket")
        jb = m.body_jntadr[self.b_blk]
        self.blk_q = m.jnt_qposadr[jb]
        self.blk_d = m.jnt_dofadr[jb]
        js = m.body_jntadr[self.b_bas]
        self.bas_q = m.jnt_qposadr[js]
        self.bas_d = m.jnt_dofadr[js]
        q_ready, pe, ra = get_ready_q()
        self.q_ready = q_ready
        self.ready_ik_err = (pe, ra)
        self.p_ref = np.zeros((n_envs, 3))
        self.yaw_ref = np.zeros(n_envs)
        self.grasped = np.zeros(n_envs, dtype=bool)
        self.prev_phi = np.zeros(n_envs)
        self.steps = np.zeros(n_envs, dtype=np.int32)
        self.block_xy = np.zeros((n_envs, 2))
        self.block_yaw = np.zeros(n_envs)
        self.basket_xy = np.zeros((n_envs, 2))
        self.grip_cmd = np.ones(n_envs)
        self.exp_hold = np.zeros(n_envs, dtype=np.int32)
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

    # ---------------- reset ----------------
    def reset(self, i, bx, by, yaw_deg, tx, ty, settle=10):
        m, d = self.m, self.datas[i]
        mujoco.mj_resetData(m, d)
        for k in range(6):
            d.qpos[self.qR[k]] = Q_HOME_R[k]
            d.ctrl[self.aR[k]] = Q_HOME_R[k]
        d.qpos[self.sR7] = GRIP_MAX
        d.ctrl[self.aR[6]] = GRIP_MAX
        d.ctrl[self.aR[7]] = -GRIP_MAX
        for k in range(6):
            d.qpos[self.qL[k]] = self.q_ready[k]
            d.ctrl[self.aL[k]] = self.q_ready[k]
        d.qpos[self.sL7] = GRIP_MAX
        d.ctrl[self.aL[6]] = GRIP_MAX
        d.ctrl[self.aL[7]] = -GRIP_MAX
        d.qpos[self.blk_q:self.blk_q + 3] = [bx, by, BLOCK_HZ + 0.0005]
        d.qpos[self.blk_q + 3:self.blk_q + 7] = yaw_quat(math.radians(yaw_deg))
        d.qvel[self.blk_d:self.blk_d + 6] = 0.0
        d.qpos[self.bas_q:self.bas_q + 3] = [tx, ty, 0.0]
        d.qpos[self.bas_q + 3:self.bas_q + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[self.bas_d:self.bas_d + 6] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(settle):
            mujoco.mj_step(m, d)
        self.p_ref[i] = d.site_xpos[self.tcp].copy()
        self.yaw_ref[i] = 0.0
        self.grasped[i] = False
        self.prev_phi[i] = 0.0
        self.steps[i] = 0
        self.block_xy[i] = (bx, by)
        self.block_yaw[i] = yaw_deg
        self.basket_xy[i] = (tx, ty)
        self.grip_cmd[i] = 1.0
        self.exp_hold[i] = 0
        return self.obs(i)

    # ---------------- observation ----------------
    def obs(self, i):
        d = self.datas[i]
        tcp = d.site_xpos[self.tcp]
        blk = d.xpos[self.b_blk]
        bas = d.xpos[self.b_bas]
        q = [d.qpos[a] for a in self.qL]
        v = [d.qvel[a] for a in self.dL]
        grip_open = d.qpos[self.sL7] / GRIP_MAX
        byaw = quat_yaw(d.qpos[self.blk_q + 3:self.blk_q + 7])
        o = np.empty(OB_LEN, dtype=np.float32)
        o[0:6] = q
        o[6:12] = np.array(v, dtype=np.float64) * 0.1
        o[12:15] = tcp
        o[15] = grip_open
        o[16:19] = blk - tcp
        o[19:21] = bas[:2] - tcp[:2]
        o[21:23] = bas[:2]
        o[23] = blk[2]
        o[24] = byaw
        o[25] = self.grip_cmd[i]
        o[26] = math.radians(self.yaw_ref[i])
        return o

    # ---------------- inverse kinematics ----------------
    def _ik_solve(self, i, target, yaw_deg, q0, iters=22, w_rot=0.05):
        m = self.m
        d = self.ik_datas[i]
        q = np.array(q0, dtype=np.float64)
        R_des = rot_from_yaw_deg(yaw_deg)
        for it in range(iters):
            for k in range(6):
                d.qpos[self.qL[k]] = q[k]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = target - d.site_xpos[self.tcp]
            er, ang = rot_err(R_des, d.site_xmat[self.tcp].reshape(3, 3))
            if float(np.dot(ep, ep)) < 1e-6 and ang < 0.02:
                break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.tcp)
            Jp = self._jacp[:, self.dL]
            Jr = self._jacr[:, self.dL]
            e = np.concatenate([ep, w_rot * er])
            J = np.vstack([Jp, w_rot * Jr])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(6), e)
            dq = np.clip(dq, -0.35, 0.35)
            q = np.clip(q + dq, self.qlo, self.qhi)
        for k in range(6):
            d.qpos[self.qL[k]] = q[k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ep = target - d.site_xpos[self.tcp]
        er, ang = rot_err(R_des, d.site_xmat[self.tcp].reshape(3, 3))
        score = float(np.linalg.norm(ep)) + 0.02 * ang
        return q, float(np.linalg.norm(ep)), ang, score

    def _fast_ik(self, i, target, yaw_deg):
        sd = self.datas[i]
        qcur = np.array([sd.qpos[a] for a in self.qL])
        q, pe, ang, sc = self._ik_solve(i, target, yaw_deg, qcur, w_rot=0.05)
        if pe > 0.006 or ang > 0.25:
            q2, pe2, ang2, sc2 = self._ik_solve(i, target, yaw_deg, self.q_ready, w_rot=0.05)
            if sc2 < sc:
                q, pe, ang, sc = q2, pe2, ang2, sc2
        return q

    # ---------------- env step ----------------
    def step(self, i, a):
        """a: 6-dim in [-1,1]: [dx,dy,dz, grip(-1 close/+1 open), yaw_deg/45, reserved]"""
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        self.p_ref[i] = np.clip(self.p_ref[i] + a[:3] * STEP_POS, POS_LOW, POS_HIGH)
        self.yaw_ref[i] = float(a[4] * YAW_MAX_DEG)
        grip_cmd = min(1.0, max(0.0, 0.5 * float(a[3]) + 0.5))
        self.grip_cmd[i] = grip_cmd
        d = self.datas[i]
        m = self.m
        q_goal = self._fast_ik(i, self.p_ref[i], self.yaw_ref[i])
        for k in range(6):
            d.ctrl[self.aL[k]] = q_goal[k]
        d.ctrl[self.aL[6]] = grip_cmd * GRIP_MAX
        d.ctrl[self.aL[7]] = -grip_cmd * GRIP_MAX
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
        self.steps[i] += 1
        o = self.obs(i)
        r, done, info = self._reward(i, grip_cmd)
        info["timeout"] = bool(done and not info["success"] and not info["oob"])
        return o, r, done, info

    def _reward(self, i, grip_cmd):
        d = self.datas[i]
        tcp = d.site_xpos[self.tcp]
        blk = d.xpos[self.b_blk]
        bas = d.xpos[self.b_bas]
        dist_ee = float(np.linalg.norm(blk - tcp))
        r = -1.2 * min(dist_ee, 0.6) - 0.01
        if (not self.grasped[i]) and grip_cmd < 0.3 and blk[2] > 0.06 and float(np.linalg.norm(blk[:2] - tcp[:2])) < 0.07:
            self.grasped[i] = True
            r += 2.0
        if self.grasped[i]:
            drop = np.array([bas[0], bas[1], 0.125])
            phi = -1.5 * float(np.linalg.norm(blk - drop))
            r += phi - self.prev_phi[i]
            self.prev_phi[i] = phi
        success = False
        oob = False
        in_x = abs(blk[0] - bas[0]) < 0.135
        in_y = abs(blk[1] - bas[1]) < 0.155
        up = d.xmat[self.b_bas][8] > 0.9
        released = (grip_cmd > 0.5) or (dist_ee > 0.055)
        bvel = float(np.linalg.norm(d.cvel[self.b_blk][3:6]))
        if in_x and in_y and 0.0 < blk[2] < 0.085 and up and released and bvel < 0.15:
            success = True
            r += 10.0
        if blk[2] < -0.03 or abs(blk[0]) > 0.6 or abs(blk[1]) > 0.45:
            oob = True
            r -= 2.0
        done = success or oob or self.steps[i] >= MAX_STEPS
        info = {"success": success, "oob": oob, "dist_ee": dist_ee,
                "blk_z": float(blk[2]), "grasped": bool(self.grasped[i])}
        return float(r), bool(done), info

    # ---------------- expert controller (same obs/action interface) ----------------
    def expert_label(self, i, phase, hold):
        """Stateless w.r.t. env counters: returns (action[6], next_phase, next_hold).
        Identical state machine to expert_action, but `hold` is passed in so it can
        be used as the DAgger expert oracle on arbitrary policy-visited states."""
        d = self.datas[i]
        blk = d.xpos[self.b_blk]
        tcp = d.site_xpos[self.tcp]
        bas = d.xpos[self.b_bas]
        p = self.p_ref[i]
        byaw = math.degrees(quat_yaw(d.qpos[self.blk_q + 3:self.blk_q + 7]))
        yaw_act = float(np.clip(byaw / YAW_MAX_DEG, -1.0, 1.0))
        xy_err_b = float(np.linalg.norm(tcp[:2] - blk[:2]))
        if phase == 0:      # approach above block
            goal = np.array([blk[0], blk[1], 0.135])
            grip = 1.0
            if np.linalg.norm(tcp - goal) < 0.015 and np.linalg.norm(p - goal) < 0.02:
                phase = 1
        elif phase == 1:    # descend to grasp height
            goal = np.array([blk[0], blk[1], 0.050])
            grip = 1.0
            if abs(tcp[2] - 0.050) < 0.010 and xy_err_b < 0.012 and np.linalg.norm(p - goal) < 0.02:
                phase = 2
                hold = 0
        elif phase == 2:    # close gripper
            goal = np.array([p[0], p[1], 0.050])
            grip = -1.0
            hold += 1
            if hold >= 10:
                phase = 3
        elif phase == 3:    # lift
            goal = np.array([p[0], p[1], 0.165])
            grip = -1.0
            if tcp[2] > 0.150 and np.linalg.norm(p - goal) < 0.02:
                phase = 4
        elif phase == 4:    # transfer above basket
            goal = np.array([bas[0], bas[1], 0.165])
            grip = -1.0
            if abs(tcp[0] - bas[0]) < 0.07 and abs(tcp[1] - bas[1]) < 0.03 and np.linalg.norm(p - goal) < 0.02:
                phase = 5
        elif phase == 5:    # lower into basket
            goal = np.array([bas[0], bas[1], 0.118])
            grip = -1.0
            if tcp[2] < 0.130 and np.linalg.norm(p - goal) < 0.02:
                phase = 6
                hold = 0
        elif phase == 6:    # open gripper
            goal = np.array([p[0], p[1], 0.118])
            grip = 1.0
            hold += 1
            if hold >= 10:
                phase = 7
        else:               # retreat
            goal = np.array([bas[0], bas[1], 0.22])
            grip = 1.0
        delta = np.clip((goal - p) / STEP_POS, -1.0, 1.0)
        act = np.array([delta[0], delta[1], delta[2], grip, yaw_act, 0.0])
        return act, phase, hold

    def expert_action(self, i, phase):
        act, phase, hold = self.expert_label(i, phase, int(self.exp_hold[i]))
        self.exp_hold[i] = hold
        return act, phase

    # ---------------- robust state-feedback oracle (DAgger labeler) ----------------
    def expert_oracle(self, i, mode, hold):
        """Robust expert used as the DAgger oracle on arbitrary policy-visited states.
        Modes: 0 approach/grasp, 1 close-wait, 2 lift, 3 carry to basket, 4 release-wait, 5 retreat.
        Mode transitions are inferred from the actual block/tcp/basket state (plus small
        hold counters), so the oracle never stalls on timing mismatches with the policy."""
        d = self.datas[i]
        blk = d.xpos[self.b_blk]
        tcp = d.site_xpos[self.tcp]
        bas = d.xpos[self.b_bas]
        p = self.p_ref[i]
        byaw = math.degrees(quat_yaw(d.qpos[self.blk_q + 3:self.blk_q + 7]))
        yaw_act = float(np.clip(byaw / YAW_MAX_DEG, -1.0, 1.0))
        dxy = float(np.linalg.norm(tcp[:2] - blk[:2]))
        p_xy_b = float(np.linalg.norm(p[:2] - blk[:2]))
        in_basket_xy = (abs(blk[0] - bas[0]) < 0.135 and abs(blk[1] - bas[1]) < 0.155)
        if mode == 0:
            if blk[2] > 0.045 and dxy < 0.055:
                mode = 2 if tcp[2] < 0.150 else 3
                hold = 0
        elif mode == 2:
            if blk[2] > 0.045 and tcp[2] > 0.145 and p[2] > 0.150:
                mode = 3
            elif blk[2] < 0.040 and tcp[2] > 0.110:
                mode = 0
        elif mode == 3:
            if blk[2] < 0.040 and tcp[2] > 0.110 and not in_basket_xy:
                mode = 0

        if mode == 0:
            if dxy > 0.012 or p_xy_b > 0.020:
                if tcp[2] < 0.075:
                    goal = np.array([p[0], p[1], 0.135])
                    grip = 1.0
                else:
                    goal = np.array([blk[0], blk[1], 0.135])
                    grip = 1.0
            elif tcp[2] > 0.062 or p[2] > 0.062:
                goal = np.array([blk[0], blk[1], 0.050])
                grip = 1.0
            else:
                mode = 1
                hold = 0
                goal = np.array([p[0], p[1], 0.050])
                grip = -1.0
        if mode == 1:
            hold += 1
            goal = np.array([p[0], p[1], 0.050])
            grip = -1.0
            if blk[2] > 0.045 and dxy < 0.055:
                mode = 3 if tcp[2] >= 0.150 else 2
                hold = 0
            elif hold >= 10:
                mode = 2
                hold = 0
        elif mode == 2:
            goal = np.array([p[0], p[1], 0.165])
            grip = -1.0
            if blk[2] > 0.045 and tcp[2] > 0.145 and p[2] > 0.150:
                mode = 3
        elif mode == 3:
            near_bas = (np.linalg.norm(tcp[:2] - bas[:2]) <= 0.030 and np.linalg.norm(p[:2] - bas[:2]) <= 0.035)
            if blk[2] < 0.040 and tcp[2] > 0.110 and not in_basket_xy:
                mode = 0
                goal = np.array([blk[0], blk[1], 0.165])
                grip = 1.0
            elif not near_bas:
                if tcp[2] < 0.145 or p[2] < 0.150:
                    goal = np.array([p[0], p[1], 0.165])
                    grip = -1.0
                else:
                    goal = np.array([bas[0], bas[1], 0.165])
                    grip = -1.0
            elif tcp[2] > 0.128 or p[2] > 0.130:
                goal = np.array([bas[0], bas[1], 0.118])
                grip = -1.0
            else:
                mode = 4
                hold = 0
                goal = np.array([p[0], p[1], 0.118])
                grip = 1.0
        elif mode == 4:
            hold += 1
            goal = np.array([p[0], p[1], 0.118])
            grip = 1.0
            if hold >= 10:
                mode = 5
                hold = 0
        elif mode == 5:
            hold += 1
            goal = np.array([p[0], p[1], 0.220])
            grip = 1.0
            if blk[2] < 0.040 and tcp[2] > 0.185 and not in_basket_xy and hold > 12:
                mode = 0
        delta = np.clip((goal - p) / STEP_POS, -1.0, 1.0)
        act = np.array([delta[0], delta[1], delta[2], grip, yaw_act, 0.0])
        return act, mode, hold
