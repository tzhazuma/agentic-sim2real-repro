# -*- coding: utf-8 -*-
import math
import numpy as np
import mujoco

Q_HOME = {
    "L": np.deg2rad(np.array([-10.0, 85.0, -65.0, 0.0, 40.0, 0.0])),
    "R": np.deg2rad(np.array([10.0, 85.0, -65.0, 0.0, 40.0, 0.0])),
}

class DualPiperIK:
    def __init__(self, m, d):
        self.m = m; self.d = d
        self.qadr = {"L": [], "R": []}
        self.dadr = {"L": [], "R": []}
        self.aid = {"L": [], "R": []}
        self.base_pos = {}; self.base_yaw = {}
        for side, pref, bname in [("L", "L_", "baseL"), ("R", "R_", "baseR")]:
            for j in range(1, 9):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}joint{j}")
                self.qadr[side].append(m.jnt_qposadr[jid])
                self.dadr[side].append(m.jnt_dofadr[jid])
                self.aid[side].append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pref}act{j}"))
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            self.base_pos[side] = m.body_pos[bid].copy()
            qw, qx, qy, qz = m.body_quat[bid]
            self.base_yaw[side] = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
        self.sid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_tcp") for s in ("L", "R")}
        self.q_low = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")][0] for i in range(1,7)])
        self.q_high = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")][1] for i in range(1,7)])
        self.d_ik = mujoco.MjData(m)
        # open range of joint3 slightly negative bound consistent with dataset (urdf -2.967..0 already allows -123deg? dataset q3 min -108 deg = -1.88 rad ok)

    def set_gripper(self, side, open_frac):
        stroke = float(np.clip(open_frac, 0.0, 1.0)) * 0.035
        self.d.ctrl[self.aid[side][6]] = stroke
        self.d.ctrl[self.aid[side][7]] = -stroke

    def init_home(self):
        self.d.qpos[:] = 0.0
        mujoco.mj_resetData(self.m, self.d)
        for s in ("L", "R"):
            for i in range(6):
                self.d.qpos[self.qadr[s][i]] = Q_HOME[s][i]
                self.d.ctrl[self.aid[s][i]] = Q_HOME[s][i]
            self.set_gripper(s, 1.0)
        mujoco.mj_forward(self.m, self.d)
        self.settle(20)

    def _rot_err(self, R_des, Rc):
        Re = R_des @ Rc.T
        cosang = min(1.0, max(-1.0, (float(np.trace(Re)) - 1.0)/2.0))
        ang = math.acos(cosang)
        if ang < 1e-6:
            return np.zeros(3), 0.0
        axis = np.array([Re[2,1]-Re[1,2], Re[0,2]-Re[2,0], Re[1,0]-Re[0,1]]) / (2.0*math.sin(ang) + 1e-9)
        return axis*ang, ang

    def solve_ik(self, side, target_pos, jaw_angle_deg=0.0, w_rot=0.35):
        m = self.m
        target_pos = np.array(target_pos, dtype=float)
        phi = math.radians(jaw_angle_deg)
        cy = np.array([math.cos(phi), math.sin(phi), 0.0])
        cz = np.array([0.0, 0.0, -1.0])
        cx = np.cross(cy, cz)
        R_des = np.column_stack([cx, cy, cz])
        bx, by = self.base_pos[side][0], self.base_pos[side][1]
        q1_base = math.degrees(math.atan2(target_pos[1]-by, target_pos[0]-bx) - self.base_yaw[side])
        qcur = np.array([self.d.qpos[a] for a in self.qadr[side][:6]])

        # random FK sampling to find good seeds near target position (avoids local branch traps)
        rng = np.random.default_rng(0)
        N = 900
        qs_rand = np.column_stack([
            rng.uniform(-0.7, 0.7, N),
            rng.uniform(0.4, 2.2, N),
            rng.uniform(-2.0, -0.4, N),
            rng.uniform(-0.6, 0.6, N),
            rng.uniform(-1.15, 1.15, N),
            rng.uniform(-1.5, 1.5, N),
        ])
        qs_rand = np.clip(qs_rand, self.q_low, self.q_high)
        di = self.d_ik
        # set other arm to home in di so it doesn't block anything (not used for jac anyway)
        pts = []
        for r in range(0, N, 3):  # evaluate subset of 300 for speed, or all 900 in batch loop (900*0.3ms=0.3s per call -> use 300)
            di.qpos[self.qadr[side][:6]] = qs_rand[r]
            mujoco.mj_forward(m, di)
            pts.append(di.site_xpos[self.sid[side]].copy())
        pts = np.array(pts)
        cand = qs_rand[::3]
        dists = np.linalg.norm(pts - target_pos[None, :], axis=1)
        idx_near = np.argsort(dists)[:8]
        seeds_list = [list(qcur)]
        for j in idx_near:
            seeds_list.append(list(np.rad2deg(cand[j])))
        # also add q1-aligned heuristic seeds
        seeds_list += [
            [q1_base, 105, -75, 0, 50, 0],
            [q1_base, 120, -90, 0, 50, 0],
        ]
        best = None
        di = self.d_ik
        for w in (w_rot, 0.15):
            for sd in seeds_list:
                q = np.clip(np.deg2rad(sd), self.q_low, self.q_high)
                for it in range(45):
                    di.qpos[self.qadr[side][:6]] = q
                    # keep other arm at current pose to avoid self-collision? kinematics only cares about this arm
                    mujoco.mj_forward(m, di)
                    jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
                    mujoco.mj_jacSite(m, di, jacp, jacr, self.sid[side])
                    Jp = jacp[:, self.dadr[side][:6]]
                    Jr = jacr[:, self.dadr[side][:6]]
                    ep = target_pos - di.site_xpos[self.sid[side]]
                    er, ang = self._rot_err(R_des, di.site_xmat[self.sid[side]].reshape(3,3))
                    e = np.concatenate([ep, w*er])
                    J = np.vstack([Jp, w*Jr])
                    dq = J.T @ np.linalg.solve(J @ J.T + (0.04**2)*np.eye(6), e)
                    dq = np.clip(dq, -0.25, 0.25)
                    q = np.clip(q + dq, self.q_low, self.q_high)
                    if np.linalg.norm(ep) < 0.002 and ang < 0.08:
                        break
                pe = float(np.linalg.norm(target_pos - di.site_xpos[self.sid[side]]))
                _, ra = self._rot_err(R_des, di.site_xmat[self.sid[side]].reshape(3,3))
                score = pe + 0.05*ra + 0.002*float(np.linalg.norm(q - qcur))
                if best is None or score < best[0]:
                    best = (score, q.copy(), pe, ra)
            if best[2] < 0.006 and best[3] < 0.25:
                break
        return best[1], best[2], best[3]

    def move_to(self, side, target_pos, jaw_angle_deg=0.0, grip_open=None, tol=0.01, max_ticks=80, substeps=15):
        if grip_open is not None:
            self.set_gripper(side, grip_open)
        q_goal, ik_pe, ik_ra = self.solve_ik(side, target_pos, jaw_angle_deg)
        q_start = np.array([self.d.qpos[a] for a in self.qadr[side][:6]])
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_interp = max(8, int(math.ceil(math.degrees(max_dj) / 3.5)))  # ~3.5 deg per 0.03s tick -> ~116 deg/s joint speed
        for k in range(1, n_interp+1):
            alpha = k / n_interp
            qk = q_start*(1-alpha) + q_goal*alpha
            for i in range(6):
                self.d.ctrl[self.aid[side][i]] = qk[i]
            self.step_ticks(1, substeps)
        self.step_ticks(8, substeps)  # settle at goal
        p_err = float(np.linalg.norm(np.array(target_pos) - self.d.site_xpos[self.sid[side]]))
        return p_err < tol, p_err

    def step_ticks(self, n_ticks, substeps=15):
        for _ in range(n_ticks):
            for _ in range(substeps):
                mujoco.mj_step(self.m, self.d)

    def settle(self, n_ticks=20):
        self.step_ticks(n_ticks)

    def hold_home(self, side=None):
        for s in ([side] if side else ["L", "R"]):
            for i in range(6):
                self.d.ctrl[self.aid[s][i]] = Q_HOME[s][i]
            self.set_gripper(s, 1.0)
        self.step_ticks(20, 15)

    def pick_and_place(self, side, pick_xy, place_xy, grasp_z=0.05, drop_z=0.16, jaw_angle_deg=0.0, hover_z=0.20):
        px, py = pick_xy; tx, ty = place_xy
        _, e1 = self.move_to(side, [px, py, hover_z], jaw_angle_deg, grip_open=1.0)
        _, e2 = self.move_to(side, [px, py, grasp_z], jaw_angle_deg, grip_open=1.0)
        self.set_gripper(side, 0.0)
        self.settle(18)
        self.move_to(side, [px, py, hover_z], jaw_angle_deg)
        self.move_to(side, [tx, ty, hover_z], jaw_angle_deg)
        self.move_to(side, [tx, ty, drop_z], jaw_angle_deg)
        self.set_gripper(side, 1.0)
        self.settle(15)
        self.move_to(side, [tx, ty, 0.22], jaw_angle_deg)
        self.hold_home(side)
        return {"hover_err_m": round(e1,4), "grasp_err_m": round(e2,4), "sim_time_s": round(float(self.d.time), 2)}

    def body_pos(self, name):
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.d.xpos[bid].copy()
