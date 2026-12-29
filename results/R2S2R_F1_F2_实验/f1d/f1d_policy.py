"""F1D RUABench scripted vision / state policies.

Policies:
  * zero:  hold measured joint pose (official baseline).
  * ctr01: closed-loop visual-servo parcel pick-and-place for C-TR-01 using
           external camera detection + wrist-camera refinement + analytic
           Panda FK/IK (joint_abs actions).
  * wu12:  press the two routing buttons for W-U12, then wait for ball
           release / routing.
  * *_slow: identical policy with an added fixed inference delay (sleep per
           predict call) to probe the realtime timing protocol.
"""

import atexit
import json
import math
import os
import random
import time

import cv2
import numpy as np

from ruabench.runner.vla_adapter import VLAAdapter

# ---------------------------------------------------------------------------
# quaternion / rotation helpers (wxyz)
# ---------------------------------------------------------------------------


def q2R(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def R_to_rotvec(R):
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-7:
        return np.zeros(3)
    s = 2.0 * math.sin(ang)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / s
    return axis * ang


def rotvec_to_R(v):
    ang = float(np.linalg.norm(v))
    if ang < 1e-9:
        return np.eye(3)
    k = np.asarray(v, float) / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


# ---------------------------------------------------------------------------
# Franka Panda kinematics (base -> panda_hand frame, measured-verified)
# ---------------------------------------------------------------------------

JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ]
)
_DH_TAB = [
    (0.0, 0.0, 0.333),
    (-math.pi / 2, 0.0, 0.0),
    (math.pi / 2, 0.0, 0.316),
    (math.pi / 2, 0.0825, 0.0),
    (-math.pi / 2, -0.0825, 0.384),
    (math.pi / 2, 0.0, 0.0),
    (math.pi / 2, 0.088, 0.0),
]
_RZ_OFF = np.array(
    [
        [math.cos(-math.pi / 4), -math.sin(-math.pi / 4), 0.0, 0.0],
        [math.sin(-math.pi / 4), math.cos(-math.pi / 4), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _dh(alpha, a, d, theta):
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -sa * d],
            [st * sa, ct * sa, ca, ca * d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def panda_fk(q):
    T = np.eye(4)
    for (alpha, a, d), qi in zip(_DH_TAB, q):
        T = T @ _dh(alpha, a, d, float(qi))
    return T @ _dh(0.0, 0.0, 0.107, 0.0) @ _RZ_OFF


def panda_ik(pos, R_target, q0, iters=80, damping=0.05):
    q = np.asarray(q0, float).copy()
    pos = np.asarray(pos, float)
    for _ in range(iters):
        T = panda_fk(q)
        Rc = T[:3, :3]
        ep = pos - T[:3, 3]
        er = 0.5 * (
            np.cross(Rc[:, 0], R_target[:, 0])
            + np.cross(Rc[:, 1], R_target[:, 1])
            + np.cross(Rc[:, 2], R_target[:, 2])
        )
        if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
            break
        J = np.zeros((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-4
            T2 = panda_fk(q + dq)
            R2 = T2[:3, :3]
            J[:3, j] = (T2[:3, 3] - T[:3, 3]) / 1e-4
            J[3:, j] = (
                0.5
                * (
                    np.cross(Rc[:, 0], R2[:, 0])
                    + np.cross(Rc[:, 1], R2[:, 1])
                    + np.cross(Rc[:, 2], R2[:, 2])
                )
                / 1e-4
            )
        dq = J.T @ np.linalg.solve(J @ J.T + damping * damping * np.eye(6), np.concatenate([ep, er]))
        m = float(np.max(np.abs(dq)))
        if m > 0.35:
            dq *= 0.35 / m
        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    T = panda_fk(q)
    ep = float(np.linalg.norm(pos - T[:3, 3]))
    er = float(
        np.linalg.norm(
            0.5
            * (
                np.cross(T[:3, 0], R_target[:, 0])
                + np.cross(T[:3, 1], R_target[:, 1])
                + np.cross(T[:3, 2], R_target[:, 2])
            )
        )
    )
    return q, ep, er


def _build_ik_seeds():
    seeds = [
        [0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741],
        [-0.2, 0.9, -0.1, -1.6, 0.1, 2.4, 0.4],
        [-0.23, 1.12, -0.34, -1.22, 0.41, 2.28, 0.13],
        [-0.22, 1.32, -0.59, -0.95, 0.68, 2.1, 0.01],
        [-0.01, 0.85, 0.02, -1.7, -0.03, 2.55, 0.81],
        [-0.05, 0.4, 0.0, -2.8, 0.0, 3.2, 0.7],
        [-0.16, 0.81, 0.65, -2.09, -0.96, 2.57, 1.99],
        [0.14, 0.79, -0.62, -2.11, 0.92, 2.6, -0.39],
    ]
    rng = random.Random(0)
    for _ in range(10):
        seeds.append(
            [
                rng.uniform(JOINT_LIMITS[j, 0] * 0.75, JOINT_LIMITS[j, 1] * 0.75)
                for j in range(7)
            ]
        )
    return [np.array(s, float) for s in seeds]


_IK_SEEDS = _build_ik_seeds()


def panda_ik_best(pos, R_target, q_cur):
    """Return (q, residual_score) for a base-frame pose; prefers q_cur branch."""
    q, ep, er = panda_ik(pos, R_target, q_cur, iters=40)
    best = (q, ep + 0.03 * er)
    if ep < 0.015 and er < 0.06:
        return best
    for seed in _IK_SEEDS:
        q2, ep2, er2 = panda_ik(pos, R_target, seed, iters=45)
        score = ep2 + 0.03 * er2
        if score < best[1]:
            best = (q2, score)
        if ep2 < 0.008 and er2 < 0.03:
            break
    return best


R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])

# ---------------------------------------------------------------------------
# camera geometry
# ---------------------------------------------------------------------------

EXT_POS = np.array([1.35, 0.0, 1.55])
EXT_R = q2R([0.573634850322232, 0.4134526073152648, 0.4134526073152648, 0.573634850322232])
EXT_F = 480.0 / (2.0 * math.tan(math.radians(42.0) / 2.0))
WRIST_POS_IN_HAND = np.array([0.055, 0.0, 0.025])
WRIST_R_IN_HAND = q2R([0.0, 0.7071067811865476, 0.7071067811865476, 0.0])
WRIST_F = 480.0 / (2.0 * math.tan(math.radians(110.0) / 2.0))
IMG_W, IMG_H = 640, 480


def ext_unproject(u, v, z_plane):
    d = EXT_R @ np.array([(u - IMG_W / 2.0) / EXT_F, -(v - IMG_H / 2.0) / EXT_F, -1.0])
    if d[2] >= -1e-6:
        return None
    t = (z_plane - EXT_POS[2]) / d[2]
    p = EXT_POS + t * d
    return float(p[0]), float(p[1])


def detect_external_parcels(img):
    """Detect bright parcel blobs on the dark conveyor belt (RGB image)."""
    y0, y1 = 330, 384
    roi = img[y0:y1].astype(np.float32)
    g = roi.mean(axis=2)
    mx = roi.max(axis=2)
    mn = roi.min(axis=2)
    sat = mx - mn
    mask = (((g > 112) & (sat > 12)) | (g > 172)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 180 or h < 10 or w < 10 or w > 150:
            continue
        if y + h >= (y1 - y0 - 2):
            continue
        u = float(cent[i][0])
        v = float(cent[i][1] + y0)
        if u < 2 or u > IMG_W - 2:
            continue
        uv = ext_unproject(u, v, 0.865)
        if uv is None:
            continue
        _, yw = uv
        if yw > 0.42 or yw < -0.78:
            continue
        out.append({"u": u, "v": v, "w": w, "h": h, "area": area, "y": yw})
    out.sort(key=lambda d: d["y"])
    return out


def detect_wrist_parcel(img, obs):
    """Return world (x, y) of the largest bright blob seen by the wrist camera."""
    robot = obs["robots"]["panda"]
    hp = np.array(robot["state"]["hand_position"], float)
    hq = np.array(robot["state"]["hand_quaternion"], float)
    Rwh = q2R(hq)
    if Rwh[2, 2] > -0.75:
        return None
    Rcam = Rwh @ WRIST_R_IN_HAND
    pcam = hp + Rwh @ WRIST_POS_IN_HAND
    v0, v1 = 30, 345
    u0, u1 = 30, 610
    sub = img[v0:v1, u0:u1].astype(np.float32)
    g = sub.mean(axis=2)
    mx = sub.max(axis=2)
    mn = sub.min(axis=2)
    sat = mx - mn
    mask = (((g > 105) & (sat > 12)) | (g > 165)).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 600 or w < 18 or h < 18:
            continue
        if w > 500 or h > 300:
            continue
        u = float(x + w / 2.0 + u0)
        v = float(y + h / 2.0 + v0)
        d_cam = np.array([(u - IMG_W / 2.0) / WRIST_F, -(v - IMG_H / 2.0) / WRIST_F, -1.0])
        d_w = Rcam @ d_cam
        if d_w[2] >= -0.05:
            continue
        t = (0.883 - pcam[2]) / d_w[2]
        p = pcam + t * d_w
        cand = {"x": float(p[0]), "y": float(p[1]), "area": area, "w": w, "h": h, "u": u, "v": v}
        if best is None or area > best["area"]:
            best = cand
    return best


# ---------------------------------------------------------------------------
# common policy base: timing stats, image dumps, chunk planning
# ---------------------------------------------------------------------------


class PolicyBase:
    def __init__(self, chunk=4):
        self.chunk = int(chunk)
        self.calls = 0
        self.durations = []
        self.phase_log = []
        self.debug = []
        self._dump_dir = os.environ.get("F1D_DUMP_DIR", "")
        calls = os.environ.get("F1D_DUMP_CALLS", "0,10,25,50,100,150,200,300,400,500")
        self._dump_calls = set(int(x) for x in calls.split(",") if x.strip())
        self._stats_file = os.environ.get("F1D_POLICY_STATS", "")
        atexit.register(self._flush_stats)

    def _flush_stats(self):
        if not self._stats_file:
            return
        d = np.array(self.durations, dtype=float)
        summary = {
            "calls": int(len(d)),
            "mean_s": float(d.mean()) if len(d) else None,
            "p50_s": float(np.percentile(d, 50)) if len(d) else None,
            "p95_s": float(np.percentile(d, 95)) if len(d) else None,
            "max_s": float(d.max()) if len(d) else None,
            "phases": self.phase_log,
            "debug": self.debug[-400:],
        }
        try:
            os.makedirs(os.path.dirname(self._stats_file), exist_ok=True)
            with open(self._stats_file, "w") as f:
                json.dump(summary, f, indent=1)
        except Exception:
            pass

    def _maybe_dump(self, obs):
        if not self._dump_dir or self.calls not in self._dump_calls:
            return
        try:
            os.makedirs(self._dump_dir, exist_ok=True)
            for name, img in obs.get("images", {}).items():
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(self._dump_dir, f"call{self.calls:04d}_{name}.png"), bgr)
        except Exception:
            pass

    @staticmethod
    def _robot(obs):
        return obs["robots"]["panda"]

    @staticmethod
    def _world_frame(obs):
        robot = obs["robots"]["panda"]
        bp = robot.get("base_pose", {}) or {}
        bpos = np.array(bp.get("position_m", [-0.56288, -0.00318, 0.852]), float)
        bR = q2R(bp.get("orientation_wxyz", [1, 0, 0, 0]))
        return bpos, bR

    def plan_to(self, obs, target_world, R_world, grip, steps=None, hold=False):
        """Return [steps, 8] joint_abs rows moving toward a world pose (joint interpolation)."""
        steps = int(steps or self.chunk)
        robot = self._robot(obs)
        q_now = np.array(robot["positions"][:7], float)
        if target_world is None or hold:
            q_t = q_now.copy()
        else:
            bpos, bR = self._world_frame(obs)
            p1 = bR.T @ (np.asarray(target_world, float) - bpos)
            R1 = bR.T @ R_world
            q_t, score = panda_ik_best(p1, R1, q_now)
            if score > 0.03:
                q_t = q_now.copy()
        rows = []
        delta = q_t - q_now
        for k in range(steps):
            s = (k + 1) / float(steps)
            s = s * s * (3.0 - 2.0 * s) if steps >= 2 else 1.0
            qk = q_now + delta * s
            rows.append(np.concatenate([qk, [float(grip)]]))
        return np.array(rows, dtype=float)


def _safe_predict(fn):
    def wrapper(self, observation):
        t0 = time.perf_counter()
        out = fn(self, observation)
        self.durations.append(time.perf_counter() - t0)
        self.calls += 1
        return out

    return wrapper


# ---------------------------------------------------------------------------
# zero / hold baseline
# ---------------------------------------------------------------------------


class ZeroHoldModel(PolicyBase):
    def __init__(self, chunk=4):
        super().__init__(chunk)

    @_safe_predict
    def predict(self, observation):
        self._maybe_dump(observation)
        rows_out = {}
        for arm_id, robot in observation["robots"].items():
            positions = [float(v) for v in robot["positions"]]
            if robot["state"].get("hand_joint_names"):
                row = positions + [float(v) for v in robot["state"]["hand_joint_pos"]]
            else:
                row = positions + [float(robot["state"]["finger_gap"])]
            rows_out[arm_id] = np.tile(np.asarray(row, float), (self.chunk, 1))
        return rows_out if len(rows_out) > 1 else rows_out[list(rows_out)[0]]


# ---------------------------------------------------------------------------
# C-TR-01 visual servo pick-and-place
# ---------------------------------------------------------------------------


class CTR01ServoModel(PolicyBase):
    BASKET = np.array([-0.219, -0.0456])
    BELT_X = 0.100
    GRASP_Z = 0.952

    def __init__(self, chunk=4):
        super().__init__(chunk)
        self.phase = "pre"
        self.phase_calls = 0
        self.attempts = 0
        self.locked = False
        self.y_est = None
        self.t_detect = None
        self.v_est = 0.04
        self.wrist_y = None
        self.wrist_t = None
        self.wrist_v = 0.05
        self.wrist_uses = 0
        self.last_ty = -0.40

    def _set_phase(self, phase, sim_t):
        self.phase = phase
        self.phase_calls = 0
        self.phase_log.append({"phase": phase, "sim_s": round(float(sim_t), 2), "call": self.calls})

    def _update_tracker(self, parcels, sim_t):
        if self.locked:
            pred = None
            if self.y_est is not None and self.t_detect is not None:
                pred = self.y_est + self.v_est * max(0.0, sim_t - self.t_detect)
            best = None
            for p in parcels:
                if pred is not None and abs(p["y"] - pred) > 0.18:
                    continue
                if best is None or (
                    pred is not None and abs(p["y"] - pred) < abs(best["y"] - pred)
                ):
                    best = p
            if best is not None:
                if self.y_est is not None and self.t_detect is not None:
                    dt = sim_t - self.t_detect
                    if 0.05 < dt < 1.0:
                        v = (best["y"] - self.y_est) / dt
                        v = min(0.18, max(0.0, v))
                        self.v_est = 0.5 * self.v_est + 0.5 * v
                self.y_est = best["y"]
                self.t_detect = sim_t
            return best
        if len(parcels) >= 3:
            left = parcels[0]
            if -0.74 < left["y"] < -0.50 and left["u"] > 12:
                self.locked = True
                self.y_est = left["y"]
                self.t_detect = sim_t
                self.v_est = 0.06
                return left
        return None

    def _y_now(self, sim_t):
        if self.y_est is None or self.t_detect is None:
            return None
        return self.y_est + self.v_est * max(0.0, sim_t - self.t_detect)

    @_safe_predict
    def predict(self, observation):
        self._maybe_dump(observation)
        sim_t = float(observation.get("state_sim_time_s", 0.0))
        robot = self._robot(observation)
        hand = np.array(robot["state"]["hand_position"], float)
        gap = float(robot["state"].get("finger_gap", 0.079))
        ext = observation["images"].get("external")
        wrist = observation["images"].get("wrist")
        active_phase = self.phase in ("pre", "track", "descend", "grasp")
        parcels = (
            detect_external_parcels(ext) if (ext is not None and active_phase) else []
        )
        if active_phase:
            self._update_tracker(parcels, sim_t)
        self.phase_calls += 1
        n = self.chunk

        wy = None
        if wrist is not None and active_phase and hand[2] < 1.25:
            w = detect_wrist_parcel(wrist, observation)
            if w is not None and abs(w["x"] - hand[0]) < 0.16 and abs(w["y"] - hand[1]) < 0.18:
                if self.wrist_y is not None and self.wrist_t is not None:
                    dt = sim_t - self.wrist_t
                    if 0.05 < dt < 0.8:
                        v = min(0.20, max(0.0, (w["y"] - self.wrist_y) / dt))
                        self.wrist_v = 0.5 * self.wrist_v + 0.5 * v
                self.wrist_y = w["y"]
                self.wrist_t = sim_t
                wy = w["y"]
                self.wrist_uses += 1
        ext_y = self._y_now(sim_t) if self.locked else None
        if wy is not None:
            meas_y = wy
            v_use = self.wrist_v
            lead_t = 0.35
        elif ext_y is not None:
            meas_y = ext_y
            v_use = self.v_est
            lead_t = 0.45
        else:
            meas_y = None
            v_use = 0.0
            lead_t = 0.0

        def y_target(extra=0.0):
            if meas_y is None:
                return -0.40
            return max(-0.42, min(0.42, meas_y + v_use * (lead_t + extra)))

        tgt = None
        grip = 0.08
        if self.phase == "pre":
            tgt = np.array([self.BELT_X, -0.40, 1.08])
            if self.locked:
                self._set_phase("track", sim_t)
        elif self.phase == "track":
            ty = y_target(0.05)
            self.last_ty = ty
            tgt = np.array([self.BELT_X, ty, 1.05])
            if meas_y is not None and meas_y >= -0.45 and self.phase_calls >= 2:
                self._set_phase("descend", sim_t)
        elif self.phase == "descend":
            ty = y_target(0.05)
            self.last_ty = ty
            tgt = np.array([self.BELT_X, ty, self.GRASP_Z])
            if (hand[2] < 0.978 and self.phase_calls >= 2) or self.phase_calls >= 6:
                self._set_phase("grasp", sim_t)
        elif self.phase == "grasp":
            ty = y_target(0.02)
            self.last_ty = ty
            tgt = np.array([self.BELT_X, ty, self.GRASP_Z])
            grip = 0.0
            if self.phase_calls >= 4:
                self._set_phase("lift", sim_t)
        elif self.phase == "lift":
            tgt = np.array([self.BELT_X, self.last_ty, 1.14])
            grip = 0.0
            if self.phase_calls >= 3:
                if gap < 0.014:
                    self.attempts += 1
                    if self.attempts < 2 and meas_y is not None and meas_y < 0.28:
                        self._set_phase("track", sim_t)
                    else:
                        self._set_phase("done", sim_t)
                else:
                    self._set_phase("carry", sim_t)
        elif self.phase == "carry":
            tx = self.BASKET[0] + float(np.clip(2.0 * (self.BASKET[0] - hand[0]), -0.03, 0.03))
            ty = self.BASKET[1] + float(np.clip(2.0 * (self.BASKET[1] - hand[1]), -0.03, 0.03))
            tgt = np.array([tx, ty, 1.14])
            grip = 0.0
            xy_err = float(np.hypot(hand[0] - self.BASKET[0], hand[1] - self.BASKET[1]))
            if (self.phase_calls >= 5 and xy_err < 0.008) or self.phase_calls >= 10:
                self._set_phase("place", sim_t)
        elif self.phase == "place":
            tx = self.BASKET[0] + float(np.clip(2.0 * (self.BASKET[0] - hand[0]), -0.03, 0.03))
            ty = self.BASKET[1] + float(np.clip(2.0 * (self.BASKET[1] - hand[1]), -0.03, 0.03))
            tgt = np.array([tx, ty, 0.955])
            grip = 0.0
            xy_err = float(np.hypot(hand[0] - self.BASKET[0], hand[1] - self.BASKET[1]))
            if (self.phase_calls >= 3 and hand[2] < 0.978 and xy_err < 0.008) or self.phase_calls >= 9:
                self._set_phase("release", sim_t)
        elif self.phase == "release":
            tx = self.BASKET[0] + float(np.clip(2.0 * (self.BASKET[0] - hand[0]), -0.03, 0.03))
            ty = self.BASKET[1] + float(np.clip(2.0 * (self.BASKET[1] - hand[1]), -0.03, 0.03))
            tgt = np.array([tx, ty, 0.955])
            grip = 0.08
            if self.phase_calls >= 4:
                self._set_phase("retreat", sim_t)
        elif self.phase == "retreat":
            tgt = np.array([self.BASKET[0], self.BASKET[1], 1.16])
            grip = 0.08
            if self.phase_calls >= 3:
                self._set_phase("done", sim_t)
        else:
            tgt = None
            grip = 0.08 if self.attempts == 0 else gap

        self.debug.append(
            {
                "call": self.calls,
                "sim_s": round(sim_t, 2),
                "phase": self.phase,
                "n": len(parcels),
                "wy": None if wy is None else round(wy, 3),
                "ey": None if ext_y is None else round(ext_y, 3),
                "v": round(v_use, 3),
                "hand": [round(float(v), 3) for v in hand],
                "gap": round(gap, 3),
                "ty": round(self.last_ty, 3),
                "tgt": None if tgt is None else [round(float(v), 3) for v in tgt],
            }
        )
        return self.plan_to(observation, tgt, R_DOWN, grip, n, hold=(tgt is None))


# ---------------------------------------------------------------------------
# W-U12 button pressing
# ---------------------------------------------------------------------------


class WU12ButtonModel(PolicyBase):
    B0 = np.array([-0.10, 0.29, 0.845])
    B1 = np.array([-0.10, -0.29, 0.845])
    PRESS_HAND_Z = 0.940
    HOVER_Z = 1.10

    def __init__(self, chunk=4):
        super().__init__(chunk)
        self.phase = "to_b0"
        self.phase_calls = 0

    def _set_phase(self, phase, sim_t):
        self.phase = phase
        self.phase_calls = 0
        self.phase_log.append({"phase": phase, "sim_s": round(float(sim_t), 2), "call": self.calls})

    @_safe_predict
    def predict(self, observation):
        self._maybe_dump(observation)
        sim_t = float(observation.get("state_sim_time_s", 0.0))
        n = self.chunk
        self.phase_calls += 1
        tgt = None
        if self.phase == "to_b0":
            tgt = np.array([self.B0[0], self.B0[1], self.HOVER_Z])
            if self.phase_calls >= 3:
                self._set_phase("press0", sim_t)
        elif self.phase == "press0":
            z = self.PRESS_HAND_Z if self.phase_calls >= 2 else self.HOVER_Z - 0.06
            tgt = np.array([self.B0[0], self.B0[1], z])
            if self.phase_calls >= 5:
                self._set_phase("up0", sim_t)
        elif self.phase == "up0":
            tgt = np.array([self.B0[0], self.B0[1], self.HOVER_Z])
            if self.phase_calls >= 2:
                self._set_phase("to_b1", sim_t)
        elif self.phase == "to_b1":
            tgt = np.array([self.B1[0], self.B1[1], self.HOVER_Z])
            if self.phase_calls >= 4:
                self._set_phase("press1", sim_t)
        elif self.phase == "press1":
            z = self.PRESS_HAND_Z if self.phase_calls >= 2 else self.HOVER_Z - 0.06
            tgt = np.array([self.B1[0], self.B1[1], z])
            if self.phase_calls >= 5:
                self._set_phase("up1", sim_t)
        elif self.phase == "up1":
            tgt = np.array([self.B1[0], self.B1[1], self.HOVER_Z])
            if self.phase_calls >= 2:
                self._set_phase("park", sim_t)
        elif self.phase == "park":
            tgt = np.array([-0.18, 0.0, 1.25])
            if self.phase_calls >= 3:
                self._set_phase("wait", sim_t)
        else:
            tgt = None
        self.debug.append(
            {"call": self.calls, "sim_s": round(sim_t, 2), "phase": self.phase,
             "tgt": None if tgt is None else [round(float(v), 3) for v in tgt]}
        )
        return self.plan_to(observation, tgt, R_DOWN, 0.0, n, hold=(tgt is None))


# ---------------------------------------------------------------------------
# slow-inference wrapper
# ---------------------------------------------------------------------------


class SlowModel:
    def __init__(self, inner, delay_s):
        self.inner = inner
        self.delay_s = float(delay_s)

    def predict(self, observation):
        t0 = time.perf_counter()
        out = self.inner.predict(observation)
        spent = time.perf_counter() - t0
        rem = self.delay_s - spent
        if rem > 0:
            time.sleep(rem)
        return out


# ---------------------------------------------------------------------------
# factories (VLAAdapter wraps joint_abs rows: 7 joints + gripper width)
# ---------------------------------------------------------------------------


def _chunk_from_env(default=4):
    try:
        return int(os.environ.get("F1D_CHUNK", str(default)))
    except Exception:
        return default


def build_zero_policy(env_index):
    return VLAAdapter(ZeroHoldModel(chunk=_chunk_from_env(4)), action_kind="joint_abs", max_chunk_actions=256)


def build_ctr01_policy(env_index):
    return VLAAdapter(CTR01ServoModel(chunk=_chunk_from_env(4)), action_kind="joint_abs", max_chunk_actions=256)


def build_ctr01_slow_policy(env_index):
    delay = float(os.environ.get("F1D_SLOW_DELAY", "0.35"))
    inner = CTR01ServoModel(chunk=_chunk_from_env(4))
    return VLAAdapter(SlowModel(inner, delay), action_kind="joint_abs", max_chunk_actions=256)


def build_wu12_policy(env_index):
    return VLAAdapter(WU12ButtonModel(chunk=_chunk_from_env(4)), action_kind="joint_abs", max_chunk_actions=256)


def build_wu12_slow_policy(env_index):
    delay = float(os.environ.get("F1D_SLOW_DELAY", "0.35"))
    inner = WU12ButtonModel(chunk=_chunk_from_env(4))
    return VLAAdapter(SlowModel(inner, delay), action_kind="joint_abs", max_chunk_actions=256)
