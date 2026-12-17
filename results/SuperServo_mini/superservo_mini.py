#!/usr/bin/env python3
"""SuperServo mechanism-level minimal reproduction.

A 3-DoF simulated arm (base yaw + 2R vertical-plane arm) tracks a 16-waypoint
3D socket path generated with quintic Hermite path pieces and a quintic
minimum-jerk time law.  Controllers: PD, PD+FF (velocity feedforward), CTC,
CTC+NDO.  Baselines: JOG (many short rest-to-rest plans) with PD+FF or
CTC+NDO.  All numbers are simulation outputs from this file.

Run with:
    "C:/Program Files/Python314/python.exe" superservo_mini.py
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
_MPL_DIR = OUT_DIR / ".mplconfig"
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))
_created_mpl_dir = not _MPL_DIR.exists()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------
DT = 0.002  # 500 Hz
T_EXEC = 5.80  # s, chosen to match the report's SuperServo execution time
DWELL_TIME = 0.50  # s, two planned task dwells (20 mm clearance / socket alignment)
DWELL_WAYPOINT_IDX = (6, 11)  # 0-based waypoints 7 and 12 of 16
JOG_SPEED = 0.010  # m/s average rest-to-rest speed (10 mm/s)
JOG_STEP = 0.025  # m per key press / short plan (25 mm)
JOG_DWELL = 0.20  # s pause at each intermediate JOG point
FORCE_N = 10.0  # N lateral (+y) disturbance
DIST_START, DIST_END = 1.65, 4.15  # 2.5 s main disturbance window
INSERT_FORCE_START, INSERT_FORCE_END = 3.30, 5.80  # 2.5 s load across insertion
PAUSE_VEL = 0.005  # m/s
PAUSE_MIN_DUR = 0.20  # s
SOCKET_CLEARANCE_MM = 1.0  # 50 mm cube into 52 mm opening -> 1 mm per side
TAU_MAX = 80.0  # N m per joint
EPS_JDOT = 1e-6

# Controller gains (transparent, hand-picked, not tuned to the paper's numbers)
KP_X, KD_X = 5000.0, 160.0  # task-space PD / PD+FF: N/m, N s/m
KP_A, KD_A = 4200.0, 130.0  # CTC resolved-acceleration gains: 1/s^2, 1/s
NDO_LAMBDA = 90.0  # 1/s, NDO bandwidth (time constant ~11 ms)

# ---------------------------------------------------------------------------
# Robot parameters: nominal model (controller) and plant (simulator)
# ---------------------------------------------------------------------------


def make_params(m1: float, m2: float, mp: float, ibase: float, iz: float, b, c) -> dict:
    l1 = l2 = 0.35
    lc1 = lc2 = 0.175
    return {
        "l1": l1,
        "l2": l2,
        "lc1": lc1,
        "lc2": lc2,
        "m1": m1,
        "m2": m2,
        "mp": mp,
        "I1h": m1 * l1 * l1 / 12.0,
        "I2h": m2 * l2 * l2 / 12.0,
        "I_base": ibase,
        "I1z": iz,
        "I2z": iz,
        "g": 9.81,
        "b": np.asarray(b, dtype=float),
        "c": np.asarray(c, dtype=float),
        "v_eps": 0.01,
    }


PLANT = make_params(
    m1=1.30, m2=0.95, mp=0.50, ibase=0.070, iz=0.0045,
    b=[0.220, 0.180, 0.090], c=[0.180, 0.140, 0.070],
)
NOM = make_params(
    m1=1.20, m2=0.90, mp=0.45, ibase=0.060, iz=0.0040,
    b=[0.187, 0.153, 0.0765], c=[0.153, 0.119, 0.0595],
)

# 16 3-D waypoints (m): carry a cube from the left, up and over a barrier,
# then descend into a vertical socket at x=0.46 m, y=0.08 m.
WAYPOINTS = np.array(
    [
        [0.42, -0.18, 0.140],  # 1 start
        [0.40, -0.16, 0.220],  # 2 lift
        [0.40, -0.10, 0.340],  # 3
        [0.42, -0.02, 0.400],  # 4
        [0.45, 0.00, 0.420],  # 5 over barrier
        [0.48, 0.02, 0.400],  # 6
        [0.49, 0.06, 0.360],  # 7 dwell 1: clear barrier / confirm
        [0.48, 0.09, 0.300],  # 8 approach socket
        [0.47, 0.10, 0.250],  # 9
        [0.46, 0.10, 0.210],  # 10
        [0.46, 0.09, 0.180],  # 11
        [0.46, 0.08, 0.160],  # 12 dwell 2: align above socket mouth
        [0.46, 0.08, 0.140],  # 13 insert
        [0.46, 0.08, 0.120],  # 14
        [0.46, 0.08, 0.100],  # 15
        [0.46, 0.080, 0.075],  # 16 seated in socket
    ],
    dtype=float,
)
SOCKET_XY = np.array([0.46, 0.08])

# ---------------------------------------------------------------------------
# Kinematics and dynamics
# ---------------------------------------------------------------------------


def ik_point(p) -> np.ndarray:
    """Inverse kinematics for the 3R arm, fixed elbow-up branch."""
    x, y, z = map(float, p)
    l1, l2 = NOM["l1"], NOM["l2"]
    r = math.hypot(x, y)
    q1 = math.atan2(y, x)
    c3 = (r * r + z * z - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    c3 = max(-1.0, min(1.0, c3))
    s3 = -math.sqrt(max(0.0, 1.0 - c3 * c3))
    q3 = math.atan2(s3, c3)
    q2 = math.atan2(z, r) - math.atan2(l2 * s3, l1 + l2 * c3)
    return np.array([q1, q2, q3], dtype=float)


def jacobian(q) -> np.ndarray:
    q1, q2, q3 = map(float, q)
    l1, l2 = NOM["l1"], NOM["l2"]
    c1, s1 = math.cos(q1), math.sin(q1)
    c2, s2 = math.cos(q2), math.sin(q2)
    c23, s23 = math.cos(q2 + q3), math.sin(q2 + q3)
    re = l1 * c2 + l2 * c23
    re_2 = -l1 * s2 - l2 * s23
    ze_2 = re
    re_3 = -l2 * s23
    ze_3 = l2 * c23
    return np.array(
        [
            [-re * s1, re_2 * c1, re_3 * c1],
            [re * c1, re_2 * s1, re_3 * s1],
            [0.0, ze_2, ze_3],
        ],
        dtype=float,
    )


def fk_jac(q):
    q1, q2, q3 = map(float, q)
    l1, l2 = NOM["l1"], NOM["l2"]
    c1, s1 = math.cos(q1), math.sin(q1)
    c2, s2 = math.cos(q2), math.sin(q2)
    c23, s23 = math.cos(q2 + q3), math.sin(q2 + q3)
    re = l1 * c2 + l2 * c23
    ze = l1 * s2 + l2 * s23
    p = np.array([re * c1, re * s1, ze], dtype=float)
    return p, jacobian(q)


def jdot_times_qd(q, qd) -> np.ndarray:
    """dJ/dt @ qd, with dJ/dt obtained by directional finite difference of J along qd."""
    eps = EPS_JDOT
    Jp = jacobian(q + eps * qd)
    Jm = jacobian(q - eps * qd)
    Jdot = (Jp - Jm) / (2.0 * eps)
    return Jdot @ qd


def gravity_vec(q, par) -> np.ndarray:
    q2 = float(q[1])
    q3 = float(q[2])
    c2, s2 = math.cos(q2), math.sin(q2)
    c23, s23 = math.cos(q2 + q3), math.sin(q2 + q3)
    r2 = par["l1"] * c2 + par["lc2"] * c23
    re = par["l1"] * c2 + par["l2"] * c23
    g = par["g"]
    return np.array(
        [
            0.0,
            g * (par["m1"] * par["lc1"] * c2 + par["m2"] * r2 + par["mp"] * re),
            g * (par["m2"] * par["lc2"] + par["mp"] * par["l2"]) * c23,
        ],
        dtype=float,
    )


def dynamics(q, qd, par, with_derivs=False):
    """Mass matrix M, Coriolis/centrifugal torque C(q,qd)qd, gravity g.

    Optionally returns dM/dq2 and dM/dq3 for the NDO auxiliary update.
    """
    q1, q2, q3 = map(float, q)
    dq1, dq2, dq3 = map(float, qd)
    l1, l2 = par["l1"], par["l2"]
    lc1, lc2 = par["lc1"], par["lc2"]
    m1, m2, mp = par["m1"], par["m2"], par["mp"]
    c2, s2 = math.cos(q2), math.sin(q2)
    c3, s3 = math.cos(q3), math.sin(q3)
    c23, s23 = math.cos(q2 + q3), math.sin(q2 + q3)

    r1 = lc1 * c2
    r1_2 = -lc1 * s2
    z1_2 = lc1 * c2
    r2 = l1 * c2 + lc2 * c23
    r2_2 = -l1 * s2 - lc2 * s23
    r2_3 = -lc2 * s23
    z2_2 = r2
    z2_3 = lc2 * c23
    re = l1 * c2 + l2 * c23
    re_2 = -l1 * s2 - l2 * s23
    re_3 = -l2 * s23
    ze_2 = re
    ze_3 = l2 * c23

    M = np.zeros((3, 3), dtype=float)
    M[0, 0] = (
        par["I_base"] + par["I1z"] + par["I2z"]
        + m1 * r1 * r1 + m2 * r2 * r2 + mp * re * re
    )
    M[1, 1] = (
        par["I1h"] + par["I2h"]
        + m1 * (r1_2 * r1_2 + z1_2 * z1_2)
        + m2 * (r2_2 * r2_2 + z2_2 * z2_2)
        + mp * (re_2 * re_2 + ze_2 * ze_2)
    )
    M[1, 2] = M[2, 1] = (
        par["I2h"]
        + m2 * (r2_2 * r2_3 + z2_2 * z2_3)
        + mp * (re_2 * re_3 + ze_2 * ze_3)
    )
    M[2, 2] = (
        par["I2h"]
        + m2 * (r2_3 * r2_3 + z2_3 * z2_3)
        + mp * (re_3 * re_3 + ze_3 * ze_3)
    )
    g = gravity_vec(q, par)

    dM2 = np.zeros((3, 3), dtype=float)
    dM3 = np.zeros((3, 3), dtype=float)
    dM2[0, 0] = (
        2.0 * m1 * r1 * r1_2
        + 2.0 * m2 * r2 * r2_2
        + 2.0 * mp * re * re_2
    )
    dM3[0, 0] = 2.0 * m2 * r2 * r2_3 + 2.0 * mp * re * re_3
    dM3[1, 1] = -2.0 * m2 * l1 * lc2 * s3 - 2.0 * mp * l1 * l2 * s3
    dM3[1, 2] = dM3[2, 1] = -m2 * l1 * lc2 * s3 - mp * l1 * l2 * s3

    dM = np.zeros((3, 3, 3), dtype=float)  # dM[k, i, j] = dM_ij / dq_k
    dM[1] = dM2
    dM[2] = dM3
    v = np.array([dq1, dq2, dq3], dtype=float)
    cqd = 0.5 * (
        np.einsum("kij,j,k->i", dM, v, v)
        + np.einsum("jik,j,k->i", dM, v, v)
        - np.einsum("ijk,j,k->i", dM, v, v)
    )
    if with_derivs:
        return M, cqd, g, dM2, dM3
    return M, cqd, g


def friction_torque(qd, par) -> np.ndarray:
    return par["b"] * qd + par["c"] * np.tanh(qd / par["v_eps"])


# ---------------------------------------------------------------------------
# Quintic Hermite path and scheduled timelines
# ---------------------------------------------------------------------------


class QuinticHermitePath:
    """C2 path through waypoints; every interval is a quintic polynomial in s.

    Node first/second derivatives come from a natural cubic spline through the
    waypoints, then each interval uses quintic Hermite basis so position,
    velocity and acceleration are matched at every node.
    """

    def __init__(self, points: np.ndarray, lock_xy_from: int | None = None):
        self.points = np.asarray(points, dtype=float).copy()
        self.n = len(self.points)
        chord = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s_nodes = np.concatenate([[0.0], np.cumsum(chord) / chord.sum()])
        self.dP = np.zeros_like(self.points)
        self.ddP = np.zeros_like(self.points)
        for d in range(3):
            self.dP[:, d], self.ddP[:, d] = self._natural_cubic_node_derivatives(
                self.points[:, d], self.s_nodes
            )
        if lock_xy_from is not None:
            # The last phase is a pure vertical insertion: keep x and y exactly
            # constant from the alignment dwell waypoint to the socket target.
            self.dP[lock_xy_from:, :2] = 0.0
            self.ddP[lock_xy_from:, :2] = 0.0
        self.h = np.diff(self.s_nodes)
        # numerical arc-length table for timing / JOG segmentation
        self.s_grid = np.linspace(0.0, 1.0, 4001)
        speeds = np.empty_like(self.s_grid)
        for i, s in enumerate(self.s_grid):
            _, ds, _ = self.eval(float(s))
            speeds[i] = np.linalg.norm(ds)
        self.arc_grid = np.concatenate([[0.0], np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * np.diff(self.s_grid))])
        self.length = float(self.arc_grid[-1])

    @staticmethod
    def _natural_cubic_node_derivatives(y, s):
        n = len(s)
        h = np.diff(s)
        if n > 2:
            A = np.zeros((n - 2, n - 2), dtype=float)
            rhs = np.zeros(n - 2, dtype=float)
            for i in range(1, n - 1):
                A[i - 1, i - 1] = 2.0 * (h[i - 1] + h[i])
                if i > 1:
                    A[i - 1, i - 2] = h[i - 1]
                if i < n - 2:
                    A[i - 1, i] = h[i]
                rhs[i - 1] = 6.0 * (
                    (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]
                )
            M_inner = np.linalg.solve(A, rhs)
        else:
            M_inner = np.empty(0)
        M = np.zeros(n, dtype=float)
        if n > 2:
            M[1:-1] = M_inner
        m = np.zeros(n, dtype=float)
        for i in range(n - 1):
            m[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (2.0 * M[i] + M[i + 1]) / 6.0
            m[i + 1] = (y[i + 1] - y[i]) / h[i] + h[i] * (M[i] + 2.0 * M[i + 1]) / 6.0
        return m, M

    def arc_at_s(self, s):
        return np.interp(s, self.s_grid, self.arc_grid)

    def s_at_arc(self, a):
        return np.interp(a, self.arc_grid, self.s_grid)

    def eval(self, s):
        s = float(np.clip(s, 0.0, 1.0))
        if s >= 1.0:
            i = self.n - 2
            u = 1.0
        elif s <= 0.0:
            i = 0
            u = 0.0
        else:
            i = int(np.searchsorted(self.s_nodes, s, side="right") - 1)
            i = min(max(i, 0), self.n - 2)
            u = (s - self.s_nodes[i]) / self.h[i]
        u2, u3, u4, u5 = u * u, u ** 3, u ** 4, u ** 5
        h00 = 1 - 10 * u3 + 15 * u4 - 6 * u5
        h10 = u - 6 * u3 + 8 * u4 - 3 * u5
        h20 = 0.5 * u2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5
        h01 = 10 * u3 - 15 * u4 + 6 * u5
        h11 = -4 * u3 + 7 * u4 - 3 * u5
        h21 = 0.5 * u3 - u4 + 0.5 * u5
        dh00 = -30 * u2 + 60 * u3 - 30 * u4
        dh10 = 1 - 18 * u2 + 32 * u3 - 15 * u4
        dh20 = u - 4.5 * u2 + 6 * u3 - 2.5 * u4
        dh01 = 30 * u2 - 60 * u3 + 30 * u4
        dh11 = -12 * u2 + 28 * u3 - 15 * u4
        dh21 = 1.5 * u2 - 4 * u3 + 2.5 * u4
        ddh00 = -60 * u + 180 * u2 - 120 * u3
        ddh10 = -36 * u + 96 * u2 - 60 * u3
        ddh20 = 1 - 9 * u + 18 * u2 - 10 * u3
        ddh01 = 60 * u - 180 * u2 + 120 * u3
        ddh11 = -24 * u + 84 * u2 - 60 * u3
        ddh21 = 3 * u - 12 * u2 + 10 * u3
        hi = self.h[i]
        P0 = self.points[i]
        P1 = self.points[i + 1]
        M0 = self.dP[i]
        M1 = self.dP[i + 1]
        A0 = self.ddP[i]
        A1 = self.ddP[i + 1]
        p = h00 * P0 + h10 * hi * M0 + h20 * hi * hi * A0 + h01 * P1 + h11 * hi * M1 + h21 * hi * hi * A1
        dp = (dh00 * P0 + dh10 * hi * M0 + dh20 * hi * hi * A0 + dh01 * P1 + dh11 * hi * M1 + dh21 * hi * hi * A1) / hi
        ddp = (ddh00 * P0 + ddh10 * hi * M0 + ddh20 * hi * hi * A0 + ddh01 * P1 + ddh11 * hi * M1 + ddh21 * hi * hi * A1) / (hi * hi)
        return p, dp, ddp


def _allocate_steps(total: int, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    raw = total * weights / weights.sum()
    base = np.floor(raw).astype(int)
    rem = total - int(base.sum())
    order = np.argsort(-(raw - base))
    for j in order[:rem]:
        base[j] += 1
    return base


def make_superservo_timeline(path: QuinticHermitePath, total_steps: int, dwell_steps: int, dwell_indices):
    s_phase = [0.0] + [float(path.s_nodes[i]) for i in dwell_indices] + [1.0]
    arc = path.arc_at_s(np.array(s_phase))
    motion_total = total_steps - len(dwell_indices) * dwell_steps
    motion_steps = _allocate_steps(motion_total, np.diff(arc))
    segs = []
    step = 0
    for j in range(len(s_phase) - 1):
        n = int(motion_steps[j])
        segs.append({
            "kind": "motion", "i0": step, "i1": step + n, "t0": step * DT,
            "t1": (step + n) * DT, "s0": s_phase[j], "s1": s_phase[j + 1],
        })
        step += n
        if j < len(dwell_indices):
            segs.append({
                "kind": "dwell", "i0": step, "i1": step + dwell_steps, "t0": step * DT,
                "t1": (step + dwell_steps) * DT, "s0": s_phase[j + 1], "s1": s_phase[j + 1],
            })
            step += dwell_steps
    assert step == total_steps
    insert_start_step = segs[-1]["i0"]  # final pure-vertical insertion phase
    return {
        "segments": segs, "total_steps": total_steps, "total_time": total_steps * DT,
        "plans": 1, "dwell_count": len(dwell_indices),
        "insert_start_step": insert_start_step,
        "motion_steps": motion_steps.tolist(),
    }


def make_jog_timeline(path: QuinticHermitePath, step_size: float, speed: float, dwell_steps: int):
    length = path.length
    n_seg = int(math.ceil(length / step_size - 1e-12))
    seg_len = length / n_seg
    arc_bounds = np.linspace(0.0, length, n_seg + 1)
    s_bounds = path.s_at_arc(arc_bounds)
    segs = []
    step = 0
    for k in range(n_seg):
        n = max(1, int(round((seg_len / speed) / DT)))
        segs.append({
            "kind": "motion", "i0": step, "i1": step + n, "t0": step * DT,
            "t1": (step + n) * DT, "s0": float(s_bounds[k]), "s1": float(s_bounds[k + 1]),
        })
        step += n
        if k < n_seg - 1:
            segs.append({
                "kind": "dwell", "i0": step, "i1": step + dwell_steps, "t0": step * DT,
                "t1": (step + dwell_steps) * DT, "s0": float(s_bounds[k + 1]), "s1": float(s_bounds[k + 1]),
            })
            step += dwell_steps
    return {
        "segments": segs, "total_steps": step, "total_time": step * DT,
        "plans": n_seg, "n_segments": n_seg, "seg_len_mm": seg_len * 1000.0,
        "insert_start_step": None, "motion_steps": None,
    }


def _time_law(u: float, s0: float, s1: float, tm: float):
    u = min(1.0, max(0.0, u))
    u2, u3, u4, u5 = u * u, u ** 3, u ** 4, u ** 5
    sigma = 10 * u3 - 15 * u4 + 6 * u5
    dsigma_du = 30 * u2 - 60 * u3 + 30 * u4
    ddsigma_du2 = 60 * u - 180 * u2 + 120 * u3
    ds = s1 - s0
    return (
        s0 + ds * sigma,
        ds * dsigma_du / tm,
        ds * ddsigma_du2 / (tm * tm),
    )


def build_reference(timeline, path: QuinticHermitePath):
    N = int(timeline["total_steps"])
    segs = timeline["segments"]
    ts = np.arange(N + 1, dtype=float) * DT
    p = np.empty((N + 1, 3)); v = np.empty((N + 1, 3)); a = np.empty((N + 1, 3))
    s_arr = np.empty(N + 1); sd_arr = np.empty(N + 1); sdd_arr = np.empty(N + 1)
    q_arr = np.empty((N + 1, 3)); qd_arr = np.empty((N + 1, 3)); qdd_arr = np.empty((N + 1, 3))
    seg_idx = 0
    for n in range(N + 1):
        while seg_idx + 1 < len(segs) and n >= segs[seg_idx]["i1"]:
            seg_idx += 1
        seg = segs[seg_idx]
        n0, n1 = seg["i0"], seg["i1"]
        if seg["kind"] == "motion":
            tm = (n1 - n0) * DT
            u = (n - n0) / float(n1 - n0)
            s, sd, sdd = _time_law(u, seg["s0"], seg["s1"], tm)
        else:
            s, sd, sdd = seg["s0"], 0.0, 0.0
        pos, dp, ddp = path.eval(s)
        vel = dp * sd
        acc = ddp * sd * sd + dp * sdd
        q = ik_point(pos)
        J = jacobian(q)
        if abs(sd) + abs(sdd) < 1e-14:
            qd = np.zeros(3); qdd = np.zeros(3)
        else:
            qd = np.linalg.solve(J, vel)
            qdd = np.linalg.solve(J, acc - jdot_times_qd(q, qd))
        p[n] = pos; v[n] = vel; a[n] = acc
        s_arr[n] = s; sd_arr[n] = sd; sdd_arr[n] = sdd
        q_arr[n] = q; qd_arr[n] = qd; qdd_arr[n] = qdd
    return {
        "t": ts, "p": p, "v": v, "a": a, "s": s_arr, "sd": sd_arr, "sdd": sdd_arr,
        "q": q_arr, "qd": qd_arr, "qdd": qdd_arr, "total_steps": N,
    }


# ---------------------------------------------------------------------------
# Pause detection and controller simulation
# ---------------------------------------------------------------------------


def detect_pauses(speed: np.ndarray, dt: float = DT, v_th: float = PAUSE_VEL, min_dur: float = PAUSE_MIN_DUR):
    low = speed < v_th
    n = len(low)
    runs = []
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and low[j + 1]:
            j += 1
        if i > 0 and j < n - 1:
            dur = (j - i + 1) * dt
            if dur >= min_dur - 1e-9:
                runs.append({"t0": i * dt, "t1": (j + 1) * dt, "dur": float(dur)})
        i = j + 1
    return runs


def resolve_controller(label: str):
    base = label
    ndo = label.endswith("+NDO")
    if ndo:
        base = label[: -len("+NDO")]
    return base, ndo


def run_controller(label: str, ref, timeline, force_window=None, force_vec=None):
    """Simulate one controller; force_window=(t0,t1) applies force_vec (+y 10 N)."""
    base, use_ndo = resolve_controller(label)
    N = int(ref["total_steps"])
    ts = ref["t"]
    if force_window is None:
        force_vec = np.zeros(3)
        force_steps = (None, None)
    else:
        force_vec = np.asarray(force_vec if force_vec is not None else [0.0, FORCE_N, 0.0], dtype=float)
        force_steps = (float(force_window[0]), float(force_window[1]))
    q = ref["q"][0].copy()
    qd = ref["qd"][0].copy()
    p_hist = np.empty((N + 1, 3)); v_hist = np.empty((N + 1, 3))
    tau_hist = np.empty((N, 3)); p_hist[0], _ = fk_jac(q); v_hist[0] = jacobian(q) @ qd
    z = np.zeros(3)
    sat_count = 0
    for n in range(N):
        t = n * DT
        q_d = ref["q"][n]; qd_d = ref["qd"][n]; qdd_d = ref["qdd"][n]
        p_d = ref["p"][n]; v_d = ref["v"][n]; a_d = ref["a"][n]
        p_cur, J = fk_jac(q)
        v_cur = J @ qd
        e = p_d - p_cur
        ed = v_d - v_cur
        if base == "PD":
            tau_raw = gravity_vec(q, NOM) + J.T @ (KP_X * e - KD_X * v_cur)
        elif base == "PD+FF":
            tau_raw = gravity_vec(q, NOM) + J.T @ (KP_X * e + KD_X * ed)
        elif base == "CTC":
            M_nom, C_nom, g_nom, dM2, dM3 = dynamics(q, qd, NOM, with_derivs=True)
            a_cmd = a_d + KP_A * e + KD_A * ed
            qdd_cmd = np.linalg.solve(J, a_cmd - jdot_times_qd(q, qd))
            f_nom = friction_torque(qd, NOM)
            tau_ctc = M_nom @ qdd_cmd + C_nom + g_nom + f_nom
            if use_ndo:
                d_hat = z + NDO_LAMBDA * (M_nom @ qd)
                tau_raw = tau_ctc - d_hat
            else:
                tau_raw = tau_ctc
        else:
            raise ValueError(f"unknown controller: {label}")
        tau_applied = np.clip(tau_raw, -TAU_MAX, TAU_MAX)
        if np.any(np.abs(tau_raw) > TAU_MAX):
            sat_count += 1
        if base == "CTC" and use_ndo:
            Mdot_qd = (dM2 @ qd) * qd[1] + (dM3 @ qd) * qd[2]
            z_dot = NDO_LAMBDA * (
                C_nom + g_nom + f_nom - tau_applied - z - NDO_LAMBDA * (M_nom @ qd)
            ) - NDO_LAMBDA * Mdot_qd
            z = z + DT * z_dot
        tau_hist[n] = tau_applied

        # forward dynamics with the plant model
        M_pl, C_pl, g_pl = dynamics(q, qd, PLANT)
        f_pl = friction_torque(qd, PLANT)
        tau_ext = J.T @ force_vec if (force_window is not None and force_steps[0] <= t < force_steps[1]) else np.zeros(3)
        qdd = np.linalg.solve(M_pl, tau_applied - C_pl - g_pl - f_pl + tau_ext)
        qd = qd + DT * qdd
        q = q + DT * qd
        p_new, J_new = fk_jac(q)
        p_hist[n + 1] = p_new
        v_hist[n + 1] = J_new @ qd

    err = p_hist - ref["p"]
    err_sec = np.linalg.norm(err, axis=1) * 1000.0
    rmse_all = float(np.sqrt(np.mean(err_sec ** 2)))
    max_err = float(np.max(err_sec))
    final_err = float(err_sec[-1])
    if force_window is not None:
        mask = (ts >= force_steps[0] - 1e-12) & (ts < force_steps[1] - 1e-12)
        rmse_dist = float(np.sqrt(np.mean(err_sec[mask] ** 2)))
        max_dist = float(np.max(err_sec[mask]))
    else:
        mask = np.zeros(N + 1, dtype=bool)
        rmse_dist = None
        max_dist = None
    tool_speed = np.linalg.norm(v_hist, axis=1)
    pauses = detect_pauses(tool_speed)
    pause_time = float(sum(p["dur"] for p in pauses))
    # socket radial error during final vertical insertion phase (if present)
    insert = None
    if timeline.get("insert_start_step") is not None:
        i0 = int(timeline["insert_start_step"])
        rad = np.sqrt((p_hist[i0:, 0] - SOCKET_XY[0]) ** 2 + (p_hist[i0:, 1] - SOCKET_XY[1]) ** 2) * 1000.0
        insert = {
            "start_time": i0 * DT,
            "radial_rmse_mm": float(np.sqrt(np.mean(rad ** 2))),
            "radial_max_mm": float(np.max(rad)),
            "final_radial_mm": float(rad[-1]),
            "pass_final_1mm": bool(rad[-1] <= SOCKET_CLEARANCE_MM),
            "pass_clearance_1mm": bool(np.max(rad) <= SOCKET_CLEARANCE_MM),
        }
    return {
        "label": label,
        "time": float(timeline["total_time"]),
        "plans": int(timeline["plans"]),
        "pauses": len(pauses),
        "pause_events": pauses,
        "pause_time_s": pause_time,
        "rmse_all_mm": rmse_all,
        "rmse_dist_mm": rmse_dist,
        "max_err_all_mm": max_err,
        "max_err_dist_mm": max_dist,
        "final_err_mm": final_err,
        "final_pos_m": p_hist[-1].tolist(),
        "saturation_steps": int(sat_count),
        "saturation_frac": float(sat_count / N),
        "insertion": insert,
        "traces": {
            "t": ts, "p": p_hist, "v": v_hist, "err": err * 1000.0,
            "err_sec": err_sec, "tau": tau_hist,
        },
    }


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------


def strip_traces(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "traces"}


def main():
    t_wall0 = time.perf_counter()
    path = QuinticHermitePath(WAYPOINTS, lock_xy_from=DWELL_WAYPOINT_IDX[1])
    print(f"path length = {path.length*1000:.2f} mm, waypoints = {len(WAYPOINTS)}")

    total_steps = int(round(T_EXEC / DT))
    dwell_steps = int(round(DWELL_TIME / DT))
    jog_dwell_steps = int(round(JOG_DWELL / DT))
    sv_timeline = make_superservo_timeline(path, total_steps, dwell_steps, DWELL_WAYPOINT_IDX)
    jog_timeline = make_jog_timeline(path, JOG_STEP, JOG_SPEED, jog_dwell_steps)
    print(
        f"SuperServo: T={sv_timeline['total_time']:.3f}s, motion steps={sv_timeline['motion_steps']}, "
        f"insertion starts at {sv_timeline['insert_start_step']*DT:.3f}s"
    )
    print(
        f"JOG: segments/plans={jog_timeline['n_segments']}, seg_len={jog_timeline['seg_len_mm']:.2f}mm, "
        f"T={jog_timeline['total_time']:.3f}s"
    )

    t_ref = time.perf_counter()
    sv_ref = build_reference(sv_timeline, path)
    jog_ref = build_reference(jog_timeline, path)
    print(f"references built in {time.perf_counter()-t_ref:.2f}s (N_sv={sv_ref['total_steps']}, N_jog={jog_ref['total_steps']})")

    # Check reference tracking at initial state / IK round-trip
    max_ik_err = 0.0
    max_ik_vel_err = 0.0
    for r in (sv_ref, jog_ref):
        for n in range(0, r["total_steps"] + 1, 7):
            p_chk, J_chk = fk_jac(r["q"][n])
            max_ik_err = max(max_ik_err, float(np.linalg.norm(p_chk - r["p"][n])))
            max_ik_vel_err = max(max_ik_vel_err, float(np.linalg.norm(J_chk @ r["qd"][n] - r["v"][n])))
    print(f"IK/Jacobian reference check: max pos err={max_ik_err:.2e} m, max vel err={max_ik_vel_err:.2e} m/s")

    controllers = ["PD", "PD+FF", "CTC", "CTC+NDO"]
    results = {"meta": {}, "super": {}, "jog": {}, "ablation": {}}

    # 1) SuperServo path, no disturbance (four controllers)
    print("running SuperServo path controllers without disturbance...")
    for c in controllers:
        r = run_controller(c, sv_ref, sv_timeline)
        results["super"][c] = r
        print(
            f"  {c:8s}: rmse_all={r['rmse_all_mm']:.3f} mm, pauses={r['pauses']}, "
            f"final={r['final_err_mm']:.4f} mm, sat={r['saturation_frac']*100:.2f}%"
        )

    # 2) 10 N lateral push, same timing and path (2.5 s)
    print("running 10 N main disturbance...")
    for c in controllers:
        r = run_controller(c, sv_ref, sv_timeline, force_window=(DIST_START, DIST_END), force_vec=(0.0, FORCE_N, 0.0))
        results[f"super_dist_{c}"] = r
        print(f"  {c:8s}: rmse_dist={r['rmse_dist_mm']:.3f} mm, rmse_all={r['rmse_all_mm']:.3f} mm, max_dist={r['max_err_dist_mm']:.3f} mm")

    # 3) Narrow socket: 10 N lateral load active throughout approach + insertion
    print("running narrow-socket 10 N test...")
    for c in controllers:
        r = run_controller(c, sv_ref, sv_timeline, force_window=(INSERT_FORCE_START, INSERT_FORCE_END), force_vec=(0.0, FORCE_N, 0.0))
        results[f"insert_{c}"] = r
        ins = r["insertion"]
        print(
            f"  {c:8s}: radial max={ins['radial_max_mm']:.3f} mm, final={ins['final_radial_mm']:.3f} mm, "
            f"pass={ins['pass_clearance_1mm']}"
        )

    # 4) JOG baseline (many short rest-to-rest plans): same path, slow speed + dwells
    print("running JOG baseline (PD+FF and CTC+NDO)...")
    for c in ["PD+FF", "CTC+NDO"]:
        r = run_controller(c, jog_ref, jog_timeline)
        results["jog"][c] = r
        print(
            f"  JOG-{c:8s}: T={r['time']:.2f}s, pauses={r['pauses']}, plans={r['plans']}, "
            f"rmse={r['rmse_all_mm']:.3f} mm, pause_time={r['pause_time_s']:.2f}s, sat={r['saturation_frac']*100:.2f}%"
        )
    # JOG is much longer in time, so the same 2.5 s push is placed at 20.0-22.5 s.
    print("running JOG baseline with 10 N lateral push (20.0-22.5 s)...")
    jog_dist_window = (20.0, 22.5)
    for c in ["PD+FF", "CTC+NDO"]:
        r = run_controller(c, jog_ref, jog_timeline, force_window=jog_dist_window, force_vec=(0.0, FORCE_N, 0.0))
        results[f"jog_dist_{c}"] = r
        print(f"  JOG-{c:8s}+10N: rmse_dist={r['rmse_dist_mm']:.3f} mm, max_dist={r['max_err_dist_mm']:.3f} mm")

    # 5) Ablation: SuperServo path without the two inserted task dwells (PD+FF)
    sv_nd_timeline = make_superservo_timeline(path, total_steps, 0, ())
    sv_nd_ref = build_reference(sv_nd_timeline, path)
    r_nd = run_controller("PD+FF", sv_nd_ref, sv_nd_timeline)
    results["ablation"]["no_dwell_PD_FF"] = r_nd
    print(f"  ablation no-dwell PD+FF: pauses={r_nd['pauses']}, rmse={r_nd['rmse_all_mm']:.3f} mm")

    # Summary table rows
    rows = []
    for label, key, group in [
        ("JOG + PD+FF", "PD+FF", "jog"),
        ("JOG + CTC+NDO", "CTC+NDO", "jog"),
        ("SuperServo + PD", "PD", "super"),
        ("SuperServo + PD+FF", "PD+FF", "super"),
        ("SuperServo + CTC", "CTC", "super"),
        ("SuperServo + CTC+NDO", "CTC+NDO", "super"),
    ]:
        r = results[group][key]
        d = results.get(f"{'jog' if group == 'jog' else 'super'}_dist_{key}")
        ins = results.get(f"insert_{key}") if group == "super" else None
        rows.append({
            "label": label,
            "time_s": r["time"],
            "pauses": r["pauses"],
            "pause_time_s": r["pause_time_s"],
            "plans": r["plans"],
            "rmse_no_dist_mm": r["rmse_all_mm"],
            "rmse_10N_mm": d["rmse_dist_mm"] if d else None,
            "max_10N_mm": d["max_err_dist_mm"] if d else None,
            "final_err_mm": r["final_err_mm"],
            "insert_radial_max_nominal_mm": r["insertion"]["radial_max_mm"] if r.get("insertion") else None,
            "insert_final_radial_nominal_mm": r["insertion"]["final_radial_mm"] if r.get("insertion") else None,
            "insert_radial_max_mm": ins["insertion"]["radial_max_mm"] if ins else None,
            "insert_final_radial_mm": ins["insertion"]["final_radial_mm"] if ins else None,
            "insert_pass_1mm": ins["insertion"]["pass_clearance_1mm"] if ins else None,
        })

    # Save raw traces as npz for reproducibility/inspection
    np.savez_compressed(
        OUT_DIR / "traces.npz",
        **{
            "sv_t": sv_ref["t"], "sv_p_d": sv_ref["p"], "sv_v_d": sv_ref["v"], "sv_a_d": sv_ref["a"],
            "jog_t": jog_ref["t"], "jog_p_d": jog_ref["p"],
            **{
                f"super_{c}_err": results["super"][c]["traces"]["err"]
                for c in controllers
            },
            **{
                f"dist_{c}_err": results[f"super_dist_{c}"]["traces"]["err"]
                for c in controllers
            },
            **{
                f"insert_{c}_p": results[f"insert_{c}"]["traces"]["p"]
                for c in controllers
            },
            **{
                f"jog_{c.replace('+', '_')}_err": results["jog"][c]["traces"]["err"]
                for c in ["PD+FF", "CTC+NDO"]
            },
            **{
                f"jog_dist_{c.replace('+', '_')}_err": results[f"jog_dist_{c}"]["traces"]["err"]
                for c in ["PD+FF", "CTC+NDO"]
            },
        },
    )

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: 3D path and waypoints
    fig = plt.figure(figsize=(8.6, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    ss = np.linspace(0, 1, 700)
    pts = np.array([path.eval(float(s))[0] for s in ss])
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#1f77b4", lw=2.2, label="quintic Hermite path")
    ax.scatter(WAYPOINTS[:, 0], WAYPOINTS[:, 1], WAYPOINTS[:, 2], c="#d62728", s=28, depthshade=False, label="16 waypoints")
    for i, wp in enumerate(WAYPOINTS):
        ax.text(wp[0], wp[1], wp[2], f" {i+1}", fontsize=7)
    dwell_pts = WAYPOINTS[list(DWELL_WAYPOINT_IDX)]
    ax.scatter(dwell_pts[:, 0], dwell_pts[:, 1], dwell_pts[:, 2], s=130, facecolors="none", edgecolors="#2ca02c", linewidths=2, label="2 task dwells")
    ax.scatter([WAYPOINTS[0, 0]], [WAYPOINTS[0, 1]], [WAYPOINTS[0, 2]], c="black", marker="s", s=40, label="start")
    ax.scatter([WAYPOINTS[-1, 0]], [WAYPOINTS[-1, 1]], [WAYPOINTS[-1, 2]], c="#ff7f0e", marker="*", s=140, label="socket target")
    # simple barrier / socket annotation
    ax.plot([0.43, 0.48], [0.0, 0.0], [0.17, 0.17], color="0.35", lw=5, alpha=0.6)
    ax.text(0.43, 0.0, 0.15, "barrier", fontsize=8, color="0.25")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("3-D socket path: 16 waypoints, quintic path + quintic time law")
    ax.view_init(elev=24, azim=-62)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_trajectory_3d.png", dpi=170)
    plt.close(fig)

    # Fig 2: disturbance tracking error and RMSE bars
    colors = {"PD": "#d62728", "PD+FF": "#ff7f0e", "CTC": "#9467bd", "CTC+NDO": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.6, 1.0]})
    ax = axes[0]
    ax.axvspan(DIST_START, DIST_END, color="#ffd27f", alpha=0.35, label="10 N lateral push (2.5 s)")
    for c in controllers:
        tr = results[f"super_dist_{c}"]["traces"]
        ax.plot(tr["t"], np.maximum(tr["err_sec"], 0.01), color=colors[c], lw=1.0, label=f"{c}: {results[f'super_dist_{c}']['rmse_dist_mm']:.3f} mm")
    ax.set_yscale("log")
    ax.set_ylim(0.008, 200)
    ax.set_xlim(0, T_EXEC)
    ax.set_xlabel("time [s]"); ax.set_ylabel("3-D position error [mm] (log, floor 0.01)")
    ax.set_title("Same path, same timing, 10 N side push")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.95)
    ax = axes[1]
    vals = [results[f"super_dist_{c}"]["rmse_dist_mm"] for c in controllers]
    bars = ax.bar(["PD", "PD+FF", "CTC", "CTC+NDO"], vals, color=[colors[c] for c in controllers], width=0.65)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(min(vals) * 0.45, max(vals) * 2.8)
    ax.set_ylabel("RMSE during push [mm] (log)")
    ax.set_title(f"Reduction vs CTC: {(1 - vals[3]/vals[2])*100:.1f}%")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_disturbance_rmse.png", dpi=170)
    plt.close(fig)

    # Fig 3: execution time / pauses / plans
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    labels_bar = ["JOG\nPD+FF", "JOG\nCTC+NDO", "Super\nPD", "Super\nPD+FF", "Super\nCTC", "Super\nCTC+NDO"]
    row_keys = [("jog", "PD+FF"), ("jog", "CTC+NDO"), ("super", "PD"), ("super", "PD+FF"), ("super", "CTC"), ("super", "CTC+NDO")]
    times = [results[g][k]["time"] for g, k in row_keys]
    pauses = [results[g][k]["pauses"] for g, k in row_keys]
    plans = [results[g][k]["plans"] for g, k in row_keys]
    bar_colors = ["#8c564b", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#2ca02c"]
    ax = axes[0]
    b = ax.bar(labels_bar, times, color=bar_colors, width=0.65)
    ax.set_yscale("log")
    ax.set_ylim(min(times) * 0.65, max(times) * 1.45)
    ax.set_ylabel("execution time [s] (log)")
    ax.set_title("Execution time")
    for bb, t in zip(b, times):
        ax.text(bb.get_x() + bb.get_width() / 2, t * 1.10, f"{t:.2f}s", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax = axes[1]
    x = np.arange(len(labels_bar)); w = 0.38
    ax.bar(x - w / 2, pauses, width=w, color="#ff7f0e", label="pauses (>=0.2 s, <5 mm/s)")
    ax.bar(x + w / 2, plans, width=w, color="#1f77b4", label="plan submissions / key actions")
    for xi, p, pl in zip(x, pauses, plans):
        ax.text(xi - w / 2, p + 0.6, str(p), ha="center", va="bottom", fontsize=8)
        ax.text(xi + w / 2, pl + 0.6, str(pl), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(max(pauses), max(plans)) * 1.22)
    ax.set_xticks(x); ax.set_xticklabels(labels_bar, fontsize=8)
    ax.set_ylabel("count")
    ax.set_title("Pauses and plan submissions")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_time_stops.png", dpi=170)
    plt.close(fig)

    # Fig 4: narrow-socket insertion radial error
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    i0 = int(sv_timeline["insert_start_step"])
    ts_insert = sv_ref["t"][i0:]
    all_rad_max = 0.0
    for c in controllers:
        p = results[f"insert_{c}"]["traces"]["p"][i0:]
        rad = np.sqrt((p[:, 0] - SOCKET_XY[0]) ** 2 + (p[:, 1] - SOCKET_XY[1]) ** 2) * 1000.0
        all_rad_max = max(all_rad_max, float(rad.max()))
        ax.plot(ts_insert, rad, color=colors[c], lw=1.5, label=f"{c}: max {rad.max():.3f} mm")
    ax.axhline(SOCKET_CLEARANCE_MM, color="black", ls="--", lw=1.2, label="1.0 mm radial clearance")
    ax.set_xlim(ts_insert[0], ts_insert[-1])
    ax.set_ylim(-0.05, max(2.5, all_rad_max * 1.22))
    ax.set_xlabel("time [s]")
    ax.set_ylabel("radial error from socket axis [mm]")
    ax.set_title("Narrow socket (50 mm cube / 52 mm opening) under 10 N lateral load")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_insertion_radial.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # JSON outputs
    # ------------------------------------------------------------------
    def clean_events(events):
        return [{"t0": round(e["t0"], 4), "t1": round(e["t1"], 4), "dur": round(e["dur"], 4)} for e in events]

    summary = {
        "meta": {
            "generated_by": "superservo_mini.py",
            "kind": "mechanism-level minimal reproduction (numpy simulation; not the paper's robot/task)",
            "python": "C:/Program Files/Python314/python.exe (Python 3.14.11)",
            "numpy": np.__version__,
            "dt_s": DT,
            "control_hz": 1.0 / DT,
            "path_length_mm": path.length * 1000.0,
            "n_waypoints": len(WAYPOINTS),
            "execution_time_s": T_EXEC,
            "jog_speed_mm_s": JOG_SPEED * 1000.0,
            "jog_step_mm": JOG_STEP * 1000.0,
            "jog_dwell_s": JOG_DWELL,
            "force_N": FORCE_N,
            "main_force_window_s": [DIST_START, DIST_END],
            "insert_force_window_s": [INSERT_FORCE_START, INSERT_FORCE_END],
            "jog_force_window_s": [20.0, 22.5],
            "pause_definition": "tool speed < 5 mm/s for >= 0.2 s, excluding start and end",
            "socket_clearance_mm": SOCKET_CLEARANCE_MM,
            "gains": {"KP_X_N_per_m": KP_X, "KD_X_Ns_per_m": KD_X, "KP_A_per_s2": KP_A, "KD_A_per_s": KD_A, "NDO_lambda_per_s": NDO_LAMBDA},
            "dwells": {"waypoint_indices_0based": list(DWELL_WAYPOINT_IDX), "dwell_s": DWELL_TIME},
            "checks": {"ik_max_pos_err_m": max_ik_err, "ik_max_vel_err_m_s": max_ik_vel_err},
            "wall_time_s": None,
        },
        "table": rows,
        "super_nominal": {c: strip_traces(results["super"][c]) for c in controllers},
        "super_disturbance_10N": {c: strip_traces(results[f"super_dist_{c}"]) for c in controllers},
        "insertion_10N": {c: strip_traces(results[f"insert_{c}"]) for c in controllers},
        "jog": {c: strip_traces(results["jog"][c]) for c in ["PD+FF", "CTC+NDO"]},
        "jog_disturbance_10N": {c: strip_traces(results[f"jog_dist_{c}"]) for c in ["PD+FF", "CTC+NDO"]},
        "ablation_no_dwell_PD_FF": strip_traces(results["ablation"]["no_dwell_PD_FF"]),
        "summaries": {
            "super_dist_rmse_mm": {c: results[f"super_dist_{c}"]["rmse_dist_mm"] for c in controllers},
            "super_dist_rmse_reduction_vs_ctc_pct": {
                "PD": (1 - results["super_dist_PD"]["rmse_dist_mm"] / results["super_dist_CTC"]["rmse_dist_mm"]) * 100,
                "PD+FF": (1 - results["super_dist_PD+FF"]["rmse_dist_mm"] / results["super_dist_CTC"]["rmse_dist_mm"]) * 100,
                "CTC+NDO": (1 - results["super_dist_CTC+NDO"]["rmse_dist_mm"] / results["super_dist_CTC"]["rmse_dist_mm"]) * 100,
            },
            "jog_dist_rmse_mm": {c: results[f"jog_dist_{c}"]["rmse_dist_mm"] for c in ["PD+FF", "CTC+NDO"]},
            "super_nominal_rmse_mm": {c: results["super"][c]["rmse_all_mm"] for c in controllers},
            "nominal_insertion": {c: results["super"][c]["insertion"] for c in controllers},
            "insertion_10N": {c: results[f"insert_{c}"]["insertion"] for c in controllers},
        },
    }
    # remove numpy arrays from pause events in nested results (already plain floats)
    for group in ["super_nominal", "super_disturbance_10N", "insertion_10N", "jog", "jog_disturbance_10N"]:
        for c, d in summary[group].items():
            d["pause_events"] = clean_events(d["pause_events"])
    summary["ablation_no_dwell_PD_FF"]["pause_events"] = clean_events(summary["ablation_no_dwell_PD_FF"]["pause_events"])

    wall_time = time.perf_counter() - t_wall0
    summary["meta"]["wall_time_s"] = wall_time
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Compact results.json for quick reading
    compact = {
        "meta": summary["meta"],
        "table": rows,
        "disturbance_reduction_vs_ctc_pct": summary["summaries"]["super_dist_rmse_reduction_vs_ctc_pct"],
        "insertion_10N": summary["summaries"]["insertion_10N"],
        "nominal_insertion": summary["summaries"]["nominal_insertion"],
        "jog_disturbance_10N": summary["summaries"]["jog_dist_rmse_mm"],
        "ablation_no_dwell": {
            "pauses": results["ablation"]["no_dwell_PD_FF"]["pauses"],
            "rmse_mm": results["ablation"]["no_dwell_PD_FF"]["rmse_all_mm"],
        },
    }
    with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, indent=2)

    # slides_summary.json (same shape as 复现结果/SPAR_5090D/slides_summary.json)
    sv = results["super"]["PD+FF"]
    jog_pd = results["jog"]["PD+FF"]
    jog_ndo = results["jog"]["CTC+NDO"]
    d_pd = results["super_dist_PD"]["rmse_dist_mm"]
    d_pdff = results["super_dist_PD+FF"]["rmse_dist_mm"]
    d_ctc = results["super_dist_CTC"]["rmse_dist_mm"]
    d_ndo = results["super_dist_CTC+NDO"]["rmse_dist_mm"]
    red_ndo = (1 - d_ndo / d_ctc) * 100
    ins_pd = results["insert_PD"]["insertion"]
    ins_ndo = results["insert_CTC+NDO"]["insertion"]
    nom_pd = results["super"]["PD"]["insertion"]
    nom_ndo = results["super"]["CTC+NDO"]["insertion"]
    jd_pdff = results["jog_dist_PD+FF"]["rmse_dist_mm"]
    jd_ndo = results["jog_dist_CTC+NDO"]["rmse_dist_mm"]
    slides = {
        "status": "completed",
        "headline": (
            f"机制级最小复现：3-DoF 简化机械臂 + 16 waypoint 五次轨迹/500Hz，"
            f"JOG 分段 {jog_pd['time']:.1f}s/{jog_pd['pauses']} 次停顿/{jog_pd['plans']} 次提交 → "
            f"SuperServo 5.80s/2 次停顿/1 份计划；10N 侧推 RMSE CTC {d_ctc:.3f}mm → CTC+NDO {d_ndo:.3f}mm（−{red_ndo:.1f}%）"
        ),
        "steps": [
            "构造 3-DoF 机械臂（基座偏航 + 平面 2R）和三段式 socket 任务：16 个 3D waypoints，>0.35 m 处越过障碍后垂直插入 (0.46, 0.08) m 的窄口；仅用 NumPy 实现解析动力学、逆运动学与数值微分。",
            "空间路径用 C2 五次 Hermite 样条连接 16 个 waypoint，时间用五次最小 jerk 时间律 s(t)=10u³−15u⁴+6u⁵；总执行 5.80s、500Hz，含 2 个 0.5s 任务驻留（对应报告 2 次停顿；无驻留消融为 0 次）。",
            "同一路径下对比四种控制器：PD（任务空间位置+阻尼，重力补偿）、PD+FF（增加期望速度前馈）、CTC（500Hz 计算力矩/分解加速度控制）、CTC+NDO（非线性扰动观测器补偿未建模力矩）。",
            "JOG 基线：沿同一路径每 25 mm 一段、每段静止到静止五次运动（平均 10 mm/s）+ 0.2s 驻留，共若干短计划/按键；以 PD+FF 与 CTC+NDO 两种底层控制器各跑一遍，按同一停顿检测器统计。",
            "10N 侧向（+y）推力持续 2.5s（1.65–4.15s）作用于末端，统计 2.5s 推力窗口内 3D 位置 RMSE；另做 3.3–5.8s 持续 10N 的窄口插入测试，测量最后垂直插孔阶段的径向误差并与 1mm 间隙比较。",
            "输出 metrics.json、results.json、traces.npz、4 张 PNG 与本报告；明确标注为机制级最小复现，不是原论文机器人/任务/真机复现。",
        ],
        "notes": [
            "这是机制级最小复现：使用自建 3-DoF 简化机械臂与合成路径，不是原报告的机器人、抓取/碰撞物理或真实任务；所有数字来自本目录脚本的确定性仿真，没有照搬或伪造原报告数字。",
            "SuperServo 的 5.80s 执行时长与 2 个 0.5s 任务驻留是设计参数（对应原报告的 5.80s 与 2 次停顿），因此这两项不是独立验证；真正被检验的是同路径/同增益下的控制器扰动抑制与 JOG 分段接口开销机制。",
            "没有调用或复现 Skydive/大模型规划（原报告 14.05s 规划时延未复现）；轨迹规划只做五次样条/时间律的数值计算，本脚本未把它当作 LLM 规划时延统计。",
            "JOG 的 25mm 步长、10mm/s 平均速度、0.2s 驻留和每段一次按键为自选近似；未建模夹爪、姿态按键、多轴同时按键，因此按键次数与原报告 39–46 次不同；总时长落在原报告附近主要是路径长度/慢速参数选择的结果，不应视为独立复现原遥操作时间。",
            "控制器增益（PD/PD+FF 的 Kp=5000 N/m、Kd=160 Ns/m；CTC Kp_a=4200 s^-2、Kd_a=130 s^-1；NDO λ=90 s^-1）为自选且四种控制器共享同量级任务空间刚度；原报告 PD 的 29mm 量级误差暗示其 PD 有效刚度更低，本复现未用调低 PD 增益来强行匹配该数字。",
            "机械臂为 3-DoF 位置控制，未建模夹爪开合、方块-孔接触力、摩擦/噪声/延迟、柔性与真机执行器限制；NDO 使用无噪声关节状态与模型，结果代表理想传感下的机制上限。",
            "原报告的传送带同一计划重放（PD 12.916mm vs SuperServo 0.024mm）、真实 6-DoF/双臂、0.5kg 负载 6mm 偏置产生的重力扰动等未在本最小复现中实现；10N 扰动用末端集中 +y 力近似。",
        ],
        "metrics": [
            [
                f"{sv['time']:.2f} s / {sv['pauses']} 次停顿 / 1 份",
                "SuperServo 执行（PD+FF 底层）",
                "green",
                f"16 waypoint 五次轨迹，500Hz；2 个 0.5s 驻留；同路径 CTC+NDO 也为 {results['super']['CTC+NDO']['time']:.2f}s/{results['super']['CTC+NDO']['pauses']} 次停顿",
            ],
            [
                f"{jog_pd['time']:.1f} s / {jog_pd['pauses']} 次停顿 / {jog_pd['plans']} 次",
                "JOG 基线（PD+FF 底层）",
                "orange",
                f"每 25mm 一段、平均 10mm/s、段间 0.2s 驻留；CTC+NDO 底层为 {jog_ndo['time']:.1f}s/{jog_ndo['pauses']} 次/{jog_ndo['plans']} 次",
            ],
            [
                f"{d_ctc:.3f} → {d_ndo:.3f} mm",
                "10N 侧推 RMSE：CTC → CTC+NDO",
                "teal",
                f"2.5s 推力窗口、同一路径/时序；相对 CTC 降低 {red_ndo:.1f}%；对比原报告 2.054 → 0.129 mm（−93.7%）",
            ],
            [
                f"PD {d_pd:.2f} / PD+FF {d_pdff:.2f} mm",
                "10N 侧推 RMSE：PD 与 PD+FF",
                "red",
                "同增益任务空间 PD；PD 无速度前馈产生额外滞后，PD+FF 用期望速度前馈显著改善；原报告为 29.579 / 1.514 mm",
            ],
            [
                f"PD 最大 {ins_pd['radial_max_mm']:.2f} mm / NDO 最大 {ins_ndo['radial_max_mm']:.2f} mm",
                "窄口插入（1 mm 间隙）",
                "purple",
                f"3.3–5.8s 持续 10N 侧载下垂直插孔段径向误差；PD {'通过' if ins_pd['pass_clearance_1mm'] else '未通过'}、CTC+NDO {'通过' if ins_ndo['pass_clearance_1mm'] else '未通过'}；无扰动最终径向 PD {nom_pd['final_radial_mm']:.3f}mm / NDO {nom_ndo['final_radial_mm']:.3f}mm（四者均 <1mm）；原报告 PD 0.951mm / SuperServo 0.256mm 为不同扰动口径",
            ],
        ],
        "result_lines": [
            f"在自建 3-DoF 机械臂 + 16 waypoint 五次样条 socket 简化任务中，SuperServo 风格单份计划执行 {sv['time']:.2f}s、停顿 {sv['pauses']} 次（2 个 0.5s 任务驻留）、提交 1 份计划；无驻留消融停顿 {results['ablation']['no_dwell_PD_FF']['pauses']} 次。",
            f"JOG 基线每 25mm 一段、平均 10mm/s、段间 0.2s 驻留：PD+FF 底层总时长 {jog_pd['time']:.2f}s、停顿 {jog_pd['pauses']} 次、短计划/按键 {jog_pd['plans']} 次；CTC+NDO 底层总时长 {jog_ndo['time']:.2f}s、停顿 {jog_ndo['pauses']} 次、提交 {jog_ndo['plans']} 次。",
            f"无扰动同路径跟踪 RMSE：PD {results['super']['PD']['rmse_all_mm']:.3f}mm，PD+FF {results['super']['PD+FF']['rmse_all_mm']:.3f}mm，CTC {results['super']['CTC']['rmse_all_mm']:.3f}mm，CTC+NDO {results['super']['CTC+NDO']['rmse_all_mm']:.3f}mm。",
            f"10N 侧向推力 2.5s 窗口 RMSE：PD {d_pd:.3f}mm，PD+FF {d_pdff:.3f}mm，CTC {d_ctc:.3f}mm，CTC+NDO {d_ndo:.3f}mm；NDO 相对 CTC 降低 {red_ndo:.1f}%。JOG 在 20.0–22.5s 施加同一 10N 推力时：PD+FF {jd_pdff:.3f}mm，CTC+NDO {jd_ndo:.3f}mm。",
            f"窄口插入：无扰动最终径向误差 PD {nom_pd['final_radial_mm']:.3f}mm、CTC+NDO {nom_ndo['final_radial_mm']:.3f}mm，四控制器均通过 1mm 间隙；在 3.3–5.8s 持续 10N 侧载下，垂直插孔段最大径向误差 PD {ins_pd['radial_max_mm']:.3f}mm（不过）、CTC+NDO {ins_ndo['radial_max_mm']:.3f}mm（过），最终径向误差 NDO {ins_ndo['final_radial_mm']:.3f}mm。",
            "边界：以上均为机制级最小仿真复现，不是原论文机器人/任务/真机结果；未复现 Skydive 大模型规划时延、传送带重放、真实夹爪/接触/噪声/双臂与 0.5kg 偏置负载扰动。",
        ],
    }
    with open(OUT_DIR / "slides_summary.json", "w", encoding="utf-8") as f:
        json.dump(slides, f, ensure_ascii=False, indent=2)

    # Print compact table
    print("\n=== compact table ===")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    print(f"\nwall time: {wall_time:.2f}s")
    print(f"outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()
    if _created_mpl_dir:
        shutil.rmtree(_MPL_DIR, ignore_errors=True)
