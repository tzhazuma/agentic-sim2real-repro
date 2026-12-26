# -*- coding: utf-8 -*-
"""Real MuJoCo <flexcomp> cloth folding simulation with dual PiPER arms.

The cloth is a real deformable flex body; arms are driven only through their
position actuators.  Nothing here modifies cloth vertices directly.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import mujoco
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as Rot

BASE_LOCAL = r"C:\Users\tzh03\piper_extract_local"
sys.path.insert(0, BASE_LOCAL)
import scene_lib as sl
from ik_controller import DualPiperIK, Q_HOME

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE_DIR = os.path.join(ROOT, "scenes")
IMAGE_DIR = os.path.join(ROOT, "images")
RUN_DIR = os.path.join(ROOT, "runs")
REF_DIR = os.path.join(BASE_LOCAL, "fold_the_towel_episode_000000")

# Real towel footprint derived from top_s0.jpg blue mask and the topcam projection
# (1 px = 1.213 mm at z=0; bbox [296,93,515,289] -> x[-0.028,0.226], y[-0.057,0.170]).
TOWEL_CENTER = (0.099, 0.057)
TOWEL_SIZE = (0.253, 0.226)
CREASE_Y = 0.057
CAM_Z = 1.05
CAM_FOVY = 31.0
FY = 240.0 / math.tan(math.radians(CAM_FOVY) / 2.0)


def default_config():
    return {
        "name": "baseline",
        # cloth
        "count": [20, 16],
        "spacing": [0.0133, 0.01507, 0.05],
        "cloth_pos": [0.099, 0.057, 0.006],
        "radius": 0.0020,
        "mass": 0.12,
        "rgba": [0.10, 0.38, 0.68, 1.0],
        "young": 1.0e5,
        "poisson": 0.3,
        "damping": 0.02,
        "thickness": 0.002,
        "elastic2d": "both",
        "cloth_friction": 1.5,
        "cloth_condim": 4,
        "cloth_margin": 0.0,
        "cloth_solref": "0.004 1",
        "cloth_solimp": "0.95 0.99 0.001",
        "cloth_priority": 1,
        "selfcollide": "none",
        # gripper pads / task
        "pad_size": [0.012, 0.028, 0.002],
        "pad_bottom": -0.0005,
        "arm_gravcomp": 1.0,
        "pad_friction": 3.0,
        "arm_kp": [720.0, 1200.0, 1120.0, 640.0, 400.0, 240.0, 1200.0, 1200.0],
        "arm_kv": [20.0, 20.0, 20.0, 10.0, 8.0, 5.0, 2.0, 2.0],
        "arm_force": [150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 80.0, 80.0],
        "grasp_x": [0.050, 0.195],
        "grasp_y": -0.056,
        "z_grasp": 0.0345,
        "tilt_deg": [30.0, 20.0],
        "psi_deg": [90.0, -90.0],
        "grip_outer_open": 0.003,
        "grip_inner_open": 0.028,
        "grip_outer_closed": 0.0012,
        "grip_inner_closed": 0.0,
        "grip_release_outer": 0.010,
        "grip_release_inner": 0.025,
        "peak_h": 0.17,
        "place_z": 0.055,
        # timing (seconds)
        "t_settle": 1.2,
        "t_approach": 1.8,
        "t_descend": 1.4,
        "t_hold_grasp": 0.6,
        "t_close": 0.8,
        "t_arc": 6.5,
        "t_hold": 0.4,
        "t_release": 0.7,
        "t_retract": 1.2,
        "t_home": 1.6,
        "t_final": 1.2,
        "dt_ctrl": 0.04,
        "physics_dt": 0.002,
        "render": True,
    }



def pad_geoms_for(cfg, prefix, side_idx):
    """Build table-aligned pad geoms attached to link7/link8.

    The wrist is pitched to reach the towel; instead of letting the pads pitch with
    it (which slants their bottom edges and wedges the cloth out), the pad boxes are
    oriented at the grasp pose so their faces are vertical and bottom edges horizontal,
    as a flat parallel-jaw grip.  The gripper orientation is constant over the fold.
    """
    side = "L" if prefix == "L_" else "R"
    x_g = cfg["grasp_x"][side_idx]
    y_g = cfg["grasp_y"]
    z_g = cfg["z_grasp"]
    tilt = cfg["tilt_deg"][side_idx]
    psi = cfg["psi_deg"][side_idx]
    Rdes = rot_des(side, tilt, psi)
    tcp = np.array([x_g, y_g, z_g])
    # link7 / link8 frame rotations relative to link6 (from piper_description.xml)
    q_l7 = np.array([0.707105, 0.707108, 0.0, 0.0])  # w x y z
    q_l8 = np.array([-2.59734e-06, -2.59735e-06, -0.707108, -0.707105])
    R_l7 = Rot.from_quat([q_l7[1], q_l7[2], q_l7[3], q_l7[0]]).as_matrix()
    R_l8 = Rot.from_quat([q_l8[1], q_l8[2], q_l8[3], q_l8[0]]).as_matrix()
    link_z_in_l6 = 0.1358
    # desired pad world orientation: local x -> world x, local y -> world z, local z -> world y
    R_pad_world = np.array([[1.0, 0.0, 0.0],
                            [0.0, 0.0, -1.0],
                            [0.0, 1.0, 0.0]])
    half_w, half_h, half_t = cfg.get("pad_size", [0.012, 0.028, 0.002])
    pad_bottom = cfg.get("pad_bottom", -0.0005)
    center_z = pad_bottom + half_h
    out = {}
    for pad_name, Rrel, plink, axis_local, q_open in [
        ("pad7", R_l7, np.array([0.0, 0.0, link_z_in_l6]), np.array([0.0, 0.0, 1.0]), 0.035),
        ("pad8", R_l8, np.array([0.0, 0.0, link_z_in_l6]), np.array([0.0, 0.0, -1.0]), -0.035),
    ]:
        # world displacement at open (q=+0.035 for joint7, -0.035 for joint8)
        disp_world = Rdes @ Rrel @ (axis_local * q_open)
        sgn = 1.0 if disp_world[1] >= 0 else -1.0
        center_world = np.array([x_g, y_g + sgn * half_t, center_z])
        delta = center_world - tcp
        # link origin is at link6 z=0.1358; site tcp is at link6 z=0.112
        p_local = Rrel.T @ (Rdes.T @ delta - (plink - np.array([0.0, 0.0, 0.112])))
        R_local = Rrel.T @ Rdes.T @ R_pad_world
        quat = Rot.from_matrix(R_local).as_quat()  # x y z w
        qw, qx, qy, qz = quat[3], quat[0], quat[1], quat[2]
        pf = cfg["pad_friction"]
        condim = cfg.get("pad_condim", 4)
        out[pad_name] = (
            f'<geom name="{prefix}{pad_name}" type="box" '
            f'pos="{p_local[0]:.5f} {p_local[1]:.5f} {p_local[2]:.5f}" '
            f'quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}" '
            f'size="{half_w} {half_h} {half_t}" friction="{pf:.3f} 0.05 0.001" '
            f'condim="{condim}" rgba="0.92 0.92 0.90 1" contype="1" conaffinity="1"/>'
        )
    return out


def side_outer_pad(cfg, side_idx):
    """Return 7 or 8: which pad is on the outside (-Y) of the cloth edge."""
    side = "L" if side_idx == 0 else "R"
    Rdes = rot_des(side, cfg["tilt_deg"][side_idx], cfg["psi_deg"][side_idx])
    q_l7 = np.array([0.707105, 0.707108, 0.0, 0.0])
    R_l7 = Rot.from_quat([q_l7[1], q_l7[2], q_l7[3], q_l7[0]]).as_matrix()
    disp = Rdes @ R_l7 @ np.array([0.0, 0.0, 1.0])
    return 7 if disp[1] < 0 else 8


def scene_xml(cfg):
    assets = sl.assets_with_prefixes().replace('file="../meshes/', 'file="')
    bL, aL, _ = sl.arm_xml("L_", "baseL", -0.50, 0.0, 0.0)
    bR, aR, _ = sl.arm_xml("R_", "baseR", 0.60, 0.0, 180.0)
    if cfg.get("arm_gravcomp", 1.0) > 0:
        bL = bL.replace("<body ", f'<body gravcomp="{cfg["arm_gravcomp"]}" ')
        bR = bR.replace("<body ", f'<body gravcomp="{cfg["arm_gravcomp"]}" ')
    # Robot link meshes are visual only; the rubber pads are the collision geoms
    # (keeps table/cloth contact on the pads, avoiding mesh crevices/edges hooking cloth).
    bL = bL.replace('contype="2" conaffinity="1"', 'contype="0" conaffinity="0"')
    bR = bR.replace('contype="2" conaffinity="1"', 'contype="0" conaffinity="0"')
    for pref, bstr, idx in [("L_", bL, 0), ("R_", bR, 1)]:
        pads = pad_geoms_for(cfg, pref, idx)
        bstr = re.sub(rf'<geom name="{pref}pad7"[^>]*/>', pads["pad7"], bstr)
        bstr = re.sub(rf'<geom name="{pref}pad8"[^>]*/>', pads["pad8"], bstr)
        if pref == "L_":
            bL = bstr
        else:
            bR = bstr

    def tune_act(act_str, pref):
        for j in range(8):
            kp = cfg["arm_kp"][j]
            fr = cfg["arm_force"][j]
            head = f'name="{pref}act{j+1}" joint="{pref}joint{j+1}"'
            idx = act_str.find(head)
            if idx < 0:
                continue
            end = act_str.find("/>", idx)
            kv = cfg["arm_kv"][j]
            tag = act_str[idx:end]
            tag = re.sub(r'kp="[^"]+"', f'kp="{kp}" kv="{kv}"', tag)
            tag = re.sub(r'forcerange="[^"]+"', f'forcerange="{-fr} {fr}"', tag)
            act_str = act_str[:idx] + tag + act_str[end:]
        return act_str

    aL = tune_act(aL, "L_")
    aR = tune_act(aR, "R_")

    nx, ny = cfg["count"]
    spx, spy = cfg["spacing"][0], cfg["spacing"][1]
    px, py, pz = cfg["cloth_pos"]
    solref = f'solref="{cfg["cloth_solref"]}"' if cfg.get("cloth_solref") else ""
    solimp = f'solimp="{cfg["cloth_solimp"]}"' if cfg.get("cloth_solimp") else ""
    priority = cfg.get("cloth_priority", 1)
    contact_attrs = (
        f'contype="1" conaffinity="1" condim="{cfg["cloth_condim"]}" priority="{priority}" '
        f'friction="{cfg["cloth_friction"]} 0.05 0.01" margin="{cfg["cloth_margin"]}" gap="0" '
        f'selfcollide="{cfg["selfcollide"]}" {solref} {solimp}'
    )
    cloth = f'''<flexcomp name="towel" type="grid" count="{nx} {ny} 1"
        spacing="{spx:.5f} {spy:.5f} 0.05" dim="2" radius="{cfg["radius"]}" mass="{cfg["mass"]}"
        pos="{px:.5f} {py:.5f} {pz:.5f}" rgba="{cfg["rgba"][0]} {cfg["rgba"][1]} {cfg["rgba"][2]} {cfg["rgba"][3]}">
      <contact {contact_attrs}/>
      <elasticity young="{cfg["young"]}" poisson="{cfg["poisson"]}" damping="{cfg["damping"]}" thickness="{cfg["thickness"]}" elastic2d="{cfg.get("elastic2d","both")}"/>
    </flexcomp>'''

    xml = f'''<mujoco model="towel_fold_flexcomp">
  <compiler angle="radian" meshdir="../meshes"/>
  <option timestep="{cfg["physics_dt"]}" gravity="0 0 -9.81" integrator="discrete" solver="Newton" tolerance="1e-6">
    <flag contact="enable"/>
  </option>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="4096"/>
  </visual>
  {assets}
  <actuator>
    {aL}
    {aR}
  </actuator>
  <worldbody>
    <light pos="0.2 -0.2 1.8" dir="0 0 -1" diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
    <light pos="-0.6 0.5 1.2" dir="0.3 -0.2 -0.9" diffuse="0.25 0.25 0.25" ambient="0.0 0.0 0.0" specular="0.0 0.0 0.0"/>
    <geom name="table_mat" type="plane" size="3 3 0.1" pos="0 0 0" rgba="0.114 0.392 0.376 1" friction="1.1 0.05 0.01"/>
    {bL}
    {bR}
    {cloth}
    <camera name="topcam" pos="0 0 {CAM_Z}" quat="1 0 0 0" fovy="{CAM_FOVY}"/>
    <camera name="persp" pos="0.15 -0.80 0.70" xyaxes="1 0 0 0 0.6 0.8" fovy="45"/>
  </worldbody>
</mujoco>'''
    return xml


def rot_des(side, tilt_deg, psi_deg=0.0):
    th = math.radians(tilt_deg)
    ps = math.radians(psi_deg)
    s = 1.0 if side == "L" else -1.0
    z = np.array([s * math.sin(th), 0.0, -math.cos(th)])
    y = np.array([math.cos(ps), math.sin(ps), 0.0])
    y = y - z * np.dot(y, z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rot_err(Rd, Rc):
    Re = Rd @ Rc.T
    c = np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0)
    ang = math.acos(c)
    if ang < 1e-6:
        return np.zeros(3), 0.0
    ax = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    ax = ax / (2.0 * math.sin(ang) + 1e-9)
    return ax * ang, ang


def solve_ik(m, ik, side, target, tilt_deg, psi_deg=0.0, q_seeds=(), n_random=24, rng=None):
    """Damped least-squares IK for tilted-gripper pose (real model Jacobian)."""
    target = np.asarray(target, float)
    Rd = rot_des(side, tilt_deg, psi_deg)
    sid = ik.sid[side]
    adr = ik.qadr[side][:6]
    dadr = ik.dadr[side][:6]
    rng = rng or np.random.default_rng(0)
    bx, by = ik.base_pos[side][0], ik.base_pos[side][1]
    q1 = math.atan2(target[1] - by, target[0] - bx) - ik.base_yaw[side]
    seeds = [np.clip(np.asarray(q, float), ik.q_low, ik.q_high) for q in q_seeds]
    seeds.append(np.array([q1, math.radians(110), math.radians(-75), 0.0, 0.0, 0.0]))
    for _ in range(n_random):
        seeds.append(np.array([
            q1 + rng.uniform(-0.25, 0.25),
            rng.uniform(0.3, 2.5),
            rng.uniform(-2.4, -0.2),
            rng.uniform(-0.7, 0.7),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-2.0, 2.0),
        ]))
    di = ik.d_ik
    best = None
    for q0 in seeds:
        q = np.clip(q0, ik.q_low, ik.q_high)
        for _ in range(55):
            di.qpos[adr] = q
            mujoco.mj_kinematics(m, di)
            mujoco.mj_comPos(m, di)
            ep = target - di.site_xpos[sid]
            er, ang = rot_err(Rd, di.site_xmat[sid].reshape(3, 3))
            if np.linalg.norm(ep) < 0.001 and ang < 0.02:
                break
            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, di, jacp, jacr, sid)
            J = np.vstack([jacp[:, dadr], 0.5 * jacr[:, dadr]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + (0.02 ** 2) * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.22, 0.22), ik.q_low, ik.q_high)
        di.qpos[adr] = q
        mujoco.mj_kinematics(m, di)
        er, ang = rot_err(Rd, di.site_xmat[sid].reshape(3, 3))
        pe = float(np.linalg.norm(target - di.site_xpos[sid]))
        sc = pe + 0.02 * ang
        if len(q_seeds) > 0:
            sc += 0.001 * float(np.linalg.norm(q - q_seeds[0]))
        if best is None or sc < best[0]:
            best = (sc, q.copy(), pe, ang)
        if best[2] < 0.002 and best[3] < 0.04:
            break
    return best[1], best[2], best[3]


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def plan_trajectory(m, ik, cfg):
    """Plan per-arm IK joint nodes for every phase; returns schedule recipe."""
    rng = np.random.default_rng(123)
    z_g = cfg["z_grasp"]
    y_g = cfg["grasp_y"]
    y_c = CREASE_Y
    y_end = y_c + (y_c - y_g)
    plan = {}
    ik_report = {}
    for side_idx, side in enumerate(["L", "R"]):
        x_g = cfg["grasp_x"][side_idx]
        tilt = cfg["tilt_deg"][side_idx]
        psi = cfg["psi_deg"][side_idx]
        q_home = Q_HOME[side].copy()
        # 1) hover
        q_hover, pe_h, ra_h = solve_ik(m, ik, side, [x_g, y_g, 0.095], tilt, psi, [q_home], n_random=40, rng=rng)
        # 2) descend nodes (top to grasp)
        z_nodes = np.linspace(0.095, z_g, 12)[1:]
        q_down = [q_hover]
        down_errs = []
        for z in z_nodes:
            q, pe, ra = solve_ik(m, ik, side, [x_g, y_g, z], tilt, psi, [q_down[-1]], n_random=6, rng=rng)
            q_down.append(q)
            down_errs.append((pe, ra))
        q_grasp = q_down[-1]
        # 3) fold arc: alpha 0..pi, 41 nodes
        alphas = np.linspace(0.0, math.pi, 41)
        q_arc = []
        arc_errs = []
        q_prev = q_grasp
        for a in alphas:
            y = y_c - (y_c - y_g) * math.cos(a)
            # rise over the crease, then stop the descent above the folded stack
            # (place_z) so finger meshes do not pierce the folded cloth
            s_lift = float(smoothstep((a / math.pi - 0.5) / 0.5))
            z = z_g + (cfg["peak_h"] - z_g) * math.sin(a) + (cfg["place_z"] - z_g) * s_lift
            q, pe, ra = solve_ik(m, ik, side, [x_g, y, z], tilt, psi, [q_prev], n_random=6, rng=rng)
            q_arc.append(q)
            arc_errs.append((pe, ra))
            q_prev = q
        # 4) release at place_z (small vertical move from arc end)
        q_place, pe_p, ra_p = solve_ik(m, ik, side, [x_g, y_end, cfg["place_z"]], tilt, psi, [q_prev], n_random=6, rng=rng)
        # 5) retract vertically
        z_ret = np.linspace(cfg["place_z"], 0.14, 10)[1:]
        q_ret = [q_place]
        ret_errs = []
        for z in z_ret:
            q, pe, ra = solve_ik(m, ik, side, [x_g, y_end, z], tilt, psi, [q_ret[-1]], n_random=6, rng=rng)
            q_ret.append(q)
            ret_errs.append((pe, ra))
        plan[side] = {
            "x_g": x_g, "y_g": y_g, "y_end": y_end,
            "q_home": q_home, "q_hover": q_hover, "q_down": q_down,
            "q_grasp": q_grasp, "q_arc": q_arc, "q_place": q_place, "q_retract": q_ret,
        }
        ik_report[side] = {
            "hover_pe": pe_h, "hover_ang": ra_h,
            "down_max_pe": max(e[0] for e in down_errs + [(pe_p, ra_p)]),
            "down_max_ang": max(e[1] for e in down_errs + [(pe_p, ra_p)]),
            "arc_max_pe": max(e[0] for e in arc_errs),
            "arc_max_ang": max(e[1] for e in arc_errs),
            "retract_max_pe": max(e[0] for e in ret_errs),
            "retract_max_ang": max(e[1] for e in ret_errs),
        }
    return plan, ik_report


def make_schedule(cfg, plan):
    sides = ["L", "R"]
    home = {s: plan[s]["q_home"] for s in sides}
    phases = [
        {"name": "settle", "dur": cfg["t_settle"], "kind": "hold", "q0": home, "grip_note": "open"},
        {"name": "approach", "dur": cfg["t_approach"], "kind": "joint", "q0": home,
         "q1": {s: plan[s]["q_hover"] for s in sides}, "grip_note": "open"},
        {"name": "descend", "dur": cfg["t_descend"], "kind": "nodes",
         "nodes": {s: plan[s]["q_down"] for s in sides}, "grip_note": "open"},
        {"name": "pre_close_hold", "dur": cfg["t_hold_grasp"], "kind": "hold",
         "q0": {s: plan[s]["q_grasp"] for s in sides}, "grip_note": "open"},
        {"name": "close", "dur": cfg["t_close"], "kind": "hold",
         "q0": {s: plan[s]["q_grasp"] for s in sides}, "grip_note": "close"},
        {"name": "fold_arc", "dur": cfg["t_arc"], "kind": "nodes",
         "nodes": {s: plan[s]["q_arc"] for s in sides}, "grip_note": "closed"},
        {"name": "place", "dur": cfg["t_hold"], "kind": "joint",
         "q0": {s: plan[s]["q_arc"][-1] for s in sides},
         "q1": {s: plan[s]["q_place"] for s in sides}, "grip_note": "closed"},
        {"name": "release", "dur": cfg["t_release"], "kind": "hold",
         "q0": {s: plan[s]["q_place"] for s in sides}, "grip_note": "release"},
        {"name": "retract", "dur": cfg["t_retract"], "kind": "nodes",
         "nodes": {s: plan[s]["q_retract"] for s in sides}, "grip_note": "release"},
        {"name": "go_home", "dur": cfg["t_home"], "kind": "joint",
         "q0": {s: plan[s]["q_retract"][-1] for s in sides}, "q1": home, "grip_note": "release"},
        {"name": "final_settle", "dur": cfg["t_final"], "kind": "hold", "q0": home, "grip_note": "release"},
    ]
    open_state = np.array([cfg["grip_outer_open"], cfg["grip_inner_open"]])
    closed_state = np.array([cfg["grip_outer_closed"], cfg["grip_inner_closed"]])
    release_state = np.array([cfg["grip_release_outer"], cfg["grip_release_inner"]])
    g = open_state.copy()
    out = []
    for ph in phases:
        ph = dict(ph)
        g_start = g.copy()
        note = ph["grip_note"]
        if note == "open":
            g_end = open_state.copy()
        elif note in ("close", "closed"):
            g_end = closed_state.copy()
        elif note == "release":
            g_end = release_state.copy()
        else:
            g_end = g_start.copy()
        ph["grip_start"] = g_start
        ph["grip_end"] = g_end
        g = g_end
        out.append(ph)
    return out


def eval_phase_tick(ph, tau, side):
    """Return (q_target[6], grip pair [outer_stroke, inner_stroke])."""
    if ph["kind"] == "hold":
        q = ph["q0"][side]
    elif ph["kind"] == "joint":
        s = smoothstep(tau)
        q = ph["q0"][side] * (1.0 - s) + ph["q1"][side] * s
    else:
        nodes = ph["nodes"][side]
        n = len(nodes)
        s = smoothstep(tau) * (n - 1)
        i0 = int(math.floor(s))
        i1 = min(n - 1, i0 + 1)
        f = s - i0
        q = nodes[i0] * (1.0 - f) + nodes[i1] * f
    s = smoothstep(tau)
    g = ph["grip_start"] * (1.0 - s) + ph["grip_end"] * s
    return q, g


def apply_grip(ik, d, side, s_pair, cfg):
    idx = 0 if side == "L" else 1
    s_out = float(np.clip(s_pair[0], 0.0, 0.035))
    s_in = float(np.clip(s_pair[1], 0.0, 0.035))
    if side_outer_pad(cfg, idx) == 7:
        q7, q8 = s_out, s_in
    else:
        q7, q8 = s_in, s_out
    d.ctrl[ik.aid[side][6]] = q7
    d.ctrl[ik.aid[side][7]] = -q8


def project_topcam(pts):
    """Project world points (N,3) through topcam in MuJoCo convention (image y down)."""
    pts = np.asarray(pts)
    z = CAM_Z - pts[:, 2]
    u = 320.0 + FY * pts[:, 0] / z
    v = 240.0 - FY * pts[:, 1] / z
    return np.column_stack([u, v])


def cloth_mask_from_verts(verts, elem, w=640, h=480):
    """Rasterize projected cloth triangles into a boolean mask."""
    uv = project_topcam(verts)
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for tri in elem:
        pts = [(float(uv[i, 0]), float(uv[i, 1])) for i in tri]
        dr.polygon(pts, fill=255)
    return np.asarray(img) > 127


def extract_blue_mask(rgb):
    r = rgb[..., 0].astype(float) / 255.0
    g = rgb[..., 1].astype(float) / 255.0
    b = rgb[..., 2].astype(float) / 255.0
    return (b > r * 1.4) & (b > g * 1.15) & (b > 0.25)


def bbox_from_mask(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def render_cam(m, d, renderer, cam_name):
    cam = mujoco.MjvCamera()
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cid
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    renderer.update_scene(d, camera=cam, scene_option=opt)
    return renderer.render().copy()


def run_episode(cfg, verbose=True, save_frames=True, render=True):
    t_wall0 = time.time()
    scene_name = cfg.get("name", "baseline")
    os.makedirs(RUN_DIR, exist_ok=True)
    run_dir = os.path.join(RUN_DIR, scene_name)
    os.makedirs(run_dir, exist_ok=True)
    scene_path = os.path.join(SCENE_DIR, f"{scene_name}.xml")
    xml = scene_xml(cfg)
    with open(scene_path, "w", encoding="utf-8") as f:
        f.write(xml)

    m = mujoco.MjModel.from_xml_path(scene_path)
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    open_state = np.array([cfg["grip_outer_open"], cfg["grip_inner_open"]])
    # home pose
    for s in ("L", "R"):
        idx = 0 if s == "L" else 1
        for i in range(6):
            d.qpos[ik.qadr[s][i]] = Q_HOME[s][i]
        if side_outer_pad(cfg, idx) == 7:
            q7, q8 = open_state[0], open_state[1]
        else:
            q7, q8 = open_state[1], open_state[0]
        d.qpos[ik.qadr[s][6]] = q7
        d.qpos[ik.qadr[s][7]] = -q8
        apply_grip(ik, d, s, open_state, cfg)
    mujoco.mj_forward(m, d)
    for s in ("L", "R"):
        apply_grip(ik, d, s, open_state, cfg)
    # settle robot at home under control
    for i in range(6):
        d.ctrl[ik.aid["L"][i]] = Q_HOME["L"][i]
        d.ctrl[ik.aid["R"][i]] = Q_HOME["R"][i]

    plan, ik_report = plan_trajectory(m, ik, cfg)
    phases = make_schedule(cfg, plan)

    t_pred = sum(p["dur"] for p in phases)
    if verbose:
        print(f"[{scene_name}] model: nq={m.nq}, nv={m.nv}, nflexelem={m.nflexelem}, nflexvert={m.nflexvert}, "
              f"nconmax={getattr(m,'nconmax',None)}, planned_sim={t_pred:.2f}s")
        print(f"[{scene_name}] IK:", json.dumps(ik_report))

    elem = m.flex_elem.reshape(-1, 3).copy()
    n_step = int(round(cfg["dt_ctrl"] / cfg["physics_dt"]))
    renderer = mujoco.Renderer(m, 480, 640) if render else None

    # phase start/end global times for keyframe capture
    phase_times = {}
    tt = 0.0
    for ph in phases:
        phase_times[ph["name"]] = (tt, tt + ph["dur"])
        tt += ph["dur"]

    def phase_frac_now(t):
        for ph in phases:
            t0 = phase_times[ph["name"]][0]
            t1 = phase_times[ph["name"]][1]
            if t0 <= t < t1 or ph is phases[-1]:
                return ph["name"], t0, t1
        return phases[-1]["name"], phase_times[phases[-1]["name"]][0], phase_times[phases[-1]["name"]][1]

    # keyframes to save (global time, label)
    key_specs = [
        ("initial", phase_times["settle"][1] - 1e-4),
        ("grasp", phase_times["close"][1] - 1e-4),
        ("lift", phase_times["fold_arc"][0] + 0.30 * cfg["t_arc"]),
        ("peak", phase_times["fold_arc"][0] + 0.50 * cfg["t_arc"]),
        ("fold_mid", phase_times["fold_arc"][0] + 0.68 * cfg["t_arc"]),
        ("pre_release", phase_times["place"][1] - 1e-4),
        ("released", phase_times["release"][1] - 1e-4),
        ("folded", phase_times["final_settle"][1] - 1e-4),
    ]
    key_times = {label: t for label, t in key_specs}
    next_key_idx = 0
    frames = {}

    traj = []
    n_total_ticks = int(math.ceil(t_pred / cfg["dt_ctrl"] - 1e-9))
    # initial settle: run control ticks from time 0; phases begin at 0
    for tick in range(n_total_ticks):
        t = tick * cfg["dt_ctrl"]
        pname, t0, t1 = phase_frac_now(t)
        tau = (t - t0) / max(1e-9, (t1 - t0))
        ph = next(p for p in phases if p["name"] == pname)
        for s in ("L", "R"):
            q, g = eval_phase_tick(ph, tau, s)
            for i in range(6):
                d.ctrl[ik.aid[s][i]] = q[i]
            apply_grip(ik, d, s, g, cfg)
        for _ in range(n_step):
            mujoco.mj_step(m, d)

        verts = d.flexvert_xpos.copy()
        cen = verts.mean(axis=0)
        span = verts[:, :2].max(axis=0) - verts[:, :2].min(axis=0)
        tcpL = d.site_xpos[ik.sid["L"]].copy()
        tcpR = d.site_xpos[ik.sid["R"]].copy()
        rec = {
            "t": round(float(d.time), 3),
            "phase": pname,
            "cen": [round(float(x), 4) for x in cen],
            "span": [round(float(x), 4) for x in span],
            "zmin": round(float(verts[:, 2].min()), 4),
            "zmax": round(float(verts[:, 2].max()), 4),
            "tcpL": [round(float(x), 4) for x in tcpL],
            "tcpR": [round(float(x), 4) for x in tcpR],
            "ncon": int(d.ncon),
        }
        traj.append(rec)

        # capture keyframes after reaching their time
        while next_key_idx < len(key_specs) and t + cfg["dt_ctrl"] >= key_specs[next_key_idx][1] - 1e-6:
            label = key_specs[next_key_idx][0]
            frames[label] = {
                "verts": verts.copy(),
                "tcpL": tcpL.copy(), "tcpR": tcpR.copy(),
                "t": float(d.time),
            }
            if renderer is not None:
                top = render_cam(m, d, renderer, "topcam")
                per = render_cam(m, d, renderer, "persp")
                Image.fromarray(top).save(os.path.join(run_dir, f"{label}_top.png"))
                Image.fromarray(per).save(os.path.join(run_dir, f"{label}_persp.png"))
            next_key_idx += 1
            if verbose:
                print(f"  key {label}: t={d.time:.2f} cen=({cen[0]:.3f},{cen[1]:.3f},{cen[2]:.3f}) "
                      f"span=({span[0]:.3f},{span[1]:.3f}) zmax={verts[:,2].max():.3f} phase={pname}")

    # capture any remaining keyframes at final state (e.g. folded after final settle)
    while next_key_idx < len(key_specs):
        label = key_specs[next_key_idx][0]
        verts = d.flexvert_xpos.copy()
        frames[label] = {
            "verts": verts.copy(),
            "tcpL": d.site_xpos[ik.sid["L"]].copy(),
            "tcpR": d.site_xpos[ik.sid["R"]].copy(),
            "t": float(d.time),
        }
        if renderer is not None:
            Image.fromarray(render_cam(m, d, renderer, "topcam")).save(os.path.join(run_dir, f"{label}_top.png"))
            Image.fromarray(render_cam(m, d, renderer, "persp")).save(os.path.join(run_dir, f"{label}_persp.png"))
        if verbose:
            print(f"  key {label} (post-loop): t={d.time:.2f} cen=({verts[:,0].mean():.3f},{verts[:,1].mean():.3f},{verts[:,2].mean():.3f})")
        next_key_idx += 1

    # ---- evaluation metrics ----
    real_s0 = np.asarray(Image.open(os.path.join(REF_DIR, "top_s0.jpg")).convert("RGB"))
    real_s3 = np.asarray(Image.open(os.path.join(REF_DIR, "top_s3.jpg")).convert("RGB"))
    real_s0_mask = extract_blue_mask(real_s0)
    real_s3_mask = extract_blue_mask(real_s3)
    real_s0_bbox = bbox_from_mask(real_s0_mask)
    real_s3_bbox = bbox_from_mask(real_s3_mask)

    v0 = frames["initial"]["verts"]
    v3 = frames["folded"]["verts"]
    cen0 = v0.mean(axis=0)
    cen3 = v3.mean(axis=0)
    span0 = v0[:, :2].max(axis=0) - v0[:, :2].min(axis=0)
    span3 = v3[:, :2].max(axis=0) - v3[:, :2].min(axis=0)
    sim_mask0 = cloth_mask_from_verts(v0, elem)
    sim_mask3 = cloth_mask_from_verts(v3, elem)
    sim_bbox0 = bbox_from_mask(sim_mask0)
    sim_bbox3 = bbox_from_mask(sim_mask3)

    ideal_rect = np.zeros((480, 640), bool)
    ideal_rect[96:191 + 1, 301:512 + 1] = True
    # also upper-half of the actual initial towel bbox as a second reference
    half_rect = np.zeros((480, 640), bool)
    half_rect[real_s0_bbox[1]:int((real_s0_bbox[1] + real_s0_bbox[3]) / 2) + 1,
              real_s0_bbox[0]:real_s0_bbox[2] + 1] = True

    # rendered topcam masks (threshold) for final frame, if rendered
    rendered_final_mask = None
    final_top_path = os.path.join(run_dir, "folded_top.png")
    if os.path.exists(final_top_path):
        rendered_final_mask = extract_blue_mask(np.asarray(Image.open(final_top_path).convert("RGB")))

    metrics = {
        "name": scene_name,
        "wall_seconds": round(time.time() - t_wall0, 2),
        "sim_seconds": round(float(d.time), 2),
        "n_physics_steps": int(round(d.time / cfg["physics_dt"])),
        "ik_report": ik_report,
        "initial": {
            "centroid_world": [round(float(x), 4) for x in cen0],
            "bbox_world_xy": [round(float(v0[:, 0].min()), 4), round(float(v0[:, 1].min()), 4),
                              round(float(v0[:, 0].max()), 4), round(float(v0[:, 1].max()), 4)],
            "width_m": round(float(span0[0]), 4), "height_m": round(float(span0[1]), 4),
            "bbox_px_projected": sim_bbox0,
            "zmax": round(float(v0[:, 2].max()), 4),
        },
        "folded": {
            "centroid_world": [round(float(x), 4) for x in cen3],
            "bbox_world_xy": [round(float(v3[:, 0].min()), 4), round(float(v3[:, 1].min()), 4),
                              round(float(v3[:, 0].max()), 4), round(float(v3[:, 1].max()), 4)],
            "width_m": round(float(span3[0]), 4), "height_m": round(float(span3[1]), 4),
            "bbox_px_projected": sim_bbox3,
            "zmax": round(float(v3[:, 2].max()), 4),
            "z_p05_p95": [round(float(np.percentile(v3[:, 2], 5)), 4), round(float(np.percentile(v3[:, 2], 95)), 4)],
        },
        "ratios": {
            "height_ratio_sim": round(float(span3[1] / span0[1]), 4),
            "width_ratio_sim": round(float(span3[0] / span0[0]), 4),
            "height_ratio_real_s3_s0": round(float((real_s3_bbox[3] - real_s3_bbox[1]) / (real_s0_bbox[3] - real_s0_bbox[1])), 4),
            "width_ratio_real_s3_s0": round(float((real_s3_bbox[2] - real_s3_bbox[0]) / (real_s0_bbox[2] - real_s0_bbox[0])), 4),
            "centroid_shift_world": [round(float(cen3[0] - cen0[0]), 4), round(float(cen3[1] - cen0[1]), 4)],
            "centroid_shift_px": [round(float(sim_bbox3[0] - sim_bbox0[0]), 1) if False else None, None],
        },
        "real_reference": {
            "s0_bbox_px": real_s0_bbox, "s3_bbox_px": real_s3_bbox,
            "s0_area_px": int(real_s0_mask.sum()), "s3_area_px": int(real_s3_mask.sum()),
            "s0_centroid_px": [round(float(np.where(real_s0_mask)[1].mean()), 1), round(float(np.where(real_s0_mask)[0].mean()), 1)],
            "s3_centroid_px": [round(float(np.where(real_s3_mask)[1].mean()), 1), round(float(np.where(real_s3_mask)[0].mean()), 1)],
            "height_ratio": round(float((real_s3_bbox[3] - real_s3_bbox[1]) / (real_s0_bbox[3] - real_s0_bbox[1])), 4),
            "width_ratio": round(float((real_s3_bbox[2] - real_s3_bbox[0]) / (real_s0_bbox[2] - real_s0_bbox[0])), 4),
        },
        "iou": {
            "sim_folded_vs_real_s3": round(iou(sim_mask3, real_s3_mask), 4),
            "sim_folded_vs_ideal_rect_301_96_512_191": round(iou(sim_mask3, ideal_rect), 4),
            "sim_folded_vs_s0_upper_half": round(iou(sim_mask3, half_rect), 4),
            "sim_folded_vs_real_s3_renderedmask": round(iou(rendered_final_mask, real_s3_mask), 4) if rendered_final_mask is not None else None,
            "sim_initial_vs_real_s0": round(iou(sim_mask0, real_s0_mask), 4),
        },
        "convergence": {
            "max_zmax_arc": round(float(max(r["zmax"] for r in traj)), 4),
            "min_zmin_all": round(float(min(r["zmin"] for r in traj)), 4),
            "final_ncon": int(traj[-1]["ncon"]),
        },
    }
    # pixel centroid of projected masks (for comparison with real s0/s3 centroids)
    def mask_centroid(mask):
        ys, xs = np.where(mask)
        return [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
    metrics["ratios"]["centroid_shift_px"] = [
        round(mask_centroid(sim_mask3)[0] - mask_centroid(sim_mask0)[0], 1),
        round(mask_centroid(sim_mask3)[1] - mask_centroid(sim_mask0)[1], 1),
    ]
    metrics["sim_centroids_px"] = {"initial": mask_centroid(sim_mask0), "folded": mask_centroid(sim_mask3)}
    metrics["sim_bboxes_px"] = {"initial": sim_bbox0, "folded": sim_bbox3}

    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "trajectory.json"), "w", encoding="utf-8") as f:
        json.dump(traj, f, ensure_ascii=False)
    np.savez_compressed(os.path.join(run_dir, "keyframes.npz"),
                        **{f"{k}_verts": v["verts"] for k, v in frames.items()},
                        **{f"{k}_tcpL": v["tcpL"] for k, v in frames.items()},
                        **{f"{k}_tcpR": v["tcpR"] for k, v in frames.items()})
    if verbose:
        print(f"[{scene_name}] DONE wall={metrics['wall_seconds']}s sim={metrics['sim_seconds']}s "
              f"h_ratio={metrics['ratios']['height_ratio_sim']} w_ratio={metrics['ratios']['width_ratio_sim']} "
              f"shift_px={metrics['ratios']['centroid_shift_px']} IoU_s3={metrics['iou']['sim_folded_vs_real_s3']} "
              f"IoU_ideal={metrics['iou']['sim_folded_vs_ideal_rect_301_96_512_191']}")
    return metrics, frames, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="optional metrics json output path")
    ap.add_argument("--config", default=None, help="optional config json")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    cfg = default_config()
    if args.config:
        cfg.update(json.load(open(args.config, encoding="utf-8")))
    os.makedirs(SCENE_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    metrics, _, _ = run_episode(cfg, render=not args.no_render)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
