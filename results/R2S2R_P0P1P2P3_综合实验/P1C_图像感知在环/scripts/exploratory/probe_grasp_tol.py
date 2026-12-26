# -*- coding: utf-8 -*-
"""Probe grasp success as a function of deliberate pick-XY bias (tolerance)."""
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from ik_controller import DualPiperIK
import p1c_env as env

XML = env.build_derived_xml()
m = env.make_model(XML); d = mujoco.MjData(m); ik = DualPiperIK(m, d)

def try_grasp(side, bname, seed, dx, dy):
    env.reset_episode(m, d, ik, 1000 + seed, rng=np.random.default_rng(1000 + seed))
    bp = ik.body_pos(bname).copy()
    tx, ty = bp[0] + dx, bp[1] + dy
    ik.move_to(side, [tx, ty, env.HOVER_Z], jaw_angle_deg=0.0, grip_open=1.0)
    ik.move_to(side, [tx, ty, env.GRASP_Z], jaw_angle_deg=0.0, grip_open=1.0)
    ik.set_gripper(side, 0.0); ik.settle(18)
    ik.move_to(side, [tx, ty, 0.18], jaw_angle_deg=0.0)
    ik.settle(10)
    z = float(ik.body_pos(bname)[2])
    return z > 0.10, z

for side, bname in [("L", "yellow_block"), ("R", "orange_block")]:
    print("side", side, bname)
    for axis in ("dx", "dy"):
        for off_mm in [0, 5, 8, 10, 12, 15, 20, 25, 30]:
            ok = 0; n = 4
            for seed in range(n):
                dx = (off_mm / 1000.0) if axis == "dx" else 0.0
                dy = (off_mm / 1000.0) if axis == "dy" else 0.0
                r, z = try_grasp(side, bname, 100 + seed, dx, dy)
                ok += int(r)
            print(f"  {axis} +{off_mm}mm: grasp-lift {ok}/{n}")
