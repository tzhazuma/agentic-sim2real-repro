# -*- coding: utf-8 -*-
import sys, os, math
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from ik_controller import DualPiperIK
import p1c_env as env

m = env.make_model(); d = mujoco.MjData(m); ik = DualPiperIK(m, d)
PARK = env.PARK_DEG
HOME = {"L": [-10, 85, -65, 0, 40, 0], "R": [10, 85, -65, 0, 40, 0]}

def setq(qL, qR):
    for s, q in (("L", qL), ("R", qR)):
        for i in range(6):
            d.qpos[ik.qadr[s][i]] = math.radians(q[i]); d.ctrl[ik.aid[s][i]] = math.radians(q[i])
    mujoco.mj_forward(m, d)

for side, baseq in [("L", PARK), ("R", PARK)]:
    bx = 0.0708 + env.DROP_OFFSET[side]; by = 0.0104
    print("side", side, "drop", bx, by)
    for qname, q in [("park", PARK), ("home", HOME[side])]:
        setq(PARK, PARK)
        for s2 in ("L", "R"):
            for i in range(6):
                d.qpos[ik.qadr[s2][i]] = math.radians(q[i] if s2 == side else PARK[i])
            # careful: use per side
        setq(q if side == "L" else PARK, q if side == "R" else PARK)
        for z in [0.13, 0.15, 0.17, 0.19, 0.21]:
            for dx in [0.0, 0.02, 0.05]:
                tg = [bx + dx, by, z]
                qg, pe, ra = ik.solve_ik(side, tg, 0.0)
                print(f"  {qname} z={z:.2f} dx={dx:+.2f} -> pe={pe*1000:.1f}mm ra={ra:.2f}")
