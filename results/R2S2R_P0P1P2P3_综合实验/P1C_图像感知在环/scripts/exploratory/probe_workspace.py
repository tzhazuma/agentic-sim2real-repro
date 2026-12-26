# -*- coding: utf-8 -*-
import sys, os, math
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from ik_controller import DualPiperIK
import p1c_env as env

m = env.make_model(); d = mujoco.MjData(m); ik = DualPiperIK(m, d)
PARK = env.PARK_DEG

def set_park():
    mujoco.mj_resetData(m, d)
    for s in ("L", "R"):
        for i in range(6):
            d.qpos[ik.qadr[s][i]] = math.radians(PARK[i]); d.ctrl[ik.aid[s][i]] = math.radians(PARK[i])
    mujoco.mj_forward(m, d)

for side in ("L", "R"):
    print("side", side)
    xs = np.arange(-0.08, 0.22, 0.03) if side == "L" else np.arange(0.02, 0.26, 0.03)
    for z in [0.14, 0.17, 0.20]:
        row = []
        for x in xs:
            for y in [0.01]:
                set_park()
                qg, pe, ra = ik.solve_ik(side, [x, y, z], 0.0)
                row.append(f"{x:+.2f}:{pe*1000:3.0f}")
        print(f" z={z:.2f} " + " ".join(row))
