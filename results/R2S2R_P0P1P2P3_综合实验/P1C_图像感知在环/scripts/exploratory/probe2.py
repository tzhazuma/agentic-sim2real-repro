# -*- coding: utf-8 -*-
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK

XML = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"
os.makedirs(OUT, exist_ok=True)

m = mujoco.MjModel.from_xml_path(XML)
d0 = mujoco.MjData(m)
ik = DualPiperIK(m, d0)
ik.init_home()
r = mujoco.Renderer(m, width=640, height=480)

def render(tag):
    r.update_scene(d0, camera="topcam")
    im = r.render().copy()
    Image.fromarray(im).save(os.path.join(OUT, tag + ".png"))
    return im

def report_links(tag):
    print("==", tag, "tcpL", np.round(d0.site_xpos[ik.sid["L"]], 3), "tcpR", np.round(d0.site_xpos[ik.sid["R"]], 3))
    for s in ("L", "R"):
        pts = []
        for nm in ["base", "link2", "link3", "link4", "link5", "link6", "link7", "link8"]:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, s + "_" + nm)
            if bid >= 0:
                pts.append((nm, np.round(d0.xpos[bid], 3).tolist()))
        print(" ", s, pts)

# 1) test park candidate poses by setting qpos directly (no dynamics)
def set_arm(side, qdeg):
    for i in range(6):
        d0.qpos[ik.qadr[side][i]] = math.radians(qdeg[i])
    mujoco.mj_forward(m, d0)

park_cands = {
    "q_zero": [0, 0, 0, 0, 0, 0],
    "q_up": [0, 0, -120, 0, 0, 0],
    "q_fold_back": [90, 0, -140, 0, 0, 0],
    "q_fold_back2": [-90, 0, -140, 0, 0, 0],
    "q_home": [-10, 85, -65, 0, 40, 0],
}
for tag, qL in park_cands.items():
    d0.qpos[:] = 0
    mujoco.mj_resetData(m, d0)
    ik.set_gripper("L", 1.0); ik.set_gripper("R", 1.0)
    qR = [-qL[0]] + qL[1:]
    # R yaw is 180 so local yaw sign? just try same values for R separately
    for side, qq in [("L", qL), ("R", qL)]:
        for i in range(6):
            d0.qpos[ik.qadr[side][i]] = math.radians(qq[i])
    mujoco.mj_forward(m, d0)
    render("park_" + tag)
    report_links("park_" + tag)

# 2) hover above yellow at several z using IK from current home
ik.init_home()
yp = ik.body_pos("yellow_block").copy()
for z in [0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25]:
    m2 = mujoco.MjModel.from_xml_path(XML)
    d2 = mujoco.MjData(m2)
    ik2 = DualPiperIK(m2, d2)
    ik2.init_home()
    q, pe, ra = ik2.solve_ik("L", [yp[0], yp[1], z], 0.0)
    print(f"solve L hover z={z}: pe={pe:.4f} ra={ra:.3f}")
    ok, err = ik2.move_to("L", [yp[0], yp[1], z], jaw_angle_deg=0.0, grip_open=1.0)
    print("   move_to", ok, round(err, 4), "tcp", np.round(d2.site_xpos[ik2.sid["L"]], 3))
    r.update_scene(d2, camera="topcam")
    Image.fromarray(r.render()).save(os.path.join(OUT, f"hover_L_z{int(z*100)}.png"))

# 3) hover above orange for R
op = ik.body_pos("orange_block").copy()
for z in [0.16, 0.19, 0.22]:
    m2 = mujoco.MjModel.from_xml_path(XML)
    d2 = mujoco.MjData(m2)
    ik2 = DualPiperIK(m2, d2)
    ik2.init_home()
    ok, err = ik2.move_to("R", [op[0], op[1], z], jaw_angle_deg=0.0, grip_open=1.0)
    print(f"R hover z={z}: ok={ok} err={err:.4f} tcp={np.round(d2.site_xpos[ik2.sid['R']],3)}")
    r.update_scene(d2, camera="topcam")
    Image.fromarray(r.render()).save(os.path.join(OUT, f"hover_R_z{int(z*100)}.png"))

r.close()
