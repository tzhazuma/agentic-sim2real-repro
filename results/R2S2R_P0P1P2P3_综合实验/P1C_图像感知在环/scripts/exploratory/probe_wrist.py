# -*- coding: utf-8 -*-
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK
from scene_p1c import build_derived_xml

XML = build_derived_xml()
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"
os.makedirs(OUT, exist_ok=True)
print(XML)

def park(ik, qdeg=(-90, 0, -140, 0, 0, 0)):
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians(qdeg[i])
            ik.d.qpos[ik.qadr[s][i]] = q
            ik.d.ctrl[ik.aid[s][i]] = q
    mujoco.mj_forward(ik.m, ik.d)

for z in [0.12, 0.14, 0.16]:
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    park(ik)
    r = mujoco.Renderer(m, width=640, height=480)
    yp = ik.body_pos("yellow_block").copy()
    ok, err = ik.move_to("L", [yp[0], yp[1], z], jaw_angle_deg=0.0, grip_open=1.0)
    print("L hover z", z, "ok", ok, "err", round(err, 4), "tcp", np.round(d.site_xpos[ik.sid["L"]], 3))
    camid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "L_wristcam")
    print("  cam xpos", np.round(d.cam_xpos[camid], 4), "cam xmat cols", np.round(d.cam_xmat[camid].reshape(3, 3), 3).tolist())
    r.update_scene(d, camera=camid)
    Image.fromarray(r.render()).save(os.path.join(OUT, f"wrist_L_z{int(z*100)}.png"))
    r.update_scene(d, camera="topcam")
    Image.fromarray(r.render()).save(os.path.join(OUT, f"top_hoverL_z{int(z*100)}.png"))
    r.close()

for z in [0.10, 0.12, 0.14]:
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    park(ik)
    r = mujoco.Renderer(m, width=640, height=480)
    op = ik.body_pos("orange_block").copy()
    ok, err = ik.move_to("R", [op[0], op[1], z], jaw_angle_deg=0.0, grip_open=1.0)
    print("R hover z", z, "ok", ok, "err", round(err, 4), "tcp", np.round(d.site_xpos[ik.sid["R"]], 3))
    camid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "R_wristcam")
    print("  cam xpos", np.round(d.cam_xpos[camid], 4))
    r.update_scene(d, camera=camid)
    Image.fromarray(r.render()).save(os.path.join(OUT, f"wrist_R_z{int(z*100)}.png"))
    r.update_scene(d, camera="topcam")
    Image.fromarray(r.render()).save(os.path.join(OUT, f"top_hoverR_z{int(z*100)}.png"))
    r.close()
