# -*- coding: utf-8 -*-
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK

XML = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs"
os.makedirs(OUT, exist_ok=True)

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
ik = DualPiperIK(m, d)
ik.init_home()
print("time", d.time, "nq", m.nq, "nu", m.nu)

cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "topcam")
print("cam pos", m.cam_pos[cam], "quat", m.cam_quat[cam], "fovy", m.cam_fovy[cam])

r = mujoco.Renderer(m, width=640, height=480)
r.update_scene(d, camera="topcam")
im0 = r.render().copy()
Image.fromarray(im0).save(os.path.join(OUT, "probe_home.png"))

fy = 240.0 / math.tan(math.radians(float(m.cam_fovy[cam])) / 2.0)
cz = float(m.cam_pos[cam][2])
print("fy", fy, "cz", cz)

def proj(x, y, z):
    u = 320.0 + fy * (x - 0.0) / (cz - z)
    v = 240.0 - fy * (y - 0.0) / (cz - z)
    return u, v

for name in ["yellow_block", "orange_block", "white_basket"]:
    p = ik.body_pos(name)
    print(name, "pos", p, "px@z", proj(p[0], p[1], p[2]), "px@z0", proj(p[0], p[1], 0.0), "px@top", proj(p[0], p[1], p[2] + 0.026))
    u, v = proj(p[0], p[1], 0.0)
    if 0 <= int(v) < 480 and 0 <= int(u) < 640:
        print("  rgb at projected", im0[int(v), int(u)])

# unique-ish colors sample
for (u, v, label) in [(320, 240, "center"), (100, 240, "left"), (540, 240, "right"), (320, 60, "top"), (320, 440, "bottom")]:
    print(label, (u, v), im0[v, u])

# hover above yellow
yp = ik.body_pos("yellow_block").copy()
print("yellow after home", yp)
ok, err = ik.move_to("L", [yp[0], yp[1], 0.20], jaw_angle_deg=0.0, grip_open=1.0)
print("move hover L", ok, err, "tcp", d.site_xpos[ik.sid["L"]])
r.update_scene(d, camera="topcam")
im1 = r.render().copy()
Image.fromarray(im1).save(os.path.join(OUT, "probe_hover_L_yellow.png"))

ok, err = ik.move_to("L", [yp[0], yp[1], 0.05], jaw_angle_deg=0.0, grip_open=1.0)
print("move grasp L", ok, err, "tcp", d.site_xpos[ik.sid["L"]])
r.update_scene(d, camera="topcam")
im2 = r.render().copy()
Image.fromarray(im2).save(os.path.join(OUT, "probe_grasp_L_yellow.png"))
ik.set_gripper("L", 0.0); ik.settle(18)
r.update_scene(d, camera="topcam")
im3 = r.render().copy()
Image.fromarray(im3).save(os.path.join(OUT, "probe_closed_L_yellow.png"))
print("yellow after close", ik.body_pos("yellow_block"))
r.close()

# color samples in home image: yellow block interior, orange, basket, mat
for name, zt in [("yellow_block", 0.0514), ("orange_block", 0.055), ("white_basket", 0.10)]:
    p = [ik.body_pos(n) if n != "white_basket" else None for n in []]
