# -*- coding: utf-8 -*-
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK

XML = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
ik = DualPiperIK(m, d)
ik.init_home()
# park fold-back2 via direct qpos set to inspect clean image
qpark = [math.radians(v) for v in [-90, 0, -140, 0, 0, 0]]
for s in ("L", "R"):
    for i in range(6):
        d.qpos[ik.qadr[s][i]] = qpark[i]
        d.ctrl[ik.aid[s][i]] = qpark[i]
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, width=640, height=480)
r.update_scene(d, camera="topcam")
im = r.render().copy()
Image.fromarray(im).save(os.path.join(OUT, "clean_park.png"))
print("yellow", ik.body_pos("yellow_block"), "orange", ik.body_pos("orange_block"), "basket", ik.body_pos("white_basket"))

# sample colors at projected top center
cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "topcam")
fy = 240.0 / math.tan(math.radians(float(m.cam_fovy[cam])) / 2.0)
def proj(p):
    return 320 + fy * p[0] / (1.05 - p[2]), 240 - fy * p[1] / (1.05 - p[2])
for name, ztop in [("yellow_block", 0.0257 + 0.0257), ("orange_block", 0.0275 + 0.0275)]:
    p = ik.body_pos(name)
    u, v = proj([p[0], p[1], ztop])
    print(name, "top", ztop, "proj", round(u, 1), round(v, 1))
    for du in (-18, 0, 18):
        for dv in (-20, 0, 20):
            uu, vv = int(round(u + du)), int(round(v + dv))
            if 0 <= uu < 640 and 0 <= vv < 480:
                print("   ", du, dv, im[vv, uu])
print("basket center px sample", im[240, 380], im[150, 300], im[330, 450])
print("mat sample", im[420, 100], im[240, 100], im[100, 620])
print("wall strip", im[20, 320], im[40, 100])
# hue/hsv ranges using colorsys
import colorsys
def hsv(rgb):
    r, g, b = [c / 255.0 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return round(h * 180, 1), round(s, 2), round(v, 2)
for label, rgb in [("yellow_top", im[227, 141]), ("yellow_side", im[250, 155]), ("orange_top", im[249, 580]), ("orange_side", im[265, 600]), ("basket_in", im[240, 380]), ("mat", im[420, 100])]:
    print(label, rgb, hsv(rgb))
r.close()
