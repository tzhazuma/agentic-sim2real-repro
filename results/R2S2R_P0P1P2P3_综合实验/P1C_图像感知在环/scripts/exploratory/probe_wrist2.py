# -*- coding: utf-8 -*-
import sys, os, math
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK

ORIG = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
MESH = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\meshes"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"
base = open(ORIG, encoding="utf-8").read().replace('meshdir="meshes"', 'meshdir="%s"' % MESH.replace("\\", "/"))

def make(zlocal, fovy, yoff=0.0, xoff=0.0):
    txt = base
    for side in ("L", "R"):
        tag = '<body name="%s_link6"' % side
        i = txt.index(tag); e = txt.index(">", i) + 1
        txt = txt[:e] + '<camera name="%s_wcam" pos="%.4f %.4f %.4f" quat="0 1 0 0" fovy="%.1f"/>' % (side, xoff, yoff, zlocal, fovy) + txt[e:]
    p = os.path.join(OUT, "_tmp_wcam.xml")
    open(p, "w", encoding="utf-8").write(txt)
    return p

for (zloc, fov, yoff) in [(0.125, 55, 0.0), (0.132, 55, 0.0), (0.14, 60, 0.0), (0.15, 70, 0.0), (0.132, 55, 0.05), (0.11, 70, 0.0)]:
    p = make(zloc, fov, yoff)
    m = mujoco.MjModel.from_xml_path(p); d = mujoco.MjData(m)
    ik = DualPiperIK(m, d); ik.init_home()
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians([-90, 0, -140, 0, 0, 0][i]); d.qpos[ik.qadr[s][i]] = q; d.ctrl[ik.aid[s][i]] = q
    mujoco.mj_forward(m, d)
    yp = ik.body_pos("yellow_block").copy()
    ik.move_to("L", [yp[0], yp[1], 0.14], jaw_angle_deg=0.0, grip_open=1.0)
    op = ik.body_pos("orange_block").copy()
    ik.move_to("R", [op[0], op[1], 0.14], jaw_angle_deg=0.0, grip_open=1.0)
    r = mujoco.Renderer(m, width=640, height=480)
    for side, cam in [("L", "L_wcam"), ("R", "R_wcam")]:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        r.update_scene(d, camera=cid)
        im = r.render().copy()
        Image.fromarray(im).save(os.path.join(OUT, f"wcam_{side}_z{int(zloc*1000)}_f{int(fov)}_y{int(yoff*100)}.png"))
        # fraction of non black/teal pixels
        print(side, zloc, fov, yoff, 'camz', round(float(d.cam_xpos[cid][2]),3), 'mean', im.mean().round(1))
    r.close()
