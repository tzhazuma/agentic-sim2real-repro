# -*- coding: utf-8 -*-
import sys, os, math
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
from PIL import Image
from ik_controller import DualPiperIK
p = os.path.abspath(r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe\_tmp_dbg.xml")
m = mujoco.MjModel.from_xml_path(p); d = mujoco.MjData(m)
ik = DualPiperIK(m, d); ik.init_home()
for s in ("L", "R"):
    for i in range(6):
        q = math.radians([-90, 0, -140, 0, 0, 0][i]); d.qpos[ik.qadr[s][i]] = q; d.ctrl[ik.aid[s][i]] = q
mujoco.mj_forward(m, d)
yp = ik.body_pos("yellow_block").copy()
ik.move_to("L", [yp[0], yp[1], 0.14], jaw_angle_deg=0.0, grip_open=1.0)
cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "L_wcam")
r = mujoco.Renderer(m, width=640, height=480)
print([a for a in dir(r) if "seg" in a.lower() or "enable" in a.lower()])
r.update_scene(d, camera=cid)
im = r.render().copy()
print(im.shape, im.dtype, im[240, 400], im[240, 100])
try:
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cid)
    seg = r.render().copy()
    print("seg", seg.shape, seg.dtype, np.unique(seg[::8, ::8].reshape(-1, seg.shape[-1]), axis=0)[:20])
    # mapping: mujoco seg returns geom id in objid? check values
    Image.fromarray(((seg[..., 0].astype(int) * 37) % 255).astype(np.uint8)).save(r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe\wcam_dbg_seg.png")
    # modal geom at right area
    ids, cnt = np.unique(seg[200:300, 350:550, 0], return_counts=True)
    print("right area geom ids:", list(zip(ids.tolist(), cnt.tolist())))
except Exception as e:
    print("seg err", e)
r.close()
