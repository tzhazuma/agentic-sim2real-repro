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
txt = base
for side in ("L", "R"):
    tag = '<body name="%s_link6"' % side
    i = txt.index(tag); e = txt.index(">", i) + 1
    txt = txt[:e] + '<camera name="%s_wcam" pos="0 0 0.15" quat="0 1 0 0" fovy="70"/>' % side + txt[e:]
p = os.path.join(OUT, "_tmp_dbg.xml"); open(p, "w", encoding="utf-8").write(txt)
m = mujoco.MjModel.from_xml_path(p); d = mujoco.MjData(m)
ik = DualPiperIK(m, d); ik.init_home()
for s in ("L", "R"):
    for i in range(6):
        q = math.radians([-90, 0, -140, 0, 0, 0][i]); d.qpos[ik.qadr[s][i]] = q; d.ctrl[ik.aid[s][i]] = q
mujoco.mj_forward(m, d)
yp = ik.body_pos("yellow_block").copy()
ik.move_to("L", [yp[0], yp[1], 0.14], jaw_angle_deg=0.0, grip_open=1.0)
cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "L_wcam")
R = d.cam_xmat[cid].reshape(3, 3); c = d.cam_xpos[cid].copy()
print("cam pos", c, "\nR cols\n", R)
fy = 240.0 / math.tan(math.radians(float(m.cam_fovy[cid])) / 2.0)
def proj(pw):
    pc = R.T @ (np.array(pw) - c)
    depth = -pc[2]
    return 320 + fy * pc[0] / depth, 240 - fy * pc[1] / depth, depth
bp = ik.body_pos("yellow_block"); print("yellow", bp)
for dz in [0.0257, -0.0257]:
    for dx in [-0.0233, 0.0233]:
        for dy in [-0.028, 0.028]:
            u, v, dep = proj([bp[0] + dx, bp[1] + dy, bp[2] + dz])
            print("  corner", round(dx, 3), round(dy, 3), round(dz, 3), "-> px", round(u, 1), round(v, 1), "depth", round(dep, 3))
# geoms of L arm near camera
print("L arm geoms world pos:")
for gid in range(m.ngeom):
    gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if gname and gname.startswith("L_"):
        pos = d.geom_xpos[gid]; mat = d.geom_xmat[gid].reshape(3, 3)
        # dist to camera
        dist = np.linalg.norm(pos - c)
        if dist < 0.25:
            u, v, dep = proj(pos)
            print("  ", gname, "pos", np.round(pos, 3), "dist", round(float(dist), 3), "proj", round(u, 0), round(v, 0), "depth", round(dep, 3))
# body positions
for nm in ["L_link6", "L_link7", "L_link8"]:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    print(nm, np.round(d.xpos[bid], 3))
r = mujoco.Renderer(m, width=640, height=480)
r.update_scene(d, camera=cid)
im = r.render().copy()
Image.fromarray(im).save(os.path.join(OUT, "wcam_dbg.png"))
r.close()
