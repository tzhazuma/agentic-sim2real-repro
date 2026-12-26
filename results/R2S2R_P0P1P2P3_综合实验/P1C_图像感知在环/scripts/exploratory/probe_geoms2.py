# -*- coding: utf-8 -*-
import sys, os, math
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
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
c = d.cam_xpos[cid]
print("cam", c)
for gid in range(m.ngeom):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
    bid = m.geom_bodyid[gid]; bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
    typ = m.geom_type[gid]
    if typ != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    mid = m.geom_dataid[gid]; vadr = m.mesh_vertadr[mid]; vn = m.mesh_vertnum[mid]
    V = m.mesh_vert[vadr:vadr + vn]; W = V @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
    if W[:, 0].min() < 0.05 and W[:, 0].max() > -0.45 and W[:, 2].min() < 0.35:
        # local coords relative link6
        l6 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_link6")
        b6p = d.xpos[l6]; b6R = d.xmat[l6].reshape(3, 3)
        L = (W - b6p) @ b6R
        print(f"{nm or '?'} body={bname} meshid={mid} n={vn} world x[{W[:,0].min():.3f},{W[:,0].max():.3f}] y[{W[:,1].min():.3f},{W[:,1].max():.3f}] z[{W[:,2].min():.3f},{W[:,2].max():.3f}] link6local x[{L[:,0].min():.3f},{L[:,0].max():.3f}] y[{L[:,1].min():.3f},{L[:,1].max():.3f}] z[{L[:,2].min():.3f},{L[:,2].max():.3f}]")
