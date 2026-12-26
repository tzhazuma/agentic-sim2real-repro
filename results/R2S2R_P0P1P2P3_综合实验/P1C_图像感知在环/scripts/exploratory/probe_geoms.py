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
print("yel", ik.body_pos("yellow_block"), "tcp", d.site_xpos[ik.sid["L"]], "cam", d.cam_xpos[cid])
for gid in range(m.ngeom):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if not nm or not nm.startswith("L_"):
        continue
    pos = d.geom_xpos[gid]; R = d.geom_xmat[gid].reshape(3, 3); sz = m.geom_size[gid]; typ = m.geom_type[gid]
    if typ == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[gid]; vadr = m.mesh_vertadr[mid]; vn = m.mesh_vertnum[mid]
        V = m.mesh_vert[vadr:vadr + vn]; W = V @ R.T + pos
        print(nm, "MESH", vn, "x", round(W[:, 0].min(), 3), round(W[:, 0].max(), 3), "y", round(W[:, 1].min(), 3), round(W[:, 1].max(), 3), "z", round(W[:, 2].min(), 3), round(W[:, 2].max(), 3))
    else:
        print(nm, typ, "pos", np.round(pos, 3), "size", np.round(sz, 3))
