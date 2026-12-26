# -*- coding: utf-8 -*-
import sys, os, math
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from PIL import Image
from ik_controller import DualPiperIK
from scene_p1c import build_derived_xml

XML = build_derived_xml(force=True)
m = mujoco.MjModel.from_xml_path(XML)
print([a for a in dir(m) if "light" in a])
for nm in ["L_wristled", "R_wristled"]:
    lid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, nm)
    print(nm, lid, "pos", m.light_pos[lid], "diffuse", m.light_diffuse[lid], "att", m.light_attenuation[lid], "cutoff", m.light_cutoff[lid], "cast", m.light_castshadow[lid], "type", m.light_type[lid])

PARK = [-90, 0, -140, 0, 0, 0]
d = mujoco.MjData(m); ik = DualPiperIK(m, d); mujoco.mj_resetData(m, d)
for s in ("L", "R"):
    for i in range(6):
        q = math.radians(PARK[i]); d.qpos[ik.qadr[s][i]] = q; d.ctrl[ik.aid[s][i]] = q
    ik.set_gripper(s, 1.0)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, width=640, height=480)
caml = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "L_wristcam")
r.update_scene(d, camera="topcam"); im0 = r.render().copy()
r.update_scene(d, camera=caml); imw0 = r.render().copy()
print("base topcam yellow sample", im0[227, 141], "wrist", imw0[250, 220], imw0[150, 420])
# vary LED diffuse and attenuation at park
lid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "L_wristled")
for diff, att in [(0.008, [0, 0, 1]), (0.8, [0, 0, 1]), (0.8, [0.01, 0, 1]), (0.8, [1, 0, 0]), (0.02, [0, 0, 1]), (0.0, [1, 0, 0])]:
    m.light_diffuse[lid] = np.array([diff, diff, diff])
    m.light_attenuation[lid] = np.array(att, dtype=np.float32)
    r.update_scene(d, camera="topcam"); im = r.render().copy()
    r.update_scene(d, camera=caml); imw = r.render().copy()
    print("park diff", diff, "att", att, "topcam yel", im[227, 141], "mat", im[420, 100], "wrist lit", imw[250, 220], "wrist shadowregion", imw[150, 420])
