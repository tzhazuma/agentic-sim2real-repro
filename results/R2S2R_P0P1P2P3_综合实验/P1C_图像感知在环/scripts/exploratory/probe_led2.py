# -*- coding: utf-8 -*-
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK
from scene_p1c import build_derived_xml, ORIG_XML

OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"
XML = build_derived_xml(force=True)
PARK = [-90, 0, -140, 0, 0, 0]

def set_park(ik):
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians(PARK[i]); ik.d.qpos[ik.qadr[s][i]] = q; ik.d.ctrl[ik.aid[s][i]] = q
        ik.set_gripper(s, 1.0)
    mujoco.mj_forward(ik.m, ik.d)

im_orig = None
for tag, xml in [("orig", ORIG_XML), ("derived", XML)]:
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    mujoco.mj_resetData(m, d)
    set_park(ik)
    print(tag, "block pos", ik.body_pos("yellow_block"), ik.body_pos("orange_block"))
    r = mujoco.Renderer(m, width=640, height=480); r.update_scene(d, camera="topcam")
    im = r.render().copy(); r.close()
    Image.fromarray(im).save(os.path.join(OUT, f"park_topcam_{tag}.png"))
    if tag == "orig":
        im_orig = im.copy()
    else:
        diff = np.abs(im.astype(int) - im_orig.astype(int))
        print("derived-vs-orig topcam diff: max", int(diff.max()), "mean", round(float(diff.mean()), 5), "npix>2", int((diff.max(2) > 2).sum()))

for side, bname in [("L", "yellow_block"), ("R", "orange_block")]:
    m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
    ik = DualPiperIK(m, d); mujoco.mj_resetData(m, d); set_park(ik)
    bp = ik.body_pos(bname).copy()
    ok, err = ik.move_to(side, [bp[0], bp[1], 0.14], jaw_angle_deg=0.0, grip_open=1.0)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"{side}_wristcam")
    r = mujoco.Renderer(m, width=640, height=480); r.update_scene(d, camera=cid)
    im = r.render().copy(); r.close()
    Image.fromarray(im).save(os.path.join(OUT, f"led3_{side}_hover.png"))
    print(side, "hover ok", ok, round(err, 4), "tcp", np.round(d.site_xpos[ik.sid[side]], 4), "cam", np.round(d.cam_xpos[cid], 4),
          "samples", im[250, 220].tolist(), im[150, 420].tolist(), im[100, 500].tolist(), im[450, 100].tolist())
    # color histogram check
    a = im.astype(float); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    yel = (R > 28) & (G / (R + 1e-6) > 0.63) & (G / (R + 1e-6) < 0.95) & (B / (R + 1e-6) < 0.34)
    org = (R > 28) & (G / (R + 1e-6) > 0.29) & (G / (R + 1e-6) < 0.58) & (B / (R + 1e-6) < 0.30)
    print("   mask counts yellow", int(yel.sum()), "orange", int(org.sum()), "mean rgb in mask", im[yel].mean(0) if yel.any() else None)
    # grasp test
    ok2, err2 = ik.move_to(side, [bp[0], bp[1], 0.05], jaw_angle_deg=0.0, grip_open=1.0)
    ik.set_gripper(side, 0.0); ik.settle(18)
    print("   grasp", ok2, round(err2, 4), "block pos", np.round(ik.body_pos(bname), 4))
    ok3, err3 = ik.move_to(side, [bp[0], bp[1], 0.21], jaw_angle_deg=0.0)
    print("   lift", ok3, round(err3, 4), "tcp", np.round(d.site_xpos[ik.sid[side]], 3), "block z", round(float(ik.body_pos(bname)[2]), 4))
