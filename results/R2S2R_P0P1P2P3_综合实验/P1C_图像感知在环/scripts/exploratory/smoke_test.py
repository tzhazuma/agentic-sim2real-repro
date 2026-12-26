# -*- coding: utf-8 -*-
import sys, os, math, time, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from ik_controller import DualPiperIK
import p1c_env as env
import perception_p1c as perc

XML = env.build_derived_xml()
m = env.make_model(XML)
d = mujoco.MjData(m)
ik = DualPiperIK(m, d)
rp = env.RendererPool(m)

for mode in ["A_true", "B_topcam_clean"]:
    t0 = time.time()
    rng = np.random.default_rng(1000)
    jit = env.reset_episode(m, d, ik, 1000, rng=np.random.default_rng(1000))
    # NOTE: reset_episode uses rng passed (fresh), so jitter identical for both modes
    true_y = ik.body_pos("yellow_block").copy(); true_o = ik.body_pos("orange_block").copy(); true_b = ik.body_pos("white_basket").copy()
    print("\n==", mode, "time", round(d.time, 2), "yellow", np.round(true_y, 4), "orange", np.round(true_o, 4), "basket", np.round(true_b, 4))
    if mode == "A_true":
        est_y = (true_y[0], true_y[1]); est_o = (true_o[0], true_o[1]); est_b = (true_b[0], true_b[1])
    else:
        im = rp.render(d, "topcam")
        det = perc.detect_topcam(im)
        print("topcam det:", {k: (None if v is None else {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'bbox'}) for k, v in det.items()})
        cam_pos, cam_quat, fovy = perc.topcam_pose(m)
        cam_R = np.eye(3)  # topcam quat identity
        for kind, det_key, ztop in [("yellow", "yellow", perc.YELLOW_TOP_Z), ("orange", "orange", perc.ORANGE_TOP_Z)]:
            dd = det[det_key]
            if dd is not None:
                pw = perc.unproject_pixel(cam_pos, cam_R, fovy, dd["u"], dd["v"], ztop)
                print("  ", kind, "det uv", round(dd["u"], 2), round(dd["v"], 2), "world", np.round(pw[:2], 4),
                      "true", np.round(true_y[:2] if kind == "yellow" else true_o[:2], 4),
                      "err_mm", round(1000 * float(np.hypot(pw[0] - (true_y[0] if kind == "yellow" else true_o[0]), pw[1] - (true_y[1] if kind == "yellow" else true_o[1]))), 2),
                      "mode", dd["mode"])
        bd = det["basket"]
        pw = perc.unproject_pixel(cam_pos, cam_R, fovy, bd["u"], bd["v"], perc.BASKET_FLOOR_Z)
        print("   basket det uv", bd["u"], bd["v"], "world", np.round(pw[:2], 4), "true", np.round(true_b[:2], 4),
              "err_mm", round(1000 * float(np.hypot(pw[0] - true_b[0], pw[1] - true_b[1])), 2))
        est_y = tuple(pw[:2]); est_o = (est_y[0], est_y[1])  # placeholder overwritten below
        for kind, det_key, ztop in [("yellow", "yellow", perc.YELLOW_TOP_Z), ("orange", "orange", perc.ORANGE_TOP_Z)]:
            dd = det[det_key]
            pw = perc.unproject_pixel(cam_pos, cam_R, fovy, dd["u"], dd["v"], ztop)
            if kind == "yellow":
                est_y = (float(pw[0]), float(pw[1]))
            else:
                est_o = (float(pw[0]), float(pw[1]))
        est_b = (float(pw[0]), float(pw[1]))
    place_l = (est_b[0] + env.DROP_OFFSET["L"], est_b[1])
    place_r = (est_b[0] + env.DROP_OFFSET["R"], est_b[1])
    t_pre = d.time
    i1 = env.execute_pick_place(ik, "L", est_y, place_l)
    print(" L info:", i1, "t", round(d.time, 2))
    i2 = env.execute_pick_place(ik, "R", est_o, place_r)
    print(" R info:", i2, "t", round(d.time, 2))
    ik.settle(20)
    yp = ik.body_pos("yellow_block"); op = ik.body_pos("orange_block"); bnow = ik.body_pos("white_basket")
    yin = env.in_basket(yp, bnow); oin = env.in_basket(op, bnow)
    print(" final y", np.round(yp, 4), "in", yin, "| o", np.round(op, 4), "in", oin, "| basket", np.round(bnow, 4),
          "| sim time", round(float(d.time), 2), "wall", round(time.time() - t0, 2))

rp.close()
