# -*- coding: utf-8 -*-
"""诊断 pilot: 复现基线并检查圆润几何抓持/失败模式"""
import sys, os, math, json, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
from ik_controller import DualPiperIK
import geom_lib as gl

OUT = gl.OUT
MAN = json.load(open(os.path.join(gl.EXPORT, "scenes_manifest.json"), encoding="utf-8"))
VIEW = MAN["view"]
FY = 240.0 / math.tan(math.radians(VIEW["fovy_deg"]) / 2.0)
BSZ = [o for o in MAN["tasks"]["08_put_bread_in_basket"]["objects"] if o["id"] == "yellow_basket"][0]["size_m"]


class Gripper8(DualPiperIK):
    def __init__(self, m, d, stroke=0.04):
        super().__init__(m, d)
        self.stroke = stroke

    def set_gripper(self, side, open_frac):
        s = float(np.clip(open_frac, 0.0, 1.0)) * self.stroke
        self.d.ctrl[self.aid[side][6]] = s
        self.d.ctrl[self.aid[side][7]] = -s


def reset_free_body(m, d, name, new_xy, new_yaw=None):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    jid = m.body_jntadr[bid]
    adr = m.jnt_qposadr[jid]
    d.qpos[adr] = new_xy[0]; d.qpos[adr + 1] = new_xy[1]
    if new_yaw is not None:
        d.qpos[adr + 3:adr + 7] = [math.cos(new_yaw / 2), 0, 0, math.sin(new_yaw / 2)]
    vadr = m.jnt_dofadr[jid]
    d.qvel[vadr:vadr + 6] = 0.0
    mujoco.mj_forward(m, d)


def bread_long_yaw_deg(m, d):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bread")
    R = d.xmat[bid].reshape(3, 3)
    # 两种几何的 local x 都是面包长轴: 长方体为 sx=长边, 椭球链为长轴
    v = R[:, 0]
    return math.degrees(math.atan2(v[1], v[0]))


def jaw_phi(long_deg):
    phi = (long_deg + 90.0) % 180.0
    if phi > 90.0:
        phi -= 180.0
    return phi


def in_basket(pt, bc, margin=0.015):
    return bool(abs(pt[0] - bc[0]) < BSZ[0] / 2 - margin and abs(pt[1] - bc[1]) < BSZ[1] / 2 - margin
                and -0.005 < pt[2] < BSZ[2] + 0.005)


def make_scenes():
    fit = gl.fit_bread_ellipsoids(N=7)
    b_info = gl.CONTOURS["bread"]["info"]
    scenes = {}
    # group1: original exported 08 xml + open range 0.04 (长方体面包)
    xml1 = gl.patch_scene(gl.base_scene_xml("08_put_bread_in_basket.xml"), finger_range=0.04)
    scenes["g1_box"] = xml1
    for mu in [0.8, 1.2, 2.0, 2.5]:
        body = gl.bread_geom_xml("bread", fit, b_info["long_axis_deg_world"], b_info["centroid_m"], mu)
        xml = gl.patch_scene(gl.base_scene_xml("08_put_bread_in_basket.xml"), finger_range=0.04,
                             pad_mu=mu, bread_body_xml=body)
        scenes[f"g2_round_mu{mu}"] = xml
    return scenes, fit


if __name__ == "__main__":
    scenes, fit = make_scenes()
    for sk, xml in scenes.items():
        open(os.path.join(OUT, "data", f"_pilot_{sk}.xml"), "w", encoding="utf-8").write(xml)
    for sk in ["g1_box", "g2_round_mu0.8", "g2_round_mu1.2", "g2_round_mu2.0", "g2_round_mu2.5"]:
        path = os.path.join(OUT, "data", f"_pilot_{sk}.xml")
        res = []
        for seed in range(10):
            m = mujoco.MjModel.from_xml_path(path); d = mujoco.MjData(m)
            ik = Gripper8(m, d, stroke=0.04)
            ik.init_home()
            rng = np.random.default_rng(3000 + seed)
            bc0 = ik.body_pos("yellow_basket").copy(); bread0 = ik.body_pos("bread").copy()
            reset_free_body(m, d, "bread", (bread0[0] + rng.uniform(-0.015, 0.015), bread0[1] + rng.uniform(-0.015, 0.015)),
                            new_yaw=rng.uniform(-0.4, 0.4))
            phi = jaw_phi(bread_long_yaw_deg(m, d))
            bp0 = ik.body_pos("bread").copy()
            ik.move_to("R", [bp0[0], bp0[1], 0.21], phi, grip_open=1.0)
            ik.move_to("R", [bp0[0], bp0[1], 0.050], phi, grip_open=1.0)
            ik.set_gripper("R", 0.0); ik.settle(20)
            ik.move_to("R", [bp0[0], bp0[1], 0.21], phi)
            bp_lift = ik.body_pos("bread").copy()
            lifted = bp_lift[2] > 0.08
            ik.move_to("R", [bc0[0], bc0[1], 0.21], phi)
            bp_above = ik.body_pos("bread").copy()
            ik.move_to("R", [bc0[0], bc0[1], 0.145], phi)
            ik.set_gripper("R", 1.0); ik.settle(15)
            ik.move_to("R", [bc0[0], bc0[1], 0.22], phi)
            ik.hold_home("R"); ik.settle(15)
            bp = ik.body_pos("bread"); bsk = ik.body_pos("yellow_basket")
            ok = in_basket(bp, bsk)
            res.append((int(ok), int(lifted), round(float(bp[2]), 3), round(float(np.linalg.norm(bsk[:2] - bc0[:2])), 4),
                        round(float(np.linalg.norm(bp[:2] - bsk[:2])), 3)))
        print(sk, "succ", sum(r[0] for r in res), "/10", "lift", sum(r[1] for r in res), "details", res, flush=True)
