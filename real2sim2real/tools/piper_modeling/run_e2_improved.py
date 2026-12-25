# -*- coding: utf-8 -*-
import json, math, os, sys, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
from ik_controller import DualPiperIK

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
RES_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模"
man = json.load(open(os.path.join(OUT_DIR, "scenes_manifest.json"), encoding="utf-8"))
view = man["view"]
fy = 240.0 / math.tan(math.radians(view["fovy_deg"])/2.0)

base_xml = open(os.path.join(OUT_DIR, "08_put_bread_in_basket.xml"), encoding="utf-8").read()
# allow max finger stroke 0.04m (8cm opening) consistent with official actuator ctrlrange 0.0475m
base_xml = base_xml.replace('range="0 0.035"', 'range="0 0.04"').replace('range="-0.035 0"', 'range="-0.04 0"')
tmp_xml = os.path.join(OUT_DIR, "_tmp_e2_scene.xml")
open(tmp_xml, "w", encoding="utf-8").write(base_xml)

def reset_free_body(m, d, name, new_xy, new_yaw=None):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    jid = m.body_jntadr[bid]
    adr = m.jnt_qposadr[jid]
    d.qpos[adr] = new_xy[0]; d.qpos[adr+1] = new_xy[1]
    if new_yaw is not None:
        d.qpos[adr+3:adr+7] = [math.cos(new_yaw/2), 0, 0, math.sin(new_yaw/2)]
    vadr = m.jnt_dofadr[jid]
    d.qvel[vadr:vadr+6] = 0.0
    mujoco.mj_forward(m, d)

class Gripper8(DualPiperIK):
    def set_gripper(self, side, open_frac):
        stroke = float(np.clip(open_frac, 0.0, 1.0)) * 0.04
        self.d.ctrl[self.aid[side][6]] = stroke
        self.d.ctrl[self.aid[side][7]] = -stroke

def bread_short_axis_jaw_deg(m, d):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bread")
    # local x is long axis l1 in free_box_xml (sx=l1 along local x, sy=l2 along local y)
    rmat = d.xmat[bid].reshape(3, 3)
    long_vec = rmat[:, 0]
    ang_long = math.degrees(math.atan2(long_vec[1], long_vec[0]))
    # jaw opening axis angle (link6 local Y direction phi in ik_controller): jaws open along phi
    # for jaws to close on narrow sides (short axis direction = long + 90), phi = ang_long + 90 (or ang_long-90 mod 180)
    phi = (ang_long + 90.0) % 180.0
    # keep phi in [-90, 90] for wrist comfort
    if phi > 90.0:
        phi -= 180.0
    return phi

def in_basket(pt, bc, bsz):
    return bool(abs(pt[0]-bc[0]) < bsz[0]/2 - 0.015 and abs(pt[1]-bc[1]) < bsz[1]/2 - 0.015 and pt[2] < bsz[2]+0.005 and pt[2] > -0.005)

bsz = [o for o in man["tasks"]["08_put_bread_in_basket"]["objects"] if o["id"]=="yellow_basket"][0]["size_m"]
r_basket = bsz[0]/2

rows = []
snapshots = []
t0 = time.time()
for sigma_px in [0.0, 9.7]:
    for strat in ["baseline_X_jaw", "aligned_jaw_only", "aligned_jaw_plus_left_rim_support"]:
        ok = 0; disp = []; n_t = 20
        for seed in range(n_t):
            m = mujoco.MjModel.from_xml_path(tmp_xml)
            d = mujoco.MjData(m)
            ik = Gripper8(m, d)
            ik.init_home()
            rng = np.random.default_rng(2000 + seed)
            bc0 = ik.body_pos("yellow_basket").copy()
            bread0 = ik.body_pos("bread").copy()
            reset_free_body(m, d, "bread", (bread0[0] + rng.uniform(-0.015,0.015), bread0[1] + rng.uniform(-0.015,0.015)), new_yaw=rng.uniform(-0.4,0.4))
            d.time = 0.0
            sigma_m = px_noise_to_m = sigma_px * ((view["cz"] - 0.025)/fy) if sigma_px > 0 else 0.0

            if strat == "baseline_X_jaw":
                # reproduce original E2 settings with default 0.035 max stroke via set_gripper scaled
                ik0 = DualPiperIK(m, d)  # use its 0.035 stroke mapping by monkey patching instance method
                ik.set_gripper = lambda side, frac, _orig=DualPiperIK.set_gripper, _self=ik: _orig(_self, side, frac)
                bx_p = ik.body_pos("bread")[0] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
                by_p = ik.body_pos("bread")[1] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
                ik.pick_and_place("R", (bx_p, by_p), (bc0[0], bc0[1]), grasp_z=0.055, drop_z=0.15, hover_z=0.21)
            else:
                # L rim support first (light straddle, no hard squeeze)
                if strat == "aligned_jaw_plus_left_rim_support":
                    rim_x = bc0[0] - r_basket + 0.001
                    rim_y = bc0[1]
                    ik.move_to("L", [rim_x, rim_y, 0.17], jaw_angle_deg=0.0, grip_open=1.0)
                    ik.move_to("L", [rim_x, rim_y, 0.060], jaw_angle_deg=0.0, grip_open=0.45)  # open ~3.6cm gap straddling wall, no contact squeeze
                    ik.settle(10)
                # R grasps bread with jaw aligned to bread short axis
                phi_jaw = bread_short_axis_jaw_deg(m, d)
                bp_now = ik.body_pos("bread")
                bx_p = bp_now[0] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
                by_p = bp_now[1] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
                # pick and place with jaw angle aligned and open gripper 1.0 (8cm stroke)
                # use custom loop so open_frac=1.0 on Gripper8 (0.04m stroke) is kept open during grasp approach
                ik.move_to("R", [bx_p, by_p, 0.21], jaw_angle_deg=phi_jaw, grip_open=1.0)
                ik.move_to("R", [bx_p, by_p, 0.050], jaw_angle_deg=phi_jaw, grip_open=1.0)
                ik.set_gripper("R", 0.0)
                ik.settle(20)
                ik.move_to("R", [bx_p, by_p, 0.21], jaw_angle_deg=phi_jaw)
                # drop into yellow basket center (with small target noise)
                drop_tx = bc0[0] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
                drop_ty = bc0[1] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
                ik.move_to("R", [drop_tx, drop_ty, 0.21], jaw_angle_deg=phi_jaw)
                ik.move_to("R", [drop_tx, drop_ty, 0.145], jaw_angle_deg=phi_jaw)
                ik.set_gripper("R", 1.0)
                ik.settle(15)
                ik.move_to("R", [drop_tx, drop_ty, 0.22], jaw_angle_deg=phi_jaw)
                ik.hold_home("R")
                ik.settle(15)

            ik.settle(15)
            br_now = ik.body_pos("bread"); bsk_now = ik.body_pos("yellow_basket")
            ok += int(in_basket(br_now, bsk_now, bsz))
            disp.append(round(float(np.linalg.norm(bsk_now[:2]-bc0[:2])), 4))
            if sigma_px == 0.0 and seed in (0, 1):
                r = mujoco.Renderer(m, width=640, height=480)
                r.update_scene(d, camera="topcam"); im1 = r.render()
                r.update_scene(d, camera="persp"); im2 = r.render()
                comp = Image.new("RGB", (1280, 480))
                comp.paste(Image.fromarray(im1), (0,0)); comp.paste(Image.fromarray(im2), (640,0))
                fname = f"E2_{strat}_end_seed{seed}.png"
                comp.save(os.path.join(RES_DIR, fname))
        row = {"sigma_px": sigma_px, "strategy": strat, "n": n_t,
               "bread_in_basket_rate": round(ok/n_t, 3),
               "mean_basket_displacement_m": round(float(np.mean(disp)), 4),
               "max_basket_displacement_m": round(float(np.max(disp)), 4)}
        rows.append(row)
        print("E2 improved row:", row, flush=True)

out = {"note": "所有组使用相同随机种子(2000+seed)与初始位置扰动。改进点：1) 夹爪开合方向(jaw_angle)对齐面包短轴(原基线固定沿世界X，面包X向投影宽11.6cm>7cm开口)；2) 参考官方MJCF夹爪ctrlrange=0.0475m将开口上限提到0.04m(8cm)；3) 左臂跨骑篮沿两侧保持适度张开(3.6cm间隙)轻扶而不硬挤。",
       "results": rows, "wall_time_s": round(time.time()-t0,1)}
json.dump(out, open(os.path.join(RES_DIR, "bread_e2_improved_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
if os.path.exists(tmp_xml):
    os.remove(tmp_xml)
print("E2 improved done in", out["wall_time_s"], "s", flush=True)
