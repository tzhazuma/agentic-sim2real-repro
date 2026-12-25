# -*- coding: utf-8 -*-
import json, math, os, sys, time, copy
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
import scene_lib as sl
from ik_controller import DualPiperIK, Q_HOME

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
RES_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模"
man = json.load(open(os.path.join(OUT_DIR, "scenes_manifest.json"), encoding="utf-8"))
view = man["view"]
fy = 240.0 / math.tan(math.radians(view["fovy_deg"])/2.0)

def px_noise_to_m(sigma_px, z_obj=0.025):
    s_m_per_px = (view["cz"] - z_obj) / fy
    return sigma_px * s_m_per_px

def in_container(pt, cont_center, outer_sx, outer_sy, rim_h, margin=0.012):
    in_x = abs(pt[0] - cont_center[0]) < (outer_sx/2 - margin)
    in_y = abs(pt[1] - cont_center[1]) < (outer_sy/2 - margin)
    # container body origin z is bottom on table (0), so inner floor ~0.005, block center z should be < rim_h and > 0.002
    in_z = (pt[2] < rim_h + 0.005) and (pt[2] > -0.005)
    return bool(in_x and in_y and in_z), bool(in_x and in_y)

def get_obj_size(fid, oid):
    return [o for o in man["tasks"][fid]["objects"] if o["id"] == oid][0]["size_m"]

# jitter object initial positions safely by resetting freejoint qpos of named body
def reset_free_body(m, d, name, new_xy, new_yaw=None):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    jid = m.body_jntadr[bid]
    adr = m.jnt_qposadr[jid]
    # body local origin for free_box is at center height; for hollow_box is bottom z=0
    old_pos = d.qpos[adr:adr+3].copy()
    d.qpos[adr] = new_xy[0]; d.qpos[adr+1] = new_xy[1]
    if new_yaw is not None:
        d.qpos[adr+3:adr+7] = [math.cos(new_yaw/2), 0, 0, math.sin(new_yaw/2)]
    # zero velocity for that free body (6 dofs)
    vadr = m.jnt_dofadr[jid]
    d.qvel[vadr:vadr+6] = 0.0
    mujoco.mj_forward(m, d)

results = {}
t_start_all = time.time()

# ---------------- E1: basket2 perception noise + hover re-observation ablation ----------------
print("=== E1 basket2 perception noise ablation ===", flush=True)
e1_path = os.path.join(OUT_DIR, "07_put_block_inside_basket.xml")
wb_sz = get_obj_size("07_put_block_inside_basket", "white_basket")
y_sz = get_obj_size("07_put_block_inside_basket", "yellow_block")
o_sz = get_obj_size("07_put_block_inside_basket", "orange_block")

e1_rows = []
noise_levels_px = [0.0, 3.8, 9.7, 20.0]
n_trials_e1 = 20
for sigma_px in noise_levels_px:
    for mode in ("single_perception", "hover_reobserve"):
        # skip reobserve duplicate at sigma=0? keep for fair paired comparison
        succ = 0; blk_counts = []; durations = []; y_in_list = []; o_in_list = []
        for seed in range(n_trials_e1):
            m = mujoco.MjModel.from_xml_path(e1_path)
            d = mujoco.MjData(m)
            ik = DualPiperIK(m, d)
            ik.init_home()
            rng = np.random.default_rng(1000 + seed)
            bc = ik.body_pos("white_basket")
            y_true = ik.body_pos("yellow_block")
            o_true = ik.body_pos("orange_block")
            # domain randomization of initial block positions (+-2.5cm x, +-3cm y)
            y_init = (y_true[0] + rng.uniform(-0.02, 0.02), y_true[1] + rng.uniform(-0.025, 0.025))
            o_init = (o_true[0] + rng.uniform(-0.02, 0.02), o_true[1] + rng.uniform(-0.025, 0.025))
            reset_free_body(m, d, "yellow_block", y_init)
            reset_free_body(m, d, "orange_block", o_init)
            d.time = 0.0

            sigma_m = px_noise_to_m(sigma_px, 0.02)
            for side, bname, b_init, drop_dx in [("L", "yellow_block", y_init, -0.05), ("R", "orange_block", o_init, 0.05)]:
                # sample fixed perception error for this object (epistemic bias from scene model)
                err_x = rng.normal(0, sigma_m) if sigma_m > 0 else 0.0
                err_y = rng.normal(0, sigma_m) if sigma_m > 0 else 0.0
                px, py = b_init[0] + err_x, b_init[1] + err_y
                ik.move_to(side, [px, py, 0.20], grip_open=1.0)
                if mode == "hover_reobserve" and sigma_m > 0:
                    # close-range/wrist observation reduces error by ~3x -> residual factor 0.33
                    res_err_x = rng.normal(0, sigma_m*0.33)
                    res_err_y = rng.normal(0, sigma_m*0.33)
                    px, py = b_init[0] + res_err_x, b_init[1] + res_err_y
                    ik.move_to(side, [px, py, 0.20], grip_open=1.0)
                # descend and grasp
                ik.move_to(side, [px, py, 0.05], grip_open=1.0)
                ik.set_gripper(side, 0.0)
                ik.settle(18)
                ik.move_to(side, [px, py, 0.21])
                # container target position (assume container position perceived cleanly from prior or small noise)
                dx_n = rng.normal(0, sigma_m*0.5) if sigma_m > 0 else 0.0
                tx, ty = bc[0] + drop_dx + dx_n, bc[1]
                ik.move_to(side, [tx, ty, 0.21])
                ik.move_to(side, [tx, ty, 0.16])
                ik.set_gripper(side, 1.0)
                ik.settle(15)
                ik.move_to(side, [tx, ty, 0.22])
                ik.hold_home(side)
            ik.settle(20)
            yp = ik.body_pos("yellow_block"); op = ik.body_pos("orange_block")
            bc_now = ik.body_pos("white_basket")
            yin, _ = in_container(yp, bc_now, wb_sz[0], wb_sz[1], 0.10)
            oin, _ = in_container(op, bc_now, wb_sz[0], wb_sz[1], 0.10)
            both = yin and oin
            succ += int(both)
            blk_counts.append(int(yin) + int(oin))
            y_in_list.append(yin); o_in_list.append(oin)
            durations.append(round(float(d.time), 2))
            if sigma_px == 9.7 and seed == 0:
                # save snapshot of this trial for report
                r = mujoco.Renderer(m, width=640, height=480)
                r.update_scene(d, camera="topcam"); imt = r.render()
                Image.fromarray(imt).save(os.path.join(RES_DIR, f"E1_basket2_s9.7_{mode}_end.jpg"))
        row = {"sigma_px": sigma_px, "sigma_mm_approx": round(sigma_m*1000, 1) if sigma_m>0 else 0.0, "mode": mode,
               "n": n_trials_e1, "both_success_rate": round(succ/n_trials_e1, 3),
               "mean_blocks_in_out_of_2": round(float(np.mean(blk_counts)), 3),
               "yellow_in_rate": round(float(np.mean(y_in_list)), 3), "orange_in_rate": round(float(np.mean(o_in_list)), 3),
               "mean_sim_duration_s": round(float(np.mean(durations)), 2)}
        e1_rows.append(row)
        print("E1 row:", row, flush=True)
results["E1_basket2_perception_noise_ablation"] = e1_rows

# ---------------- E2: bread left-arm stabilization ablation ----------------
print("=== E2 bread stabilize ablation ===", flush=True)
e2_path = os.path.join(OUT_DIR, "08_put_bread_in_basket.xml")
br_basket_sz = get_obj_size("08_put_bread_in_basket", "yellow_basket")
r_basket = br_basket_sz[0]/2
e2_rows = []
for sigma_px in [0.0, 9.7]:
    for stabilize in (False, True):
        succ = 0; disp_list = []; n_t = 20
        for seed in range(n_t):
            m = mujoco.MjModel.from_xml_path(e2_path)
            d = mujoco.MjData(m)
            ik = DualPiperIK(m, d)
            ik.init_home()
            rng = np.random.default_rng(2000 + seed)
            bc0 = ik.body_pos("yellow_basket")
            bread0 = ik.body_pos("bread")
            # randomize bread initial pos slightly (+-2cm)
            reset_free_body(m, d, "bread", (bread0[0] + rng.uniform(-0.015,0.015), bread0[1] + rng.uniform(-0.015,0.015)), new_yaw=rng.uniform(-0.4,0.4))
            bc_start = ik.body_pos("yellow_basket").copy()
            d.time = 0.0

            if stabilize:
                # L holds left rim of yellow basket: left rim world x = bc_x - r_basket
                rim_x, rim_y = bc0[0] - r_basket + 0.002, bc0[1]
                ik.move_to("L", [rim_x, rim_y, 0.16], jaw_angle_deg=0.0, grip_open=1.0)
                ik.move_to("L", [rim_x, rim_y, 0.055], jaw_angle_deg=0.0, grip_open=1.0)
                ik.set_gripper("L", 0.05)  # lightly grip rim (stroke ~1.75mm per side around 4mm wall)
                ik.settle(15)

            sigma_m = px_noise_to_m(sigma_px, 0.025) if sigma_px > 0 else 0.0
            # sample perceived bread position (noise) and perceived basket center (noise)
            bx_p = ik.body_pos("bread")[0] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
            by_p = ik.body_pos("bread")[1] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
            drop_tx = bc0[0] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
            drop_ty = bc0[1] + (rng.normal(0, sigma_m) if sigma_m>0 else 0)
            ik.pick_and_place("R", (bx_p, by_p), (drop_tx, drop_ty), grasp_z=0.055, drop_z=0.15, hover_z=0.21)
            # let L release after bread inside to check final state without L support? Real s3 L still holding; release gently for fair final check
            ik.set_gripper("L", 1.0)
            ik.settle(15)
            ik.hold_home("L")
            ik.settle(15)

            br_now = ik.body_pos("bread"); bsk_now = ik.body_pos("yellow_basket")
            b_in, _ = in_container(br_now, bsk_now, br_basket_sz[0], br_basket_sz[1], br_basket_sz[2])
            # also require bread z below basket rim
            succ += int(b_in)
            disp = float(np.linalg.norm(bsk_now[:2] - bc_start[:2]))
            disp_list.append(round(disp, 4))
        row = {"sigma_px": sigma_px, "left_stabilize": stabilize, "n": n_t,
               "bread_in_basket_rate": round(succ/n_t, 3),
               "mean_basket_displacement_m": round(float(np.mean(disp_list)), 4),
               "max_basket_displacement_m": round(float(np.max(disp_list)), 4)}
        e2_rows.append(row)
        print("E2 row:", row, flush=True)
results["E2_bread_left_stabilize_ablation"] = e2_rows

# ---------------- E3: hand_blue_box transport strategies & workspace overlap ----------------
print("=== E3 handbox strategies ===", flush=True)
# Build a handbox variant with closer dual-arm bases (0.80m spacing: bxL=-0.40, bxR=+0.40) for feasible handoff overlap,
# plus run on exported scene bases as comparison note.
hb_xml_base = open(os.path.join(OUT_DIR, "03_hand_blue_box.xml"), encoding="utf-8").read()
hb_sz = get_obj_size("03_hand_blue_box", "blue_box")
print("blue box size:", hb_sz, flush=True)

def run_handbox_trial(bxL, bxR, strategy, seed):
    xml = hb_xml_base
    import re as _re
    # patch baseL pos x and baseR pos x in XML string
    xml = _re.sub(r'(<body name="baseL" pos=")-?[0-9.]+( [^"]*")', lambda m: m.group(1) + f"{bxL:.4f}" + m.group(2), xml, count=1)
    xml = _re.sub(r'(<body name="baseR" pos=")[-0-9.]+( [^"]*")', lambda m: m.group(1) + f"{bxR:.4f}" + m.group(2), xml, count=1)
    tmp_xml = os.path.join(OUT_DIR, "_tmp_handbox_test.xml")
    open(tmp_xml, "w", encoding="utf-8").write(xml)
    m = mujoco.MjModel.from_xml_path(tmp_xml)
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    rng = np.random.default_rng(3000 + seed)
    box0 = ik.body_pos("blue_box").copy()
    # box body origin is bottom (z=0)
    bcx0, bcy0 = box0[0], box0[1]
    # target on right side like real s3 world (~x=+0.18): set target right position reachable for R
    target_right = (0.17 + rng.uniform(-0.01, 0.01), bcy0 + rng.uniform(-0.01, 0.01))
    d.time = 0.0
    # blue box outer x size = hb_sz[0]; left wall at bcx - hb_sz[0]/2; grasp centered on left wall (wall thickness ~0.004)
    wall_wt = 0.004

    def grasp_box_wall(side, wall_dx_from_center):
        bpos = ik.body_pos("blue_box")
        wx = bpos[0] + wall_dx_from_center
        wy = bpos[1]
        ik.move_to(side, [wx, wy, 0.19], jaw_angle_deg=0.0, grip_open=1.0)
        ik.move_to(side, [wx, wy, 0.058], jaw_angle_deg=0.0, grip_open=1.0)
        ik.set_gripper(side, 0.0)  # clamp 4mm wall firmly
        ik.settle(20)
        # check wall actually grasped: distance between finger inner surfaces after close small & box lifted on lift
        return wx, wy

    def carry_box_to(side, dest_xy, lift_z=0.20, place_site_z=0.062):
        ik.move_to(side, [0, 0, 0], max_ticks=1)  # no-op tiny? avoid hack -> do direct move
    # avoid dummy call; explicit moves below

    if strategy == "single_arm_direct":
        # L grasps left wall and tries to carry all the way to target_right (far from L base)
        grasp_box_wall("L", -hb_sz[0]/2 + wall_wt/2)
        ik.move_to("L", [bcx0, bcy0, 0.20])
        ik.move_to("L", [target_right[0], target_right[1], 0.20])
        ik.move_to("L", [target_right[0], target_right[1], 0.062])
        ik.set_gripper("L", 1.0)
        ik.settle(15)
        ik.hold_home("L")

    elif strategy == "table_relay":
        # L carries blue box to middle relay point (reachable by both L and R), releases; R picks and places right target
        mid_x = 0.5*(bxL + bxR)  # midpoint between bases
        mid_y = bcy0
        grasp_box_wall("L", -hb_sz[0]/2 + wall_wt/2)
        ik.move_to("L", [bcx0, bcy0, 0.20])
        ik.move_to("L", [mid_x, mid_y, 0.20])
        ik.move_to("L", [mid_x, mid_y, 0.062])
        ik.set_gripper("L", 1.0)
        ik.settle(15)
        ik.hold_home("L")
        ik.settle(10)
        # R grasps right wall of box at relay point and places to target
        bpos = ik.body_pos("blue_box")
        grasp_box_wall("R", hb_sz[0]/2 - wall_wt/2)
        ik.move_to("R", [bpos[0], bpos[1], 0.20])
        ik.move_to("R", [target_right[0], target_right[1], 0.20])
        ik.move_to("R", [target_right[0], target_right[1], 0.062])
        ik.set_gripper("R", 1.0)
        ik.settle(15)
        ik.hold_home("R")

    elif strategy == "midair_handoff":
        # L lifts blue box to mid-air handoff point (mid_x, bcy0, site z=0.20); R grabs right wall in air, L releases, R places
        mid_x = 0.5*(bxL + bxR)
        mid_y = bcy0
        # L grasp offset relative to box center is dxL = -hb_sz[0]/2+wt/2
        dxL = -hb_sz[0]/2 + wall_wt/2
        grasp_box_wall("L", dxL)
        # site of L is above box left wall; to place box center at (mid_x, mid_y), L site target x = mid_x + dxL
        hand_x_L = mid_x + dxL
        ik.move_to("L", [bcx0, bcy0, 0.21])
        ik.move_to("L", [hand_x_L, mid_y, 0.21])
        ik.settle(10)
        # box center now approx at (mid_x, mid_y, height lifted)
        bpos = ik.body_pos("blue_box")
        # R grasps right wall at current box position (right wall x = bpos_x + sx/2 - wt/2), slightly higher hover to avoid L wrist
        rx_wall = bpos[0] + hb_sz[0]/2 - wall_wt/2
        ry_wall = bpos[1]
        # compute expected site height of R while box held at same height as L: box bottom z ~ site_z_L - 0.058? Use current bpos[2] and grasp site z such that pads overlap box wall:
        # box bottom is bpos[2]; grasp site height = bpos[2] + 0.055 (similar to on-table 0.058)
        gr_site_z = bpos[2] + 0.055
        ik.move_to("R", [rx_wall, ry_wall, gr_site_z + 0.09], jaw_angle_deg=0.0, grip_open=1.0)
        ik.move_to("R", [rx_wall, ry_wall, gr_site_z], jaw_angle_deg=0.0, grip_open=1.0)
        ik.set_gripper("R", 0.0)
        ik.settle(20)
        # L releases and retracts straight up
        ik.set_gripper("L", 1.0)
        ik.settle(12)
        lp = d.site_xpos[ik.sid["L"]].copy()
        ik.move_to("L", [lp[0] - 0.06, lp[1], lp[2] + 0.12], grip_open=1.0)
        ik.hold_home("L")
        # R carries to target
        bpos2 = ik.body_pos("blue_box")
        ik.move_to("R", [target_right[0], target_right[1], 0.21])
        # desired site height for placing box bottom near table z=0: bpos2[2] vs current site height offset:
        r_site_now = d.site_xpos[ik.sid["R"]][2]
        place_site = max(0.06, r_site_now - bpos2[2] + 0.01)
        ik.move_to("R", [target_right[0], target_right[1], place_site])
        ik.set_gripper("R", 1.0)
        ik.settle(15)
        ik.hold_home("R")

    bpos_f = ik.body_pos("blue_box")
    dist_err = float(np.hypot(bpos_f[0] - target_right[0], bpos_f[1] - target_right[1]))
    placed_ok = (dist_err < 0.06) and (bpos_f[2] < 0.03) and (abs(bpos_f[2]) >= -0.01)
    # also compute L single-arm reach test: ik_pe at target_right for L
    _, ik_pe_L, _ = ik.solve_ik("L", [target_right[0], target_right[1], 0.062])
    return {"success": bool(placed_ok), "final_xy": [round(float(bpos_f[0]),3), round(float(bpos_f[1]),3)],
            "target_xy": [round(float(target_right[0]),3), round(float(target_right[1]),3)],
            "dist_err_m": round(dist_err,3), "sim_time_s": round(float(d.time),2), "L_ik_err_to_target_m": round(ik_pe_L,3)}

e3_res = {"note": "蓝盒为空心盒，机械臂最大开口7cm小于盒宽，因此抓一侧盒壁（4mm）搬运。比较0.80m基座间距下三种策略，以及1.1m间距（导出默认基座）对交接工作空间的影响。"}
for bname, bxL, bxR in [("bases_0.80m_spacing", -0.40, 0.40), ("bases_1.10m_spacing_exported", -0.50, 0.60)]:
    e3_res[bname] = {}
    for strat in ("single_arm_direct", "table_relay", "midair_handoff"):
        rows = [run_handbox_trial(bxL, bxR, strat, s) for s in range(10)]
        sr = sum(r["success"] for r in rows)/len(rows)
        mean_err = float(np.mean([r["dist_err_m"] for r in rows]))
        mean_t = float(np.mean([r["sim_time_s"] for r in rows]))
        ik_err_L = rows[0]["L_ik_err_to_target_m"]
        e3_res[bname][strat] = {"success_rate": round(sr,3), "mean_final_dist_err_m": round(mean_err,3),
                                "mean_sim_time_s": round(mean_t,2), "L_ik_err_to_target_m_first": ik_err_L, "trials": rows}
        print(f"E3 {bname} {strat}: SR={sr:.2f}, mean_err={mean_err:.3f}m, mean_t={mean_t:.1f}s", flush=True)
results["E3_handbox_strategy_comparison"] = e3_res

# ---------------- E4: open-loop real joint trajectory physics replay on 8 exported scenes ----------------
print("=== E4 open-loop trajectory replay on all 8 tasks ===", flush=True)
npz = np.load(r"C:\Users\tzh03\piper_extract_local\ep0_trajectories.npz")
qs_json = json.load(open(r"C:\Users\tzh03\piper_extract_local\joint_states_ep0.json"))
sam = json.load(open(r"C:\Users\tzh03\piper_det_out\perception_summary.json", encoding="utf-8"))["tasks"]
import scene_lib as sl

e4_rows = []
for fid, tinfo in man["tasks"].items():
    key = tinfo["key"]; tdir = tinfo["task_dir_on_server"]
    st_arr = npz[f"{key}_state"]  # (N, 14) deg, last col of each 7 is gripper 0-100
    N = len(st_arr)
    m = mujoco.MjModel.from_xml_path(os.path.join(OUT_DIR, tinfo["xml_file"]))
    d = mujoco.MjData(m)
    # set initial joint qpos to frame 0 state so robot starts in true initial pose
    def set_arm_ctrl_qpos(row_st):
        for side, slc, gidx in [("L", slice(0,6), 6), ("R", slice(7,13), 13)]:
            pref = f"{side}_"
            for j in range(6):
                qid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}joint{j+1}")
                d.qpos[m.jnt_qposadr[qid]] = np.deg2rad(row_st[slc.start+j])
            stg = np.clip(row_st[gidx]/100.0, 0, 1.05)*0.035
            for jn, sgn in [("joint7",1),("joint8",-1)]:
                qid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}{jn}")
                d.qpos[m.jnt_qposadr[qid]] = sgn*stg
    set_arm_ctrl_qpos(st_arr[0])
    mujoco.mj_forward(m, d)
    # settle 0.3s gravity on initial object positions
    for _ in range(150): mujoco.mj_step(m, d)
    d.time = 0.0

    # actuator indices for joints 1..8 of L and R
    aidsL = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"L_act{j}") for j in range(1,9)]
    aidsR = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"R_act{j}") for j in range(1,9)]
    qadrL = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{j}")] for j in range(1,9)]
    qadrR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"R_joint{j}")] for j in range(1,9)]
    # widen limits for actuator ctrl to cover recorded q
    m.jnt_limited[:] = 0

    # step at 15Hz reference update (every 2 frames of 30fps) -> substeps of 16 at dt=0.002 = 0.032s per frame pair
    track_errs = []
    for idx in range(0, N, 2):
        row_st = st_arr[idx]
        for j in range(6):
            d.ctrl[aidsL[j]] = np.deg2rad(row_st[j])
            d.ctrl[aidsR[j]] = np.deg2rad(row_st[7+j])
        gL = np.clip(row_st[6]/100.0, 0, 1.05)*0.035
        gR = np.clip(row_st[13]/100.0, 0, 1.05)*0.035
        d.ctrl[aidsL[6]] = gL; d.ctrl[aidsL[7]] = -gL
        d.ctrl[aidsR[6]] = gR; d.ctrl[aidsR[7]] = -gR
        for _ in range(16):
            mujoco.mj_step(m, d)
        # joint tracking error deg on revolute joints
        ql = np.rad2deg(np.array([d.qpos[a] for a in qadrL[:6]]))
        qr = np.rad2deg(np.array([d.qpos[a] for a in qadrR[:6]]))
        track_errs.append(float(np.mean(np.abs(np.concatenate([ql - row_st[:6], qr - row_st[7:13]])))))

    # compare sim tracked colored block/box xy (project to pixel via sl.world_xy_to_px at z) with SAM3 s3 track (or real goal)
    obs_summary = []
    # find main tracked target in SAM3
    for obj_name, tr in sam[tdir]["tracks"].items():
        # map SAM3 track object name to our scene body names
        body_cands = [obj_name]
        if obj_name == "orange_box": body_cands = ["orange_box_body", "orange_box_lid"]
        if obj_name == "blue_towel": body_cands = ["blue_towel"]
        bname = next((bn for bn in body_cands if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0), None)
        if bname is None:
            continue
        pos_f = ik_pos = None
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        pos_f = d.xpos[bid].copy()
        # for hollow container body origin is bottom -> add half height for pixel comparison
        z_proj = pos_f[2] + 0.03
        u_sim, v_sim = sl.world_xy_to_px(pos_f[0], pos_f[1], z_proj, view)
        u_s0, v_s0 = tr["s0"]["u"], tr["s0"]["v"]
        u_s3, v_s3 = tr["s3"]["u"], tr["s3"]["v"]
        # pixel displacement comparison
        d_sim = np.array([u_sim-u_s0, v_sim-v_s0])
        d_real = np.array([u_s3-u_s0, v_s3-v_s0])
        e4_rows.append({"fid": fid, "obj": obj_name, "sim_px_disp": [round(float(d_sim[0]),1), round(float(d_sim[1]),1)],
                        "real_px_disp": [round(float(d_real[0]),1), round(float(d_real[1]),1)],
                        "disp_error_px": round(float(np.linalg.norm(d_sim - d_real)),1),
                        "mean_joint_track_err_deg": round(float(np.mean(track_errs)), 2)})

results["E4_open_loop_joint_trajectory_replay"] = e4_rows
for r in e4_rows:
    print("E4:", r, flush=True)

results["total_wall_time_s"] = round(time.time() - t_start_all, 1)
json.dump(results, open(os.path.join(RES_DIR, "physics_experiments_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("ALL PHYSICS EXPERIMENTS DONE in", results["total_wall_time_s"], "s wall", flush=True)
