# -*- coding: utf-8 -*-
"""P1-1 面包任务重跑消融 (真实 MuJoCo 物理仿真, 单进程):
 G1 baseline: 原导长方体面包 + 短轴对齐 + 8cm开口 + 原摩擦/grasp_z=0.050
 G2 round_geo: 2.5D实测轮廓椭球链面包 + 短轴对齐 + 8cm开口 + 原摩擦(bread1.4,pad2.5)/grasp_z=0.050
 G3 round+calib: 椭球链面包 + 标定摩擦mu*=2.0(pad&bread) + 改进抓持高度grasp_z=0.032
 G4 G3 + 左臂轻跨黄篮左沿扶稳
 每组在 sigma_px=0 与 9.7 下, 用相同配对随机种子(4000..4000+n-1)跑 n=30 次。
输出 p1a_results.json (含标定摘要), 并保存改进场景 XML。
"""
import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
from ik_controller import DualPiperIK
import geom_lib as gl
from pilot_diag import Gripper8, jaw_phi, reset_free_body, OUT, VIEW, FY, BSZ, MAN

N_TRIALS = int(os.environ.get("P1A_N", "30"))
SIGMAS = [0.0, 9.7]
GROUPS = ["G1_baseline", "G2_round_geo", "G3_round_calib_grasp", "G4_G3_plus_L_rim"]
T0 = time.time()

# ---------------- build scene XMLs for groups ----------------
fit = gl.fit_bread_ellipsoids(N=7)
b_info = gl.CONTOURS["bread"]["info"]
CAL = json.load(open(os.path.join(OUT, "data", "friction_calibration.json"), encoding="utf-8"))
MU_STAR = float(CAL["selection"]["chosen_mu"])
GZ_G1G2 = 0.050
GZ_G3 = 0.032


def build_group_xmls():
    xmls = {}
    # G1: 原导出 XML 仅放开夹爪行程到 0.04
    xmls["G1_baseline"] = gl.patch_scene(gl.base_scene_xml("08_put_bread_in_basket.xml"), finger_range=0.04)
    # G2: 圆润几何, 其余(摩擦/高度)保持基线
    body_g2 = gl.bread_geom_xml("bread", fit, b_info["long_axis_deg_world"], b_info["centroid_m"], mu=1.4)
    xmls["G2_round_geo"] = gl.patch_scene(gl.base_scene_xml("08_put_bread_in_basket.xml"), finger_range=0.04,
                                          bread_body_xml=body_g2)
    # G3/G4: 圆润几何 + 标定摩擦 mu*=2.0 (pad 与 bread 同值 => 接触有效mu=2.0) + 改进抓持高度
    body_g3 = gl.bread_geom_xml("bread", fit, b_info["long_axis_deg_world"], b_info["centroid_m"], mu=MU_STAR)
    xml_g3 = gl.patch_scene(gl.base_scene_xml("08_put_bread_in_basket.xml"), finger_range=0.04, pad_mu=MU_STAR,
                            bread_body_xml=body_g3)
    xmls["G3_round_calib_grasp"] = xml_g3
    xmls["G4_G3_plus_L_rim"] = xml_g3
    # 保存最终改进场景 XML (G3 场景)
    open(os.path.join(OUT, "08_put_bread_in_basket_improved.xml"), "w", encoding="utf-8").write(xml_g3)
    # 蓝积木改进场景
    blue_body = gl.blue_geom_xml("blue_block", mu=MU_STAR, mass=0.08)
    xml_blue = gl.patch_scene(gl.base_scene_xml("05_put_block_in_bag.xml"), finger_range=0.04, pad_mu=MU_STAR,
                              blue_body_xml=blue_body)
    open(os.path.join(OUT, "05_put_block_in_bag_improved.xml"), "w", encoding="utf-8").write(xml_blue)
    return xmls


XMLS = build_group_xmls()
for g, x in XMLS.items():
    m = mujoco.MjModel.from_xml_path if False else None
# 写出临时每组 XML(供诊断/复现)
GROUP_XML_PATH = {}
for g, x in XMLS.items():
    p = os.path.join(OUT, "data", f"scene_{g}.xml")
    open(p, "w", encoding="utf-8").write(x)
    GROUP_XML_PATH[g] = p
    mujoco.MjModel.from_xml_path(p)  # 校验可编译

R_BASKET = BSZ[0] / 2.0
BREAD_BOTTOM_OFFSET = 0.024  # 椭球链 body 原点在底面; 长方体 body 原点在中心


def bread_center(m, d):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bread")
    off = d.xipos[bid] - d.xpos[bid]
    return d.xpos[bid] + off


def in_basket(pt, bc, margin=0.015):
    return bool(abs(pt[0] - bc[0]) < BSZ[0] / 2 - margin and abs(pt[1] - bc[1]) < BSZ[1] / 2 - margin
                and -0.005 < pt[2] < BSZ[2] + 0.005)


def long_yaw_deg(m, d):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bread")
    R = d.xmat[bid].reshape(3, 3)
    v = R[:, 0]
    return math.degrees(math.atan2(v[1], v[0]))


def run_trial(group, sigma_px, seed, snapshots=None):
    """返回 dict: success, lift, basket_disp_* , bread_final 等; snapshots 为 list 时在阶段点截图"""
    xml_path = GROUP_XML_PATH[group]
    m = mujoco.MjModel.from_xml_path(xml_path); d = mujoco.MjData(m)
    ik = Gripper8(m, d, 0.04)
    ik.init_home()
    rng = np.random.default_rng(4000 + seed)
    bc0 = ik.body_pos("yellow_basket").copy()
    bread0 = bread_center(m, d).copy()
    init_dx, init_dy, init_dyaw = rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015), rng.uniform(-0.4, 0.4)
    # 初始扰动: 注意圆润面包 body 原点在底面平面 (x,y 相同), 直接设 xy; 长方体 body 原点在中心也设 xy
    reset_free_body(m, d, "bread", (bread0[0] + init_dx, bread0[1] + init_dy), new_yaw=init_dyaw)
    # 噪声采样(成对: 无论 sigma 是否0都消费同样随机数)
    sig_m = sigma_px * ((VIEW["cz"] - 0.025) / FY) if sigma_px > 0 else 0.0
    n_bx, n_by = rng.normal(0, sig_m, 2)
    n_tx, n_ty = rng.normal(0, sig_m, 2)
    bc_after_perturb = ik.body_pos("yellow_basket").copy()
    bp_now = bread_center(m, d)
    px, py = bp_now[0] + n_bx, bp_now[1] + n_by
    dt_x, dt_y = bc_after_perturb[0] + n_tx, bc_after_perturb[1] + n_ty
    phi = jaw_phi(long_yaw_deg(m, d))
    gz = GZ_G3 if group in ("G3_round_calib_grasp", "G4_G3_plus_L_rim") else GZ_G1G2

    def snap(tag):
        if snapshots is None:
            return
        r = mujoco.Renderer(m, width=640, height=480)
        r.update_scene(d, camera="topcam"); im_top = r.render()
        r.update_scene(d, camera="persp"); im_persp = r.render()
        snapshots.append({"tag": tag, "top": im_top.copy(), "persp": im_persp.copy()})
        r.close()

    snap("start")
    lift_ok = False
    rim_state = None
    rim_x = rim_y = None
    if group == "G4_G3_plus_L_rim":
        rim_x, rim_y = bc_after_perturb[0] - R_BASKET + 0.002, bc_after_perturb[1]
        ik.move_to("L", [rim_x, rim_y, 0.17], jaw_angle_deg=0.0, grip_open=1.0)
        ik.move_to("L", [rim_x, rim_y, 0.060], jaw_angle_deg=0.0, grip_open=0.45)
        ik.settle(10)
        rim_state = ik.body_pos("yellow_basket").copy()

    # R arm pick
    ik.move_to("R", [px, py, 0.21], phi, grip_open=1.0)
    ik.move_to("R", [px, py, gz], phi, grip_open=1.0)
    ik.set_gripper("R", 0.0)
    ik.settle(20)
    snap("grasp")
    ik.move_to("R", [px, py, 0.21], phi)
    bc_lift = bread_center(m, d)
    lift_ok = bool(bc_lift[2] > 0.07)
    snap("lift")
    # carry to basket
    ik.move_to("R", [dt_x, dt_y, 0.21], phi)
    ik.move_to("R", [dt_x, dt_y, 0.145], phi)
    snap("above_basket")
    ik.set_gripper("R", 1.0)
    ik.settle(15)
    ik.move_to("R", [dt_x, dt_y, 0.22], phi)
    ik.hold_home("R")
    ik.settle(15)
    bc_held = ik.body_pos("yellow_basket").copy()
    disp_held = float(np.linalg.norm(bc_held[:2] - bc_after_perturb[:2]))
    bc_after = bread_center(m, d).copy()
    ok = in_basket(bc_after, bc_held)
    snap("final_rim_held" if group == "G4_G3_plus_L_rim" else "final")
    disp_release = disp_held
    if group == "G4_G3_plus_L_rim":
        ik.set_gripper("L", 1.0)
        ik.settle(5)
        ik.move_to("L", [rim_x, rim_y, 0.18], jaw_angle_deg=0.0, grip_open=1.0)
        ik.hold_home("L")
        ik.settle(15)
        bc_rel = ik.body_pos("yellow_basket").copy()
        disp_release = float(np.linalg.norm(bc_rel[:2] - bc_after_perturb[:2]))
        bc_after = bread_center(m, d).copy()
        ok_after = in_basket(bc_after, ik.body_pos("yellow_basket"))
        ok = bool(ok and ok_after)  # 松手后仍需在篮内才算成功
        snap("final")
    res = {
        "group": group, "sigma_px": sigma_px, "seed": seed,
        "success": int(ok), "lifted": int(lift_ok), "grasp_z": gz,
        "phi_jaw_deg": round(float(phi), 2),
        "init_perturb_m": [round(float(init_dx), 4), round(float(init_dy), 4)],
        "init_dyaw_rad": round(float(init_dyaw), 3),
        "percept_noise_bread_m": [round(float(n_bx), 4), round(float(n_by), 4)],
        "percept_noise_basket_m": [round(float(n_tx), 4), round(float(n_ty), 4)],
        "basket_disp_held_m": round(disp_held, 5),
        "basket_disp_final_m": round(disp_release, 5),
        "bread_final_xyz_m": [round(float(v), 4) for v in bc_after],
        "bread_dist_to_basket_center_m": round(float(np.linalg.norm(bc_after[:2] - ik.body_pos("yellow_basket")[:2])), 4),
        "bread_final_z_center_m": round(float(bc_after[2]), 4),
    }
    return res


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def main():
    results = {"meta": {
        "n_trials_per_group_sigma": N_TRIALS, "sigmas_px": SIGMAS, "groups": GROUPS,
        "paired_seeds": f"4000..{4000 + N_TRIALS - 1}",
        "noise_model": "sigma_m = sigma_px*(cz-0.025)/fy; fy=240/tan(fovy/2); 独立高斯加在面包xy与篮子投放xy",
        "initial_perturbation": "bread xy +-0.015m 均匀分布, yaw +-0.4rad 均匀分布",
        "success_rule": "bread 中心距篮心 |dx|,|dy| < 0.5*0.198-0.015=0.084m, 且 z_center < 0.07m; G4 需左臂松开回位后仍满足",
        "G1_baseline": "原导长方体面包(0.1006x0.0614x0.048, yaw139.1deg) + 夹爪短轴对齐 + 开口行程0.04 + 原摩擦(bread1.4/pad2.5) + grasp_z=0.050",
        "G2_round_geo": "2.5D实测轮廓椭球链面包 + 短轴对齐 + 开口0.04 + 原摩擦(bread1.4/pad2.5) + grasp_z=0.050 (只变几何)",
        "G3_round_calib_grasp": f"椭球链面包 + 标定摩擦 mu*={MU_STAR}(pad&bread) + grasp_z={GZ_G3} (夹垫跨过最大截面 z=0.024)",
        "G4_G3_plus_L_rim": "G3 + 左臂跨黄篮左沿(开口0.45, 3.3cm间隙)轻扶",
    }, "geometry": {"bread": b_info, "blue_block": gl.CONTOURS["blue_block"]["info"],
                    "bread_ellipsoid_fit_err": fit["fit_err"], "bread_ellipsoids": fit["ellipsoids"]},
        "friction_calibration": CAL, "trials": [], "summary": []}

    for sigma in SIGMAS:
        for group in GROUPS:
            rows = []
            for seed in range(N_TRIALS):
                r = run_trial(group, sigma, seed)
                rows.append(r)
                results["trials"].append(r)
            k = sum(r["success"] for r in rows)
            lifts = sum(r["lifted"] for r in rows)
            disp_all = [r["basket_disp_final_m"] for r in rows]
            disp_held = [r["basket_disp_held_m"] for r in rows]
            succ_disp = [r["basket_disp_final_m"] for r in rows if r["success"]]
            summ = {"group": group, "sigma_px": sigma, "n": len(rows),
                    "successes": k, "success_rate": round(k / len(rows), 3),
                    "success_rate_wilson95": wilson_ci(k, len(rows)),
                    "lift_rate": round(lifts / len(rows), 3),
                    "basket_disp_mean_m": round(float(np.mean(disp_all)), 5),
                    "basket_disp_std_m": round(float(np.std(disp_all)), 5),
                    "basket_disp_max_m": round(float(np.max(disp_all)), 5),
                    "basket_disp_held_mean_m": round(float(np.mean(disp_held)), 5),
                    "basket_disp_success_mean_m": round(float(np.mean(succ_disp)), 5) if succ_disp else None,
                    "bread_dist_mean_m": round(float(np.mean([r["bread_dist_to_basket_center_m"] for r in rows])), 4)}
            results["summary"].append(summ)
            print(f"[{time.time()-T0:6.1f}s] sigma={sigma:4.1f} {group:22s} succ={k:2d}/{len(rows)} ({k/len(rows)*100:5.1f}%) "
                  f"lift={lifts:2d}/{len(rows)} basket_disp mean={summ['basket_disp_mean_m']*1000:.2f}mm max={summ['basket_disp_max_m']*1000:.2f}mm", flush=True)

    results["wall_time_s"] = round(time.time() - T0, 1)
    json.dump(results, open(os.path.join(OUT, "p1a_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved p1a_results.json, elapsed", results["wall_time_s"], "s")


if __name__ == "__main__":
    main()
