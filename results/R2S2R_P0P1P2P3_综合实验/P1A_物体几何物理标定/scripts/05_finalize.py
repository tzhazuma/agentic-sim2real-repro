# -*- coding: utf-8 -*-
"""汇总校验: 验证改进 XML 可独立加载/稳定, 补充诊断信息到 p1a_results.json。"""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
import geom_lib as gl

OUT = gl.OUT
res_path = os.path.join(OUT, "p1a_results.json")
R = json.load(open(res_path, encoding="utf-8"))

# ---- scene validation ----
scenes = {}
for fn in ["08_put_bread_in_basket_improved.xml", "05_put_block_in_bag_improved.xml"]:
    p = os.path.join(OUT, fn)
    m = mujoco.MjModel.from_xml_path(p)
    d = mujoco.MjData(m)
    body = "bread" if "bread" in fn else "blue_block"
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    # 双臂摆到实验用 Q_HOME 并固定(否则默认 qpos=0/ctrl=0 会使机械臂乱动撞击物体)
    from ik_controller import Q_HOME
    for side, pref in [("L", "L_"), ("R", "R_")]:
        for i in range(1, 7):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}joint{i}")
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pref}act{i}")
            d.qpos[m.jnt_qposadr[jid]] = Q_HOME[side][i - 1]
            d.ctrl[aid] = Q_HOME[side][i - 1]
        d.ctrl[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pref}act7")] = 0.04
        d.ctrl[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pref}act8")] = -0.04
    mujoco.mj_forward(m, d)
    for _ in range(150):
        mujoco.mj_step(m, d)
    p0 = d.xpos[bid].copy()
    for _ in range(300):
        mujoco.mj_step(m, d)
    p1 = d.xpos[bid].copy()
    info = {
        "path": p, "load_ok": True,
        "meshdir": [l for l in open(p, encoding="utf-8").read().splitlines() if "meshdir" in l][0].strip(),
        "body": body, "body_ngeom": int(m.body_geomnum[bid]),
        "geom_types": sorted(set(str(m.geom_type[i]) for i in range(m.ngeom) if m.geom_bodyid[i] == bid)),
        "settle_drift_m": round(float(np.linalg.norm(p1 - p0)), 6),
        "pad_friction": float(m.geom_friction[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_pad7")][0]),
        "finger_joint_range": [float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "L_joint7")][1])],
    }
    scenes[fn] = info

# ---- diagnostic measurements (from separate runs, reproducible with scripts/pilot_diag.py-style setup) ----
diag = {
    "R_drop_reach_error": {
        "note": "目标为篮心 (0.0137,-0.0193, z=0.145); 右臂竖直夹爪 IK 在低位无法精确到达篮心 -> 实际释放点整体偏左(朝左臂)",
        "G3_actual_TCP_m": [-0.0261, -0.0103, 0.1534],
        "G3_actual_bread_center_m": [-0.0320, -0.0081, 0.1441],
        "G3_release_bias_xy_m": [-0.0457, 0.0112],
        "G3_IK_pos_err_m": 0.0417,
        "G4_actual_TCP_m": [-0.0258, -0.0097, 0.1610],
        "G4_actual_bread_center_m": [-0.0282, -0.0068, 0.1546],
        "G4_release_bias_xy_m": [-0.0419, 0.0125],
        "G4_IK_pos_err_m": 0.0437,
    },
    "G4_left_rim_geometry": {
        "basket_center_xy_m": [0.0137, -0.0193],
        "basket_inner_left_wall_x_m": -0.0803,
        "L_pad7_center_m": [-0.1031, -0.0191, 0.0570],
        "L_pad8_center_m": [-0.0711, -0.0191, 0.0562],
        "inner_pad_protrusion_into_basket_m": 0.0112,
        "note": "左臂跨骑篮沿(开口0.45≈3.3cm)时内侧夹垫伸入篮内约1.1cm; 与右臂释放点偏左~4.3cm叠加, 面包在G4中易被内侧夹垫/夹爪带出",
    },
    "G4_failure_pattern": {
        "sigma0_failures": 7, "sigma0_all_lifted": True,
        "sigma0_failure_final_bread_xy_m": [[-0.2359, -0.4144], [-0.2914, -0.9192], [0.0026, 0.1665], [0.0103, -0.2053],
                                            [-0.0154, 0.1631], [-0.2701, -0.7358], [0.0040, -0.2145]],
        "sigma0_failure_dist_range_m": [0.168, 0.950],
        "note": "G4在σ=0的7次失败均为抓取/提起成功但终态面包落在篮外(0.17~0.95m), 篮位移<0.3mm; 说明是左臂扶沿改变了释放/回弹过程, 而非抓取失败",
    },
}
R["scene_files"] = scenes
R["diagnostics"] = diag
R["renders"] = sorted([f for f in os.listdir(os.path.join(OUT, "renders")) if f.lower().endswith((".png", ".jpg"))])
R["outputs"] = {
    "results_json": res_path,
    "report": os.path.join(OUT, "P1A实验报告.md"),
    "scripts_dir": os.path.join(OUT, "scripts"),
    "improved_xmls": [os.path.join(OUT, "08_put_bread_in_basket_improved.xml"),
                      os.path.join(OUT, "05_put_block_in_bag_improved.xml")],
    "data_dir": os.path.join(OUT, "data"),
}
json.dump(R, open(res_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("validated scenes:", json.dumps(scenes, ensure_ascii=False, indent=1))
print("renders:", R["renders"])
print("finalize done, updated", res_path)
