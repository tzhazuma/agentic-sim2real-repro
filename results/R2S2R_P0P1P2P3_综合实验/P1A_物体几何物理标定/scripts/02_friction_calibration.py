# -*- coding: utf-8 -*-
"""摩擦与接触参数标定实验:
A) 桌面滑移标定: 给扁平刚体初速度 v0, 测滑行距离 -> 有效摩擦 mu_eff = v0^2/(2 g d);
   并验证 MuJoCo 默认摩擦组合规则(max)。
B) 夹持滑移标定: 圆润面包(椭球链)固定抓持高度, 以不同加速度横向平移/垂直提升,
   测面包相对夹爪滑移量、是否滑落, 得到临界加速度 a_crit(mu) 与保持率。
输出 data/friction_calibration.json
"""
import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
from ik_controller import DualPiperIK
import geom_lib as gl
from pilot_diag import Gripper8, jaw_phi, reset_free_body, OUT, VIEW, FY

T0 = time.time()
MUS = [0.8, 1.2, 2.0, 2.5]


# ---------------- A. slide calibration ----------------
def slide_trial(mu_table, mu_box, v0=0.5):
    xml = f'''<mujoco><option timestep="0.0005" gravity="0 0 -9.81"><flag contact="enable"/></option>
<worldbody><geom name="floor" type="plane" size="3 3 0.1" friction="{mu_table} 0.05 0.01"/>
<body name="box" pos="0 0 0.015"><freejoint/><geom name="g" type="box" size="0.05 0.05 0.015" friction="{mu_box} 0.05 0.01" mass="0.2"/></body>
</worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    for _ in range(200):  # 先落稳接触
        mujoco.mj_step(m, d)
    d.qvel[:] = 0.0; d.qvel[0] = v0
    x0 = float(d.qpos[0])
    for _ in range(6000):
        mujoco.mj_step(m, d)
        if d.qvel[0] < 0.002:
            break
    dist = float(d.qpos[0]) - x0
    return dist


slide = {"note": "mu_eff = v0^2/(2 g d), MuJoCo 默认摩擦组合规则为逐元素 max(由 table=1.1 与 box=mu 组验证)",
         "v0_mps": 0.5, "same_mu": [], "max_combine_check": []}
for mu in MUS:
    d = slide_trial(mu, mu)
    slide["same_mu"].append({"mu": mu, "slide_dist_m": round(d, 4),
                             "mu_eff_slide": round(0.5 ** 2 / (2 * 9.81 * d), 3),
                             "mu_eff_slide_w_margin": round(0.5 ** 2 / (2 * 9.81 * max(d - 0.003, 1e-4)), 3)})
    print("slide same mu", mu, "dist", round(d, 4), "mu_eff", round(0.25 / (2 * 9.81 * d), 3), flush=True)
for mu in MUS:
    d = slide_trial(1.1, mu)
    slide["max_combine_check"].append({"mu_table": 1.1, "mu_box": mu, "slide_dist_m": round(d, 4),
                                       "mu_eff_slide": round(0.25 / (2 * 9.81 * d), 3),
                                       "max_rule_expected_eff": max(1.1, mu)})
    print("slide table1.1 box", mu, "dist", round(d, 4), "eff", round(0.25 / (2 * 9.81 * d), 3), flush=True)


# ---------------- B. grasp slip calibration ----------------
fit = gl.fit_bread_ellipsoids(N=7)
b_info = gl.CONTOURS["bread"]["info"]
GZ = 0.032  # 标定用稳定抓持高度(夹垫中心≈GZ, 跨过面包最大截面 z=0.024)


def make_mu_xml(mu):
    body = gl.bread_geom_xml("bread", fit, b_info["long_axis_deg_world"], b_info["centroid_m"], mu)
    xml = gl.patch_scene(gl.base_scene_xml("08_put_bread_in_basket.xml"), finger_range=0.04, pad_mu=mu, bread_body_xml=body)
    p = os.path.join(OUT, "data", f"_calib_mu{mu}.xml")
    open(p, "w", encoding="utf-8").write(xml)
    return p


def pad_mid(ik, side="R"):
    g7 = mujoco.mj_name2id(ik.m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_pad7")
    g8 = mujoco.mj_name2id(ik.m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_pad8")
    return 0.5 * (ik.d.geom_xpos[g7] + ik.d.geom_xpos[g8])


def move_profile(ik, side, q_goal, T, substeps=15):
    """关节空间余弦(S-curve)插值: q=(q0+qg)/2 - (q0-qg)/2*cos(pi*s), 记录TCP/夹垫/面包轨迹"""
    dt = float(ik.m.opt.timestep) * substeps
    n = max(4, int(round(T / dt)))
    q0 = np.array([ik.d.qpos[a] for a in ik.qadr[side][:6]])
    qg = np.array(q_goal)
    traces = []
    for k in range(1, n + 1):
        s = k / n
        alpha = 0.5 * (1 - math.cos(math.pi * s))
        qk = q0 + (qg - q0) * alpha
        for i in range(6):
            ik.d.ctrl[ik.aid[side][i]] = qk[i]
        ik.step_ticks(1, substeps)
        traces.append({
            "t": float(ik.d.time),
            "tcp": ik.d.site_xpos[ik.sid[side]].copy(),
            "pad": pad_mid(ik, side),
            "bread": ik.body_pos("bread").copy(),
        })
    return traces


def analyze_trace(traces, axis=0):
    tcp = np.array([r["tcp"] for r in traces]); bread = np.array([r["bread"] for r in traces]); pad = np.array([r["pad"] for r in traces])
    t = np.array([r["t"] for r in traces])
    # 相对位移: bread - pad_mid
    rel = bread - pad
    slip_vec = rel - rel[0]
    slip = np.linalg.norm(slip_vec[:, :3], axis=1)
    # 沿运动轴的相对滑移
    slip_axis = np.abs(slip_vec[:, axis])
    # TCP 加速度(二阶差分, 平滑)
    dt = np.gradient(t)
    v = np.gradient(tcp, t, axis=0)
    a = np.gradient(v, t, axis=0)
    a_mag = np.linalg.norm(a, axis=1)
    return {
        "peak_accel_mps2": float(a_mag[1:-1].max()),
        "peak_accel_axis_mps2": float(np.abs(a[1:-1, axis]).max()),
        "max_slip_m": float(slip.max()),
        "final_slip_m": float(slip[-1]),
        "bread_drop_m": float(bread[-1, 2] - bread[0, 2]),
        "tcp_disp_m": float(np.linalg.norm(tcp[-1] - tcp[0])),
    }


def setup_grasp(ik, mu_xml):
    """固定初始姿态: 下降 GZ 抓面包并合爪稳定(不抬起)"""
    ik.init_home()
    bid = mujoco.mj_name2id(ik.m, mujoco.mjtObj.mjOBJ_BODY, "bread")
    R = ik.d.xmat[bid].reshape(3, 3); v = R[:, 0]
    phi = jaw_phi(math.degrees(math.atan2(v[1], v[0])))
    bp0 = ik.body_pos("bread").copy()
    ik.move_to("R", [bp0[0], bp0[1], 0.21], phi, grip_open=1.0)
    ik.move_to("R", [bp0[0], bp0[1], GZ], phi, grip_open=1.0)
    ik.set_gripper("R", 0.0)
    ik.settle(20)
    return phi


def lateral_trial(mu_xml, T):
    m = mujoco.MjModel.from_xml_path(mu_xml); d = mujoco.MjData(m)
    ik = Gripper8(m, d, 0.04)
    phi = setup_grasp(ik, mu_xml)
    ik.move_to("R", [0.2335, 0.0332, 0.10], phi)  # 慢抬到可精确IK的高度
    ik.settle(12)
    bread0 = ik.body_pos("bread").copy()
    if bread0[2] < 0.06:
        return {"held_before": False, "T_s": T, "peak_accel_mps2": 0.0, "peak_accel_axis_mps2": 0.0,
                "max_slip_m": 0.0, "final_slip_m": 0.0, "bread_drop_m": 0.0, "tcp_disp_m": 0.0,
                "held": False, "direction": "lateral_x", "bread_z_final": float(bread0[2])}
    tcp0 = ik.d.site_xpos[ik.sid["R"]].copy()
    q_goal, pe, ra = ik.solve_ik("R", tcp0 + np.array([0.11, 0.0, 0.0]), phi)
    return run_profile(ik, q_goal, T, "lateral_x", pe, bread0)


def vertical_trial(mu_xml, T):
    m = mujoco.MjModel.from_xml_path(mu_xml); d = mujoco.MjData(m)
    ik = Gripper8(m, d, 0.04)
    phi = setup_grasp(ik, mu_xml)
    bread0 = ik.body_pos("bread").copy()
    tcp0 = ik.d.site_xpos[ik.sid["R"]].copy()
    q_goal, pe, ra = ik.solve_ik("R", tcp0 + np.array([0.0, 0.0, 0.068]), phi)
    return run_profile(ik, q_goal, T, "vertical_z", pe, bread0)


def run_profile(ik, q_goal, T, direction, pe, bread0):
    traces = move_profile(ik, "R", q_goal, T)
    ik.settle(12)
    bread = ik.body_pos("bread"); pad = pad_mid(ik, "R")
    ref = traces[0]["bread"] - traces[0]["pad"]
    rel_end = bread - pad
    an = analyze_trace(traces, axis=0 if direction == "lateral_x" else 2)
    an.update({"held_before": True, "direction": direction, "T_s": T, "tcp_pos_err_ik_m": float(pe),
               "bread_z_final": float(bread[2]),
               "held": bool(bread[2] > 0.06 and np.linalg.norm(rel_end - ref) < 0.02)})
    return an


grasp_calib = {"note": f"圆润椭球链面包, pad 与 bread 的 friction 同时设为 mu(默认 max 组合=mu), 抓持高度GZ={GZ}m; "
                       "lateral: 慢抬到TCP z=0.10后沿+x平移0.11m; vertical: 从抓取位置直接向上抬0.068m",
               "GZ_m": GZ, "delta_lateral_m": 0.11, "delta_vertical_m": 0.068,
               "durations_lateral_s": [0.80, 0.50, 0.35, 0.28, 0.22, 0.18, 0.15, 0.12],
               "durations_vertical_s": [0.80, 0.50, 0.35, 0.28, 0.22, 0.18, 0.15, 0.12],
               "by_mu": {}}
for mu in MUS:
    p = make_mu_xml(mu)
    rows = []
    for T in grasp_calib["durations_lateral_s"]:
        for rep in range(2):
            r = lateral_trial(p, T); r["rep"] = rep; rows.append(r)
    for T in grasp_calib["durations_vertical_s"]:
        for rep in range(2):
            r = vertical_trial(p, T); r["rep"] = rep; rows.append(r)
    lat = [r for r in rows if r["direction"] == "lateral_x"]
    ver = [r for r in rows if r["direction"] == "vertical_z"]
    held_all = [r for r in rows if r["held"]]

    def crit(rs):
        ok = [r for r in rs if r["held"] and r["max_slip_m"] < 0.005]
        return max((r["peak_accel_mps2"] for r in ok), default=0.0)
    a_lat, a_ver = crit(lat), crit(ver)
    summ = {"summary": True, "hold_rate_all": round(len(held_all) / len(rows), 3),
            "hold_rate_lateral": round(len([r for r in lat if r["held"]]) / len(lat), 3),
            "hold_rate_vertical": round(len([r for r in ver if r["held"]]) / len(ver), 3),
            "a_crit_lateral_mps2": round(a_lat, 2), "a_crit_vertical_mps2": round(a_ver, 2)}
    grasp_calib["by_mu"][str(mu)] = rows + [summ]
    print(f"grasp mu={mu}: hold={len(held_all)}/{len(rows)} lat={summ['hold_rate_lateral']} ver={summ['hold_rate_vertical']} "
          f"a_crit_lat={a_lat:.2f} a_crit_vert={a_ver:.2f}", flush=True)
    for r in rows:
        print(f"   {r['direction']:10s} T={r['T_s']:.2f} a_peak={r['peak_accel_mps2']:6.1f} slip={r['max_slip_m']*1000:6.1f}mm held={r['held']}", flush=True)

summ = {mu: [r for r in grasp_calib["by_mu"][str(mu)] if r.get("summary")][0] for mu in MUS}
a_max = max(v["a_crit_lateral_mps2"] for v in summ.values())
cands = [mu for mu, v in summ.items() if v["a_crit_lateral_mps2"] >= 0.85 * a_max and a_max > 0]
mu_opt = min(cands) if cands else 2.0
sel = {"rule": "横向临界加速度最大; 若在最优值85%以内视为持平, 取较小(更保守/更接近橡胶-面包真实摩擦)的mu",
       "a_crit_lateral_by_mu": {str(mu): summ[mu]["a_crit_lateral_mps2"] for mu in MUS},
       "a_crit_vertical_by_mu": {str(mu): summ[mu]["a_crit_vertical_mps2"] for mu in MUS},
       "chosen_mu": mu_opt}
slide["selected_mu"] = mu_opt
out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "slide_calibration": slide,
       "grasp_slip_calibration": grasp_calib, "selection": sel,
       "wall_time_s": round(time.time() - T0, 1)}
json.dump(out, open(os.path.join(OUT, "data", "friction_calibration.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("selected mu:", mu_opt, "elapsed", out["wall_time_s"], "s")
