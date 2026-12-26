# -*- coding: utf-8 -*-
"""Core task definitions, geometry decoding and MuJoCo execution for P1D."""
import os, sys, json, re, math, time, copy
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from ik_controller import DualPiperIK, Q_HOME

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1D_紧凑DSL分层规划"
SCENES_DIR = os.path.join(ROOT, "scenes")
ORIG_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
MESH_DIR = os.path.join(ORIG_DIR, "meshes")
BASE_XML = os.path.join(ORIG_DIR, "07_put_block_inside_basket.xml")
TASK_JSON = os.path.join(ROOT, "tasks.json")

SIZES = {
    "yellow_block": (0.0466, 0.0560, 0.0514),
    "orange_block": (0.0596, 0.0572, 0.0550),
    "white_basket": (0.3304, 0.3896, 0.1000),
}
BASKET_INNER_MARGIN = 0.015
TABLE_DROP_Z = 0.085
BASKET_DROP_Z = 0.160

# category, instruction, goals. jitter is drawn per task (yellow x in [-0.235,-0.19], orange x in [0.30,0.34]).
TASK_SPECS = [
    # ---------------- simple (8) ----------------
    dict(id="S01", category="simple", instruction="把黄色积木放进白色篮子。",
         goals=[dict(object="yellow_block", kind="inside", container="white_basket")]),
    dict(id="S02", category="simple", instruction="把橙色积木放进白色篮子。",
         goals=[dict(object="orange_block", kind="inside", container="white_basket")]),
    dict(id="S03", category="simple", instruction="把黄色积木移到桌面左前方的空位（目标 x=-0.17 m，y=-0.10 m）。",
         goals=[dict(object="yellow_block", kind="absolute", xy_m=[-0.17, -0.10])]),
    dict(id="S04", category="simple", instruction="把橙色积木移到桌面右前方的空位（目标 x=0.31 m，y=-0.10 m）。",
         goals=[dict(object="orange_block", kind="absolute", xy_m=[0.31, -0.10])]),
    dict(id="S05", category="simple", instruction="把黄色积木拿起并放进白色篮子内。",
         goals=[dict(object="yellow_block", kind="inside", container="white_basket")]),
    dict(id="S06", category="simple", instruction="把橙色积木拿起并放进白色篮子内。",
         goals=[dict(object="orange_block", kind="inside", container="white_basket")]),
    dict(id="S07", category="simple", instruction="把黄色积木移到桌面左侧中部的空位（目标 x=-0.15 m，y=0.08 m）。",
         goals=[dict(object="yellow_block", kind="absolute", xy_m=[-0.15, 0.08])]),
    dict(id="S08", category="simple", instruction="把橙色积木移到桌面右侧中部的空位（目标 x=0.32 m，y=0.09 m）。",
         goals=[dict(object="orange_block", kind="absolute", xy_m=[0.32, 0.09])]),

    # ---------------- medium, ordered two-object (8) ----------------
    dict(id="M01", category="medium", instruction="先把黄色积木放进白色篮子，再把橙色积木放进白色篮子。",
         goals=[dict(object="yellow_block", kind="inside", container="white_basket"),
                dict(object="orange_block", kind="inside", container="white_basket")]),
    dict(id="M02", category="medium", instruction="先把橙色积木放进白色篮子，再把黄色积木放进白色篮子。",
         goals=[dict(object="orange_block", kind="inside", container="white_basket"),
                dict(object="yellow_block", kind="inside", container="white_basket")]),
    dict(id="M03", category="medium", instruction="先把黄色积木放进白色篮子，再把橙色积木移到桌面右前方空位（x=0.32 m，y=-0.05 m）。",
         goals=[dict(object="yellow_block", kind="inside", container="white_basket"),
                dict(object="orange_block", kind="absolute", xy_m=[0.32, -0.05])]),
    dict(id="M04", category="medium", instruction="先把橙色积木放进白色篮子，再把黄色积木移到桌面左前方空位（x=-0.17 m，y=-0.08 m）。",
         goals=[dict(object="orange_block", kind="inside", container="white_basket"),
                dict(object="yellow_block", kind="absolute", xy_m=[-0.17, -0.08])]),
    dict(id="M05", category="medium", instruction="先把黄色积木移到桌面左侧中部空位（x=-0.16 m，y=0.08 m），再把橙色积木放进白色篮子。",
         goals=[dict(object="yellow_block", kind="absolute", xy_m=[-0.16, 0.08]),
                dict(object="orange_block", kind="inside", container="white_basket")]),
    dict(id="M06", category="medium", instruction="先把橙色积木移到桌面右侧中部空位（x=0.31 m，y=0.07 m），再把黄色积木放进白色篮子。",
         goals=[dict(object="orange_block", kind="absolute", xy_m=[0.31, 0.07]),
                dict(object="yellow_block", kind="inside", container="white_basket")]),
    dict(id="M07", category="medium", instruction="先把黄色积木放进白色篮子，再把橙色积木移到桌面右前方空位（x=0.30 m，y=-0.12 m）。",
         goals=[dict(object="yellow_block", kind="inside", container="white_basket"),
                dict(object="orange_block", kind="absolute", xy_m=[0.30, -0.12])]),
    dict(id="M08", category="medium", instruction="先把橙色积木放进白色篮子，再把黄色积木移到桌面左前方空位（x=-0.18 m，y=-0.12 m）。",
         goals=[dict(object="orange_block", kind="inside", container="white_basket"),
                dict(object="yellow_block", kind="absolute", xy_m=[-0.18, -0.12])]),

    # ---------------- spatial / relative (12) ----------------
    dict(id="R01", category="relative", instruction="把黄色积木放到白色篮子左侧外 5 cm 处的桌面上（积木与篮子外壁留 5 cm 间隙，不要碰篮）。",
         goals=[dict(object="yellow_block", kind="relative", ref="white_basket", dir="left", off_cm=5)]),
    dict(id="R02", category="relative", instruction="把黄色积木放到白色篮子左侧外 8 cm 处的桌面上（积木与篮子外壁留 8 cm 间隙）。",
         goals=[dict(object="yellow_block", kind="relative", ref="white_basket", dir="left", off_cm=8)]),
    dict(id="R03", category="relative", instruction="把橙色积木放到白色篮子右侧外 5 cm 处的桌面上（积木与篮子外壁留 5 cm 间隙，不要碰篮）。",
         goals=[dict(object="orange_block", kind="relative", ref="white_basket", dir="right", off_cm=5)]),
    dict(id="R04", category="relative", instruction="把橙色积木放到白色篮子右侧外 8 cm 处的桌面上（积木与篮子外壁留 8 cm 间隙）。",
         goals=[dict(object="orange_block", kind="relative", ref="white_basket", dir="right", off_cm=8)]),
    dict(id="R05", category="relative", instruction="把黄色积木放到白色篮子左侧外 4 cm 处的桌面上（积木与篮子外壁留 4 cm 间隙）。",
         goals=[dict(object="yellow_block", kind="relative", ref="white_basket", dir="left", off_cm=4)]),
    dict(id="R06", category="relative", instruction="把橙色积木放到白色篮子右侧外 4 cm 处的桌面上（积木与篮子外壁留 4 cm 间隙）。",
         goals=[dict(object="orange_block", kind="relative", ref="white_basket", dir="right", off_cm=4)]),
    dict(id="R07", category="relative", instruction="把黄色积木放到它初始位置正前方 5 cm 处的桌面上（前方指 y 减小方向，积木最近面与初始位置留 5 cm 间隙）。",
         goals=[dict(object="yellow_block", kind="relative", ref="yellow_block", dir="front", off_cm=5)]),
    dict(id="R08", category="relative", instruction="把黄色积木放到它初始位置正后方 5 cm 处的桌面上（后方指 y 增大方向，积木最近面与初始位置留 5 cm 间隙）。",
         goals=[dict(object="yellow_block", kind="relative", ref="yellow_block", dir="back", off_cm=5)]),
    dict(id="R09", category="relative", instruction="把橙色积木放到它初始位置正前方 6 cm 处的桌面上（前方指 y 减小方向，积木最近面与初始位置留 6 cm 间隙）。",
         goals=[dict(object="orange_block", kind="relative", ref="orange_block", dir="front", off_cm=6)]),
    dict(id="R10", category="relative", instruction="把橙色积木放到它初始位置正后方 6 cm 处的桌面上（后方指 y 增大方向，积木最近面与初始位置留 6 cm 间隙）。",
         goals=[dict(object="orange_block", kind="relative", ref="orange_block", dir="back", off_cm=6)]),
    dict(id="R11", category="relative", instruction="先把黄色积木放到白色篮子左侧外 6 cm 处，再把橙色积木放到白色篮子右侧外 8 cm 处。",
         goals=[dict(object="yellow_block", kind="relative", ref="white_basket", dir="left", off_cm=6),
                dict(object="orange_block", kind="relative", ref="white_basket", dir="right", off_cm=8)]),
    dict(id="R12", category="relative", instruction="先把黄色积木放进白色篮子，再把橙色积木放到白色篮子右侧外 6 cm 处。",
         goals=[dict(object="yellow_block", kind="inside", container="white_basket"),
                dict(object="orange_block", kind="relative", ref="white_basket", dir="right", off_cm=6)]),
]


def _rewrite_scene(base_text, y_xy, o_xy):
    def repl_mesh(t):
        t = re.sub(r'<compiler([^>]*?)meshdir="[^"]*"',
                   f'<compiler\\1meshdir="{MESH_DIR.replace(chr(92), "/")}"', t, count=1)
        t = t.replace('file="../meshes/', 'file="')
        return t
    txt = repl_mesh(base_text)
    txt = re.sub(r'(<body name="yellow_block" pos=")[^"]+(")',
                 lambda m: f"{m.group(1)}{y_xy[0]:.4f} {y_xy[1]:.4f} 0.0257{m.group(2)}", txt, count=1)
    txt = re.sub(r'(<body name="orange_block" pos=")[^"]+(")',
                 lambda m: f"{m.group(1)}{o_xy[0]:.4f} {o_xy[1]:.4f} 0.0275{m.group(2)}", txt, count=1)
    return txt


def build_tasks(rebuild=False):
    os.makedirs(SCENES_DIR, exist_ok=True)
    if os.path.exists(TASK_JSON) and not rebuild:
        return json.load(open(TASK_JSON, encoding="utf-8"))
    base_text = open(BASE_XML, encoding="utf-8").read()
    tasks = []
    for i, spec in enumerate(TASK_SPECS):
        rng = np.random.default_rng(20261226 + i * 17)
        y_xy = [float(-0.2066 + rng.uniform(-0.028, 0.016)),
                float(0.0152 + rng.uniform(-0.045, 0.040))]
        o_xy = [float(0.3157 + rng.uniform(-0.002, 0.030)),
                float(-0.0111 + rng.uniform(-0.035, 0.035))]
        scene_path = os.path.join(SCENES_DIR, f"{spec['id']}.xml")
        open(scene_path, "w", encoding="utf-8").write(_rewrite_scene(base_text, y_xy, o_xy))
        t = copy.deepcopy(spec)
        t["scene_path"] = scene_path
        t["initial_pos"] = {
            "yellow_block": [y_xy[0], y_xy[1], 0.0257],
            "orange_block": [o_xy[0], o_xy[1], 0.0275],
            "white_basket": [0.0708, 0.0104, 0.0],
        }
        t["ordered"] = len(t["goals"]) > 1
        tasks.append(t)
    json.dump(tasks, open(TASK_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return tasks


def get_task(tid, rebuild=False):
    for t in build_tasks(rebuild):
        if t["id"] == tid:
            return t
    raise KeyError(tid)


def load_env(task):
    m = mujoco.MjModel.from_xml_path(task["scene_path"])
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    d.time = 0.0
    return m, d, ik


def _in_basket(p, bc, margin=BASKET_INNER_MARGIN):
    sx, sy, h = SIZES["white_basket"]
    return bool(abs(p[0] - bc[0]) < sx / 2 - margin and
                abs(p[1] - bc[1]) < sy / 2 - margin and
                -0.005 < p[2] < h + 0.005)


def compute_target(ik, arm, obj, target, initial_pos):
    """Rule-engine geometry decoder. Returns target xy, drop_z, extra check info."""
    osx, osy, _ = SIZES[obj]
    typ = target["type"]
    if typ == "container":
        cont = target.get("container", "white_basket")
        bc = ik.body_pos(cont)
        # arm-compatible safe drop slot: avoids big basket walls and keeps two blocks apart
        dx = -0.05 if arm == "L" else 0.05
        return dict(xy=[float(bc[0] + dx), float(bc[1])], drop_z=BASKET_DROP_Z,
                    target_type="inside", container=cont,
                    target_pose_used=[float(bc[0]), float(bc[1])])
    if typ == "relative":
        ref = target["ref"]
        dirn = target["dir"]
        off = float(target["off_cm"]) / 100.0
        if ref == obj:
            refp = initial_pos[ref]
        else:
            refp = ik.body_pos(ref)
        rsx, rsy, _ = SIZES[ref]
        if dirn == "left":
            tx = refp[0] - rsx / 2 - osx / 2 - off
            ty = refp[1]
        elif dirn == "right":
            tx = refp[0] + rsx / 2 + osx / 2 + off
            ty = refp[1]
        elif dirn == "front":
            tx = refp[0]
            ty = refp[1] - rsy / 2 - osy / 2 - off
        elif dirn == "back":
            tx = refp[0]
            ty = refp[1] + rsy / 2 + osy / 2 + off
        else:
            raise ValueError(f"unknown dir {dirn}")
        return dict(xy=[float(tx), float(ty)], drop_z=TABLE_DROP_Z,
                    target_type="relative", ref=ref, dir=dirn, off_cm=off * 100.0,
                    ref_initial=list(map(float, refp[:2])))
    if typ == "absolute":
        xy = target["xy_m"]
        return dict(xy=[float(xy[0]), float(xy[1])], drop_z=TABLE_DROP_Z, target_type="absolute")
    raise ValueError(f"unknown target type {typ}")


def pick_and_place_sim(ik, arm, obj, tx, ty, drop_z, grasp_z=0.05, hover_z=0.20, jaw=0.0):
    op = ik.body_pos(obj)
    px, py = float(op[0]), float(op[1])
    trace = {}
    _, trace["hover_err_m"] = ik.move_to(arm, [px, py, hover_z], jaw, grip_open=1.0)
    _, trace["grasp_err_m"] = ik.move_to(arm, [px, py, grasp_z], jaw, grip_open=1.0)
    ik.set_gripper(arm, 0.0)
    ik.settle(18)
    _, trace["lift_err_m"] = ik.move_to(arm, [px, py, 0.21], jaw)
    _, trace["move_err_m"] = ik.move_to(arm, [tx, ty, 0.21], jaw)
    _, trace["drop_err_m"] = ik.move_to(arm, [tx, ty, drop_z], jaw)
    held = ik.body_pos(obj).copy()
    ik.set_gripper(arm, 1.0)
    ik.settle(15)
    ik.move_to(arm, [tx, ty, 0.22], jaw)
    ik.hold_home(arm)
    ik.settle(15)
    return {"pick_xy": [px, py], "held_xyz": [float(v) for v in held],
            "errors_m": {k: round(float(v), 4) for k, v in trace.items()}}


def goal_check(ik, task, goal, initial_pos):
    obj = goal["object"]
    p = ik.body_pos(obj)
    kind = goal["kind"]
    if kind == "inside":
        cont = goal.get("container", "white_basket")
        bc = ik.body_pos(cont)
        ok = _in_basket(p, bc)
        return {"goal": goal, "achieved": bool(ok), "final_xyz_m": [round(float(v), 4) for v in p],
                "basket_xy_m": [round(float(v), 4) for v in bc[:2]],
                "detail": f"block_xy=({p[0]:.3f},{p[1]:.3f}) rel_basket=({p[0]-bc[0]:.3f},{p[1]-bc[1]:.3f}) z={p[2]:.3f}"}
    if kind == "absolute":
        tx, ty = goal["xy_m"]
        err = math.hypot(p[0] - tx, p[1] - ty)
        ok = err < 0.03
        return {"goal": goal, "achieved": bool(ok), "final_xyz_m": [round(float(v), 4) for v in p],
                "target_xy_m": [tx, ty], "error_cm": round(err * 100, 2)}
    if kind == "relative":
        ref = goal["ref"]
        dirn = goal["dir"]
        off = float(goal["off_cm"]) / 100.0
        osx, osy, _ = SIZES[obj]
        rsx, rsy, _ = SIZES[ref]
        if ref == obj:
            refp = initial_pos[ref]
        else:
            refp = ik.body_pos(ref)
        if dirn == "left":
            tx = refp[0] - rsx / 2 - osx / 2 - off; ty = refp[1]
        elif dirn == "right":
            tx = refp[0] + rsx / 2 + osx / 2 + off; ty = refp[1]
        elif dirn == "front":
            tx = refp[0]; ty = refp[1] - rsy / 2 - osy / 2 - off
        else:
            tx = refp[0]; ty = refp[1] + rsy / 2 + osy / 2 + off
        err = math.hypot(p[0] - tx, p[1] - ty)
        ref_shift = 0.0
        check_ref_move = (ref != obj)
        if ref == "white_basket" and check_ref_move:
            b0 = initial_pos["white_basket"]
            ref_shift = math.hypot(refp[0] - b0[0], refp[1] - b0[1])
        ok = (err < 0.03) and (not (ref == "white_basket") or ref_shift < 0.005)
        return {"goal": goal, "achieved": bool(ok), "final_xyz_m": [round(float(v), 4) for v in p],
                "target_xy_m": [round(float(tx), 4), round(float(ty), 4)],
                "error_cm": round(err * 100, 2), "ref_shift_cm": round(ref_shift * 100, 2)}
    raise ValueError(kind)


def evaluate_task_state(ik, task, initial_pos):
    checks = [goal_check(ik, task, g, initial_pos) for g in task["goals"]]
    return checks, all(c["achieved"] for c in checks)


def execute_semantic_steps(task, steps):
    """Execute normalized semantic steps through IK. steps parsed A/B."""
    m, d, ik = load_env(task)
    initial_pos = {k: list(map(float, ik.body_pos(k))) for k in SIZES}
    t0 = time.time()
    t_sim0 = float(d.time)
    exec_log = []
    error = None
    try:
        for i, st in enumerate(steps):
            arm = st["arm"]; obj = st["object"]; target = st["target"]
            geo = compute_target(ik, arm, obj, target, initial_pos)
            swing = pick_and_place_sim(ik, arm, obj, geo["xy"][0], geo["xy"][1],
                                       geo["drop_z"], jaw=float(st.get("jaw", 0.0) or 0.0))
            p = ik.body_pos(obj)
            exec_log.append({"step": i + 1, "arm": arm, "object": obj, "target": target,
                             "decoded_xy_m": [round(geo["xy"][0], 4), round(geo["xy"][1], 4)],
                             "drop_z": geo["drop_z"],
                             "final_obj_xyz_m": [round(float(v), 4) for v in p],
                             "ik": swing})
        ik.settle(10)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    wall = time.time() - t0
    sim_s = float(d.time) - t_sim0
    checks, goals_ok = evaluate_task_state(ik, task, initial_pos)
    executed_objs = [st["object"] for st in steps]
    expected_objs = [g["object"] for g in task["goals"]]
    order_ok = (executed_objs == expected_objs)
    return {"execution_type": "ik_semantic", "exec_log": exec_log, "exec_error": error,
            "goal_checks": checks, "goals_ok": goals_ok, "executed_objects": executed_objs,
            "expected_objects": expected_objs, "order_ok": bool(order_ok),
            "exec_wall_s": round(wall, 3), "exec_sim_s": round(sim_s, 3),
            "success": bool(goals_ok and order_ok and error is None)}


def execute_joint_waypoints(task, waypoints):
    """Execute direct 14-dim joint waypoints (C group). Each waypoint: dict(q_deg[14], ticks)."""
    m, d, ik = load_env(task)
    initial_pos = {k: list(map(float, ik.body_pos(k))) for k in SIZES}
    qlow = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")][0] for i in range(1, 7)])
    qhigh = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")][1] for i in range(1, 7)])
    t0 = time.time(); t_sim0 = float(d.time)
    cur_q = {"L": np.array([d.qpos[a] for a in ik.qadr["L"][:6]]),
             "R": np.array([d.qpos[a] for a in ik.qadr["R"][:6]])}
    cur_g = {"L": 1.0, "R": 1.0}
    log = []
    error = None
    try:
        for wi, wp in enumerate(waypoints[:4]):
            vals = wp["q_deg"]; ticks = int(max(20, min(120, wp.get("ticks", 80))))
            tgt_q = {}
            for si, side in enumerate(("L", "R")):
                deg = np.array(vals[si * 7: si * 7 + 6], dtype=float)
                tgt_q[side] = np.clip(np.deg2rad(deg), qlow, qhigh)
            tgt_g = {"L": float(np.clip(vals[6], 0.0, 1.0)), "R": float(np.clip(vals[13], 0.0, 1.0))}
            start_q = {s: cur_q[s].copy() for s in ("L", "R")}
            start_g = dict(cur_g)
            for k in range(1, ticks + 1):
                a = k / ticks
                for side in ("L", "R"):
                    qk = start_q[side] * (1 - a) + tgt_q[side] * a
                    for j in range(6):
                        d.ctrl[ik.aid[side][j]] = qk[j]
                    ik.set_gripper(side, start_g[side] * (1 - a) + tgt_g[side] * a)
                ik.step_ticks(1, 15)
            cur_q = {s: tgt_q[s].copy() for s in ("L", "R")}
            cur_g = tgt_g
            log.append({"waypoint": wi + 1, "ticks": ticks, "target_q_deg": [round(float(np.rad2deg(v)), 2) for v in tgt_q["L"]] +
                        [round(tgt_g["L"], 2)] +
                        [round(float(np.rad2deg(v)), 2) for v in tgt_q["R"]] + [round(tgt_g["R"], 2)]})
        ik.settle(15)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    wall = time.time() - t0; sim_s = float(d.time) - t_sim0
    checks, goals_ok = evaluate_task_state(ik, task, initial_pos)
    return {"execution_type": "direct_joints", "waypoint_log": log, "exec_error": error,
            "goal_checks": checks, "goals_ok": goals_ok,
            "executed_objects": None, "expected_objects": [g["object"] for g in task["goals"]],
            "order_ok": None, "exec_wall_s": round(wall, 3), "exec_sim_s": round(sim_s, 3),
            "success": bool(goals_ok and error is None)}
