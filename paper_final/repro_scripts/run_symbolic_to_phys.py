# -*- coding: utf-8 -*-
"""Closed-loop MuJoCo execution of symbolic plans (SFT0 vs rule post-processor vs GT oracle).

Controller servoing uses live simulator state (perfect-state perception assumption);
physical success is scored OFFLINE against ground-truth DSL goals only after execution.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, re, json, math, time, random, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\r2s2r-studio\backend")
import dsl_parser as P
from app.twin_core.local_policy_env import rot_from_yaw_deg, rot_err, get_ready_q, Q_HOME_R, GRIP_MAX
from app.rsi_sim_engine import _encode_mlp  # ensure package import path valid

SRC_XML = Path(r"C:\Users\tzh03\Downloads\r2s2r-studio\backend\app\data\twin_assets\scene.xml")
WORK_DIR = Path(r"D:\sym2phys_eval")
WORK_DIR.mkdir(parents=True, exist_ok=True)
XML_EVAL = WORK_DIR / "scene_symbolic_6obj.xml"

OBJ_RGBA = {
    "yellow_block": "0.92 0.72 0.10 1",
    "orange_block": "0.92 0.38 0.08 1",
    "blue_block": "0.20 0.45 0.90 1",
    "red_block": "0.85 0.15 0.15 1",
    "bread": "0.78 0.55 0.28 1",
    "blue_box": "0.30 0.55 0.85 1",
}
CONT_RGBA = {
    "white_basket": "0.92 0.92 0.92 0.35",
    "yellow_basket": "0.95 0.80 0.15 0.35",
    "white_bag": "0.85 0.88 0.95 0.35",
    "orange_box": "0.95 0.45 0.10 0.35",
}

PAD_H = 0.004  # 4 mm low floor pad (non-overlapping visual rim markers have collisions disabled)


def build_eval_xml():
    txt = SRC_XML.read_text(encoding="utf-8")
    abs_mesh = (SRC_XML.parent / "meshes").as_posix()
    txt = txt.replace('meshdir="meshes"', f'meshdir="{abs_mesh}"')
    # remove stock blocks and white_basket body (we add 6 objects + 4 static pads cleanly)
    for nm in ("white_basket", "yellow_block", "orange_block"):
        txt, n = re.subn(r'\s*<body name="%s"[^>]*>.*?</body>' % nm, "", txt, count=1, flags=re.S)
        assert n == 1, nm
    parts = []
    for name, rgba in CONT_RGBA.items():
        sx, sy, wh = P.SIZES_CM[name]
        hx, hy = sx / 200.0, sy / 200.0
        cx, cy = P.CONTAINER_POS_CM[name][0] / 100.0, P.CONTAINER_POS_CM[name][1] / 100.0
        # physical thin floor pad + non-colliding visual rim boxes
        b = [f'<body name="{name}" pos="{cx:.4f} {cy:.4f} 0">',
             f'<geom name="{name}_floor" type="box" size="{hx:.4f} {hy:.4f} {PAD_H/2:.4f}" pos="0 0 {PAD_H/2:.4f}" rgba="{rgba}"/>']
        t = 0.004
        b.append(f'<geom type="box" size="{hx:.4f} {t:.4f} {wh/2:.4f}" pos="0 {-hy:.4f} {wh/2:.4f}" rgba="{rgba}" contype="0" conaffinity="0"/>')
        b.append(f'<geom type="box" size="{hx:.4f} {t:.4f} {wh/2:.4f}" pos="0 {hy:.4f} {wh/2:.4f}" rgba="{rgba}" contype="0" conaffinity="0"/>')
        b.append(f'<geom type="box" size="{t:.4f} {hy:.4f} {wh/2:.4f}" pos="{-hx:.4f} 0 {wh/2:.4f}" rgba="{rgba}" contype="0" conaffinity="0"/>')
        b.append(f'<geom type="box" size="{t:.4f} {hy:.4f} {wh/2:.4f}" pos="{hx:.4f} 0 {wh/2:.4f}" rgba="{rgba}" contype="0" conaffinity="0"/>')
        b.append("</body>")
        parts.append("\n".join(b))
    for name, rgba in OBJ_RGBA.items():
        sx, sy = P.SIZES_CM[name][:2]
        hx, hy, hz = sx / 200.0, sy / 200.0, 0.026
        mass = 0.06
        ixx = mass / 12.0 * ((2 * hy) ** 2 + (2 * hz) ** 2)
        iyy = mass / 12.0 * ((2 * hx) ** 2 + (2 * hz) ** 2)
        izz = mass / 12.0 * ((2 * hx) ** 2 + (2 * hy) ** 2)
        parts.append(
            f'<body name="{name}" pos="0 0 {hz:.4f}"><freejoint/>'
            f'<inertial pos="0 0 0" mass="{mass}" diaginertia="{ixx:.8f} {iyy:.8f} {izz:.8f}"/>'
            f'<geom name="{name}_g" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba}" friction="1.5 0.05 0.01"/></body>'
        )
    inject = "\n    ".join(parts) + "\n    "
    txt, n = re.subn(r"(\s*<camera name=\"topcam\")", lambda m: "\n    " + inject + m.group(1), txt, count=1)
    if n != 1:
        # fallback insert before </worldbody>
        txt = txt.replace("</worldbody>", inject + "</worldbody>", 1)
    XML_EVAL.write_text(txt, encoding="utf-8")
    return str(XML_EVAL)


MODEL = None

def get_m():
    global MODEL
    if MODEL is None:
        MODEL = mujoco.MjModel.from_xml_path(str(XML_EVAL))
    return MODEL


class DualIKSim:
    def __init__(self):
        m = get_m()
        self.m = m
        self.d = mujoco.MjData(m)
        self.scr = mujoco.MjData(m)
        self.q_ready, _, _ = get_ready_q(str(SRC_XML))
        self.qL = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")] for i in range(1, 7)]
        self.qR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"R_joint{i}")] for i in range(1, 7)]
        self.dL = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")] for i in range(1, 7)]
        self.dR = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"R_joint{i}")] for i in range(1, 7)]
        self.qlo = {s: np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_joint{i}")][0] for i in range(1, 7)]) for s in ("L", "R")}
        self.qhi = {s: np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_joint{i}")][1] for i in range(1, 7)]) for s in ("L", "R")}
        self.a = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_act{i}") for i in range(1, 9)] for s in ("L", "R")}
        self.s7 = {s: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_joint7")] for s in ("L", "R")}
        self.tcp = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_tcp") for s in ("L", "R")}
        self.bodies = {b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in OBJ_RGBA}
        self.obj_qadr = {b: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, b + "_free") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, b + "_free") >= 0 else 0] for b in ()}
        self.free_q = {}
        self.free_d = {}
        for b in OBJ_RGBA:
            bid = self.bodies[b]
            jid = m.body_jntadr[bid]
            self.free_q[b] = int(m.jnt_qposadr[jid])
            self.free_d[b] = int(m.jnt_dofadr[jid])
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.park_home = {s: (np.array(self.q_ready) if s == "L" else np.array(Q_HOME_R)) for s in ("L", "R")}
        self.grip_cur = {"L": 1.0, "R": 1.0}

    def reset_scene(self, objects_cm, seed=0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        # park both arms at home with open grippers
        for s in ("L", "R"):
            qa = self.qL if s == "L" else self.qR
            da = self.dL if s == "L" else self.dR
            home = self.park_home[s]
            d.qpos[qa] = home
            d.ctrl[self.a[s][:6]] = home
            d.qpos[self.s7[s]] = GRIP_MAX
            d.qpos[self.s7[s] + 1] = -GRIP_MAX
            d.ctrl[self.a[s][6]] = GRIP_MAX
            d.ctrl[self.a[s][7]] = -GRIP_MAX
        rng = np.random.default_rng(seed)
        for b in OBJ_RGBA:
            q = self.free_q[b]
            dq = self.free_d[b]
            # park unspawned objects far below table (invisible, disabled below surface) so collisions never interfere
            if b not in objects_cm:
                d.qpos[q:q+3] = [0.0, 0.0, -2.0]
                d.qpos[q+3:q+7] = [1.0, 0.0, 0.0, 0.0]
                d.qvel[dq:dq+6] = 0.0
                continue
            x_cm, y_cm = objects_cm[b]
            x_m, y_m = x_cm / 100.0, y_cm / 100.0
            # compute spawn z: on top of pad if within pad footprint else on table
            z0 = 0.026 + 0.001
            for c in P.CONTAINERS:
                cx, cy = P.CONTAINER_POS_CM[c]
                sx, sy = P.SIZES_CM[c][:2]
                if abs(x_m * 100 - cx) < sx / 2.0 and abs(y_m * 100 - cy) < sy / 2.0:
                    z0 = max(z0, PAD_H + 0.027)
            d.qpos[q:q+3] = [x_m, y_m, z0]
            d.qpos[q+3:q+7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[dq:dq+6] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(40):
            mujoco.mj_step(m, d)
        for s in ("L", "R"):
            d.ctrl[self.a[s][:6]] = d.qpos[self.qL if s == "L" else self.qR]

    def _ik_goal(self, side, target_xyz, yaw_deg=0.0, w_rot=0.05, iters=35):
        m = self.m
        scr = self.scr
        qa = self.qL if side == "L" else self.qR
        da = self.dL if side == "L" else self.dR
        sid = self.tcp[side]
        q = np.array(self.d.qpos[qa]).copy()
        scr.qpos[:] = self.d.qpos
        scr.qpos[qa] = q
        mujoco.mj_forward(m, scr)
        R_des = rot_from_yaw_deg(yaw_deg)
        tgt = np.asarray(target_xyz, dtype=float)
        lo, hi = self.qlo[side], self.qhi[side]
        for _ in range(iters):
            mujoco.mj_kinematics(m, scr)
            mujoco.mj_comPos(m, scr)
            tcp = scr.site_xpos[sid]
            ep = tgt - tcp
            Rm = scr.site_xmat[sid].reshape(3, 3)
            er, ang = rot_err(R_des, Rm)
            if np.linalg.norm(ep) < 0.003 and np.linalg.norm(er) < 0.05:
                break
            mujoco.mj_jacSite(m, scr, self.jacp, self.jacr, sid)
            Jp = self.jacp[:, da]
            Jr = self.jacr[:, da]
            e = np.concatenate([ep, w_rot * er])
            J = np.vstack([Jp, w_rot * Jr])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(6), e)
            dq = np.clip(dq, -0.35, 0.35)
            q = np.clip(q + dq, lo, hi)
            scr.qpos[qa] = q
        return q

    def move_arm(self, side, target_xyz, grip=1.0, n_ticks=14, yaw_deg=0.0, w_rot=0.05, hold_ticks=16):
        m, d = self.m, self.d
        q_goal = self._ik_goal(side, target_xyz, yaw_deg=yaw_deg, w_rot=w_rot, iters=45)
        qa = self.qL if side == "L" else self.qR
        q_start = np.array(d.qpos[qa]).copy()
        other = "R" if side == "L" else "L"
        oq = self.qR if other == "R" else self.qL
        oq_cur = np.array(d.qpos[oq]).copy()
        self.grip_cur[side] = grip
        for t in range(1, n_ticks + hold_ticks + 1):
            alpha = min(1.0, t / max(1, n_ticks))
            qk = q_start * (1 - alpha) + q_goal * alpha
            d.ctrl[self.a[side][:6]] = qk
            d.ctrl[self.a[other][:6]] = oq_cur
            d.ctrl[self.a[side][6]] = self.grip_cur[side] * GRIP_MAX
            d.ctrl[self.a[side][7]] = -self.grip_cur[side] * GRIP_MAX
            d.ctrl[self.a[other][6]] = self.grip_cur[other] * GRIP_MAX
            d.ctrl[self.a[other][7]] = -self.grip_cur[other] * GRIP_MAX
            for _ in range(20):
                mujoco.mj_step(m, d)

    def set_grip(self, side, grip, n_ticks=18):
        m, d = self.m, self.d
        qa = self.qL if side == "L" else self.qR
        q_hold = np.array(d.qpos[qa]).copy()
        other = "R" if side == "L" else "L"
        oq_cur = np.array(d.qpos[self.qR if other == "R" else self.qL]).copy()
        self.grip_cur[side] = grip
        for t in range(n_ticks):
            d.ctrl[self.a[side][:6]] = q_hold
            d.ctrl[self.a[other][:6]] = oq_cur
            d.ctrl[self.a[side][6]] = self.grip_cur[side] * GRIP_MAX
            d.ctrl[self.a[side][7]] = -self.grip_cur[side] * GRIP_MAX
            d.ctrl[self.a[other][6]] = self.grip_cur[other] * GRIP_MAX
            d.ctrl[self.a[other][7]] = -self.grip_cur[other] * GRIP_MAX
            for _ in range(20):
                mujoco.mj_step(m, d)

    def pick_at(self, side, x_m, y_m):
        self.move_arm(side, [x_m, y_m, 0.19], grip=1.0, n_ticks=12, hold_ticks=14, w_rot=0.05)
        self.move_arm(side, [x_m, y_m, 0.048], grip=1.0, n_ticks=12, hold_ticks=16, w_rot=0.06)
        self.set_grip(side, 0.0, n_ticks=20)
        self.move_arm(side, [x_m, y_m, 0.22], grip=0.0, n_ticks=12, hold_ticks=10, w_rot=0.03)

    def place_drop(self, side, x_m, y_m, drop_z=0.038, hover_z=0.20):
        self.move_arm(side, [x_m, y_m, hover_z], grip=0.0, n_ticks=14, hold_ticks=16, w_rot=0.03)
        self.move_arm(side, [x_m, y_m, drop_z], grip=0.0, n_ticks=12, hold_ticks=20, w_rot=0.03)
        self.set_grip(side, 1.0, n_ticks=22)
        self.move_arm(side, [x_m, y_m, hover_z], grip=1.0, n_ticks=10, hold_ticks=8, w_rot=0.03)

    def park_arm(self, side):
        home = self.park_home[side]
        m, d = self.m, self.d
        qa = self.qL if side == "L" else self.qR
        q_start = np.array(d.qpos[qa]).copy()
        for t in range(1, 9):
            a = t / 8.0
            qk = q_start * (1 - a) + home * a
            d.ctrl[self.a[side][:6]] = qk
            self.grip_cur[side] = 1.0
            d.ctrl[self.a[side][6]] = GRIP_MAX
            d.ctrl[self.a[side][7]] = -GRIP_MAX
            for _ in range(20):
                mujoco.mj_step(m, d)

    def settle(self, n_ticks=20):
        m, d = self.m, self.d
        for _ in range(n_ticks):
            for s in ("L", "R"):
                qa = self.qL if s == "L" else self.qR
                d.ctrl[self.a[s][:6]] = d.qpos[qa]
            for _ in range(20):
                mujoco.mj_step(m, d)


def extract_scene_init(user_text):
    objs = {}
    for m in re.finditer(r"^\s*([a-z0-9_]+):\s*pos=\(([-\d.]+),\s*([-\d.]+)\)", user_text or "", flags=re.M):
        nm = m.group(1)
        if nm in OBJ_RGBA:
            objs[nm] = [float(m.group(2)), float(m.group(3))]
    return objs


def execute_dsl(sim, dsl_text, init_xy_cm):
    res = P.parse_dsl(dsl_text or "")
    if not res.get("ok"):
        return {"exec_ok": False, "reason": "parse_fail"}
    steps = res["steps"]
    executed_units = 0
    handoff_pending = None  # receiving arm after relay
    try:
        for st in steps:
            if st[0] == "PICK":
                _, arm, obj, g = st
                if obj not in sim.bodies:
                    return {"exec_ok": False, "reason": "unknown_obj"}
                pos = sim.d.xpos[sim.bodies[obj]]
                sim.pick_at(arm, float(pos[0]), float(pos[1]))
                sim.last_obj = obj
                handoff_pending = None
            elif st[0] == "HANDOFF":
                _, giver, recv = st
                hx, hy = 0.0, -0.06  # central relay point (0, -6) cm in L/R reach overlap
                # table-mediated relay at official handoff xy: giver places, receiver picks
                sim.place_drop(giver, hx, hy, drop_z=0.042, hover_z=0.20)
                sim.park_arm(giver)
                # receiver grasps from actual settled relay object position
                lpos = sim.d.xpos[sim.bodies[sim.last_obj]]
                sim.pick_at(recv, float(lpos[0]), float(lpos[1]))
                handoff_pending = recv
            elif st[0] == "PLACE_IN":
                _, arm, cont = st
                cx, cy = P.CONTAINER_POS_CM[cont]
                slot_dx = P.CONTAINER_ARM_DX_CM.get(cont, {}).get(arm, 0.0)
                tx = (cx + slot_dx) / 100.0
                ty = cy / 100.0
                sim.place_drop(arm, tx, ty, drop_z=0.09, hover_z=0.22)
                sim.park_arm(arm)
                handoff_pending = None
                executed_units += 1
            elif st[0] == "PLACE_AT":
                _, arm, obj, tgt = st
                # official resolver uses initial scene object coords
                tx_cm, ty_cm, _ = P.resolve_target_xy_cm(arm, obj, tgt, init_xy_cm)
                tx, ty = tx_cm / 100.0, ty_cm / 100.0
                sim.place_drop(arm, tx, ty, drop_z=0.038, hover_z=0.20)
                sim.park_arm(arm)
                handoff_pending = None
                executed_units += 1
        sim.settle(25)
        return {"exec_ok": True, "units_executed": executed_units}
    except Exception as e:
        raise


def score_phys_goals(sim, gt_dsl, init_xy_cm):
    res = P.parse_dsl(gt_dsl)
    if not res.get("ok"):
        return False, 0, 0
    steps = res["steps"]
    goals = []
    cur_obj = None
    for st in steps:
        if st[0] == "PICK":
            cur_obj = st[2]
        elif st[0] == "PLACE_IN":
            goals.append(("PLACE_IN", cur_obj, st[2]))
            cur_obj = None
        elif st[0] == "PLACE_AT":
            goals.append(("PLACE_AT", cur_obj or st[2], (st[2], st[3])))
            cur_obj = None
    n_ok = 0
    for kind, obj, info in goals:
        if obj not in sim.bodies:
            continue
        bp = sim.d.xpos[sim.bodies[obj]]
        if kind == "PLACE_IN":
            cx, cy = P.CONTAINER_POS_CM[info]
            sx, sy = P.SIZES_CM[info][:2]
            # inner footprint with 2cm wall margin; cap to generous container area
            ix = min(sx / 200.0 - 0.02, 0.14)
            iy = min(sy / 200.0 - 0.02, 0.16)
            ok = (abs(float(bp[0]) - cx / 100.0) < ix and abs(float(bp[1]) - cy / 100.0) < iy and float(bp[2]) < 0.075)
        else:
            _, tgt = info
            try:
                tx_cm, ty_cm, _ = P.resolve_target_xy_cm("L", obj, tgt, init_xy_cm)
            except Exception:
                tx_cm, ty_cm = (0.0, 0.0)
            dist = math.hypot(float(bp[0]) - tx_cm / 100.0, float(bp[1]) - ty_cm / 100.0)
            ok = (dist < 0.05 and float(bp[2]) < 0.065)
        n_ok += int(ok)
    all_ok = len(goals) > 0 and n_ok == len(goals)
    return all_ok, n_ok, len(goals)


def eval_task(args):
    """One prompt across conditions: GT oracle plan, Off (SFT0), Full (SFT0+rule)."""
    idx, user_text, gt_dsl, off_dsl, full_dsl = args
    init_xy = extract_scene_init(user_text)
    out = {"idx": idx}
    for tag, dsl in (("gt", gt_dsl), ("off", off_dsl), ("full", full_dsl)):
        sim = DualIKSim()  # reuse global model, fresh MjData cheap
        sim.reset_scene(init_xy, seed=idx)
        ex = execute_dsl(sim, dsl, init_xy)
        ok, n_ok, n_g = score_phys_goals(sim, gt_dsl, init_xy)
        out[tag] = int(ok)
        out[tag + "_goals_ok"] = n_ok
        out[tag + "_exec"] = ex.get("exec_ok", False)
    return out


if __name__ == "__main__":
    build_eval_xml()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    # ensure apply_variant function without re-running training
    src = Path(r"C:\Users\tzh03\piper_hier_bridge\paper_reviews\run_offline_rule_ablation.py").read_text(encoding="utf-8")
    ns = {}
    exec(src[:src.index('out = {"models"')], ns)
    apply_variant = ns["apply_variant"]

    j = json.loads(Path(r"C:\Users\tzh03\piper_hier_bridge\rsi_results\rsi_sft0_results.json").read_text(encoding="utf-8"))
    items = j["results"]["ExamA_CompNew"]["preds"][:args.n]
    tasks = []
    for i, it in enumerate(items):
        pred = it.get("pred") or ""
        gt = it["gt"]
        # full rule equivalent in apply_variant: holder=True, spatial=True, clamp=True
        full = apply_variant(pred, it.get("user") or "", holder=True, spatial=True, clamp=True)
        tasks.append((i, it.get("user") or "", gt, pred, full))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(eval_task, tasks))
    dt = time.time() - t0
    for k in ("gt", "off", "full"):
        sr = sum(r[k] for r in res) / len(res)
        print(f"{k}: phys SR = {sr*100:.1f}% ({sum(r[k] for r in res)}/{len(res)})")
    print(f"wall={dt:.1f}s for {len(tasks)} prompts x 3 conditions = {3*len(tasks)} rollouts")
    Path(r"D:\sym2phys_eval\smoke_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
