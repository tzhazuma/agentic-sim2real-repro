# -*- coding: utf-8 -*-
"""Local MuJoCo physical execution test for the 30 representative val prompts.

For each of the 30 prompts (val30_spec.json produced by the 148 GPU3 eval):
  - teacher DSL (oracle sanity check)
  - base-model raw output
  - LoRA-model raw output
the DSL is parsed and executed with the rule-engine geometry decoder on a
fresh copy of the 07_put_block_inside_basket MuJoCo scene (original XML is
read-only; a temp scene with the prompt's object/container coordinates is
written to a scratch directory) using C:/Users/tzh03/piper_extract_local/ik_controller.py.

End-to-end success (strict) = syntax valid AND semantic match with teacher
plan AND all planned goals physically achieved in MuJoCo.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco  # noqa: E402
from ik_controller import DualPiperIK  # noqa: E402
import dsl_parser as P  # noqa: E402

BASE_XML = (r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
            r"\07_put_block_inside_basket.xml")
MESH_DIR = (r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\meshes")
SCRATCH = r"C:\Users\tzh03\r2s2r_tmp_conn_148v\_mujoco_scenes"

OBJ_HALF_M = {
    "yellow_block": (0.0233, 0.0280, 0.0257),
    "orange_block": (0.0298, 0.0286, 0.0275),
    "blue_block": (0.0260, 0.0260, 0.0250),
    "red_block": (0.0260, 0.0260, 0.0250),
    "bread": (0.0280, 0.0225, 0.0200),
    "blue_box": (0.0300, 0.0300, 0.0250),
}
OBJ_RGBA = {
    "yellow_block": "0.92 0.72 0.10 1",
    "orange_block": "0.92 0.38 0.08 1",
    "blue_block": "0.15 0.35 0.85 1",
    "red_block": "0.85 0.15 0.15 1",
    "bread": "0.78 0.55 0.30 1",
    "blue_box": "0.20 0.45 0.90 1",
}
CONT_STYLE = {
    "yellow_basket": ("0.93 0.78 0.20 1", 0.06),
    "white_bag": ("0.90 0.90 0.88 1", 0.08),
    "orange_box": ("0.90 0.50 0.15 1", 0.06),
}


def container_body_xml(name, cx, cy, sx, sy, h, rgba, wall=0.004):
    hx, hy = sx / 2.0, sy / 2.0
    wx = hx - wall / 2.0
    wy = hy - wall / 2.0
    inx = hx - wall  # inner half x
    iny = hy - wall
    g = []
    g.append('<geom name="%s_bottom" type="box" size="%.4f %.4f 0.0025" pos="0 0 0.0025" rgba="%s"/>'
             % (name, hx, hy, rgba))
    g.append('<geom name="%s_wx1" type="box" size="%.4f %.4f %.4f" pos="%.4f 0 %.4f" rgba="%s" friction="1.2 0.05 0.01"/>'
             % (name, wall / 2.0, wy, h / 2.0, -wx, h / 2.0, rgba))
    g.append('<geom name="%s_wx2" type="box" size="%.4f %.4f %.4f" pos="%.4f 0 %.4f" rgba="%s" friction="1.2 0.05 0.01"/>'
             % (name, wall / 2.0, wy, h / 2.0, wx, h / 2.0, rgba))
    g.append('<geom name="%s_wy1" type="box" size="%.4f %.4f %.4f" pos="0 %.4f %.4f" rgba="%s" friction="1.2 0.05 0.01"/>'
             % (name, inx, wall / 2.0, h / 2.0, -wy, h / 2.0, rgba))
    g.append('<geom name="%s_wy2" type="box" size="%.4f %.4f %.4f" pos="0 %.4f %.4f" rgba="%s" friction="1.2 0.05 0.01"/>'
             % (name, inx, wall / 2.0, h / 2.0, wy, h / 2.0, rgba))
    mass = 0.30
    ixx = mass / 12.0 * ((2 * hy) ** 2 + h ** 2)
    iyy = mass / 12.0 * ((2 * hx) ** 2 + h ** 2)
    izz = mass / 12.0 * ((2 * hx) ** 2 + (2 * hy) ** 2)
    return ('<body name="%s" pos="%.4f %.4f 0"><freejoint/>'
            '<inertial pos="0 0 %.4f" mass="%.3f" diaginertia="%.6f %.6f %.6f"/>%s</body>'
            % (name, cx / 100.0, cy / 100.0, h / 2.0, mass, ixx, iyy, izz, "".join(g)))


def obj_body_xml(name, x_cm, y_cm):
    hx, hy, hz = OBJ_HALF_M[name]
    mass = 0.06
    ixx = mass / 12.0 * ((2 * hy) ** 2 + (2 * hz) ** 2)
    iyy = mass / 12.0 * ((2 * hx) ** 2 + (2 * hz) ** 2)
    izz = mass / 12.0 * ((2 * hx) ** 2 + (2 * hy) ** 2)
    return ('<body name="%s" pos="%.4f %.4f %.4f" quat="1 0 0 0"><freejoint/>'
            '<inertial pos="0 0 0" mass="%.3f" diaginertia="%.8f %.8f %.8f"/>'
            '<geom name="%s_g" type="box" size="%.4f %.4f %.4f" rgba="%s" friction="1.5 0.05 0.01"/></body>'
            % (name, x_cm / 100.0, y_cm / 100.0, hz, mass, ixx, iyy, izz,
               name, hx, hy, hz, OBJ_RGBA[name]))


_base_text = None


def build_scene_xml(objects_cm, out_path):
    """Clone the base 07 scene, replace free bodies with the prompt's scene."""
    global _base_text
    if _base_text is None:
        _base_text = open(BASE_XML, encoding="utf-8").read()
    txt = _base_text
    md = MESH_DIR.replace("\\", "/")
    txt = re.sub(r'<compiler([^>]*?)meshdir="[^"]*"', lambda m: '<compiler%smeshdir="%s"' % (m.group(1), md), txt, count=1)
    txt = txt.replace('file="../meshes/', 'file="')
    # extract original white_basket body then strip the three stock free bodies
    m = re.search(r'<body name="white_basket".*?</body>', txt, flags=re.S)
    assert m, "white_basket body not found"
    white_basket_xml = m.group(0)
    for nm in ("white_basket", "yellow_block", "orange_block"):
        txt, n = re.subn(r'\s*<body name="%s"[^>]*>.*?</body>' % nm, "", txt, count=1, flags=re.S)
        assert n == 1, nm
    parts = [white_basket_xml]
    for cname, (rgba, h) in CONT_STYLE.items():
        cx, cy = P.CONTAINER_POS_CM[cname]
        sx, sy = P.SIZES_CM[cname][:2]
        parts.append(container_body_xml(cname, cx, cy, sx / 100.0, sy / 100.0, h, rgba))
    for name, xy in objects_cm.items():
        parts.append(obj_body_xml(name, xy[0], xy[1]))
    inject = "\n    " + "\n    ".join(parts) + "\n    "
    txt, n = re.subn(r'(\s*<camera name="topcam")', lambda m: inject + m.group(1), txt, count=1)
    assert n == 1
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(txt)
    return out_path


# ------------------------------------------------------------------ IK execution helpers
def move_to_w(ik, side, target_pos, jaw=0.0, grip_open=None, w_rot=0.03, substeps=15, settle_ticks=8):
    if grip_open is not None:
        ik.set_gripper(side, grip_open)
    q_goal, ik_pe, ik_ra = ik.solve_ik(side, target_pos, jaw, w_rot=w_rot)
    q_start = np.array([ik.d.qpos[a] for a in ik.qadr[side][:6]])
    max_dj = float(np.max(np.abs(q_goal - q_start)))
    n_interp = max(8, int(math.ceil(math.degrees(max_dj) / 3.5)))
    for k in range(1, n_interp + 1):
        a = k / n_interp
        qk = q_start * (1 - a) + q_goal * a
        for i in range(6):
            ik.d.ctrl[ik.aid[side][i]] = qk[i]
        ik.step_ticks(1, substeps)
    if settle_ticks:
        ik.step_ticks(settle_ticks, substeps)
    p_err = float(np.linalg.norm(np.array(target_pos, dtype=float) - ik.d.site_xpos[ik.sid[side]]))
    return p_err


def hold_home(ik, side):
    for i in range(6):
        ik.d.ctrl[ik.aid[side][i]] = ik.Q_HOME_CTRL[side][i] if hasattr(ik, "Q_HOME_CTRL") else 0.0
    # reuse Q_HOME from module
    import ik_controller as ikm
    for i in range(6):
        ik.d.ctrl[ik.aid[side][i]] = ikm.Q_HOME[side][i]
    ik.set_gripper(side, 1.0)
    ik.step_ticks(20, 15)


def pick_only(ik, arm, obj, grasp_z=0.045, hover_z=0.20, lift_z=0.21):
    op = ik.body_pos(obj)
    px, py = float(op[0]), float(op[1])
    pe = {}
    pe["hover"] = move_to_w(ik, arm, [px, py, hover_z], grip_open=1.0, w_rot=0.03)
    pe["desc"] = move_to_w(ik, arm, [px, py, grasp_z], grip_open=1.0, w_rot=0.03)
    ik.set_gripper(arm, 0.0)
    ik.settle(18)
    pe["lift"] = move_to_w(ik, arm, [px, py, lift_z], w_rot=0.03)
    z_after = float(ik.body_pos(obj)[2])
    return dict(px=px, py=py, pos_err={k: round(v, 4) for k, v in pe.items()}, obj_z_after_lift=round(z_after, 4),
                grasped=bool(z_after > 0.06))


def place_only(ik, arm, obj, tx, ty, drop_z, hover_z=0.21, jaw=0.0, lift_first=False):
    pe = {}
    if lift_first:
        cur = ik.d.site_xpos[ik.sid[arm]].copy()
        pe["pre_lift"] = move_to_w(ik, arm, [float(cur[0]), float(cur[1]), 0.22], w_rot=0.03)
    pe["to_target"] = move_to_w(ik, arm, [tx, ty, hover_z], w_rot=0.03)
    pe["down"] = move_to_w(ik, arm, [tx, ty, drop_z], w_rot=0.03)
    ik.set_gripper(arm, 1.0)
    ik.settle(15)
    pe["up"] = move_to_w(ik, arm, [tx, ty, 0.22], grip_open=1.0, w_rot=0.03)
    hold_home(ik, arm)
    ik.settle(8)
    return {k: round(v, 4) for k, v in pe.items()}


def do_handoff(ik, src, dst, hover_before=0.21):
    """L->R hand-over: both grippers meet at the staged hand-over point above
    the white basket (fixed pre-poses make the arm configurations deterministic),
    dst closes, src opens and retreats; dst ends holding the object."""
    hx, hy = P.HANDOFF_POS_CM
    hz = P.HANDOFF_Z_M
    w = 0.02
    sdx = 0.06
    pe = {}
    pe["src_pre"] = move_to_w(ik, src, [hx / 100.0 - sdx, hy / 100.0, 0.21], w_rot=w)
    pe["src_H"] = move_to_w(ik, src, [hx / 100.0, hy / 100.0, hz], w_rot=w)
    pe["dst_pre"] = move_to_w(ik, dst, [hx / 100.0 + sdx, hy / 100.0, 0.21], grip_open=1.0, w_rot=w)
    pe["dst_H"] = move_to_w(ik, dst, [hx / 100.0, hy / 100.0, hz], grip_open=1.0, w_rot=w)
    ik.set_gripper(dst, 0.0)
    ik.settle(20)
    ik.set_gripper(src, 1.0)
    ik.settle(15)
    pe["src_up"] = move_to_w(ik, src, [hx / 100.0, hy / 100.0, hz + 0.08], grip_open=1.0, w_rot=w)
    hold_home(ik, src)
    pe["dst_up"] = move_to_w(ik, dst, [hx / 100.0, hy / 100.0, hz + 0.10], w_rot=w)
    return {k: round(float(v), 4) for k, v in pe.items()}


def resolve_drop(arm, obj, step, init_xy_cm):
    """Return (tx_cm, ty_cm, drop_z_m, kind)."""
    if step[0] == "PLACE_IN":
        cont = step[2]
        tx, ty = P.resolve_place_in_xy_cm(arm, cont)
        drop_z = 0.16 if cont == "white_basket" else 0.135
        return tx, ty, drop_z, "inside"
    # PLACE_AT
    target = step[3]
    tx, ty, kind = P.resolve_target_xy_cm(arm, obj, target, init_xy_cm)
    if kind == "OFFSET_FROM" and target[1] in P.CONTAINERS:
        drop_z = 0.085
    else:
        drop_z = 0.085
    return float(tx), float(ty), drop_z, kind


def check_goals(ik, parsed_steps, init_xy_cm, bodies):
    """Goal checks for the parsed plan, mirroring the rule-engine geometry."""
    checks = []
    # final positions
    pos = {}
    for b in bodies:
        pos[b] = ik.body_pos(b) * 100.0  # cm
    i = 0
    while i < len(parsed_steps):
        st = parsed_steps[i]
        arm, obj = st[1], st[2]
        j = i + 1
        if j < len(parsed_steps) and parsed_steps[j][0] == "HANDOFF":
            arm = parsed_steps[j][2]
            j += 1
        ps = parsed_steps[j]
        p = pos[obj]
        if ps[0] == "PLACE_IN":
            cont = ps[2]
            c = ik.body_pos(cont) * 100.0
            sx, sy, h = P.SIZES_CM[cont]
            ok = (abs(p[0] - c[0]) < sx / 2.0 - 1.5 and abs(p[1] - c[1]) < sy / 2.0 - 1.5
                  and p[2] < h + 3.0)
            checks.append(dict(step=j, kind="PLACE_IN", obj=obj, container=cont, achieved=bool(ok),
                               final_xy_cm=[round(float(p[0]), 2), round(float(p[1]), 2)],
                               cont_xy_cm=[round(float(c[0]), 2), round(float(c[1]), 2)],
                               z_cm=round(float(p[2]), 2)))
        else:
            tgt = ps[3]
            tx, ty, kind = P.resolve_target_xy_cm(arm, obj, tgt, init_xy_cm)
            err = math.hypot(p[0] - tx, p[1] - ty)
            # reference must not have been dragged (for container refs / other objects)
            ref_shift = 0.0
            if tgt[0] == "OFFSET_FROM":
                ref = tgt[1]
                if ref in P.CONTAINERS:
                    c0 = P.CONTAINER_POS_CM[ref]
                    rc = ik.body_pos(ref) * 100.0
                    ref_shift = math.hypot(rc[0] - c0[0], rc[1] - c0[1])
                elif ref != obj and ref in init_xy_cm:
                    ref_shift = math.hypot(pos[ref][0] - init_xy_cm[ref][0], pos[ref][1] - init_xy_cm[ref][1])
            ok = (err < 3.0 and p[2] < 12.0)
            checks.append(dict(step=j, kind="PLACE_AT:" + kind, obj=obj, achieved=bool(ok),
                               target_xy_cm=[round(float(tx), 2), round(float(ty), 2)],
                               final_xy_cm=[round(float(p[0]), 2), round(float(p[1]), 2)],
                               err_cm=round(float(err), 2), z_cm=round(float(p[2]), 2),
                               ref_shift_cm=round(float(ref_shift), 2)))
        i = j + 1
    return checks, all(c["achieved"] for c in checks)


def execute_parsed(scene_objects_cm, parsed_steps, tag="run", verbose=False):
    """Execute parsed canonical steps in a fresh MuJoCo scene. Returns result dict."""
    scene_path = os.path.join(SCRATCH, "scene_%s.xml" % re.sub(r"[^A-Za-z0-9_]", "_", tag))
    build_scene_xml(scene_objects_cm, scene_path)
    m = mujoco.MjModel.from_xml_path(scene_path)
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    d.time = 0.0
    init_xy_cm = {k: [float(v[0]), float(v[1])] for k, v in scene_objects_cm.items()}
    bodies = [k for k in scene_objects_cm if k in OBJ_HALF_M]
    t0 = time.time()
    err = None
    sel_log = []
    try:
        i = 0
        while i < len(parsed_steps):
            st = parsed_steps[i]
            if st[0] != "PICK":
                raise ValueError("bad step %r" % (st,))
            arm0, obj = st[1], st[2]
            if obj not in scene_objects_cm:
                raise KeyError("object %s not in scene" % obj)
            j = i + 1
            if j < len(parsed_steps) and parsed_steps[j][0] == "HANDOFF":
                src, dst = parsed_steps[j][1], parsed_steps[j][2]
                ps = parsed_steps[j + 1]
                tx, ty, drop_z, kind = resolve_drop(dst, obj, ps, init_xy_cm)
                pk = pick_only(ik, src, obj)
                ho = do_handoff(ik, src, dst)
                pl = place_only(ik, dst, obj, tx / 100.0, ty / 100.0, drop_z, lift_first=False)
                sel_log.append(dict(unit=i, kind="handoff+" + ps[0], arm_pick=src, arm_place=dst, obj=obj,
                                    target_xy_cm=[round(tx, 2), round(ty, 2)], drop_z=drop_z,
                                    pick=pk, handoff=ho, place=pl))
                i = j + 2
                continue
            ps = parsed_steps[j]
            tx, ty, drop_z, kind = resolve_drop(arm0, obj, ps, init_xy_cm)
            pk = pick_only(ik, arm0, obj)
            pl = place_only(ik, arm0, obj, tx / 100.0, ty / 100.0, drop_z)
            sel_log.append(dict(unit=i, kind=ps[0], arm=arm0, obj=obj,
                                target_xy_cm=[round(tx, 2), round(ty, 2)], drop_z=drop_z, pick=pk, place=pl))
            i = j + 1
        ik.settle(10)
        for b in bodies:
            p = ik.body_pos(b)
            if not np.all(np.isfinite(p)) or p[2] < -0.2:
                raise ValueError("object %s fell off / non-finite: %r" % (b, p.tolist()))
    except Exception as e:
        err = "%s: %s" % (type(e).__name__, e)
    wall = time.time() - t0
    if err:
        return dict(ok=False, error=err, exec_log=sel_log, wall_s=round(wall, 2), checks=[], goals_ok=False)
    checks, goals_ok = check_goals(ik, parsed_steps, init_xy_cm, bodies)
    return dict(ok=bool(goals_ok), error=None, exec_log=sel_log, wall_s=round(wall, 2),
                checks=checks, goals_ok=bool(goals_ok))


def run_one(item, which):
    """which in {'oracle','base','lora'}: returns dict with parse + exec results."""
    raw = item["teacher_dsl"] if which == "oracle" else item.get(which + "_raw")
    out = dict(which=which, id=item["id"], category=item["category"], raw=raw)
    if raw is None:
        out.update(syntax_ok=False, semantic_ok=False, parsed_ok=False, exec_ok=False,
                   end2end_ok=False, error="missing raw output", checks=[])
        return out
    parsed = P.parse_dsl(raw)
    teacher_parsed = P.parse_dsl(item["teacher_dsl"])
    semantic = bool(parsed["ok"] and P.seq_semantic_equal(parsed["steps"], teacher_parsed["steps"]))
    out.update(parsed_ok=bool(parsed["ok"]), syntax_ok=bool(parsed["ok"]),
               semantic_ok=semantic, parse_error=parsed.get("error"))
    if not parsed["ok"]:
        out.update(exec_ok=False, end2end_ok=False, error="DSL parse failed: %s" % parsed.get("error"),
                   checks=[])
        return out
    res = execute_parsed(item["objects"], parsed["steps"], tag="%s_%s" % (which, item["id"]))
    out.update(exec_ok=bool(res["ok"]), exec_error=res["error"], checks=res["checks"],
               exec_wall_s=res["wall_s"], exec_log=res["exec_log"],
               end2end_ok=bool(res["ok"] and semantic))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val30", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                    "eval_raw", "val30_spec.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                  "eval_raw", "mujoco_val30_results.json"))
    ap.add_argument("--only", default="oracle,base,lora")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    items = json.load(open(args.val30, encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    whichs = args.only.split(",")
    all_out = {}
    for which in whichs:
        t0 = time.time()
        results = []
        for k, item in enumerate(items):
            r = run_one(item, which)
            results.append(r)
            print("[%s] %d/%d %s %s %s sem=%s exec=%s e2e=%s err=%s (%.1fs)" % (
                which, k + 1, len(items), item["id"], item["category"],
                "PASS" if r.get("end2end_ok") else "FAIL", r.get("semantic_ok"), r.get("exec_ok"),
                r.get("end2end_ok"), (r.get("exec_error") or r.get("parse_error") or r.get("error") or "")[:90],
                r.get("exec_wall_s") or 0.0), flush=True)
        n = len(results)
        summary = dict(
            n=n,
            parsed_ok_rate=round(sum(r["parsed_ok"] for r in results) / max(1, n), 4),
            semantic_ok_rate=round(sum(r["semantic_ok"] for r in results) / max(1, n), 4),
            exec_ok_rate=round(sum(r.get("exec_ok", False) for r in results) / max(1, n), 4),
            end2end_success_rate=round(sum(r.get("end2end_ok", False) for r in results) / max(1, n), 4),
            n_end2end_ok=int(sum(r.get("end2end_ok", False) for r in results)),
            wall_s=round(time.time() - t0, 1),
        )
        by_cat = {}
        for cat in sorted(set(r["category"] for r in results)):
            rs = [r for r in results if r["category"] == cat]
            by_cat[cat] = dict(n=len(rs),
                               end2end_ok=int(sum(r.get("end2end_ok", False) for r in rs)),
                               parsed_ok=int(sum(r["parsed_ok"] for r in rs)),
                               semantic_ok=int(sum(r["semantic_ok"] for r in rs)),
                               exec_ok=int(sum(r.get("exec_ok", False) for r in rs)))
        summary["by_category"] = by_cat
        all_out[which] = dict(summary=summary, results=results)
        print("=== %s summary: %s" % (which, json.dumps(summary, ensure_ascii=False)), flush=True)
    json.dump(all_out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
