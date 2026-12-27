# -*- coding: utf-8 -*-
"""Hierarchical tabletop manipulation agent (top VLM planner + rule-engine
geometric decoder + 30 Hz local visual servo / gripper check / retry layer).

Clean public interface:

    agent = HierarchicalAgent()
    result = agent.run_instruction(
        instruction,                       # natural-language instruction, or DSL if no planner
        scene_xml_or_config,               # XML path, or dict with objects_cm / xml / teacher_dsl
        use_closed_loop=True,              # False = open-loop baseline (no wrist servo / retry)
        planner=my_planner,                # optional callable(user_prompt, instruction) -> DSL text
        condition="clean",                 # "clean" or "disturbed" (glare + noise + calib. bias)
        episode_seed=0,
        teacher_dsl=None,                  # optional ground-truth DSL for semantic scoring
    )

The vision side reads ONLY rendered RGB images (topcam + eye-in-hand wrist
cameras).  Ground-truth MuJoCo body positions are used exclusively for scoring.
"""
import math
import os
import sys
import time

import numpy as np
import mujoco

sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ik_controller import DualPiperIK, Q_HOME  # noqa: E402
import dsl_parser as P  # noqa: E402
import scene_hier as S  # noqa: E402
import perception_hier as perc  # noqa: E402

# ---------------------------------------------------------------- constants
PARK_DEG = (-90.0, 0.0, -140.0, 0.0, 0.0, 0.0)
HOVER_Z = 0.14        # highest stable hover directly above the blocks (IK limit)
GRASP_Z = 0.05
LIFT_Z = 0.21
PLACE_HOVER_Z = 0.21
PLACE_UP_Z = 0.22
DROP_Z_IN_BASKET = 0.16
DROP_Z_TABLE = 0.085
HANDOFF_XY_M = (0.03, 0.0)   # hand-over point above the basket cavity
HANDOFF_HZ = 0.20            # block bottom clears the 10 cm basket rim
HANDOFF_R_DZOL = -0.022      # open-loop R gripper z offset (compensates grasp slip)

NOISE_STD = 8.0
PATCH_RANGE = (50.0, 84.0)
PATCH_OFFSET_PX = 32.0
CALIB_BIAS_CM = (1.0, 1.8)
DIST_SEED_BASE = 5000
WRIST_SEED_BASE = 6000
SEED_BASE = 1000

HELD_FRAC_THRESHOLD = 0.20   # wrist image colour fraction for a held block
POST_PLACE_TOL_CM = 2.5
MAX_PICK_RETRIES = 2


# ---------------------------------------------------------------- motion primitives
def move_joints(ik, side, qdeg, max_deg_per_tick=3.5, substeps=15, settle_ticks=4):
    q_goal = np.deg2rad(np.asarray(qdeg, dtype=float))
    q_start = np.array([ik.d.qpos[a] for a in ik.qadr[side][:6]])
    max_dj = float(np.max(np.abs(q_goal - q_start)))
    n = max(4, int(math.ceil(math.degrees(max_dj) / max_deg_per_tick)))
    for k in range(1, n + 1):
        a = k / n
        qk = q_start * (1 - a) + q_goal * a
        for i in range(6):
            ik.d.ctrl[ik.aid[side][i]] = qk[i]
        ik.step_ticks(1, substeps)
    ik.step_ticks(settle_ticks, substeps)


def set_park(ik):
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians(PARK_DEG[i])
            ik.d.qpos[ik.qadr[s][i]] = q
            ik.d.ctrl[ik.aid[s][i]] = q
        ik.set_gripper(s, 1.0)


def park_arm(ik, side):
    move_joints(ik, side, PARK_DEG)


def move_to_w(ik, side, target_pos, jaw=0.0, grip_open=None, w_rot=0.03,
              substeps=15, settle_ticks=8, max_deg_per_tick=3.5):
    if grip_open is not None:
        ik.set_gripper(side, grip_open)
    q_goal, ik_pe, ik_ra = ik.solve_ik(side, target_pos, jaw, w_rot=w_rot)
    q_start = np.array([ik.d.qpos[a] for a in ik.qadr[side][:6]])
    max_dj = float(np.max(np.abs(q_goal - q_start)))
    n_interp = max(8, int(math.ceil(math.degrees(max_dj) / max_deg_per_tick)))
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
        ik.d.ctrl[ik.aid[side][i]] = Q_HOME[side][i]
    ik.set_gripper(side, 1.0)
    ik.step_ticks(20, 15)


class RendererPool:
    def __init__(self, m):
        self.r = mujoco.Renderer(m, width=perc.W, height=perc.H)
        self.m = m
        self.ids = {}

    def render(self, d, cam_name):
        cid = self.ids.get(cam_name)
        if cid is None:
            cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            self.ids[cam_name] = cid
        self.r.update_scene(d, camera=cid)
        return self.r.render().copy()

    def close(self):
        self.r.close()


def cam_pose(m, d, cam_name):
    cid = m.camera(cam_name).id
    return d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy(), float(m.cam_fovy[cid])


# ---------------------------------------------------------------- rule engine geometry
def resolve_target_xy_cm(arm, obj, target, est_objects_cm, est_basket_cm, obj_ref_override_cm=None):
    """Rule-engine geometric decoder (cm).  est_objects_cm / est_basket_cm come
    from the initial topcam perception (or wrist-refined positions)."""
    osx, osy = P.SIZES_CM[obj][:2]
    kind = target[0]
    if kind == "AREA":
        return P.AREA_POS_CM[target[1]][0], P.AREA_POS_CM[target[1]][1], kind
    if kind == "ABS":
        return float(target[1]), float(target[2]), kind
    if kind == "OFFSET_FROM":
        ref, dx, dy = target[1], float(target[2]), float(target[3])
        if ref == "white_basket":
            rx, ry = est_basket_cm
        elif ref == obj and obj_ref_override_cm is not None:
            rx, ry = obj_ref_override_cm
        elif ref in est_objects_cm:
            rx, ry = est_objects_cm[ref]
        else:
            raise KeyError("unknown OFFSET ref %r" % ref)
        rsx, rsy = P.SIZES_CM[ref][:2]
        if dx < 0:
            return rx - rsx / 2.0 - osx / 2.0 + dx, ry + dy, kind
        if dx > 0:
            return rx + rsx / 2.0 + osx / 2.0 + dx, ry + dy, kind
        if dy < 0:
            return rx, ry - rsy / 2.0 - osy / 2.0 + dy, kind
        if dy > 0:
            return rx, ry + rsy / 2.0 + osy / 2.0 + dy, kind
        return rx, ry, kind
    if kind == "PLACE_IN":
        cont = target[1]
        return est_basket_cm[0] + P.CONTAINER_ARM_DX_CM[cont][arm], est_basket_cm[1], kind
    raise ValueError("unknown target %r" % (target,))


def render_user(arms_line, objects_cm, instruction):
    return "\n".join([
        "Arms: " + arms_line,
        "Scene (cm; origin=table center, +x right, +y back):",
        "Objects: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                                for k, v in sorted(objects_cm.items())),
        "Containers: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                                   for k, v in P.CONTAINER_POS_CM.items()),
        "Areas: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                              for k, v in P.AREA_POS_CM.items()),
        "Instruction: " + instruction,
    ])


_MODEL_CACHE = {}


def get_model(xml_path):
    m = _MODEL_CACHE.get(xml_path)
    if m is None:
        m = mujoco.MjModel.from_xml_path(xml_path)
        _MODEL_CACHE[xml_path] = m
    return m


# ---------------------------------------------------------------- the agent
class HierarchicalAgent:
    def __init__(self, scene_dir=None, max_pick_retries=MAX_PICK_RETRIES):
        self.scene_dir = scene_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scenes", "tasks")
        self.max_pick_retries = max_pick_retries

    # ---- perception helpers ------------------------------------------------
    def _pad_contact(self, m, d, side, obj):
        """Physics contact sensing: number of contacts between the arm's finger
        pads and the object (used only for in-air hand-over verification)."""
        g_obj = "%s_g" % obj
        n = 0
        for c in d.contact[:d.ncon]:
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
            if g1 == g_obj and g2 and g2.startswith(side + "_pad"):
                n += 1
            elif g2 == g_obj and g1 and g1.startswith(side + "_pad"):
                n += 1
        return n

    def _obs_topcam(self, rp, m, d, condition, rng, bias_cm):
        im = rp.render(d, "topcam")
        spec = []
        if condition == "disturbed":
            spec = perc.topcam_patch_specs(rng, self.cam_pos, self.cam_R, self.fov,
                                           size_range=PATCH_RANGE, offset_px=PATCH_OFFSET_PX)
            im = perc.apply_disturbance(im, rng, noise_std=NOISE_STD, patch_specs=spec)
        det = perc.detect_topcam(im, denoise=(condition == "disturbed"))
        est = {}
        drec = {}
        for name, kind in perc.KIND_OF.items():
            dd = det.get(kind)
            if dd is None:
                est[name] = tuple(np.array(perc.NOMINAL_XY[name]) * 100.0)  # fallback anchor
                drec[name] = None
            else:
                pw = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov, dd["u"], dd["v"], perc.Z_TOP[name])
                est[name] = (float(pw[0] * 100.0 + bias_cm[0]), float(pw[1] * 100.0 + bias_cm[1]))
                drec[name] = dict(u=dd["u"], v=dd["v"], area=dd["area"], mode=dd["mode"])
        bd = det.get("basket")
        if bd is None:
            est_basket = (float(perc.NOMINAL_BASKET_XY[0] * 100.0 + bias_cm[0]),
                          float(perc.NOMINAL_BASKET_XY[1] * 100.0 + bias_cm[1]))
            drec["basket"] = None
        else:
            pw = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov, bd["u"], bd["v"],
                                      perc.BASKET_FLOOR_Z)
            est_basket = (float(pw[0] * 100.0 + bias_cm[0]), float(pw[1] * 100.0 + bias_cm[1]))
            drec["basket"] = dict(u=bd["u"], v=bd["v"], area=bd["area"])
        return im, det, est, est_basket, drec, spec

    def _render_wrist(self, rp, d, cname, condition, seed):
        im = rp.render(d, cname)
        spec = []
        if condition == "disturbed":
            wrng = np.random.default_rng(WRIST_SEED_BASE + int(seed) * 100 + 13)
            spec = perc.random_patch_specs(wrng, n=2, size_range=PATCH_RANGE)
            im = perc.apply_disturbance(im, wrng, noise_std=NOISE_STD, patch_specs=spec)
        return im, spec

    def _obs_wrist(self, rp, m, d, side, obj, prior_xy_m, condition, rng, obs_idx, allow_recenter=True):
        """Eye-in-hand wrist re-observation at hover (up to 3 frames on a
        corrupted/missed detection). Returns (world_xy_m or None, info)."""
        kind = perc.KIND_OF[obj]
        cname = "%s_wristcam" % side
        cpos, cR, cfov = cam_pose(m, d, cname)
        depth = float(cpos[2] - perc.Z_TOP[obj])
        sx, sy = P.SIZES_CM[obj][:2]
        expected_px = (sx / 100.0) * (sy / 100.0) * (240.0 / max(0.03, depth)) ** 2
        min_good = 0.60 * expected_px
        best = (None, None)
        for fr in range(4):
            im, spec = self._render_wrist(rp, d, cname, condition, int(rng) * 7 + fr)
            res = perc.detect_wrist_block(im, kind, cpos, cR, cfov, prior_xy_m,
                                          denoise=True, z_plane=perc.Z_TOP[obj])
            info = dict(side=side, obj=obj, found=bool(res["found"]), patches=spec,
                        roi_expanded=bool(res.get("roi_expanded")), frame=fr,
                        expected_px=round(expected_px, 0))
            out = None
            if res["found"]:
                x0, y0, x1, y1 = res["bbox"]
                clipped = bool(x0 <= 1 or y0 <= 1 or x1 >= perc.W - 2 or y1 >= perc.H - 2)
                out = (float(res["world"][0]), float(res["world"][1]))
                info.update(world_m=[out[0], out[1]], area=int(res["area"]), clipped=clipped)
            if out is not None and info["area"] >= min_good and (best[0] is None):
                best = (out, info)
            if out is not None and info["area"] >= min_good:
                return out, info
            if out is not None and best[0] is None:
                best = (out, info)
        if best[1] is not None:
            best[1]["fallback_partial"] = True
        else:
            best = (None, info)
        return best

    def _grasp_check(self, rp, m, d, side, obj, condition, seed):
        """Visual grasp check on the wrist frame after lifting: the block's
        table spot is empty (no object-colour component) <=> held.  Up to 3
        frames are checked; held if the majority says held."""
        kind = perc.KIND_OF[obj]
        cname = "%s_wristcam" % side
        votes = []
        res = None
        for fr in range(3):
            im, spec = self._render_wrist(rp, d, cname, condition, int(seed) * 7 + 31 + fr)
            res = perc.grasp_check_wrist(im, kind, denoise=True)
            res["frame"] = fr
            votes.append(bool(res["held"]))
            if not votes[-1]:
                # block clearly visible on the table -> not held, stop early
                return False, res
        return bool(sum(votes) >= 2), res

    # ---- main entry --------------------------------------------------------
    def run_instruction(self, instruction, scene_xml_or_config, use_closed_loop=True,
                        planner=None, condition="clean", episode_seed=0, teacher_dsl=None,
                        raw_dsl=None, return_agent=False, snapshot_prefix=None):
        t_wall0 = time.time()
        cfg = scene_xml_or_config if isinstance(scene_xml_or_config, dict) else {"xml": scene_xml_or_config}
        # ---- scene XML & object positions
        if "objects_cm" in cfg:
            objects_cm = {k: [float(v[0]), float(v[1])] for k, v in cfg["objects_cm"].items()}
        elif "objects" in cfg:
            objects_cm = {k: [float(v[0]), float(v[1])] for k, v in cfg["objects"].items()}
        else:
            objects_cm = {k: [float(v[0]), float(v[1])] for k, v in cfg.get("true_objects_cm", {}).items()}
        xml_path = cfg.get("xml")
        if not xml_path:
            tag = cfg.get("id", "scene")
            xml_path = os.path.join(self.scene_dir, "scene_%s.xml" % tag)
            if (not os.path.exists(xml_path)) or os.path.getsize(xml_path) < 2000:
                S.build_scene_xml(objects_cm, xml_path)
        if teacher_dsl is None:
            teacher_dsl = cfg.get("teacher_dsl")
        # ---- top-level planning
        user_prompt = cfg.get("user")
        if raw_dsl is None:
            if planner is not None:
                if user_prompt is None:
                    arms_line = cfg.get("arms_line", "both (L, R)")
                    user_prompt = render_user(arms_line, objects_cm, instruction)
                raw_dsl = planner(user_prompt, instruction)
            else:
                raw_dsl = instruction
        parsed = P.parse_dsl(raw_dsl)
        syntax_ok = bool(parsed["ok"])
        semantic_ok = None
        if teacher_dsl:
            tp = P.parse_dsl(teacher_dsl)
            if tp["ok"] and parsed["ok"]:
                semantic_ok = bool(P.seq_semantic_equal(parsed["steps"], tp["steps"]))
        rec = dict(category=cfg.get("category"), task_id=cfg.get("id"), instruction=instruction,
                   raw_dsl=raw_dsl, parsed_ok=syntax_ok, parse_error=parsed.get("error"),
                   semantic_ok=semantic_ok, use_closed_loop=bool(use_closed_loop),
                   condition=condition, episode_seed=int(episode_seed),
                   mode="closed_loop" if use_closed_loop else "open_loop")
        if not syntax_ok:
            rec.update(success=False, stage="dsl_parse", goals=[], retries=0,
                       wall_time_s=round(time.time() - t_wall0, 2), sim_time_s=0.0)
            return rec
        steps = parsed["steps"]
        # ---- MuJoCo scene & reset
        m = get_model(xml_path)
        d = mujoco.MjData(m)
        ik = DualPiperIK(m, d)
        mujoco.mj_resetData(m, d)
        set_park(ik)
        mujoco.mj_forward(m, d)
        rp = RendererPool(m)
        self.cam_pos, cam_quat, self.fov = perc.topcam_pose(m)
        self.cam_R = np.eye(3)
        true_init = {b: ik.body_pos(b).copy() for b in list(S.OBJ_HALF_M) + ["white_basket"]}
        true_init_cm = {k: [float(v[0] * 100.0), float(v[1] * 100.0)] for k, v in true_init.items()}
        # ---- initial topcam perception (source of all world coordinates)
        rng = np.random.default_rng(DIST_SEED_BASE + int(episode_seed))
        bias_cm = (0.0, 0.0)
        if condition == "disturbed":
            ang = float(rng.uniform(0, 2 * math.pi))
            mag = float(rng.uniform(*CALIB_BIAS_CM))
            bias_cm = (mag * math.cos(ang), mag * math.sin(ang))
        im0, det0, est_objs, est_basket, drec, spec0 = self._obs_topcam(rp, m, d, condition, rng, bias_cm)
        rec["perception_init"] = dict(
            est_objects_cm={k: [round(v[0], 2), round(v[1], 2)] for k, v in est_objs.items()},
            est_basket_cm=[round(est_basket[0], 2), round(est_basket[1], 2)],
            biases_cm=[round(bias_cm[0], 2), round(bias_cm[1], 2)],
            patches=[[round(float(x), 1) for x in sp] for sp in spec0],
            det=drec,
            err_mm={k: round(10 * math.hypot(est_objs[k][0] - true_init_cm[k][0],
                                             est_objs[k][1] - true_init_cm[k][1]), 1) for k in est_objs},
            basket_err_mm=round(10 * math.hypot(est_basket[0] - true_init_cm["white_basket"][0],
                                              est_basket[1] - true_init_cm["white_basket"][1]), 1),
            misses=[k for k, v in drec.items() if v is None])

        events = []
        obs_counter = {"i": 0}

        def next_obs_seed():
            obs_counter["i"] += 1
            return int(episode_seed) * 1000 + obs_counter["i"]

        # ---- unit execution helpers
        def pick_unit(arm, obj, est_ref):
            """Returns dict(ok, xy, attempts, retries, grasp_checks, obs)."""
            out = dict(ok=False, xy=None, attempts=0, retries=0, obs=[], grasp_checks=[])
            xy = (est_objs[obj][0] / 100.0, est_objs[obj][1] / 100.0)
            move_to_w(ik, arm, [xy[0], xy[1], HOVER_Z], grip_open=1.0, w_rot=0.03)
            max_att = 1 + (self.max_pick_retries if use_closed_loop else 0)
            for att in range(max_att):
                out["attempts"] = att + 1
                if use_closed_loop:
                    res, info = self._obs_wrist(rp, m, d, arm, obj, xy, condition,
                                                next_obs_seed(), obs_counter["i"])
                    info["attempt"] = att
                    if res is not None:
                        xy = res
                        # wrist FK is unbiased -> update the object's initial
                        # position estimate (used for OFFSET_FROM self references)
                        est_ref[obj] = (xy[0] * 100.0, xy[1] * 100.0)
                        if att == 0:
                            move_to_w(ik, arm, [xy[0], xy[1], HOVER_Z], grip_open=1.0, w_rot=0.03)
                    out["obs"].append(info)
                move_to_w(ik, arm, [xy[0], xy[1], GRASP_Z], grip_open=1.0, w_rot=0.03)
                ik.set_gripper(arm, 0.0)
                ik.settle(18)
                move_to_w(ik, arm, [xy[0], xy[1], LIFT_Z], w_rot=0.03)
                if not use_closed_loop:
                    out["ok"] = True
                    break
                held, ginfo = self._grasp_check(rp, m, d, arm, obj, condition, next_obs_seed())
                ginfo["attempt"] = att
                out["grasp_checks"].append(ginfo)
                if held:
                    out["ok"] = True
                    break
                if att + 1 >= max_att:
                    break
                out["retries"] += 1
                ik.set_gripper(arm, 1.0)
                ik.settle(6)
                move_to_w(ik, arm, [xy[0], xy[1], HOVER_Z], grip_open=1.0, w_rot=0.03)
            out["xy"] = xy
            return out

        def do_handoff(src, dst, obj):
            """Hand-over above the basket.  Open loop: fixed hand-over pose with a
            calibrated R gripper z offset.  Closed loop: the R wrist camera
            re-observes the block held by L (image -> 3D: XY from bbox centre,
            height from apparent bbox size) and servos the R gripper onto the
            block body before closing."""
            hx, hy = HANDOFF_XY_M
            pe = {}
            pe["src_pre"] = move_to_w(ik, src, [hx - 0.06, hy, 0.22], w_rot=0.02)
            pe["src_H"] = move_to_w(ik, src, [hx, hy, HANDOFF_HZ], w_rot=0.02)
            pe["dst_pre"] = move_to_w(ik, dst, [hx + 0.06, hy, 0.24], grip_open=1.0, w_rot=0.02)
            r_target = [hx, hy, HANDOFF_HZ + HANDOFF_R_DZOL]
            if use_closed_loop:
                # Closed-loop hand-off: the block is held by the L gripper, so its
                # centre is known from L-arm proprioception (TCP FK + tool axis *
                # 2.65 cm) and is cross-checked with the R wrist camera image.
                cpos, cR, cfov = cam_pose(m, d, "%s_wristcam" % dst)
                Rl = ik.d.site_xmat[ik.sid[src]].reshape(3, 3).copy()
                ltcp = ik.d.site_xpos[ik.sid[src]].copy()
                bc = ltcp + Rl[:, 2] * 0.0265
                cpos2, cR2, cfov2 = cpos, cR, cfov
                w_m = 2.0 * S.OBJ_HALF_M[obj][0]
                det3 = None
                for fr in range(2):
                    imw, spec = self._render_wrist(rp, d, "%s_wristcam" % dst, condition,
                                                   int(episode_seed) * 7 + 66 + len(events) + fr)
                    det3 = perc.detect_wrist_block_3d(imw, perc.KIND_OF[obj], cpos2, cR2, cfov2,
                                                      (hx, hy), w_m, denoise=True)
                    if det3["found"]:
                        break
                vis_world = None
                if det3 is not None and det3["found"]:
                    bx, by, ztop = det3["world"]
                    vis_world = [round(float(bx), 4), round(float(by), 4), round(float(ztop), 4)]
                    # plausibility gate vs proprioception
                    if math.hypot(bx - float(bc[0]), by - float(bc[1])) < 0.03 and abs(ztop - (bc[2] + 0.025)) < 0.03:
                        bc = np.array([bx, by, ztop - S.OBJ_HALF_M[obj][2]], dtype=float)
                pe["handoff_vis"] = dict(found=bool(det3 is not None and det3["found"]),
                                         world=vis_world,
                                         proprio_block_center=[round(float(v), 4) for v in bc])
                # R gripper approach: try the nominal point and, if no pad contact
                # with the held block is sensed after closing, small offset probes
                # while L keeps holding the block.
                base = np.array([bc[0], bc[1], float(ltcp[2]) - 0.036], dtype=float)
                offsets = [(0, 0, 0), (0, 0, -0.012), (0, 0, 0.012), (0.012, 0, 0), (-0.012, 0, 0),
                           (0, 0.012, 0), (0, -0.012, 0)]
                acq = None
                for k, (ox, oy, oz) in enumerate(offsets):
                    cand = [float(base[0] + ox), float(base[1] + oy), float(base[2] + oz)]
                    e_h = move_to_w(ik, dst, cand, grip_open=1.0, w_rot=0.02)
                    ik.set_gripper(dst, 0.0)
                    ik.settle(22)
                    nc = self._pad_contact(m, d, dst, obj)
                    if acq is None or nc > acq["contacts"]:
                        acq = dict(k=k, target=cand, contacts=nc, err=round(float(e_h), 4))
                    if nc > 0:
                        break
                    ik.set_gripper(dst, 1.0)
                    ik.settle(6)
                    move_to_w(ik, dst, [hx + 0.06, hy, 0.24], grip_open=1.0, w_rot=0.02)
                pe["acq"] = acq
                r_target = acq["target"]
            else:
                pe["dst_H"] = move_to_w(ik, dst, r_target, grip_open=1.0, w_rot=0.02)
                ik.set_gripper(dst, 0.0)
                ik.settle(20)
            ik.set_gripper(src, 1.0)
            ik.settle(15)
            pe["src_ret"] = move_to_w(ik, src, [hx - 0.10, hy, HANDOFF_HZ + 0.06],
                                      grip_open=1.0, w_rot=0.02)
            hold_home(ik, src)
            cur_r = ik.d.site_xpos[ik.sid[dst]]
            pe["dst_up"] = move_to_w(ik, dst, [float(cur_r[0]), float(cur_r[1]),
                                               max(float(r_target[2]) + 0.10, 0.24)],
                                     w_rot=0.02)
            return {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                    for k, v in pe.items()}

        def place_once(arm, obj, tx_cm, ty_cm, drop_z, lift_first=False):
            tx, ty = tx_cm / 100.0, ty_cm / 100.0
            pe = {}
            spd = 3.5
            if lift_first:
                cur = ik.d.site_xpos[ik.sid[arm]]
                pe["pre_lift"] = move_to_w(ik, arm, [float(cur[0]), float(cur[1]), PLACE_UP_Z],
                                           w_rot=0.03, max_deg_per_tick=spd)
            pe["to_target"] = move_to_w(ik, arm, [tx, ty, PLACE_HOVER_Z], w_rot=0.03, max_deg_per_tick=spd)
            pe["down"] = move_to_w(ik, arm, [tx, ty, drop_z], w_rot=0.03, max_deg_per_tick=spd)
            ik.set_gripper(arm, 1.0)
            ik.settle(15)
            pe["up"] = move_to_w(ik, arm, [tx, ty, PLACE_UP_Z], grip_open=1.0, w_rot=0.03)
            return {k: round(float(v), 4) for k, v in pe.items()}

        def verify_place_wrist(arm, obj, tx_cm, ty_cm, kind, drop_z):
            """Post-place visual check: move the arm to a side-offset observation
            pose above the target (so the gripper itself does not occlude the
            block in the eye-in-hand camera) and re-detect the block."""
            dx = -0.10 if arm == "L" else 0.10
            move_to_w(ik, arm, [tx_cm / 100.0 + dx, ty_cm / 100.0, PLACE_UP_Z],
                      grip_open=1.0, w_rot=0.03)
            cpos, cR, cfov = cam_pose(m, d, "%s_wristcam" % arm)
            prior = (tx_cm / 100.0, ty_cm / 100.0)
            res = None
            for fr in range(3):
                im, spec = self._render_wrist(rp, d, "%s_wristcam" % arm, condition,
                                              int(episode_seed) * 7 + 55 + len(events) + fr)
                res = perc.detect_wrist_block(im, perc.KIND_OF[obj], cpos, cR, cfov, prior,
                                              denoise=True, roi_half=240, min_area=800,
                                              z_plane=perc.Z_TOP[obj])
                if res["found"]:
                    break
            if not res["found"]:
                return False, None, None
            wx, wy = res["world"][0] * 100.0, res["world"][1] * 100.0
            if kind == "PLACE_IN":
                bx, by = est_basket
                sx_c, sy_c, _ = P.SIZES_CM["white_basket"]
                inside = (abs(wx - bx) < sx_c / 2.0 - 2.0) and (abs(wy - by) < sy_c / 2.0 - 2.0)
                err = math.hypot(wx - bx, wy - by)
                return bool(inside), round(err, 2), [round(wx, 2), round(wy, 2)]
            err = math.hypot(wx - tx_cm, wy - ty_cm)
            return bool(err < POST_PLACE_TOL_CM), round(err, 2), [round(wx, 2), round(wy, 2)]

        # ---- run the parsed units
        unit_logs = []
        i = 0
        unit_idx = 0
        while i < len(steps):
            st = steps[i]
            if st[0] != "PICK":
                break
            arm0, obj = st[1], st[2]
            j = i + 1
            handoff = None
            if j < len(steps) and steps[j][0] == "HANDOFF":
                handoff = steps[j]
                j += 1
            ps = steps[j]
            arm_place = handoff[2] if handoff else arm0
            est_ref = {k: (float(v[0]), float(v[1])) for k, v in est_objs.items()}
            # resolve placement target from current estimates
            if ps[0] == "PLACE_IN":
                cont = ps[2]
                tx_cm, ty_cm, kind = resolve_target_xy_cm(arm_place, obj, ("PLACE_IN", cont),
                                                          est_ref, est_basket)
                drop_z = DROP_Z_IN_BASKET if cont == "white_basket" else 0.135
            else:
                tgt = ps[3]
                tx_cm, ty_cm, kind = resolve_target_xy_cm(arm_place, obj, tgt, est_ref, est_basket)
                drop_z = DROP_Z_TABLE
            ulog = dict(unit=unit_idx, pick=list(st), handoff=handoff, place=list(ps),
                        arm_pick=arm0, arm_place=arm_place, obj=obj,
                        target_xy_cm=[round(tx_cm, 2), round(ty_cm, 2)], kind=kind,
                        drop_z=drop_z, retries=0, place_retries=0)
            if obj not in est_objs:
                ulog.update(ok=False, error="object not in scene")
                unit_logs.append(ulog)
                i = j + 1
                unit_idx += 1
                continue
            # ---- pick (+ optional handoff + place), with local retry on failure
            ok_all = False
            while True:
                pk = pick_unit(arm0, obj, est_ref)
                ulog["retries"] += pk["retries"]
                ulog["last_pick"] = pk
                if not pk["ok"]:
                    ulog.update(ok=False, stage="pick_failed")
                    break
                handoff_info = None
                if handoff is not None:
                    handoff_info = do_handoff(handoff[1], handoff[2], obj)
                    if use_closed_loop:
                        held, ginfo = self._grasp_check(rp, m, d, handoff[2], obj, condition,
                                                       next_obs_seed())
                        handoff_info["dst_held"] = held
                        handoff_info["dst_held_info"] = ginfo
                        if not held:
                            ulog.update(ok=False, stage="handoff_failed", handoff=handoff_info)
                            break
                ulog["handoff_info"] = handoff_info
                pl = place_once(arm_place, obj, tx_cm, ty_cm, drop_z, lift_first=(handoff is not None))
                ulog["place_info"] = pl
                if not use_closed_loop:
                    park_arm(ik, arm_place)
                    ulog["ok"] = True
                    ok_all = True
                    break
                # ---- post-place visual verification (wrist cam at the up pose)
                v_ok, v_err, v_xy = verify_place_wrist(arm_place, obj, tx_cm, ty_cm, kind, drop_z)
                ulog["place_check"] = dict(ok=v_ok, err_cm=v_err, block_xy_cm=v_xy)
                park_arm(ik, arm_place)
                if v_ok:
                    ulog["ok"] = True
                    ok_all = True
                    break
                # failed -> re-observe + local retry within the per-PICK budget
                if ulog["retries"] >= self.max_pick_retries:
                    ulog.update(ok=False, stage="place_failed")
                    break
                ulog["place_retries"] += 1
                ulog["retries"] += 1
                # re-observe the block where it actually ended up (wrist at hover)
                move_to_w(ik, arm_place, [tx_cm / 100.0, ty_cm / 100.0, HOVER_Z],
                          grip_open=1.0, w_rot=0.03)
                res, info = self._obs_wrist(rp, m, d, arm_place, obj,
                                            (tx_cm / 100.0, ty_cm / 100.0), condition,
                                            next_obs_seed(), obs_counter["i"], allow_recenter=False)
                info["stage"] = "place_retry_reobserve"
                ulog["last_pick"]["obs"].append(info)
                park_arm(ik, arm_place)
                if res is not None:
                    est_ref[obj] = (res[0] * 100.0, res[1] * 100.0)
                else:
                    est_ref[obj] = (tx_cm, ty_cm)
            ulog["ok"] = bool(ok_all)
            unit_logs.append(ulog)
            i = j + 1
            unit_idx += 1

        ik.settle(10)
        # ---- ground-truth goal evaluation (scoring only)
        goals = []
        true_basket_cm = true_init_cm["white_basket"]
        k = 0
        while k < len(steps):
            st = steps[k]
            arm_g = st[1]
            obj = st[2]
            m2 = k + 1
            if m2 < len(steps) and steps[m2][0] == "HANDOFF":
                arm_g = steps[m2][2]
                m2 += 1
            ps = steps[m2]
            p = ik.body_pos(obj) * 100.0
            if ps[0] == "PLACE_IN":
                cont = ps[2]
                arr = ik.body_pos(cont) * 100.0
                sx_c, sy_c, h = P.SIZES_CM[cont]
                ok = (abs(p[0] - arr[0]) < sx_c / 2.0 - 1.5 and abs(p[1] - arr[1]) < sy_c / 2.0 - 1.5
                      and p[2] < h + 3.0)
                goals.append(dict(kind="PLACE_IN", obj=obj, container=cont, achieved=bool(ok),
                                  final_xy_cm=[round(float(p[0]), 2), round(float(p[1]), 2)],
                                  final_z_cm=round(float(p[2]), 2),
                                  cont_xy_cm=[round(float(arr[0]), 2), round(float(arr[1]), 2)]))
            else:
                tgt = ps[3]
                tx, ty, kind = resolve_target_xy_cm(arm_g, obj, tgt, true_init_cm, true_basket_cm)
                err = math.hypot(p[0] - tx, p[1] - ty)
                released = float(ik.d.ctrl[ik.aid[arm_g][6]]) > 0.02
                ok = err < 3.0 and p[2] < 12.0 and released
                goals.append(dict(kind="PLACE_AT:" + kind, obj=obj, achieved=bool(ok),
                                  target_xy_cm=[round(float(tx), 2), round(float(ty), 2)],
                                  final_xy_cm=[round(float(p[0]), 2), round(float(p[1]), 2)],
                                  err_cm=round(float(err), 2), final_z_cm=round(float(p[2]), 2),
                                  released=bool(released)))
            k = m2 + 1
        goals_ok = bool(goals) and all(g["achieved"] for g in goals)
        # failure attribution between planning and execution
        if (semantic_ok is False):
            stage = "planner_semantic_error"
        elif (not goals_ok) or (not all(u["ok"] for u in unit_logs)):
            stage = "execution_failure"
        else:
            stage = "success"
        rec.update(
            success=bool(goals_ok and all(u.get("ok", False) for u in unit_logs) and
                         (semantic_ok is not False)),
            goals_ok=bool(goals_ok), goals=goals, units=unit_logs,
            stage=stage,
            retries=int(sum(u.get("retries", 0) for u in unit_logs)),
            pick_retries=int(sum(max(0, u.get("retries", 0) - u.get("place_retries", 0)) for u in unit_logs)),
            place_retries=int(sum(u.get("place_retries", 0) for u in unit_logs)),
            n_obs=int(1 + obs_counter["i"]),
            final_positions_cm={b: [round(float(v[0] * 100), 2), round(float(v[1] * 100), 2),
                                    round(float(v[2] * 100), 2)] for b, v in
                                ((b, ik.body_pos(b)) for b in list(S.OBJ_HALF_M) + ["white_basket"])},
            sim_time_s=round(float(d.time), 2),
            wall_time_s=round(time.time() - t_wall0, 2),
        )
        if snapshot_prefix:
            from PIL import Image
            rec["snapshots"] = {}
            for cam in ("topcam", "persp"):
                try:
                    im = rp.render(d, cam)
                except Exception:
                    continue
                fn = "%s_%s.png" % (snapshot_prefix, cam)
                Image.fromarray(im).save(fn)
                rec["snapshots"][cam] = fn
        rp.close()
        return rec
