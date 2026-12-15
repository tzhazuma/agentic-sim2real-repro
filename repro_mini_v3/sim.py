"""Lightweight 2.5D tabletop manipulation simulator for a mechanism-level
reproduction of RoMA (environment scaling + verifier filtering + camera
geometry closed-loop policy) and RoboExpand (single-demo -> layout/visual
expansion).

Pure numpy.  World: a flat table z=0, 4 objects (movable A, reference B,
landmark M, distractor D), a pinhole camera looking at the table.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

W, H = 160, 120
RELATIONS = ["on_top", "inside", "stacking", "orientation", "placement"]
TOL = {"on_top": 0.045, "inside": 0.035, "stacking": 0.028,
       "orientation": 0.030, "placement": 0.032}
YAW_TOL_DEG = {"stacking": 12.0, "orientation": 10.0, "placement": 15.0}
ORIENT_OFFSET = 0.14
BOUND_X = (-0.30, 0.30)
BOUND_Y = (-0.24, 0.24)

PALETTE = np.array([
    [0.85, 0.20, 0.20],  # red
    [0.20, 0.45, 0.85],  # blue
    [0.20, 0.75, 0.30],  # green
    [0.92, 0.80, 0.20],  # yellow
    [0.65, 0.30, 0.80],  # purple
    [0.20, 0.80, 0.80],  # cyan
], dtype=np.float32)

RADII = {"A": 0.035, "B": 0.050, "M": 0.045, "D": 0.040}
OBJ_KEYS = ["A", "B", "M", "D"]

def fixed_nominal_camera():
    return camera_from_angles(260.0, 260.0, 80.0, 60.0, np.deg2rad(45.0),
                              np.deg2rad(55.0), 1.10, [0.0, 0.0, 0.0])


# Observation layout for the geometry model
REL_SLICE = slice(0, 5)
COLA_SLICE = slice(5, 11)
COLB_SLICE = slice(11, 17)
CAM_SLICE = slice(17, 33)     # 4 intrinsics + 3 cam pos + 9 rotation entries
ROBOT_SLICE = slice(33, 39)
DET_START = 39                # 4 detections x 11 dims = 44 -> dim 83
N_DET = 4
DET_DIM = 11
OBS_DIM_GEOM = 83
OBS_DIM_PIXEL = 67
DET_START_PIXEL = 23          # 5 + 6 + 6 + 6 robot = 23


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap_pi_half(a):
    """Yaw is symmetric modulo pi (squares / rectangles)."""
    return np.mod(a, np.pi)


def angle_diff_mod_pi(a, b):
    d = np.mod(a - b, np.pi)
    return np.minimum(d, np.pi - d)


def unit(angle):
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------
@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    pos: np.ndarray        # (3,)
    right: np.ndarray      # (3,)
    up: np.ndarray         # (3,)
    forward: np.ndarray    # (3,)

    def project(self, xy, z=0.0):
        p = np.array([xy[0], xy[1], z], dtype=np.float64) - self.pos
        xc = float(np.dot(self.right, p))
        yc = float(np.dot(self.up, p))
        zc = float(np.dot(self.forward, p))
        u = self.cx + self.fx * xc / max(zc, 1e-6)
        v = self.cy - self.fy * yc / max(zc, 1e-6)
        return np.array([u, v]), zc


def camera_from_angles(fx, fy, cx, cy, az, el, radius, look_at):
    look_at = np.array(look_at, dtype=np.float64)
    pos = look_at + radius * np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    forward = look_at - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return Camera(float(fx), float(fy), float(cx), float(cy), pos,
                  right, up, forward)


def sample_camera(rng, mode="default"):
    if mode == "default":
        az = np.deg2rad(45.0 + rng.normal(0, 2.0))
        el = np.deg2rad(55.0 + rng.normal(0, 1.5))
        r = 1.10 + rng.normal(0, 0.02)
        fx = 260.0 + rng.normal(0, 3.0)
        cx = 80.0 + rng.normal(0, 1.0)
        cy = 60.0 + rng.normal(0, 1.0)
        look = [rng.normal(0, 0.01), rng.normal(0, 0.01), 0.0]
    elif mode == "perturb":
        az = np.deg2rad(45.0 + rng.uniform(-15.0, 15.0))
        el = np.deg2rad(55.0 + rng.uniform(-8.0, 8.0))
        r = 1.10 + rng.uniform(-0.12, 0.12)
        fx = 260.0 * rng.uniform(0.88, 1.12)
        cx = 80.0 + rng.uniform(-6.0, 6.0)
        cy = 60.0 + rng.uniform(-4.0, 4.0)
        look = [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.0]
    elif mode == "ood":
        az = np.deg2rad(45.0 + rng.uniform(18.0, 28.0))
        el = np.deg2rad(55.0 + rng.uniform(-12.0, -6.0))
        r = 1.10 * rng.uniform(1.08, 1.20)
        fx = 260.0 * rng.uniform(1.08, 1.20)
        cx = 80.0 + rng.uniform(4.0, 8.0)
        cy = 60.0 + rng.uniform(-5.0, 5.0)
        look = [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.0]
    else:
        raise ValueError(mode)
    fy = fx * (1.0 + rng.normal(0, 0.005))
    return camera_from_angles(fx, fy, cx, cy, az, el, r, look)


def camera_vector(cam: Camera):
    R = np.stack([cam.right, cam.up, cam.forward], axis=0)
    return np.array([cam.fx / 260.0, cam.fy / 260.0, cam.cx / 80.0, cam.cy / 60.0,
                     *(cam.pos / 1.5), *R.reshape(-1)], dtype=np.float32)


FIXED_NOMINAL_CAM_VEC = camera_vector(fixed_nominal_camera())


def unproject_from_vector(cam_vec, u_norm, v_norm, z_plane=0.0):
    """Analytic pixel -> table-plane ray intersection (closed-loop geometry)."""
    fx = cam_vec[0] * 260.0
    fy = cam_vec[1] * 260.0
    cx = cam_vec[2] * 80.0
    cy = cam_vec[3] * 60.0
    pos = cam_vec[4:7] * 1.5
    R = cam_vec[7:16].reshape(3, 3)
    right, up, forward = R[0], R[1], R[2]
    u = u_norm * W
    v = v_norm * H
    xc = (u - cx) / fx
    yc = -(v - cy) / fy
    d = right * xc + up * yc + forward * 1.0
    t = (z_plane - pos[2]) / d[2]
    return (pos + t * d)[:2]


# ----------------------------------------------------------------------------
# Visual perturbations
# ----------------------------------------------------------------------------
def sample_visual(rng, mode="default"):
    if mode == "default":
        return {"brightness": float(rng.uniform(0.98, 1.02)),
                "tint": np.ones(3) + rng.normal(0, 0.01, 3)}
    if mode == "perturb":
        return {"brightness": float(rng.uniform(0.75, 1.25)),
                "tint": rng.uniform(0.85, 1.15, 3)}
    if mode == "ood":
        return {"brightness": float(rng.uniform(0.68, 1.32)),
                "tint": rng.uniform(0.80, 1.20, 3)}
    raise ValueError(mode)


# ----------------------------------------------------------------------------
# Scenes, tasks, checkers
# ----------------------------------------------------------------------------
def _in_bounds(p, margin=0.03):
    return (BOUND_X[0] - margin <= p[0] <= BOUND_X[1] + margin and
            BOUND_Y[0] - margin <= p[1] <= BOUND_Y[1] + margin)


def base_target(scene, relation):
    pos = scene["pos"]
    yaw = scene["yaw"]
    if relation in ("on_top", "inside", "stacking"):
        return pos["B"].copy(), (yaw["B"] if relation == "stacking" else None)
    if relation == "orientation":
        t = pos["B"] + ORIENT_OFFSET * unit(yaw["B"])
        return t, yaw["B"]
    if relation == "placement":
        return pos["M"].copy(), yaw["M"]
    raise ValueError(relation)


def sample_scene(rng, relation, colors=None):
    for _ in range(2000):
        B = np.array([rng.uniform(-0.27, 0.27), rng.uniform(-0.21, 0.21)])
        yawB = float(rng.uniform(0, np.pi))
        tgt, _ = base_target({"pos": {"B": B}, "yaw": {"B": yawB}}, relation) \
            if relation != "placement" else (None, None)
        if relation != "placement" and not _in_bounds(tgt, margin=0.04):
            continue
        # landmark
        ok = False
        for _ in range(300):
            M = np.array([rng.uniform(-0.30, 0.30), rng.uniform(-0.24, 0.24)])
            if np.linalg.norm(M - B) < 0.18:
                continue
            if relation != "placement" and np.linalg.norm(M - tgt) < 0.16:
                continue
            ok = True
            break
        if not ok:
            continue
        tgt_final = M if relation == "placement" else tgt
        # distractor
        ok = False
        for _ in range(300):
            D = np.array([rng.uniform(-0.30, 0.30), rng.uniform(-0.24, 0.24)])
            if np.linalg.norm(D - B) < 0.15 or np.linalg.norm(D - M) < 0.15:
                continue
            if np.linalg.norm(D - tgt_final) < 0.18:
                continue
            ok = True
            break
        if not ok:
            continue
        # movable object start
        ok = False
        for _ in range(400):
            A = np.array([rng.uniform(-0.30, 0.30), rng.uniform(-0.24, 0.24)])
            if np.linalg.norm(A - tgt_final) < 0.18 or np.linalg.norm(A - B) < 0.16:
                continue
            if np.linalg.norm(A - M) < 0.16 or np.linalg.norm(A - D) < 0.12:
                continue
            ok = True
            break
        if not ok:
            continue
        if colors is None:
            cols = rng.choice(len(PALETTE), size=4, replace=False)
        else:
            cols = np.array(colors, dtype=int)
        return {
            "pos": {"A": A, "B": B, "M": M, "D": D},
            "yaw": {"A": float(rng.uniform(0, np.pi)), "B": yawB,
                    "M": float(rng.uniform(0, np.pi)), "D": float(rng.uniform(0, np.pi))},
            "color": {k: int(cols[i]) for i, k in enumerate(OBJ_KEYS)},
            "radius": dict(RADII),
        }
    raise RuntimeError("failed to sample scene")


def resample_scene(scene, relation, rng):
    return sample_scene(rng, relation, colors=[scene["color"][k] for k in OBJ_KEYS])


def default_spec():
    return {"tol_scale": 1.0, "yaw_check": True, "pos_shift": np.zeros(2),
            "wrong_ref": False, "zero": False}


def available_bugs(relation):
    bugs = ["loose_tol", "loose_mild", "zero_tol"]
    if relation in YAW_TOL_DEG:
        bugs.append("no_yaw")
    if relation == "orientation":
        bugs.append("shifted_ref")
    if relation == "placement":
        bugs.append("wrong_ref")
    return bugs


def bug_spec(relation, bug, rng):
    spec = default_spec()
    if bug == "loose_tol":
        spec["tol_scale"] = 2.5
    elif bug == "loose_mild":
        # tolerance 1.2x: a bug the 1.5x-tolerance counterexamples cannot expose
        spec["tol_scale"] = 1.2
    elif bug == "zero_tol":
        spec["zero"] = True
    elif bug == "no_yaw":
        spec["yaw_check"] = False
    elif bug == "shifted_ref":
        ang = rng.uniform(0, 2 * np.pi)
        spec["pos_shift"] = 0.08 * unit(ang)
    elif bug == "wrong_ref":
        spec["wrong_ref"] = True
    elif bug != "none":
        raise ValueError(bug)
    return spec


def checker_target(scene, relation, spec):
    pos, yaw_ref = base_target(scene, relation)
    if spec["wrong_ref"]:
        pos = scene["pos"]["B"].copy()
        yaw_ref = scene["yaw"]["B"]
    pos = pos + spec["pos_shift"]
    return pos, yaw_ref


def check_state(state, scene, relation, spec, return_margin=False):
    """The (possibly buggy) success checker stored inside an environment."""
    if spec["zero"]:
        return (False, {}) if return_margin else False
    target, yaw_ref = checker_target(scene, relation, spec)
    tol = TOL[relation] * spec["tol_scale"]
    pos_err = float(np.linalg.norm(np.asarray(state["pos"]) - target))
    ok = pos_err <= tol
    yaw_ok = True
    yaw_err = 0.0
    if relation in YAW_TOL_DEG and spec["yaw_check"] and yaw_ref is not None:
        yaw_err = float(angle_diff_mod_pi(state["yaw"], yaw_ref))
        yaw_ok = yaw_err <= np.deg2rad(YAW_TOL_DEG[relation])
        ok = ok and yaw_ok
    if return_margin:
        return ok, {"pos_err": pos_err, "yaw_err": yaw_err, "tol": tol}
    return bool(ok)


def true_check(state, scene, relation):
    return check_state(state, scene, relation, default_spec())


def make_state(pos, yaw):
    return {"pos": np.asarray(pos, dtype=np.float64).copy(),
            "yaw": float(wrap_pi_half(yaw))}


def make_program(idx, relation, scene, bug, rng, camera=None, visual=None):
    spec = bug_spec(relation, bug, rng)
    tgt, yaw_ref = base_target(scene, relation)
    goal_yaw = yaw_ref if yaw_ref is not None else 0.0
    goal_state = make_state(tgt, goal_yaw)
    # near-miss counterexamples (1.5x tolerance position error, 2.2x yaw error)
    tol = TOL[relation]
    cex = []
    a1 = rng.uniform(0, 2 * np.pi)
    a2 = rng.uniform(0, 2 * np.pi)
    cex.append(make_state(tgt + 1.5 * tol * unit(a1), goal_yaw))
    if relation in YAW_TOL_DEG:
        yaw_nm = yaw_ref + np.deg2rad(2.2 * YAW_TOL_DEG[relation])
        cex.append(make_state(tgt, yaw_nm))
    else:
        cex.append(make_state(tgt + 1.9 * tol * unit(a2), rng.uniform(0, np.pi)))
    cex.append(make_state(tgt + 2.8 * tol * unit(a2 + 1.3), goal_yaw + 1.1))
    prog = {
        "idx": int(idx),
        "relation": relation,
        "scene": scene,
        "bug": bug,
        "spec": spec,
        "goal_state": goal_state,
        "counterexamples": cex,
        "camera": camera if camera is not None else sample_camera(rng, "default"),
        "visual": visual if visual is not None else sample_visual(rng, "default"),
    }
    prog["verified"] = bool(verify_env(prog)["passed"])
    return prog


MULTISCALE_POS_SCALES = (1.02, 1.08, 1.20, 1.35, 1.50, 1.90, 2.20, 2.50, 2.80)
MULTISCALE_YAW_SCALES = (1.02, 1.10, 1.20, 1.50, 2.20)
MULTISCALE_N_ANGLES = 8
MULTISCALE_N_RANDOM = 12


def multiscale_probes(program):
    """Counterexample search targets: a radial sweep just outside the true
    tolerance plus random target perturbations.  All probes are strictly
    infeasible under the true checker (radius >= 1.02 * TOL, yaw error >=
    1.02 * YAW_TOL), so a correct checker rejects every one of them."""
    scene = program["scene"]
    rel = program["relation"]
    tgt, yaw_ref = base_target(scene, rel)
    goal_yaw = yaw_ref if yaw_ref is not None else 0.0
    tol = TOL[rel]
    probes = []
    for s in MULTISCALE_POS_SCALES:
        for a_i in range(MULTISCALE_N_ANGLES):
            ang = 2 * np.pi * a_i / MULTISCALE_N_ANGLES
            probes.append(make_state(tgt + s * tol * unit(ang), goal_yaw))
    if rel in YAW_TOL_DEG:
        for s in MULTISCALE_YAW_SCALES:
            dyaw = np.deg2rad(s * YAW_TOL_DEG[rel])
            probes.append(make_state(tgt, goal_yaw + dyaw))
            probes.append(make_state(tgt, goal_yaw - dyaw))
    # random target perturbations (deterministic per program)
    rng = np.random.default_rng(700000 + int(program.get("idx", 0)))
    for _ in range(MULTISCALE_N_RANDOM):
        r = rng.uniform(1.02, 3.0) * tol
        ang = rng.uniform(0, 2 * np.pi)
        if rel in YAW_TOL_DEG:
            yaw = goal_yaw + rng.uniform(-2.5, 2.5) * np.deg2rad(YAW_TOL_DEG[rel])
        else:
            yaw = rng.uniform(0, np.pi)
        probes.append(make_state(tgt + r * unit(ang), yaw))
    return probes


def verify_env(program, mode="fixed", return_probes=False):
    """Verifier: start=False, goal=True, all counterexamples=False.

    mode="fixed": original verifier (the 3 stored near-miss counterexamples).
    mode="multiscale": original checks + multi-scale radial/yaw sweep +
    random target perturbation counterexample search."""
    scene = program["scene"]
    rel = program["relation"]
    spec = program["spec"]
    start = make_state(scene["pos"]["A"], scene["yaw"]["A"])
    r = {"start_false": not check_state(start, scene, rel, spec),
         "goal_true": check_state(program["goal_state"], scene, rel, spec),
         "cex_false": all(not check_state(c, scene, rel, spec)
                          for c in program["counterexamples"])}
    if mode == "multiscale":
        probes = multiscale_probes(program)
        r["multiscale_false"] = all(not check_state(c, scene, rel, spec)
                                    for c in probes)
    out = {"passed": all(r.values()), "checks": r}
    if return_probes:
        out["probes"] = probes if mode == "multiscale" else []
    return out


def sample_raw_program(idx, rng, bug_prob=0.4, relation=None):
    rel = relation if relation is not None else RELATIONS[idx % len(RELATIONS)]
    scene = sample_scene(rng, rel)
    if rng.random() < bug_prob:
        bug = str(rng.choice(available_bugs(rel)))
    else:
        bug = "none"
    return make_program(idx, rel, scene, bug, rng)


def generate_verified(n, rng, bug_prob=0.4, max_trials=None, verifier="fixed"):
    """Keep drawing raw programs until n pass the verifier (relation-balanced)."""
    max_trials = max_trials or 60 * n
    out = []
    trials = 0
    attempts = 0
    while len(out) < n:
        if trials >= max_trials:
            raise RuntimeError(f"could not generate {n} verified envs")
        rel = RELATIONS[attempts % len(RELATIONS)]
        attempts += 1
        p = sample_raw_program(trials, rng, bug_prob=bug_prob, relation=rel)
        trials += 1
        if p["bug"] == "loose_mild" and verifier == "multiscale":
            pass
        passed = p["verified"] if verifier == "fixed" else verify_env(p, mode="multiscale")["passed"]
        if passed:
            p["verified"] = True
            p["idx"] = len(out)
            p["relation"] = rel
            out.append(p)
    return out, trials


def expert_plan(program, rng, mode="sample"):
    """Scripted expert: sample candidate goals, accept the first the
    environment's own checker accepts.  Buggy checkers therefore produce
    corrupted demonstration labels."""
    rel = program["relation"]
    scene = program["scene"]
    spec = program["spec"]
    bug = program["bug"]
    tol = TOL[rel]
    tgt, yaw_ref = checker_target(scene, rel, spec)
    ys = yaw_ref if yaw_ref is not None else 0.0
    if bug == "zero_tol":
        bt, by = base_target(scene, rel)
        return make_state(bt, by if by is not None else rng.uniform(0, np.pi))
    for _ in range(400):
        if bug == "loose_tol":
            r = 3.2 * tol * np.sqrt(rng.random())
            ang = rng.uniform(0, 2 * np.pi)
            off = r * unit(ang)
            yaw = ys + (rng.uniform(-0.5, 0.5) * np.deg2rad(YAW_TOL_DEG[rel])
                        if yaw_ref is not None else 0.0)
        elif bug == "loose_mild":
            r = 1.6 * tol * np.sqrt(rng.random())
            ang = rng.uniform(0, 2 * np.pi)
            off = r * unit(ang)
            yaw = ys + (rng.uniform(-0.5, 0.5) * np.deg2rad(YAW_TOL_DEG[rel])
                        if yaw_ref is not None else 0.0)
        elif bug == "no_yaw":
            off = rng.normal(0, 0.2 * tol, 2)
            yaw = ys + rng.uniform(-np.deg2rad(50.0), np.deg2rad(50.0))
        else:  # clean, shifted_ref, wrong_ref
            off = rng.normal(0, 0.2 * tol, 2)
            yaw = (ys + rng.normal(0, np.deg2rad(YAW_TOL_DEG[rel] * 0.25))
                   if yaw_ref is not None else rng.uniform(0, np.pi))
        st = make_state(tgt + off, yaw)
        if check_state(st, scene, rel, spec):
            return st
    return make_state(tgt, ys)


def is_label_corrupted(state, program):
    return not true_check(state, program["scene"], program["relation"])


# ----------------------------------------------------------------------------
# Observation rendering
# ----------------------------------------------------------------------------
def render_observation(program, rng, camera=None, visual=None, noise_scale=1.0,
                       shuffle=True):
    scene = program["scene"]
    rel = program["relation"]
    cam = camera if camera is not None else program["camera"]
    vis = visual if visual is not None else program["visual"]
    colA = scene["color"]["A"]
    colB_query = scene["color"]["M"] if rel == "placement" else scene["color"]["B"]
    rows = []
    for key in OBJ_KEYS:
        xy = scene["pos"][key]
        uv, depth = cam.project(xy, z=0.0)
        uv = uv + rng.normal(0, 0.5 * noise_scale, 2)
        un, vn = uv[0] / W, uv[1] / H
        size_norm = float(np.clip(2.0 * scene["radius"][key] * cam.fx / depth / W, 0, 1))
        rgb_base = PALETTE[scene["color"][key]]
        rgb = np.clip(rgb_base * vis["brightness"] * vis["tint"]
                      * (1.0 + rng.normal(0, 0.02 * noise_scale, 3)), 0, 1)
        yaw_meas = scene["yaw"][key] + rng.normal(0, np.deg2rad(1.5) * noise_scale)
        c2, s2 = np.cos(2 * yaw_meas), np.sin(2 * yaw_meas)
        simA = cosine_sim(rgb, PALETTE[colA])
        simB = cosine_sim(rgb, PALETTE[colB_query])
        rows.append([un, vn, size_norm, rgb[0], rgb[1], rgb[2], c2, s2, 1.0, simA, simB])

    if shuffle:
        perm = rng.permutation(N_DET)
    else:
        perm = np.arange(N_DET)
    det = np.array([rows[i] for i in perm], dtype=np.float32)
    det_uv = det[:, :2].copy()
    anchor_key = 2 if rel == "placement" else 1
    anchor_slot = int(np.where(perm == anchor_key)[0][0])

    rel_oh = np.zeros(5, dtype=np.float32)
    rel_oh[RELATIONS.index(rel)] = 1.0
    colA_oh = np.zeros(6, dtype=np.float32)
    colA_oh[colA] = 1.0
    colB_oh = np.zeros(6, dtype=np.float32)
    colB_oh[colB_query] = 1.0
    cam_vec = camera_vector(cam)
    a_xy = scene["pos"]["A"]
    yawA = scene["yaw"]["A"]
    robot = np.array([a_xy[0] / 0.5, a_xy[1] / 0.5, np.cos(2 * yawA), np.sin(2 * yawA),
                      0.2, 1.0], dtype=np.float32)
    obs = np.concatenate([rel_oh, colA_oh, colB_oh, cam_vec, robot, det.reshape(-1)])
    return obs.astype(np.float32), {"cam_vec": cam_vec.astype(np.float32),
                                    "det_uv": det_uv, "anchor_slot": anchor_slot,
                                    "camera": cam}


def pixel_obs_from_geom(obs_geom):
    """Drop camera features (indices 17:33) for the camera-unaware baseline."""
    obs_geom = np.asarray(obs_geom)
    return np.concatenate([obs_geom[..., :17], obs_geom[..., 33:]], axis=-1)


# ----------------------------------------------------------------------------
# Training sample construction
# ----------------------------------------------------------------------------
def demo_from_program(program, rng, camera=None, visual=None, noise_scale=1.0):
    """Run the scripted expert on an environment program and render the
    observation of the pre-action scene for behavior cloning."""
    rel = program["relation"]
    state = expert_plan(program, rng)
    corrupted = is_label_corrupted(state, program)
    obs, meta = render_observation(program, rng, camera=camera, visual=visual,
                                   noise_scale=noise_scale)
    cam_vec = meta["cam_vec"]
    anchor_slot = meta["anchor_slot"]
    u, v = meta["det_uv"][anchor_slot]
    p0 = unproject_from_vector(cam_vec, float(u), float(v), z_plane=0.0)
    target_xy = np.asarray(state["pos"], dtype=np.float32).copy()
    target_yaw = float(state["yaw"])
    return {
        "obs": obs,
        "anchor_slot": anchor_slot,
        "delta_xy": (target_xy - p0).astype(np.float32),
        "target_xy": target_xy,
        "target_yaw": target_yaw,
        "yaw_vec": np.array([np.cos(2 * target_yaw), np.sin(2 * target_yaw)], dtype=np.float32),
        "corrupted": bool(corrupted),
        "relation": rel,
        "cam_vec": cam_vec,
    }


def build_training_data(programs, rng, k=1, camera_mode="default", visual_mode="default",
                        use_perturb=False):
    """k=1 -> one demo per program.  k>1 -> base demo + (k-1) RoboExpand-style
    layout/visual/camera variations with expert replanning."""
    samples = []
    rel_idx = {r: i for i, r in enumerate(RELATIONS)}
    for pi, base in enumerate(programs):
        samples.append(demo_from_program(base, rng))
        for j in range(1, k):
            scene = resample_scene(base["scene"], base["relation"], rng)
            cam = sample_camera(rng, "perturb" if camera_mode == "perturb" else "default")
            vis = sample_visual(rng, "perturb" if visual_mode == "perturb" else "default")
            var = make_program(pi * 1000 + j, base["relation"], scene, base["bug"], rng,
                               camera=cam, visual=vis)
            if not var["verified"]:
                raise RuntimeError("variation of a verified program failed verification")
            samples.append(demo_from_program(var, rng))
    return samples


def build_eval_envs(n, seed=900000, bug_prob=0.4, verifier="fixed"):
    rng = np.random.default_rng(seed)
    envs, _ = generate_verified(n, rng, bug_prob=bug_prob, verifier=verifier)
    rng2 = np.random.default_rng(seed + 17)
    for e in envs:
        e["eval_camera_ood"] = sample_camera(rng2, "ood")
        e["eval_visual_ood"] = sample_visual(rng2, "ood")
    return envs
