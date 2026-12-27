# -*- coding: utf-8 -*-
"""E3 core: eye-in-hand wrist camera relative geometry, detectors, model fit, motion
primitives and the two control architectures G1 (global open-loop) / G2 (wrist relative
visual servoing).  All numbers come from real MuJoCo physics + rendering.

Only object geometry constants (block / basket dimensions from the scene model) and
robot proprioception (joint angles -> FK) are used.  No top-view camera calibration is
used by G2's relative measurement.
"""
import sys, os, math, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from scipy import ndimage as ndi
from ik_controller import DualPiperIK

ROOT = r"C:\Users\tzh03\Downloads\复现结果\免实验室相对视觉伺服_E3"
XML = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figs")

W, H = 640, 480
CX, CY = 320.0, 240.0
WRIST_FOVY = 90.0
WRIST_FY = CY / math.tan(math.radians(WRIST_FOVY) / 2.0)   # 240 px
TOPCAM_FOVY = 31.0
TOPCAM_FY = CY / math.tan(math.radians(TOPCAM_FOVY) / 2.0)  # 865.4 px

# Wrist camera mounting extrinsic relative to the TCP site (fixed by the mechanical
# structure; measured offline from the model: camera at z_link6=0.110, TCP at 0.112,
# camera quat rot_x(180deg)).  Does not depend on where the table / topcam is.
R_REL = np.diag([1.0, -1.0, -1.0])          # cam <- tcp : R_cam = R_tcp @ R_REL
P_REL = np.array([0.0, 0.0, -0.002])        # cam origin in TCP frame

# Scene geometry constants (object model, known offline; not a table calibration)
BLOCK_HALF = np.array([0.0233, 0.0280, 0.0257])
BLOCK_TOP_Z = 2 * BLOCK_HALF[2]             # 0.0514 (resting on table plane z=0)
BASKET_HALF_IN = (0.160, 0.190)             # inner cavity half extents
BASKET_FLOOR_Z = 0.005
BASE_YELLOW = (-0.2066, 0.0152)
BASE_BASKET = (0.0708, 0.0104)
JITTER_M = 0.02
DROP_OFFSET = (0.025, -0.050)               # nominal drop point relative to basket centre (L arm)

HOVER_Z = 0.11        # wrist observation/servo hover height over the block (IK-accurate, close-up)
APPROACH_Z_G1 = 0.14  # G1 uses the P1C reachable hover (global only, open loop)
GRASP_Z = 0.05
LIFT_Z = 0.21
CARRY_Z = 0.21        # carrying hover above the estimated basket centre
DROP_Z = 0.16
RETRACT_Z = 0.22
PARK_DEG = (-90.0, 0.0, -140.0, 0.0, 0.0, 0.0)

# G2 relative-measurement error budget: fixed 2 mm mounting-extrinsic bias in TCP frame
# (+ real rendered-image detection noise, + IK residual).  Never the 1-5 cm global offset.
REL_MEAS_BIAS_TCP = np.array([0.0014, 0.0014])
SERVO_GAIN = 0.9
SERVO_TOL = 0.003
SERVO_MAX_OBS = 4

# Local search pattern when the block is out of / clipped in the wrist FOV
def search_candidates():
    out = []
    for r, n in ((0.045, 8), (0.090, 8)):
        for k in range(n):
            th = 2 * math.pi * k / n
            out.append((r * math.cos(th), r * math.sin(th)))
    return out

SEED_JIT = 1000
SEED_DIR = 3000

# --------------------------------------------------------------------------------------
# camera geometry
# --------------------------------------------------------------------------------------

def cam_pose_from_tcp(tcp_pos, tcp_R):
    """Wrist camera pose (pos, R) from TCP pose via the fixed mounting extrinsic."""
    return tcp_pos + tcp_R @ P_REL, tcp_R @ R_REL


def project_point(cam_pos, cam_R, fy, pw, cx=CX, cy=CY):
    pc = cam_R.T @ (np.asarray(pw, float) - cam_pos)
    depth = -pc[2]
    u = cx + fy * pc[0] / depth
    v = cy - fy * pc[1] / depth
    return float(u), float(v), float(depth)


def pixel_ray_world(u, v, cam_R, fy, cx=CX, cy=CY):
    return cam_R @ np.array([(u - cx) / fy, -(v - cy) / fy, -1.0])


def pixel_relative_tcp(u, v, tcp_pos, tcp_R, z_plane):
    """Pixel (u,v) in the wrist camera + known horizontal plane height z_plane (world,
    from robot base frame) -> 3D point expressed in the TCP frame.

    Formula:  cam_pos = tcp + R_tcp @ P_REL ;  R_cam = R_tcp @ R_REL
              ray_w = R_cam @ [(u-cx)/fy, -(v-cy)/fy, -1]^T
              s = (z_plane - cam_pos_z) / ray_w_z ;  p_w = cam_pos + s * ray_w
              p_tcp = R_tcp^T (p_w - tcp)
    When the gripper is vertical (R_tcp z-axis = world -z) this reduces to
              x_tcp = (tcp_z - 0.0494) * (u-cx)/fy ,  y_tcp = (tcp_z - 0.0494) * (v-cy)/fy.
    """
    cam_pos, cam_R = cam_pose_from_tcp(tcp_pos, tcp_R)
    ray_w = pixel_ray_world(u, v, cam_R, WRIST_FY)
    s = (z_plane - cam_pos[2]) / ray_w[2]
    pw = cam_pos + s * ray_w
    return tcp_R.T @ (pw - tcp_pos)


# --------------------------------------------------------------------------------------
# colour detectors (adapted from P1C perception_p1c.py thresholds; verified on E3 renders)
# --------------------------------------------------------------------------------------

def colour_masks(im):
    a = im.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) / (mx + 1e-6)
    gr = G / (R + 1e-6)
    br = B / (R + 1e-6)
    yellow = (R > 28) & (gr > 0.63) & (gr < 0.95) & (br < 0.35) & (sat > 0.55)
    gray = (mn > 150) & ((mx - mn) < 16)
    return yellow, gray


def _components(mask, min_area):
    lab, n = ndi.label(mask)
    out = []
    if n == 0:
        return out
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < min_area:
            continue
        y0, y1 = sl[0].start, sl[0].stop - 1
        x0, x1 = sl[1].start, sl[1].stop - 1
        out.append(dict(area=area, bbox=(x0, y0, x1, y1), u=0.5 * (x0 + x1), v=0.5 * (y0 + y1)))
    out.sort(key=lambda c: -c["area"])
    return out


def detect_wrist_block(im, min_area=600):
    """Yellow block in the wrist camera: largest yellow connected component, bbox centre."""
    ym, _ = colour_masks(im)
    comps = _components(ym, min_area)
    if not comps:
        return None
    c = comps[0]
    x0, y0, x1, y1 = c["bbox"]
    c["clipped"] = bool(x0 <= 2 or y0 <= 2 or x1 >= W - 3 or y1 >= H - 3)
    c["clean"] = (not c["clipped"]) and c["area"] <= 120000
    return c


def _mask_centroid(mask, bbox):
    x0, y0, x1, y1 = bbox
    ys, xs = np.nonzero(mask[y0:y1 + 1, x0:x1 + 1])
    return float(xs.mean() + x0), float(ys.mean() + y0)


def detect_topcam(im):
    """Top-view colour detection of the yellow block and the white basket (as P1C)."""
    ym, gm = colour_masks(im)
    a = im.astype(np.float32)
    bright = ym & (a[..., 0] > 120)
    out = {"yellow": None, "basket": None}
    for mask, min_area, wlo in ((bright, 180, 12), (ym, 250, 10)):
        comps = [c for c in _components(mask, min_area)
                 if c["area"] <= 9000 and wlo <= (c["bbox"][2] - c["bbox"][0]) <= 80
                 and wlo <= (c["bbox"][3] - c["bbox"][1]) <= 80]
        if comps:
            c = comps[0]
            u, v = _mask_centroid(mask, c["bbox"])
            out["yellow"] = dict(u=u, v=v, area=c["area"], bbox=c["bbox"])
            break
    g2 = gm.copy()
    g2[:60, :] = False
    for c in _components(g2, 20000):
        w = c["bbox"][2] - c["bbox"][0]
        h = c["bbox"][3] - c["bbox"][1]
        if 160 <= w and 160 <= h and c["area"] <= 200000 and c["area"] / float(w * h) >= 0.45:
            out["basket"] = c
            break
    return out


# --------------------------------------------------------------------------------------
# basket model-fit: known cavity geometry + camera FK + observed bright-floor mask
# --------------------------------------------------------------------------------------

def bright_floor_mask(im):
    a = im.astype(np.float32)
    mn = a.min(axis=2)
    mx = a.max(axis=2)
    return (mn > 185) & ((mx - mn) < 30)


def fit_basket_center(im, tcp_pos, tcp_R, half_xy=(0.12, 0.13), coarse=0.012, fine=0.0024):
    """Estimate the basket cavity centre (world xy) relative to the TCP by maximising
    agreement between the projected known floor rectangle and the rendered bright mask.
    Returns dict(dx, dy, score, npts) with centre = tcp_xy + (dx, dy)."""
    cam_pos, cam_R = cam_pose_from_tcp(tcp_pos, tcp_R)
    bm = bright_floor_mask(im)
    dark = im.astype(np.float32).max(axis=2) < 70          # gripper / self occlusion -> ignore
    vis = bm & ~dark
    gx = np.linspace(-BASKET_HALF_IN[0] + 0.008, BASKET_HALF_IN[0] - 0.008, 23)
    gy = np.linspace(-BASKET_HALF_IN[1] + 0.008, BASKET_HALF_IN[1] - 0.008, 27)
    GX, GY = np.meshgrid(gx, gy)
    GX, GY = GX.ravel(), GY.ravel()

    def score(dx, dy):
        P = np.stack([tcp_pos[0] + dx + GX, tcp_pos[1] + dy + GY, np.full_like(GX, BASKET_FLOOR_Z)], axis=1)
        pc = (P - cam_pos) @ cam_R
        depth = -pc[:, 2]
        ok = depth > 0.02
        if ok.sum() < 40:
            return -1.0, 0
        u = CX + WRIST_FY * pc[ok, 0] / depth[ok]
        v = CY - WRIST_FY * pc[ok, 1] / depth[ok]
        ui = np.round(u).astype(int)
        vi = np.round(v).astype(int)
        inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        if inside.sum() < 40:
            return -1.0, int(inside.sum())
        b = vis[vi[inside], ui[inside]]
        return float(np.mean(np.where(b, 1.0, -1.0))), int(inside.sum())

    best = (-9.0, 0.0, 0.0, 0)
    for dx in np.arange(-half_xy[0], half_xy[0] + 1e-9, coarse):
        for dy in np.arange(-half_xy[1], half_xy[1] + 1e-9, coarse):
            s, npts = score(dx, dy)
            if s > best[0]:
                best = (s, dx, dy, npts)
    s0, bx, by, _ = best
    for dx in np.arange(-coarse, coarse + 1e-9, fine):
        for dy in np.arange(-coarse, coarse + 1e-9, fine):
            s, npts = score(bx + dx, by + dy)
            if s > best[0]:
                best = (s, bx + dx, by + dy, npts)
    return dict(dx=float(best[1]), dy=float(best[2]), score=float(best[0]), npts=int(best[3]))


# --------------------------------------------------------------------------------------
# simulation wrapper
# --------------------------------------------------------------------------------------

class Sim:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(XML)
        self.d = mujoco.MjData(self.m)
        self.ik = DualPiperIK(self.m, self.d)
        self.r = mujoco.Renderer(self.m, width=W, height=H)
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "L_tcp")
        self.cid = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, n)
                    for n in ("L_wristcam", "R_wristcam", "topcam", "persp")}
        self.body = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
                     for n in ("yellow_block", "orange_block", "white_basket")}
        self.top_cam_pos = self.m.cam_pos[self.cid["topcam"]].copy()
        self.top_cam_R = np.eye(3)
        self.frames = []          # optional frame recorder for demo C
        self.path = None          # optional TCP trajectory recorder (x, y, z) for demo C
        self.path_marks = []

    def close(self):
        self.r.close()

    def render(self, cam):
        self.r.update_scene(self.d, camera=self.cid[cam])
        return self.r.render().copy()

    def tcp(self):
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def body_pos(self, name):
        return self.d.xpos[self.body[name]].copy()

    def park(self):
        for s in ("L", "R"):
            for i in range(6):
                q = math.radians(PARK_DEG[i])
                self.d.qpos[self.ik.qadr[s][i]] = q
                self.d.ctrl[self.ik.aid[s][i]] = q
            self.ik.set_gripper(s, 1.0)
        mujoco.mj_forward(self.m, self.d)

    def reset(self, seed, jitter=True):
        mujoco.mj_resetData(self.m, self.d)
        self.park()
        if jitter:
            rng = np.random.default_rng(SEED_JIT + int(seed))
            bid = self.body["yellow_block"]
            jid = self.m.body_jntadr[bid]
            adr = self.m.jnt_qposadr[jid]
            dx, dy = rng.uniform(-JITTER_M, JITTER_M, 2)
            self.d.qpos[adr] = BASE_YELLOW[0] + dx
            self.d.qpos[adr + 1] = BASE_YELLOW[1] + dy
            vadr = self.m.jnt_dofadr[jid]
            self.d.qvel[vadr:vadr + 6] = 0.0
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)

    # ---------------- motion primitives (identical for G1 and G2) ----------------
    def _local_solve(self, target, jaw_deg=0.0, w_rot=0.30, iters=150, pos_tol=0.001, rot_tol=0.05,
                     lam=0.04, step=0.2):
        """Damped least-squares IK seeded from the CURRENT joint configuration: stays in
        the same solution branch, so the achieved pose varies smoothly with the target."""
        ik, di = self.ik, self.ik.d_ik
        phi = math.radians(jaw_deg)
        cy = np.array([math.cos(phi), math.sin(phi), 0.0])
        cz = np.array([0.0, 0.0, -1.0])
        R_des = np.column_stack([np.cross(cy, cz), cy, cz])
        q = np.array([di.qpos[a] for a in ik.qadr["L"][:6]])
        target = np.asarray(target, float)
        pe, ang = 1e9, 1e9
        for _ in range(iters):
            di.qpos[ik.qadr["L"][:6]] = q
            mujoco.mj_forward(self.m, di)
            jacp = np.zeros((3, self.m.nv))
            jacr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, di, jacp, jacr, self.sid)
            Jp = jacp[:, ik.dadr["L"][:6]]
            Jr = jacr[:, ik.dadr["L"][:6]]
            ep = target - di.site_xpos[self.sid]
            er, ang = ik._rot_err(R_des, di.site_xmat[self.sid].reshape(3, 3))
            pe = float(np.linalg.norm(ep))
            if pe < pos_tol and ang < rot_tol:
                break
            e = np.concatenate([ep, w_rot * er])
            J = np.vstack([Jp, w_rot * Jr])
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -step, step), ik.q_low, ik.q_high)
        return q, pe, ang

    def local_move(self, target, jaw_deg=0.0, grip_open=None, w_rot=0.30, settle=4):
        """Joint-space interpolation to the local-DLS solution, then hold."""
        ik, d = self.ik, self.d
        if grip_open is not None:
            ik.set_gripper("L", grip_open)
        q_start = np.array([d.qpos[a] for a in ik.qadr["L"][:6]])
        q_goal, pe_ik, ra = self._local_solve(target, jaw_deg, w_rot)
        n = max(6, int(math.ceil(math.degrees(float(np.max(np.abs(q_goal - q_start)))) / 3.5)))
        for k in range(1, n + 1):
            a = k / n
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                d.ctrl[ik.aid["L"][i]] = qk[i]
            ik.step_ticks(1, 15)
            self._rec_path()
        ik.step_ticks(settle, 15)
        self._rec_path()
        ach, _ = self.tcp()
        return float(np.linalg.norm(np.asarray(target, float) - ach))

    def _rec_path(self):
        if self.path is not None:
            self.path.append([float(self.d.site_xpos[self.sid][0]), float(self.d.site_xpos[self.sid][1]),
                              float(self.d.site_xpos[self.sid][2])])

    def reach(self, target, jaw_deg=0.0, grip_open=None):
        """First move from the parked pose uses DualPiperIK.move_to (global multi-start
        solve; reliable far from the workspace edge)."""
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        tgt = np.asarray(target, float)
        q_goal, _, _ = self.ik.solve_ik("L", tgt, jaw_deg)
        q_start = np.array([self.d.qpos[a] for a in self.ik.qadr["L"][:6]])
        n = max(8, int(math.ceil(math.degrees(float(np.max(np.abs(q_goal - q_start)))) / 3.5)))
        for k in range(1, n + 1):
            a = k / n
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                self.d.ctrl[self.ik.aid["L"][i]] = qk[i]
            self.ik.step_ticks(1, 15)
            self._rec_path()
        self.ik.step_ticks(8, 15)
        self._rec_path()
        ach, _ = self.tcp()
        return float(np.linalg.norm(tgt - ach))

    def go_park(self):
        ik, d = self.ik, self.d
        q_start = np.array([d.qpos[a] for a in ik.qadr["L"][:6]])
        q_goal = np.deg2rad(np.array(PARK_DEG))
        n = max(6, int(math.ceil(math.degrees(float(np.max(np.abs(q_goal - q_start)))) / 3.5)))
        for k in range(1, n + 1):
            a = k / n
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                d.ctrl[ik.aid["L"][i]] = qk[i]
            ik.step_ticks(1, 15)
            self._rec_path()
        ik.set_gripper("L", 1.0)
        ik.step_ticks(20, 15)

    def topcam_perception(self):
        """Initial global top-view perception (nominal, un-perturbed): block & basket xy."""
        im = self.render("topcam")
        det = detect_topcam(im)
        out = {"image": im, "det": det}
        if det["yellow"] is not None:
            pw = self._topcam_unproject(det["yellow"]["u"], det["yellow"]["v"], BLOCK_TOP_Z)
            out["yellow_nom"] = (float(pw[0]), float(pw[1]))
        else:
            out["yellow_nom"] = BASE_YELLOW
        if det["basket"] is not None:
            x0, y0, x1, y1 = det["basket"]["bbox"]
            bu, bv = 0.5 * (x0 + x1 - 1), 0.5 * (y0 + y1 - 1)
            det["basket"].update(u=bu, v=bv)
            pw = self._topcam_unproject(bu, bv, BASKET_FLOOR_Z)
            out["basket_nom"] = (float(pw[0]), float(pw[1]))
        else:
            out["basket_nom"] = BASE_BASKET
        return out

    def _topcam_unproject(self, u, v, z_plane):
        ray = self.top_cam_R @ np.array([(u - CX) / TOPCAM_FY, -(v - CY) / TOPCAM_FY, -1.0])
        s = (z_plane - self.top_cam_pos[2]) / ray[2]
        return self.top_cam_pos + s * ray


# --------------------------------------------------------------------------------------
# global calibration error model
# --------------------------------------------------------------------------------------

def global_error_vector(seed, offset_m):
    rng = np.random.default_rng(SEED_DIR + int(seed))
    th = rng.uniform(0.0, 2.0 * math.pi)
    return np.array([offset_m * math.cos(th), offset_m * math.sin(th)])


def apply_global_error(p_nom, offset_vec, scale_ratio):
    """Errored global world estimate: radial scale error around the topcam optical axis
    (projected at world origin) followed by a fixed-direction translation offset."""
    return np.array([scale_ratio * p_nom[0] + offset_vec[0], scale_ratio * p_nom[1] + offset_vec[1]])


# --------------------------------------------------------------------------------------
# G1: global open-loop pick & place (no wrist camera used)
# --------------------------------------------------------------------------------------

def run_G1(sim, est_yellow, est_basket, log=None, record=False):
    ik = sim.ik
    rec = {}
    px, py = est_yellow
    tx, ty = est_basket[0] + DROP_OFFSET[0], est_basket[1] + DROP_OFFSET[1]
    sim.reach([px, py, APPROACH_Z_G1], 0.0, grip_open=1.0)          # from park (global IK)
    sim.local_move([px, py, GRASP_Z], 0.0, grip_open=1.0)
    tcp_close, _ = sim.tcp()
    yb = sim.body_pos("yellow_block")
    rec["grasp_align_err_mm"] = 1000.0 * float(math.hypot(tcp_close[0] - yb[0], tcp_close[1] - yb[1]))
    rec["grasp_tcp_xy"] = [float(tcp_close[0]), float(tcp_close[1])]
    rec["grasp_tcp_z"] = float(tcp_close[2])
    ik.set_gripper("L", 0.0)
    ik.settle(18)
    yb0 = sim.body_pos("yellow_block").copy()
    rel0 = yb0 - tcp_close
    sim.local_move([px, py, LIFT_Z], 0.0)
    tcp_l, _ = sim.tcp()
    yb_lift = sim.body_pos("yellow_block")
    rec["grasped"] = bool(yb_lift[2] > 0.06)
    rec["slip_after_lift_mm"] = 1000.0 * float(np.linalg.norm((yb_lift - tcp_l)[:2] - rel0[:2]))
    sim.local_move([tx, ty, CARRY_Z], 0.0)
    sim.local_move([tx, ty, DROP_Z], 0.0)
    tcp_drop, _ = sim.tcp()
    rec["drop_cmd_xy"] = [float(tx), float(ty)]
    rec["drop_tcp_xy"] = [float(tcp_drop[0]), float(tcp_drop[1])]
    rec["drop_tcp_z"] = float(tcp_drop[2])
    ik.set_gripper("L", 1.0)
    ik.settle(15)
    sim.local_move([tx, ty, RETRACT_Z], 0.0)
    sim.go_park()
    ik.settle(10)
    return rec


# --------------------------------------------------------------------------------------
# G2: wrist eye-in-hand relative visual servoing
# --------------------------------------------------------------------------------------

def run_G2(sim, est_yellow, est_basket, log=None, record=False):
    ik = sim.ik
    rec = dict(search_points=[], pick_obs=[], basket_obs=[], search_triggered=False)
    frames = []

    # ---------- pick: approach errored estimate, then relative visual servo ----------
    xe, ye = est_yellow
    sim.reach([xe, ye, HOVER_Z], 0.0, grip_open=1.0)                # from park (global IK)
    aligned = False
    last_target_xy = None
    obs = 0
    for it in range(SERVO_MAX_OBS):
        tcp, Rt = sim.tcp()
        im = sim.render("L_wristcam")
        det = detect_wrist_block(im)
        clean = bool(det is not None and det["clean"])
        if not clean and it == 0:
            # ----- local search: block outside / clipped in the wrist FOV -----
            rec["search_triggered"] = True
            if record:
                frames.append(dict(tag="search_start", wrist=im.copy(), tcp=tcp.copy(), det=dict(det) if det else None))
            found = None
            for si, (ox, oy) in enumerate(search_candidates()):
                sim.local_move([xe + ox, ye + oy, HOVER_Z], 0.0, grip_open=1.0)
                tcp2, Rt2 = sim.tcp()
                im2 = sim.render("L_wristcam")
                det2 = detect_wrist_block(im2)
                ok2 = bool(det2 is not None and det2["clean"])
                rec["search_points"].append(dict(ox=float(ox), oy=float(oy), found=ok2,
                                                 tcp_xy=[float(tcp2[0]), float(tcp2[1])]))
                if record:
                    frames.append(dict(tag=f"search{si + 1}", wrist=im2.copy(), tcp=tcp2.copy(),
                                       det=dict(det2) if det2 else None, found=ok2))
                if ok2:
                    found = (im2, det2, tcp2, Rt2)
                    break
            if found is None:
                if det is not None:
                    found = (im, det, tcp, Rt)
                else:
                    rec["search_failed"] = True
                    break
            im, det, tcp, Rt = found
        if det is None:
            break
        p_tcp = pixel_relative_tcp(det["u"], det["v"], tcp, Rt, BLOCK_TOP_Z)
        meas = p_tcp[:2] + REL_MEAS_BIAS_TCP          # measurement (TCP frame) incl. fixed 2 mm bias
        world_dir = Rt[:, :2] @ meas                  # world xy displacement that nulls the measured offset
        obs += 1
        rec["pick_obs"].append(dict(obs=obs, u=float(det["u"]), v=float(det["v"]), area=int(det["area"]),
                                    clipped=bool(det["clipped"]), tcp_xy=[float(tcp[0]), float(tcp[1])],
                                    tcp_z=float(tcp[2]),
                                    meas_tcp_mm=[round(1000 * float(meas[0]), 2), round(1000 * float(meas[1]), 2)],
                                    world_delta_mm=[round(1000 * float(world_dir[0]), 2),
                                                    round(1000 * float(world_dir[1]), 2)]))
        last_target_xy = np.array([tcp[0] + world_dir[0], tcp[1] + world_dir[1]])
        if record:
            frames.append(dict(tag=f"pick_obs{obs}", wrist=im.copy(), tcp=tcp.copy(), det=dict(det)))
        if float(np.linalg.norm(world_dir)) < SERVO_TOL and it >= 1:
            aligned = True
            break
        sim.local_move([tcp[0] + SERVO_GAIN * world_dir[0], tcp[1] + SERVO_GAIN * world_dir[1], HOVER_Z],
                       0.0, grip_open=1.0)
    rec["pick_aligned"] = bool(aligned)
    # ---------- descend (vertical) over the last relative estimate ----------
    tcp_now, _ = sim.tcp()
    tgt_xy = last_target_xy if last_target_xy is not None else tcp_now[:2]
    sim.local_move([tgt_xy[0], tgt_xy[1], HOVER_Z], 0.0, grip_open=1.0)
    if record:
        frames.append(dict(tag="pick_pre_descend", wrist=sim.render("L_wristcam"), tcp=sim.tcp()[0].copy()))
    sim.local_move([tgt_xy[0], tgt_xy[1], GRASP_Z], 0.0, grip_open=1.0)
    tcp_close, _ = sim.tcp()
    yb = sim.body_pos("yellow_block")
    rec["grasp_align_err_mm"] = 1000.0 * float(math.hypot(tcp_close[0] - yb[0], tcp_close[1] - yb[1]))
    rec["grasp_tcp_xy"] = [float(tcp_close[0]), float(tcp_close[1])]
    rec["grasp_tcp_z"] = float(tcp_close[2])
    ik.set_gripper("L", 0.0)
    ik.settle(18)
    yb0 = sim.body_pos("yellow_block").copy()
    rel0 = yb0 - tcp_close
    sim.local_move([tgt_xy[0], tgt_xy[1], LIFT_Z], 0.0)
    tcp_l, _ = sim.tcp()
    yb_lift = sim.body_pos("yellow_block")
    rec["grasped"] = bool(yb_lift[2] > 0.06)
    rec["slip_after_lift_mm"] = 1000.0 * float(np.linalg.norm((yb_lift - tcp_l)[:2] - rel0[:2]))
    if record:
        frames.append(dict(tag="lifted", wrist=sim.render("L_wristcam"), tcp=tcp_l.copy(),
                           topcam=sim.render("topcam"), persp=sim.render("persp")))
    # ---------- carry to errored basket estimate, then wrist-camera basket servo ----------
    bx_e, by_e = est_basket
    sim.local_move([bx_e, by_e, CARRY_Z], 0.0)
    fit_obs = 0
    basket_center = None
    for it in range(3):
        tcp, Rt = sim.tcp()
        im = sim.render("L_wristcam")
        fit = fit_basket_center(im, tcp, Rt)
        fit_obs += 1
        cx = tcp[0] + fit["dx"]
        cy = tcp[1] + fit["dy"]
        basket_center = np.array([cx, cy])
        rec["basket_obs"].append(dict(obs=fit_obs, score=round(fit["score"], 3), npts=fit["npts"],
                                      tcp_xy=[float(tcp[0]), float(tcp[1])], tcp_z=float(tcp[2]),
                                      delta_mm=[round(1000 * fit["dx"], 1), round(1000 * fit["dy"], 1)],
                                      center=[float(cx), float(cy)]))
        if record:
            frames.append(dict(tag=f"basket_obs{fit_obs}", wrist=im.copy(), tcp=tcp.copy(), fit=dict(fit)))
        if math.hypot(fit["dx"], fit["dy"]) < 0.006 and it >= 1:
            break
        sim.local_move([tcp[0] + SERVO_GAIN * fit["dx"], tcp[1] + SERVO_GAIN * fit["dy"], CARRY_Z], 0.0)
    # ---------- drop at corrected basket centre + known DROP_OFFSET ----------
    if basket_center is None:
        basket_center = np.array([bx_e, by_e])
    tx, ty = basket_center[0] + DROP_OFFSET[0], basket_center[1] + DROP_OFFSET[1]
    sim.local_move([tx, ty, DROP_Z], 0.0)
    tcp_drop, _ = sim.tcp()
    rec["drop_cmd_xy"] = [float(tx), float(ty)]
    rec["drop_tcp_xy"] = [float(tcp_drop[0]), float(tcp_drop[1])]
    rec["drop_tcp_z"] = float(tcp_drop[2])
    if record:
        frames.append(dict(tag="drop_pose", wrist=sim.render("L_wristcam"), persp=sim.render("persp"),
                           topcam=sim.render("topcam"), tcp=tcp_drop.copy()))
    ik.set_gripper("L", 1.0)
    ik.settle(15)
    if record:
        frames.append(dict(tag="released", topcam=sim.render("topcam"), persp=sim.render("persp")))
    sim.local_move([tx, ty, RETRACT_Z], 0.0)
    sim.go_park()
    ik.settle(10)
    if record:
        frames.append(dict(tag="final", topcam=sim.render("topcam"), persp=sim.render("persp"),
                           wrist=sim.render("L_wristcam"), tcp=sim.tcp()[0].copy()))
        rec["frames"] = frames
    rec["basket_center_est"] = [float(basket_center[0]), float(basket_center[1])]
    return rec


# --------------------------------------------------------------------------------------
# one paired trial
# --------------------------------------------------------------------------------------

def in_basket(pt, bc, margin=0.003):
    return bool(abs(pt[0] - bc[0]) < BASKET_HALF_IN[0] - margin and
                abs(pt[1] - bc[1]) < BASKET_HALF_IN[1] - margin and
                0.0 < pt[2] < 0.10)


def run_trial(sim, arch, seed, offset_m, scale_ratio, record=False):
    t0 = time.time()
    sim.reset(seed)
    true_y0 = sim.body_pos("yellow_block").copy()
    true_b0 = sim.body_pos("white_basket").copy()
    # ---- global top-view perception (nominal) ----
    tp = sim.topcam_perception()
    off = global_error_vector(seed, offset_m)
    est_y = apply_global_error(tp["yellow_nom"], off, scale_ratio)
    est_b = apply_global_error(tp["basket_nom"], off, scale_ratio)
    rec = dict(arch=arch, seed=int(seed), offset_m=float(offset_m), scale_ratio=float(scale_ratio),
               offset_vec_m=[round(float(off[0]), 5), round(float(off[1]), 5)],
               true_init_yellow=[float(true_y0[0]), float(true_y0[1])],
               true_basket=[float(true_b0[0]), float(true_b0[1])],
               topcam_nom={k: [round(float(v), 4) for v in tp[k]] for k in ("yellow_nom", "basket_nom")},
               topcam_nom_err_mm=dict(
                   yellow=round(1000 * float(math.hypot(tp["yellow_nom"][0] - true_y0[0],
                                                        tp["yellow_nom"][1] - true_y0[1])), 2),
                   basket=round(1000 * float(math.hypot(tp["basket_nom"][0] - true_b0[0],
                                                        tp["basket_nom"][1] - true_b0[1])), 2)),
               est_yellow=[float(est_y[0]), float(est_y[1])], est_basket=[float(est_b[0]), float(est_b[1])],
               est_yellow_err_mm=round(1000 * float(math.hypot(est_y[0] - true_y0[0], est_y[1] - true_y0[1])), 2),
               est_basket_err_mm=round(1000 * float(math.hypot(est_b[0] - true_b0[0], est_b[1] - true_b0[1])), 2))
    if record:
        rec["topcam_image"] = tp["image"]
    if record:
        sim.path = []
    if arch == "G1":
        mrec = run_G1(sim, est_y, est_b)
    else:
        mrec = run_G2(sim, est_y, est_b, record=record)
    if record:
        rec["tcp_path"] = sim.path
        sim.path = None
    rec.update(mrec)
    # ---- evaluation (ground truth, evaluation only) ----
    yf = sim.body_pos("yellow_block").copy()
    bf = sim.body_pos("white_basket").copy()
    nominal_drop = np.array([true_b0[0] + DROP_OFFSET[0], true_b0[1] + DROP_OFFSET[1]])
    rec["final_yellow"] = [round(float(v), 4) for v in yf]
    rec["final_basket"] = [round(float(v), 4) for v in bf]
    rec["basket_disp_mm"] = round(1000 * float(math.hypot(bf[0] - true_b0[0], bf[1] - true_b0[1])), 2)
    rec["success"] = bool(in_basket(yf, bf))
    rec["success_vs_initial_basket"] = bool(in_basket(yf, true_b0))
    rec["drop_landing_err_mm"] = round(1000 * float(math.hypot(yf[0] - nominal_drop[0], yf[1] - nominal_drop[1])), 1)
    rec["drop_target_err_mm"] = round(1000 * float(math.hypot(mrec["drop_tcp_xy"][0] - nominal_drop[0],
                                                              mrec["drop_tcp_xy"][1] - nominal_drop[1])), 1)
    rec["final_yellow_rel_basket_mm"] = [round(1000 * float(yf[0] - bf[0]), 1), round(1000 * float(yf[1] - bf[1]), 1)]
    rec["sim_time_s"] = round(float(sim.d.time), 2)
    rec["wall_time_s"] = round(time.time() - t0, 2)
    return rec
