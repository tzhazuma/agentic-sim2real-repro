# -*- coding: utf-8 -*-
"""P5 graded benchmark: physical 3D occlusion, clutter collisions, friction/mass perturbation.

Methods
  OpenLoop_IK        : single topcam observation, fixed low open-loop pick & place
  WristServo_std     : stock IKServoSkill closed-loop wrist visual servo (hover 0.15, carry 0.22)
  WristServo_highClear : closed-loop wrist servo + high-clearance transport (vertical lift,
                       carry z = 0.38, descend only after horizontal alignment) + automatic
                       elevated wrist scan when topcam detection looks occluded/unreliable
                       (uses camera images + proprioception only, never obstacle GT)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, math, time, json, copy, itertools
import numpy as np
import mujoco

BRIDGE = r"C:\Users\tzh03\piper_hier_bridge"
sys.path.insert(0, BRIDGE)
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception_p1c as perc
import p5_scene as S
from local_policy_env import LocalPiperEnv, BLOCK_HZ
from ik_servo_skill import IKServoSkill
from eval_vision_sets import bounds_at

OUT_DIR = S.OUT_DIR
TESTSEEDS_JSON = os.path.join(OUT_DIR, "scripts", "p5_testset_seeds.json")

BLOCK_MU_BASE = 1.5
BLOCK_MASS_BASE = 0.06
AREA_REF_YELLOW = 2000.0   # clean topcam bright-yellow pixel area at initial ready pose
HOVER_Z = 0.15
GRASP_Z = 0.048
CARRY_Z = 0.54             # highClear transport height command (carried block bottom >=0.43, clears pillars up to 0.36)
SCAN_Z = 0.50              # elevated wrist scan height (clears occluders up to 0.36 m)

LEVELS = {
    "L0_clean": dict(bias=0.0, noise=0.0, occ=None, n_clutter=0, mu=(1.0, 1.0), mass=(1.0, 1.0)),
    "L1_cam_calib": dict(bias=(0.025, 0.035), noise=8.0, occ=None, n_clutter=0, mu=(1.0, 1.0), mass=(1.0, 1.0)),
    "L2_occluder": dict(bias=(0.02, 0.02), noise=8.0, occ=dict(f=(0.30, 0.50), hmax=0.33), n_clutter=0,
                        mu=(1.0, 1.0), mass=(1.0, 1.0)),
    "L3_clutter_friction": dict(bias=(0.02, 0.02), noise=8.0, occ=dict(f=(0.30, 0.50), hmax=0.33), n_clutter=3,
                                mu=(0.5, 1.5), mass=(0.7, 1.4)),
    "L4_severe_physics": dict(bias=(0.04, 0.04), noise=8.0, occ=dict(f=(0.50, 0.65), hmax=0.36), n_clutter=5,
                              mu=(0.4, 1.6), mass=(0.6, 1.5)),
}
METHODS = ("OpenLoop_IK", "WristServo_std", "WristServo_highClear")


# ---------------------------------------------------------------- sampling helpers
def sample_block_basket(rng):
    b = bounds_at(1.0)
    return [float(x) for x in (lambda bx, by, yaw, ty, tx: [bx, by, yaw, tx, ty])(
        rng.uniform(*b["bx"]), rng.uniform(*b["by"]), rng.uniform(*b["yaw"]), rng.uniform(*b["ty"]),
        rng.uniform(max(b["tx"][0], 0.0), b["tx"][1]))]


def raw_candidate(seed):
    """Deterministic block/basket sample for a candidate seed (rejection r_b >= 0.25)."""
    rng = np.random.default_rng(seed)
    for _ in range(200):
        bx, by, yaw, tx, ty = sample_block_basket(rng)
        if math.hypot(bx, by) < 0.25:
            continue
        # basket must not overlap the block
        if abs(tx - bx) < 0.205:
            continue
        return dict(bx=bx, by=by, yaw=yaw, tx=tx, ty=ty)
    raise RuntimeError("no candidate")


def _clutter_candidates(cfg, rng, n):
    """Clutter placed along the block -> basket transport corridor (outside the basket)
    plus, for n>=3, flanking pieces 8-9 cm from the block centre (just outside the
    open-gripper envelope: aligned vertical grasps clear them, biased approaches hit them)."""
    bx, by, tx, ty = cfg["bx"], cfg["by"], cfg["tx"], cfg["ty"]
    occ = cfg["occluder"]
    occ_xy = np.array(occ["xy"]) if occ is not None else None
    occ_d = occ["depth"] / 2.0 if occ is not None else 0.0
    occ_w = occ["width"] / 2.0 if occ is not None else 0.0
    occ_th = occ["yaw"] if occ is not None else 0.0

    def dist_occ(p):
        if occ_xy is None:
            return 1e9
        dx, dy = p[0] - occ_xy[0], p[1] - occ_xy[1]
        c, s = math.cos(occ_th), math.sin(occ_th)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        ex = abs(lx) - occ_d
        ey = abs(ly) - occ_w
        if ex < 0 and ey < 0:
            return max(ex, ey)
        return math.hypot(max(ex, 0.0), max(ey, 0.0))

    def seg_dist(p, a, b):
        vx, vy = b[0] - a[0], b[1] - a[1]
        L2 = vx * vx + vy * vy
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2))
        return math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy))

    def ok(p, hs, others):
        if not (-0.42 < p[0] < 0.20 and -0.24 < p[1] < 0.24):
            return False
        if math.hypot(p[0] - bx, p[1] - by) < 0.025 + hs + 0.010:
            return False
        if (tx - 0.165 - hs - 0.012 < p[0] < tx + 0.165 + hs + 0.012) and            (ty - 0.195 - hs - 0.012 < p[1] < ty + 0.195 + hs + 0.012):
            return False
        if dist_occ(p) < hs + 0.014:
            return False
        for q in others:
            if math.hypot(p[0] - q[0], p[1] - q[1]) < hs + q[2] + 0.016:
                return False
        return True

    out = []
    n_corr = max(1, n - (1 if n <= 3 else 2))
    tries = 0
    while len(out) < n_corr and tries < 8000:
        tries += 1
        hs = float(rng.uniform(0.015, 0.019))
        a = float(rng.uniform(0.08, 0.85))
        px = bx + (tx - bx) * a + float(rng.uniform(-0.015, 0.015))
        py = by + (ty - by) * a + float(rng.uniform(-0.04, 0.04))
        p = (px, py)
        if ok(p, hs, out) and seg_dist(p, (bx, by), (tx, ty)) <= 0.075:
            out.append((float(px), float(py), hs, "corridor"))
    # flank pieces around the block
    target_total = n_corr + (n - n_corr)
    tries = 0
    while len(out) < target_total and tries < 12000:
        tries += 1
        hs = float(rng.uniform(0.015, 0.018))
        ang = float(rng.uniform(0, 2 * math.pi))
        rad = 0.088 + float(rng.uniform(0.0, 0.012))
        px = bx + rad * math.cos(ang)
        py = by + rad * math.sin(ang)
        p = (px, py)
        if ok(p, hs, out):
            out.append((float(px), float(py), hs, "flank"))
    return out


def build_cfg(level, seed, base=None):
    """Full scene cfg for (level, seed). Same seed -> same block/basket in every level and method."""
    base = base or raw_candidate(seed)
    L = LEVELS[level]
    lvl_idx = list(LEVELS.keys()).index(level)
    rng = np.random.default_rng(seed * 131 + lvl_idx * 17 + 7)
    cfg = dict(level=level, seed=int(seed), bx=base["bx"], by=base["by"], yaw=base["yaw"],
               tx=base["tx"], ty=base["ty"])
    # calibration bias: random direction, fixed magnitude band
    bmin, bmax = L["bias"] if isinstance(L["bias"], tuple) else (L["bias"], L["bias"])
    mag = float(rng.uniform(bmin, bmax)) if bmax > 0 else 0.0
    ang = float(rng.uniform(0, 2 * math.pi))
    cfg["bias"] = [mag * math.cos(ang), mag * math.sin(ang)]
    cfg["noise"] = float(L["noise"])
    cfg["mu_scale"] = float(rng.uniform(*L["mu"]))
    cfg["mass_scale"] = float(rng.uniform(*L["mass"]))
    # occluder
    if L["occ"] is not None:
        r = math.hypot(base["bx"], base["by"])
        f_t = float(rng.uniform(*L["occ"]["f"]))
        H, cov = S.solve_occluder_height(base["bx"], base["by"], f_t)
        H = float(np.clip(H, 0.20, L["occ"]["hmax"]))
        gap = S.MIN_GAP
        xy, th = S.occluder_pose(base["bx"], base["by"], H, gap)
        cov = S.occluder_coverage(base["bx"], base["by"], H, gap)
        # small tangential jitter (+-8 mm) along the tangential direction (keeps image overlap)
        jit = float(rng.uniform(-0.008, 0.008))
        tx_tan, ty_tan = -math.sin(th), math.cos(th)
        xy = xy + jit * np.array([tx_tan, ty_tan])
        cfg["occluder"] = dict(xy=[float(xy[0]), float(xy[1])], yaw=float(th), H=float(H),
                               depth=S.OCC_DEPTH, width=S.OCC_WIDTH_T, gap=float(gap),
                               f_target=f_t, coverage_est=float(cov),
                               r_b=float(r))
    else:
        cfg["occluder"] = None
    # clutter
    cl = []
    if L["n_clutter"] > 0:
        crng = np.random.default_rng(seed * 977 + 13 + (0 if level == "L3_clutter_friction" else 1))
        cl = _clutter_candidates(cfg, crng, L["n_clutter"])
    cfg["clutter"] = [dict(xy=[c[0], c[1]], hs=c[2], kind=c[3],
                           yaw=float(rng.uniform(-0.6, 0.6))) for c in cl]
    return cfg


# ---------------------------------------------------------------- scene manager
class SceneManager:
    def __init__(self, xml_path=S.XML_DERIVED):
        self.xml_path = xml_path
        self.env = LocalPiperEnv(xml_path, perception_mode="gt")
        m = self.env.m
        self.m, self.d = m, self.env.datas[0]
        jn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        gn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
        bn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        self.occ_body = bn("p5_occluder")
        self.occ_geom = gn("p5_occluder_g")
        self.blk_body = self.env.b_blk
        self.blk_geom = gn("yellow_block_g")
        self.blk_inertia0 = m.body_inertia[self.blk_body].copy()
        self.cl_body = [bn(f"p5_clutter_{i}") for i in range(S.N_CLUTTER)]
        self.cl_geom = [gn(f"p5_clutter_{i}_g") for i in range(S.N_CLUTTER)]
        self.cl_jq = [m.jnt_qposadr[jn(f"p5_clutter_{i}_j")] for i in range(S.N_CLUTTER)]
        self.cl_jd = [m.jnt_dofadr[jn(f"p5_clutter_{i}_j")] for i in range(S.N_CLUTTER)]
        self.bas_body = self.env.b_bas
        self.arm_geom_ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("L_")]
        self.arm_geom_ids = sorted(set(self.arm_geom_ids))
        self.obs_geom_ids = [self.occ_geom] + self.cl_geom

    def apply_cfg(self, cfg):
        m = self.m
        # --- yellow block friction / mass
        m.geom_friction[self.blk_geom, 0] = BLOCK_MU_BASE * cfg["mu_scale"]
        m.body_mass[self.blk_body] = BLOCK_MASS_BASE * cfg["mass_scale"]
        m.body_inertia[self.blk_body] = self.blk_inertia0 * cfg["mass_scale"]
        # --- occluder (static 3D pillar)
        occ = cfg["occluder"]
        if occ is None:
            m.body_pos[self.occ_body] = [3.0, 3.0, 0.0]
            m.geom_contype[self.occ_geom] = 0
            m.geom_conaffinity[self.occ_geom] = 0
            m.geom_size[self.occ_geom] = [0.025, 0.04, 0.10]
            m.geom_pos[self.occ_geom] = [0, 0, 0.10]
        else:
            m.body_pos[self.occ_body] = [occ["xy"][0], occ["xy"][1], 0.0]
            m.body_quat[self.occ_body] = S.yaw_quat(occ["yaw"])
            m.geom_pos[self.occ_geom] = [0.0, 0.0, occ["H"] / 2.0]
            m.geom_size[self.occ_geom] = [occ["depth"] / 2.0, occ["width"] / 2.0, occ["H"] / 2.0]
            m.geom_contype[self.occ_geom] = 1
            m.geom_conaffinity[self.occ_geom] = 1
        # --- clutter (movable boxes, enabled per trial)
        cl = cfg["clutter"]
        for i in range(S.N_CLUTTER):
            if i < len(cl):
                c = cl[i]
                hs = c["hs"]
                m.geom_size[self.cl_geom[i]] = [hs, hs, hs]
                mass = 900.0 * (2 * hs) ** 3          # ~0.02-0.03 kg
                m.body_mass[self.cl_body[i]] = mass
                iner = mass * (2 * hs) ** 2 / 6.0
                m.body_inertia[self.cl_body[i]] = [iner, iner, iner]
                m.geom_contype[self.cl_geom[i]] = 1
                m.geom_conaffinity[self.cl_geom[i]] = 1
            else:
                m.geom_contype[self.cl_geom[i]] = 0
                m.geom_conaffinity[self.cl_geom[i]] = 0
                m.body_pos[self.cl_body[i]] = [2.0 + 0.2 * i, 2.0, 0.017]
        mujoco.mj_setConst(m, self.d)

    def reset(self, cfg, settle=25):
        env, m, d = self.env, self.m, self.d
        env.reset(cfg["bx"], cfg["by"], cfg["yaw"], cfg["tx"], cfg["ty"], settle=10)
        for i, c in enumerate(cfg["clutter"]):
            q = self.cl_jq[i]
            d.qpos[q:q + 3] = [c["xy"][0], c["xy"][1], c["hs"] + 0.0005]
            d.qpos[q + 3:q + 7] = S.yaw_quat(c["yaw"])
            d.qvel[self.cl_jd[i]:self.cl_jd[i] + 6] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(settle):
            mujoco.mj_step(m, d)
        # re-assert block/basket undisturbed check
        return d

    def arm_obs_contacts(self, margin=0.0):
        """Arm-vs-obstacle contacts at the current state (used for scene validation)."""
        d = self.d
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obs_geom_ids and g2 in self.arm_geom_ids) or \
               (g2 in self.obs_geom_ids and g1 in self.arm_geom_ids):
                out.append((g1, g2))
        return out


# ---------------------------------------------------------------- skill with collision monitor
class P5Skill(IKServoSkill):
    def __init__(self, sm, capture_frames=False):
        self.sm = sm
        super().__init__(xml_path=sm.xml_path, env=sm.env)
        self.d = self.env.datas[0]
        self.ik.d = self.d
        m = self.m
        self._is_arm = np.zeros(m.ngeom, dtype=bool)
        self._is_obs = np.zeros(m.ngeom, dtype=bool)
        self._is_occl = np.zeros(m.ngeom, dtype=bool)
        self._is_arm[sm.arm_geom_ids] = True
        self._is_obs[sm.obs_geom_ids] = True
        self._is_occl[sm.occ_geom] = True
        self._cf = np.zeros(6, dtype=np.float64)
        self._step_idx = 0
        self._last_hit = {}
        self._active_coll = None
        self._carrying_check = False
        self.dt = float(m.opt.timestep)
        # wrap gripper setter to snapshot collision counters at release moment
        self._orig_set_gripper = self.ik.set_gripper
        self.ik.set_gripper = self._hooked_set_gripper
        # wrap step_ticks used by skill.execute / _ik_openloop
        self.ik.step_ticks = self._mon_step_ticks
        self.capture_frames = capture_frames
        self.frame_log = []
        self._frame_label = ""
        self._last_top_diag = {}
        self.area_ref = AREA_REF_YELLOW
        self.hc_carry_z = CARRY_Z
        self.hc_scan_z = SCAN_Z
        self.hc_events = []

    # ---------- collision monitor
    def _new_coll(self):
        return dict(steps=0, events=0, impulse_max=0.0, force_max=0.0, occ_steps=0, clutter_steps=0,
                    pairs={}, episodes=[])
    def _begin_coll(self):
        self._active_coll = self._new_coll()
        self._last_hit = {}
        self._release_snap = None

    def _mon_step(self):
        mujoco.mj_step(self.m, self.d)
        self._step_idx += 1
        d = self.d
        nc = d.ncon
        if nc == 0 or self._active_coll is None:
            return
        g1 = d.contact.geom1[:nc]
        g2 = d.contact.geom2[:nc]
        mask = (self._is_obs[g1] & self._is_arm[g2]) | (self._is_obs[g2] & self._is_arm[g1])
        if not mask.any():
            return
        coll = self._active_coll
        for ci in np.nonzero(mask)[0]:
            a, b = int(g1[ci]), int(g2[ci])
            key = (a, b) if a < b else (b, a)
            fn = 0.0
            try:
                mujoco.mj_contactForce(self.m, self.d, int(ci), self._cf)
                fn = abs(float(self._cf[0]))
            except Exception:
                pass
            if self._step_idx - self._last_hit.get(key, -100000) > 4:
                coll["events"] += 1
                pname = "%s|%s" % (self.m.body(self.m.geom_bodyid[key[0]]).name,
                                   self.m.body(self.m.geom_bodyid[key[1]]).name)
                coll["pairs"][pname] = coll["pairs"].get(pname, 0) + 1
                if len(coll["episodes"]) < 60:
                    tcp = self.d.site_xpos[self.env.tcp]
                    blk = self.d.xpos[self.env.b_blk]
                    coll["episodes"].append(dict(step=int(self._step_idx), pair=pname,
                        fn=round(float(fn), 1), label=self._frame_label,
                        tcp=[round(float(x), 3) for x in tcp], blk=[round(float(x), 3) for x in blk],
                        grip=round(float(self.d.qpos[self.env.sL7]), 4)))
            self._last_hit[key] = self._step_idx
            coll["steps"] += 1
            coll["impulse_max"] = max(coll["impulse_max"], fn * self.dt)
            coll["force_max"] = max(coll["force_max"], fn)
            if self._is_occl[a] or self._is_occl[b]:
                coll["occ_steps"] += 1
            else:
                coll["clutter_steps"] += 1

    def _mon_step_ticks(self, n_ticks, substeps=15):
        for _ in range(int(n_ticks)):
            for _ in range(int(substeps)):
                self._mon_step()

    def _hooked_set_gripper(self, side, open_frac):
        if side == "L" and open_frac >= 0.99 and self._active_coll is not None and self._release_snap is None:
            d = self.d
            tcp = d.site_xpos[self.env.tcp]
            blk = d.xpos[self.env.b_blk]
            carried = (np.linalg.norm(blk[:2] - tcp[:2]) < 0.06 and blk[2] > 0.085)
            if carried:
                self._release_snap = copy.deepcopy(self._active_coll)
        return self._orig_set_gripper(side, open_frac)

    # ---------- movement
    def _ik_move(self, pos, jaw_deg=0.0, grip_open=None, substeps=15):
        # identical to IKServoSkill._ik_move, but stepping through the collision monitor
        q_goal = self.env._fast_ik(np.asarray(pos, dtype=float), jaw_deg)
        q_start = np.array([self.d.qpos[a] for a in self.env.qL])
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_ticks = max(5, int(math.ceil(math.degrees(max_dj) / 4.5)))
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        for k in range(1, n_ticks + 1):
            a = k / n_ticks
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                self.d.ctrl[self.env.aL[i]] = qk[i]
            for _ in range(substeps):
                self._mon_step()
        for _ in range(6 * substeps):
            self._mon_step()
        err = float(np.linalg.norm(np.array(pos) - self.d.site_xpos[self.env.tcp]))
        self._maybe_frame()
        return err

    def _ik_move_hi(self, pos, jaw_deg=0.0, grip_open=None, substeps=15, w_rot=0.01, iters=40):
        """Position-priority IK move used for high-clearance waypoints (z >= 0.25).
        The stock tool-down IK saturates joint5 above ~0.19 m; w_rot=0.01 lets the wrist
        pitch so the TCP actually reaches the commanded high position (proprioception free)."""
        pos = np.asarray(pos, dtype=float)
        q_start = np.array([self.d.qpos[a] for a in self.env.qL])
        q_goal, pe, ang, sc = self.env._ik_solve(pos, jaw_deg, q_start, iters=iters, w_rot=w_rot)
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_ticks = max(5, int(math.ceil(math.degrees(max_dj) / 4.5)))
        if grip_open is not None:
            self.ik.set_gripper("L", grip_open)
        for k in range(1, n_ticks + 1):
            a = k / n_ticks
            qk = q_start * (1 - a) + q_goal * a
            for i in range(6):
                self.d.ctrl[self.env.aL[i]] = qk[i]
            for _ in range(substeps):
                self._mon_step()
        for _ in range(6 * substeps):
            self._mon_step()
        err = float(np.linalg.norm(pos - self.d.site_xpos[self.env.tcp]))
        self._maybe_frame()
        return err

    def _maybe_frame(self):
        if not self.capture_frames:
            return
        try:
            im = self.r_top.render() if False else None
            # perspective + wrist frames
            self.r_wrist.update_scene(self.d, camera=self.wrist_id)
            imw = self.r_wrist.render()
            self.r_top.update_scene(self.d, camera=self.m.camera("persp").id)
            imp = self.r_top.render()
            cs = self._active_coll["steps"] if self._active_coll is not None else 0
            self.frame_log.append(dict(label=self._frame_label, tcp=self.d.site_xpos[self.env.tcp].copy(),
                                       blk=self.d.xpos[self.env.b_blk].copy(),
                                       coll_steps=int(cs),
                                       persp=imp.copy(), wrist=imw.copy()))
        except Exception:
            pass

    # ---------- perception
    def obs_top(self):
        self.r_top.update_scene(self.d, camera=self.topcam_id)
        im = self.r_top.render()
        if self.topcam_noise > 0:
            rng = np.random.default_rng(1234)
            im = np.clip(im.astype(np.float32) + rng.normal(0, self.topcam_noise, im.shape), 0, 255).astype(np.uint8)
        td = perc.detect_topcam(im)
        est_blk = None; est_bas = None
        y = td.get("yellow")
        self._last_top_diag = dict(yellow=None if y is None else {k: y[k] for k in ("u", "v", "area", "mode", "fill")},
                                   basket=None if td.get("basket") is None else td["basket"]["bbox"])
        if y:
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id], self.d.cam_xmat[self.topcam_id].reshape(3, 3),
                                     self.fovy_t, y["u"], y["v"], perc.Z_TOP["yellow"])
            est_blk = np.array([p[0] + self.global_bias[0], p[1] + self.global_bias[1]])
        if td.get("basket"):
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id], self.d.cam_xmat[self.topcam_id].reshape(3, 3),
                                     self.fovy_t, td["basket"]["u"], td["basket"]["v"], 0.005)
            est_bas = np.array([p[0] + self.global_bias[0], p[1] + self.global_bias[1]])
        return est_blk, est_bas

    def _obs_wrist_global(self, prior_xy):
        self.r_wrist.update_scene(self.d, camera=self.wrist_id)
        im = self.r_wrist.render()
        wd = perc.detect_wrist(im, "yellow", self.d.cam_xpos[self.wrist_id],
                               self.d.cam_xmat[self.wrist_id].reshape(3, 3), self.fovy_w,
                               np.asarray(prior_xy, float), denoise=True, roi_half=330, min_area=500)
        if wd["found"]:
            return np.array(wd["world"][:2])
        return None

    # ---------- shared reset
    def begin_trial(self, cfg):
        self.global_bias = np.array(cfg["bias"], dtype=float)
        self.topcam_glare = False
        self.topcam_noise = float(cfg["noise"])
        self.d = self.env.datas[0]
        self.ik.d = self.d
        self._step_idx = 0
        self._begin_coll()
        self.frame_log = []
        self.hc_events = []
        self._start_time = float(self.d.time)
        self._wall0 = time.time()

    def _finish(self, res):
        coll = res.get("coll", self._active_coll)
        snap = self._release_snap or self._active_coll
        total = self._active_coll
        res["coll_total"] = {k: (v if not isinstance(v, dict) else dict(v)) for k, v in total.items()}
        res["coll"] = {k: (v if not isinstance(v, dict) else dict(v)) for k, v in snap.items()}
        res["coll_post_release"] = {
            "steps": max(0, total["steps"] - snap["steps"]),
            "events": max(0, total["events"] - snap["events"])}
        res["released_snapshot"] = bool(self._release_snap is not None)
        d = self.d
        blk = d.xpos[self.env.b_blk].copy(); bas = d.xpos[self.env.b_bas].copy()
        res["blk_final"] = [round(float(x), 4) for x in blk]
        res["bas_final"] = [round(float(x), 4) for x in bas]
        res["basket_up"] = bool(d.xmat[self.env.b_bas][8] > 0.9)
        res["blk_speed"] = round(float(np.linalg.norm(d.cvel[self.env.b_blk][3:6])), 4)
        res["sim_time_s"] = round(float(d.time) - self._start_time, 3)
        res["wall_time_s"] = round(time.time() - self._wall0, 3)
        return res

    # ---------- method 1 / 2: stock protocol
    def run_openloop(self):
        res = self.execute("PLACE_IN", open_loop=True)
        res["method"] = "OpenLoop_IK"
        return self._finish(res)

    def run_std(self):
        res = self.execute("PLACE_IN")
        res["method"] = "WristServo_std"
        return self._finish(res)

    # ---------- method 3: highClear
    def _wrist_look_ring(self, center_xy, jaw_deg=0.0):
        """Low-hover eye-in-hand look, with a local ring search if the first look misses.
        Everything here uses only wrist-camera images + proprioception."""
        c = np.asarray(center_xy, dtype=float)
        wpos, _ = self.obs_wrist_block(c)
        hit_off = 0 if wpos is not None else -1
        if wpos is None:
            for k, (ox, oy) in enumerate([(0.05, 0), (0, 0.05), (0, -0.05), (-0.05, 0),
                                          (0.04, 0.04), (-0.04, 0.04), (0.04, -0.04), (-0.04, -0.04)]):
                p = c + np.array([ox, oy])
                self._ik_move([p[0], p[1], HOVER_Z], jaw_deg, grip_open=1.0)
                wpos, _ = self.obs_wrist_block(p)
                if wpos is not None:
                    hit_off = k + 1
                    break
        self.hc_events.append(dict(kind="wrist_look_ring", center=[float(c[0]), float(c[1])],
                                   hit=bool(wpos is not None), ring_idx=int(hit_off)))
        return wpos

    def _high_fallback_scan(self, jaw_deg=0.0):
        """Only used when the topcam loses the block completely: visit a coarse grid of
        workspace hypotheses (high transit between them), look down with the wrist camera."""
        grid = [(-0.30, 0.0), (-0.30, 0.13), (-0.30, -0.13), (-0.22, 0.13), (-0.22, -0.13),
                (-0.22, 0.0), (-0.34, 0.13), (-0.34, -0.13)]
        for i, (gx, gy) in enumerate(grid):
            self._ik_move_hi([gx, gy, self.hc_carry_z], jaw_deg, grip_open=1.0, w_rot=0.01)
            self._ik_move([gx, gy, HOVER_Z], jaw_deg, grip_open=1.0)
            w = self._obs_wrist_global((gx, gy))
            self.hc_events.append(dict(kind="fallback_scan", i=i, xy=[gx, gy], hit=bool(w is not None)))
            if w is not None:
                return w
        return None

    def _top_reliable(self):
        diag = self._last_top_diag.get("yellow")
        if diag is None:
            return False, 0.0
        ratio = diag["area"] / self.area_ref
        ok = (diag["mode"] == "bright") and (ratio >= 0.72)
        return bool(ok), float(ratio)

    def run_highclear(self):
        t_start = float(self.d.time)
        est_blk, est_bas = self.obs_top()
        reliable, area_ratio = self._top_reliable()
        top_gate = (not reliable) or (est_blk is None)
        self.hc_events.append(dict(kind="topcam", reliable=bool(reliable), area_ratio=float(area_ratio),
                                   est=None if est_blk is None else [float(est_blk[0]), float(est_blk[1])]))
        if est_bas is None:
            est_bas = np.array([0.07, 0.01]) + self.global_bias
        scan_triggered = bool(top_gate)
        if est_blk is None:
            # topcam detection lost the block entirely -> high-transit grid scan with wrist camera
            tcp0 = self.d.site_xpos[self.env.tcp].copy()
            self._ik_move_hi([tcp0[0], tcp0[1], self.hc_carry_z], 0.0, grip_open=1.0, w_rot=0.02)
            wscan = self._high_fallback_scan(0.0)
            est_blk = wscan if wscan is not None else (np.array([-0.20, 0.0]) + self.global_bias)
        placed_ok = False
        n_retries = 0
        grasped = False
        for attempt in range(self.max_pick_retries + 1):
            # 1) rise vertically to high clearance at the current xy, then move horizontally above est
            tcp0 = self.d.site_xpos[self.env.tcp].copy()
            if tcp0[2] < self.hc_carry_z - 0.20:
                self._ik_move_hi([tcp0[0], tcp0[1], self.hc_carry_z], 0.0, grip_open=1.0, w_rot=0.02)
            self._ik_move_hi([est_blk[0], est_blk[1], self.hc_carry_z], 0.0, grip_open=1.0, w_rot=0.01)
            # 2) descend straight down at aligned xy to the local hover, refine with wrist camera
            self._ik_move([est_blk[0], est_blk[1], HOVER_Z], 0.0, grip_open=1.0)
            if top_gate or attempt > 0:
                wpos = self._wrist_look_ring(est_blk, 0.0)
            else:
                wpos, _ = self.obs_wrist_block(est_blk)
            if wpos is not None:
                if float(np.linalg.norm(wpos - est_blk)) > 0.006:
                    self._ik_move([wpos[0], wpos[1], HOVER_Z], 0.0, grip_open=1.0)
                est_blk = wpos
                wpos2, _ = self.obs_wrist_block(est_blk)
                if wpos2 is not None:
                    est_blk = wpos2
            self._ik_move([est_blk[0], est_blk[1], GRASP_Z + 0.05], 0.0, grip_open=1.0)
            self._ik_move([est_blk[0], est_blk[1], GRASP_Z], 0.0, grip_open=1.0)
            self.ik.set_gripper("L", 0.0)
            self.ik.step_ticks(25, substeps=20)
            # 3) vertical lift in position-priority waypoints, then high carry
            self._ik_move_hi([est_blk[0], est_blk[1], 0.17], 0.0, w_rot=0.05)
            self._ik_move_hi([est_blk[0], est_blk[1], 0.25], 0.0, w_rot=0.02)
            self._ik_move_hi([est_blk[0], est_blk[1], self.hc_carry_z], 0.0, w_rot=0.01)
            jaw_q_lift = float(self.d.qpos[self.env.sL7])
            grasped = (jaw_q_lift > 0.008)
            if grasped:
                dst = est_bas
                for a in (0.34, 0.67, 1.0):
                    px = est_blk[0] * (1 - a) + dst[0] * a
                    py = est_blk[1] * (1 - a) + dst[1] * a
                    self._ik_move_hi([px, py, self.hc_carry_z], 0.0, w_rot=0.01)
                self._ik_move([dst[0], dst[1], 0.22], 0.0)
                self._ik_move([dst[0], dst[1], 0.135], 0.0)
                self.ik.set_gripper("L", 1.0)
                self.ik.step_ticks(18, substeps=20)
                self._ik_move([dst[0], dst[1], 0.20], 0.0)
                placed_ok = True
                break
            else:
                n_retries += 1
                self.ik.set_gripper("L", 1.0)
                self._ik_move_hi([est_blk[0], est_blk[1], self.hc_carry_z], 0.0, grip_open=1.0, w_rot=0.01)
        self._frame_label = "retreat"
        self._ik_move([-0.20, 0.01, 0.18], 0.0, grip_open=1.0)
        self.ik.step_ticks(20, substeps=20)
        res = dict(success=bool(self._score_phys("PLACE_IN", None)),
                   grasped_proprio=bool(grasped) if placed_ok else False,
                   n_retries=int(n_retries), placed_ok=bool(placed_ok),
                   scan_triggered=bool(scan_triggered), top_reliable=bool(reliable),
                   top_area_ratio=float(area_ratio), hc_events=list(self.hc_events))
        res["method"] = "WristServo_highClear"
        return self._finish(res)


# ---------------------------------------------------------------- run one trial
def run_trial(sm, skill, cfg, method, capture_frames=False):
    # reset scene deterministically for every method (same seed -> identical scene)
    sm.apply_cfg(cfg)
    sm.reset(cfg)
    skill.d = sm.env.datas[0]
    skill.ik.d = skill.d
    skill.capture_frames = capture_frames
    skill.begin_trial(cfg)
    if method == "OpenLoop_IK":
        res = skill.run_openloop()
    elif method == "WristServo_std":
        res = skill.run_std()
    elif method == "WristServo_highClear":
        res = skill.run_highclear()
    else:
        raise ValueError(method)
    res["seed"] = cfg["seed"]; res["level"] = cfg["level"]
    return res


# ---------------------------------------------------------------- stats
def mcnemar_exact(b, c):
    """Two-sided exact McNemar test from discordant counts b (A=1,B=0), c (A=0,B=1)."""
    from scipy.stats import binomtest
    n = b + c
    if n == 0:
        return 1.0
    p = binomtest(b, n, 0.5, alternative="two-sided").pvalue
    return float(p)
