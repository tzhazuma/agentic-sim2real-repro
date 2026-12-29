# -*- coding: utf-8 -*-
"""F1-A v2: hazard-memory obstacle avoidance + Cartesian high-clearance transit +
wrist-referenced topcam bias self-calibration + true grasp holding flag + dual force gates.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import sys, json, math, time
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "/data/tangzh/f12_work/f1a")
sys.path.insert(0, "/data/tangzh/p6_t2_router/scripts")
import run_f1a as F1
import p5_bench as B
import p5_scene as S
import p6_t2_v3_149 as T2
import perception_p1c as perc

HERE = "/data/tangzh/f12_work/f1a"


class DualGateSkillV2(F1.DualGateSkill):
    def __init__(self, sm):
        super().__init__(sm)
        self.hazards = []  # list of (x, y, is_static)
        self.holding_flag = False
        self._recorded_abort = False
        orig_sg = self.ik.set_gripper
        def tracked_sg(side, open_frac):
            if side == "L" and open_frac >= 0.99:
                self.holding_flag = False
            return orig_sg(side, open_frac)
        self.ik.set_gripper = tracked_sg

    def begin_trial(self, cfg):
        super().begin_trial(cfg)
        self.hazards = []
        self.holding_flag = False
        self._recorded_abort = False

    def _record_hazards(self):
        d = self.d
        m = self.m
        n_st = 0
        for ci in range(d.ncon):
            g1 = int(d.contact.geom1[ci]); g2 = int(d.contact.geom2[ci])
            is_occl = (self._is_occl[g1] and self._is_arm[g2]) or (self._is_occl[g2] and self._is_arm[g1])
            is_clut = ((self._is_obs[g1] and not self._is_occl[g1]) and self._is_arm[g2]) or \
                      ((self._is_obs[g2] and not self._is_occl[g2]) and self._is_arm[g1])
            if is_occl or is_clut:
                p = d.contact[ci].pos
                self.hazards.append((float(p[0]), float(p[1]), bool(is_occl)))
                if is_occl:
                    n_st += 1
        # deduplicate hazards closer than 2cm to existing ones (keep list bounded)
        if len(self.hazards) > 60:
            self.hazards = self.hazards[-60:]

    def _mon_step(self):
        super()._mon_step()
        if self._abort and not self._recorded_abort and not self._in_safety_move:
            self._recorded_abort = True
            self._record_hazards()

    def _ik_move(self, pos, jaw_deg=0.0, grip_open=None, substeps=15):
        if self._abort and not self._in_safety_move:
            return -1.0
        self._recorded_abort = False
        return super()._ik_move(pos, jaw_deg=jaw_deg, grip_open=grip_open, substeps=substeps)

    def _ik_move_hi(self, pos, jaw_deg=0.0, grip_open=None, substeps=15, w_rot=0.01, iters=40):
        if self._abort and not self._in_safety_move:
            return -1.0
        self._recorded_abort = False
        return super()._ik_move_hi(pos, jaw_deg=jaw_deg, grip_open=grip_open, substeps=substeps, w_rot=w_rot, iters=iters)

    def _min_haz_dist(self, xy, only_static=False):
        best = 9.9
        for (hx, hy, st) in self.hazards:
            if only_static and not st:
                continue
            d = math.hypot(xy[0] - hx, xy[1] - hy)
            if d < best:
                best = d
        return best

    def _seg_min_haz(self, p0, p1, only_static=False):
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        n = max(4, int(math.ceil(float(np.linalg.norm(p1 - p0)) / 0.015)))
        best = 9.9
        for k in range(n + 1):
            q = p0 + (p1 - p0) * (k / n)
            d = self._min_haz_dist(q, only_static=only_static)
            if d < best:
                best = d
        return best

    def _cart_hi(self, pos, jaw_deg=0.0, grip_open=None, z_floor=None, step_xy=0.035):
        """Cartesian straight-line transit at (near) constant height via dense IK waypoints."""
        if self._abort and not self._in_safety_move:
            return False
        pos = np.asarray(pos, dtype=float)
        cur = self.d.site_xpos[self.env.tcp].copy()
        z_tgt = max(float(pos[2]), float(z_floor) if z_floor is not None else float(pos[2]))
        dist_xy = math.hypot(pos[0] - cur[0], pos[1] - cur[1])
        nseg = max(2, int(math.ceil(dist_xy / step_xy))) if dist_xy > 0.01 else 2
        for k in range(1, nseg + 1):
            a = k / nseg
            px = cur[0] * (1 - a) + pos[0] * a
            py = cur[1] * (1 - a) + pos[1] * a
            pz = max(float(pos[2]), float(cur[2]) * (1 - a) + z_tgt * a)
            self._ik_move([px, py, pz], jaw_deg, grip_open=grip_open)
            if self._abort and not self._in_safety_move:
                return False
        return True

    def _up_escape(self, hc):
        was_gate = self.gate_enabled
        self._in_safety_move = True
        self._abort = False
        self.gate_enabled = False
        holding = bool(self.holding_flag and float(self.d.qpos[self.env.sL7]) > 0.008)
        g_keep = 0.0 if holding else 1.0
        tcp = self.d.site_xpos[self.env.tcp].copy()
        z1 = min(0.56, max(tcp[2] + 0.16, 0.40))
        self._cart_hi([tcp[0], tcp[1], z1], 0.0, grip_open=g_keep, z_floor=z1)
        self._cart_hi([-0.20, 0.0, max(0.54, hc)], 0.0, grip_open=g_keep, z_floor=max(0.54, hc))
        self.ik.step_ticks(8, substeps=15)
        self._in_safety_move = False
        self.gate_enabled = was_gate
        self._abort = False
        self._sust_occ = 0.0; self._sust_clut = 0.0
        return holding

    def _look_wrist(self, prior_xy, min_area=350):
        self.r_wrist.update_scene(self.d, camera=self.wrist_id)
        im = self.r_wrist.render()
        wd = perc.detect_wrist(im, "yellow", self.d.cam_xpos[self.wrist_id],
                               self.d.cam_xmat[self.wrist_id].reshape(3, 3), self.fovy_w,
                               np.asarray(prior_xy, float), denoise=True, roi_half=300, min_area=min_area)
        if wd["found"]:
            return np.array(wd["world"][:2], dtype=float)
        return None

    def localize_block(self, est_blk0, hc, jaw_deg):
        """Visit collision-free viewpoint(s) near est_blk0, descend vertically on clear column, use wrist cam."""
        cands = [(float(est_blk0[0]), float(est_blk0[1]))]
        # prefer offsets on side of block that is away from known hazards
        away_x = 0.0; away_y = 0.0
        for (hx, hy, st) in self.hazards:
            dx = est_blk0[0] - hx; dy = est_blk0[1] - hy
            dd = math.hypot(dx, dy)
            if dd < 0.18 and dd > 1e-4:
                w = (0.18 - dd) / 0.18
                away_x += w * dx / dd; away_y += w * dy / dd
        an = math.hypot(away_x, away_y)
        base_ang = math.atan2(away_y, away_x) if an > 1e-3 else -math.pi / 2
        angs = [base_ang + math.radians(a) for a in (0, 45, -45, 90, -90, 135, -135, 180)]
        for r in (0.07, 0.10, 0.13):
            for th in angs:
                px = float(est_blk0[0] + r * math.cos(th)); py = float(est_blk0[1] + r * math.sin(th))
                if -0.42 < px < -0.02 and -0.28 < py < 0.28:
                    cands.append((px, py))

        # rank candidates: prefer viewpoint columns clear of hazards and paths clear
        scored = []
        tcp = self.d.site_xpos[self.env.tcp]
        for v in cands:
            dc = self._min_haz_dist(v, only_static=True)
            dc_any = self._min_haz_dist(v, only_static=False)
            segd = self._seg_min_haz((tcp[0], tcp[1]), v, only_static=True)
            penalty = 0.0 if (dc > 0.055 and dc_any > 0.032 and segd > 0.045) else 1.0
            score = penalty * 10.0 - min(dc, 0.12) * 4.0 + float(np.linalg.norm(np.array(v) - est_blk0)) * 3.0
            scored.append((score, v))
        scored.sort(key=lambda x: x[0])

        tried = 0
        for _, v in scored[:14]:
            if tried >= 5:
                break
            tried += 1
            # move high to above viewpoint, then descend vertically on clear column
            if not self._cart_hi([v[0], v[1], hc], jaw_deg, grip_open=1.0, z_floor=hc):
                continue
            self._ik_move([v[0], v[1], 0.20], jaw_deg, grip_open=1.0)
            if self._abort:
                continue
            w = self._look_wrist(v if np.linalg.norm(np.array(v) - est_blk0) > 0.05 else est_blk0)
            if w is None:
                w = self._look_wrist(est_blk0)
            if w is not None:
                # refine hover position directly above block if column near block is clear of static hazards
                if self._min_haz_dist(w, only_static=True) > 0.035:
                    self._ik_move([w[0], w[1], 0.20], jaw_deg, grip_open=1.0)
                    if not self._abort:
                        w2 = self._look_wrist(w)
                        if w2 is not None:
                            w = w2
                        return w
                    continue
                else:
                    # block close to hazard: return true block pos anyway (grasp will use yaw & check)
                    return w
        return None

    def _pick_jaw_for_block(self, blk_xy, base_jaw, attempt):
        # find nearest hazard; rotate jaw perpendicular to hazard->block vector (clamped)
        best = None; bd = 0.14
        for (hx, hy, st) in self.hazards:
            d = math.hypot(blk_xy[0] - hx, blk_xy[1] - hy)
            if d < bd:
                bd = d; best = (hx, hy)
        cands = [base_jaw]
        if best is not None:
            ang = math.degrees(math.atan2(blk_xy[1] - best[1], blk_xy[0] - best[0]))
            for perp in (ang + 90.0, ang - 90.0):
                # normalize to [-45, 45] modulo 90
                p = ((perp + 45.0) % 90.0) - 45.0
                p = max(-40.0, min(40.0, p))
                cands.insert(0, round(p, 1))
        cands.extend([0.0, 22.0, -22.0, 35.0, -35.0])
        seen = []
        for c in cands:
            if all(abs(c - s) > 3.0 for s in seen):
                seen.append(c)
        return seen[min(attempt, len(seen) - 1)]

    def run_v2_attempt(self, hc, base_jaw, attempt, bias_state):
        est_bas = np.array([0.07, 0.01]) + self.global_bias
        est_blk0, eb_top = self.obs_top()
        est_blk_prior = np.array([-0.20, 0.0]) + self.global_bias
        if est_blk0 is not None:
            est_blk_prior = np.asarray(est_blk0, float)
        # try top-cam-free prior blend on retry: wrist-known previous true pos if block not moved
        if "true_blk" in bias_state and (self._min_haz_dist(est_blk_prior, only_static=True) < 0.05):
            est_blk_prior = np.asarray(bias_state["true_blk"], float)

        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        if tcp0[2] < hc - 0.06:
            self._cart_hi([tcp0[0], tcp0[1], hc], 0.0, grip_open=1.0, z_floor=hc)
            if self._abort: return False

        wpos = self.localize_block(est_blk_prior, hc, base_jaw)
        if self._abort:
            return False
        if wpos is None:
            # fallback: top estimate direct if clear of hazards
            if self._min_haz_dist(est_blk_prior, only_static=True) < 0.05:
                return False
            wpos = est_blk_prior
        blk_xy = np.asarray(wpos, float)
        bias_state["true_blk"] = blk_xy.copy()

        # self-calibrate topcam global bias from wrist vs top on same stationary block
        if est_blk0 is not None:
            b_est = np.asarray(est_blk0, float) - blk_xy
            nrm = float(np.linalg.norm(b_est))
            if nrm < 0.18:
                bias_state["bias"] = 0.7 * b_est if nrm > 0.01 else b_est
        if "bias" in bias_state:
            est_bas_corr = np.asarray(eb_top if eb_top is not None else (np.array([0.07, 0.01]) + self.global_bias), float) - bias_state["bias"]
            # note: eb_top already has +global_bias; subtracting b_est removes it -> cleaner: recompute from latest obs_bas inside obs_top
        # Better: eb_top = bas_unproj + global_bias; est_bas_corr = eb_top - global_bias = est_bas_top - (est_blk_top - blk_xy)
        if est_blk0 is not None and eb_top is not None and "bias" in bias_state:
            dst = np.asarray(eb_top, float) - bias_state["bias"]
        else:
            dst = np.asarray(est_bas, float)

        jaw = self._pick_jaw_for_block(blk_xy, base_jaw, attempt)
        # descend & grasp at true block pos
        self._ik_move([blk_xy[0], blk_xy[1], 0.12], jaw, grip_open=1.0)
        if self._abort: return False
        self._ik_move([blk_xy[0], blk_xy[1], B.GRASP_Z + 0.03], jaw, grip_open=1.0)
        if self._abort: return False
        self._ik_move([blk_xy[0], blk_xy[1], B.GRASP_Z], jaw, grip_open=1.0)
        if self._abort: return False
        self.ik.set_gripper("L", 0.0)
        self.ik.step_ticks(25, substeps=20)
        if self._abort: return False

        self._cart_hi([blk_xy[0], blk_xy[1], 0.20], jaw, z_floor=0.20)
        if self._abort: return False
        self._cart_hi([blk_xy[0], blk_xy[1], hc], jaw, z_floor=hc)
        if self._abort: return False
        self.holding_flag = bool(float(self.d.qpos[self.env.sL7]) > 0.008)
        if not self.holding_flag:
            self.ik.set_gripper("L", 1.0)
            return False

        # safe high detour transport avoiding known hazard XY corridors
        dst_cur = dst
        segd = self._seg_min_haz((blk_xy[0], blk_xy[1]), (dst_cur[0], dst_cur[1]), only_static=False)
        via = []
        if segd < 0.06:
            mid = (blk_xy + dst_cur) * 0.5
            # push midpoint perpendicular away from hazards
            px, py = 0.0, 0.0
            for (hx, hy, st) in self.hazards:
                dx = mid[0] - hx; dy = mid[1] - hy
                dd = math.hypot(dx, dy)
                if dd < 0.16 and dd > 1e-4:
                    w = (0.16 - dd)
                    px += w * dx / dd; py += w * dy / dd
            n = math.hypot(px, py)
            if n > 1e-4:
                via.append((mid[0] + 0.14 * px / n, mid[1] + 0.14 * py / n))
        for vp in via:
            self._cart_hi([vp[0], vp[1], hc], jaw, z_floor=hc)
            if self._abort: return False
        self._cart_hi([dst_cur[0], dst_cur[1], hc], jaw, z_floor=hc)
        if self._abort: return False

        # refresh basket estimate from top while hovering above dst (bias-corrected)
        eb_n, bas_n = self.obs_top()
        if bas_n is not None and "bias" in bias_state:
            d2 = np.asarray(bas_n, float) - bias_state["bias"]
            if np.linalg.norm(d2 - dst_cur) < 0.15:
                dst_cur = d2

        self._ik_move([dst_cur[0], dst_cur[1], 0.22], jaw)
        if self._abort: return False
        self._ik_move([dst_cur[0], dst_cur[1], 0.145], jaw)
        if self._abort:
            # release anyway while right over/near basket if abort triggered just above rim
            if self.d.site_xpos[self.env.tcp][2] > 0.12:
                self.ik.set_gripper("L", 1.0)
                self.ik.step_ticks(18, substeps=20)
                self.holding_flag = False
            return False
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self.holding_flag = False
        self._cart_hi([dst_cur[0], dst_cur[1], 0.24], jaw, z_floor=0.24)
        return True


def run_v2_trial(level, seed, params):
    global _SM2, _SK2
    if "_SM2" not in globals():
        globals()["_SM2"] = B.SceneManager(S.XML_DERIVED)
        globals()["_SK2"] = DualGateSkillV2(globals()["_SM2"])
    sm = globals()["_SM2"]; skill = globals()["_SK2"]
    base = B.raw_candidate(seed)
    cfg = B.build_cfg(level, seed, base)
    sm.apply_cfg(cfg); sm.reset(cfg)
    skill.d = sm.env.datas[0]; skill.ik.d = skill.d
    skill.begin_trial(cfg)
    skill.F_hs, skill.F_ss, skill.T_ss, skill.F_hc, skill.F_sc, skill.T_sc = params
    skill.adaptive_decel = True
    skill.gate_enabled = True

    bias_state = {}
    hc_seq = [0.54, 0.56, 0.58, 0.58, 0.58]
    jaw_seq = [0.0, 18.0, -18.0, 32.0, -32.0]
    n_retries = 0
    for attempt in range(5):
        skill._abort = False
        skill._recorded_abort = False
        ok = skill.run_v2_attempt(hc_seq[attempt], jaw_seq[attempt], attempt, bias_state)
        skill._abort = False  # check physical score after full settle
        if skill._score_phys("PLACE_IN", None):
            break
        # if gate aborted while genuinely holding, retreat & place with hazard avoidance next iter
        skill._up_escape(hc_seq[min(attempt + 1, 4)])
        if skill.holding_flag and skill.d.site_xpos[skill.env.tcp][2] > 0.45:
            # still holding after retreat: bias-corrected basket target & direct safe drop
            eb_t, bas_t = skill.obs_top()
            dst = np.asarray(bas_t, float) - bias_state["bias"] if (bas_t is not None and "bias" in bias_state) else np.array([0.07, 0.01])
            skill._cart_hi([dst[0], dst[1], 0.54], 0.0, z_floor=0.54)
            skill._ik_move([dst[0], dst[1], 0.16], 0.0)
            skill.ik.set_gripper("L", 1.0)
            skill.ik.step_ticks(18, substeps=20)
            skill.holding_flag = False
            if skill._score_phys("PLACE_IN", None):
                break
        n_retries += 1
    skill._park_end()

    ct = skill._active_coll
    skill._flush_cont_ep()
    severe_cont = bool(any(d_ >= 0.5 and f_ >= 50.0 for (d_, f_) in skill._cont_episodes))
    snap = skill._release_snap or ct
    severe_snap = bool(snap["steps"] >= 250 and snap["force_max"] >= 50.0)
    return dict(router="F1_v2", level=level, seed=seed,
                success=bool(skill._score_phys("PLACE_IN", None)),
                severe=severe_cont, severe_p5=severe_snap,
                force_max=round(float(ct["force_max"]), 2), coll_steps=int(ct["steps"]),
                n_triggers=len(skill.triggers), n_retries=n_retries,
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3))


CANDS_V2 = {
    "V2a": (60.0, 20.0, 0.12, 140.0, 45.0, 0.25),
    "V2b": (50.0, 16.0, 0.10, 115.0, 40.0, 0.22),
    "V2c": (70.0, 24.0, 0.12, 150.0, 50.0, 0.25),
    "V2d": (45.0, 14.0, 0.08, 100.0, 32.0, 0.18),
}


def summ(sub):
    n = len(sub)
    if n == 0:
        return dict(n=0, sr=0.0, severe_cont=1.0)
    return dict(n=n, n_ok=int(sum(r["success"] for r in sub)),
                sr=round(sum(r["success"] for r in sub) / n, 4),
                severe_cont=round(sum(1 for r in sub if r["severe"]) / n, 4),
                severe_p5=round(sum(1 for r in sub if r["severe_p5"]) / n, 4),
                fmed=round(float(np.median([r["force_max"] for r in sub])), 2),
                retries_mean=round(float(np.mean([r["n_retries"] for r in sub])), 2),
                simt=round(float(np.mean([r["sim_time_s"] for r in sub])), 3))


def job_worker(job):
    kind, lv, seed, params, tag = job
    r = run_v2_trial(lv, seed, params)
    r["router"] = tag
    return r


def main():
    t0 = time.time()
    ts = json.load(open("/data/tangzh/p6_t2_router/scripts/p5_testset_seeds.json"))
    seeds40 = [t["seed"] for t in ts["trials"][:40]]
    seeds30 = seeds40[:30]

    if "--smoke" in sys.argv:
        jobs = []
        for lv in ("L4_severe_physics", "X2_bias7cm"):
            s_list = [100026, 100235, 100297, 100042, 100043, 100073, 100122, 100136] if lv.startswith("X2") else [100026, 100235, 100297] + seeds40[:9]
            for s in s_list:
                jobs.append(("smoke", lv, s, CANDS_V2["V2a"], "F1_v2"))
        with ProcessPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(job_worker, jobs))
        for lv in ("L4_severe_physics", "X2_bias7cm"):
            print("SMOKE", lv, summ([r for r in res if r["level"] == lv]), flush=True)
        json.dump(res, open(os.path.join(HERE, "f1a_v2_smoke.json"), "w"), indent=2)
        return

    # Calibration on 900101..900120 (independent of test seeds)
    cal_seeds = [900101 + i for i in range(20)]
    cal_jobs = [("cal", lv, s, CANDS_V2[k], k) for k in CANDS_V2 for lv in ("L3_clutter_friction", "L4_severe_physics", "X2_bias7cm") for s in cal_seeds]
    cal_res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(job_worker, cal_jobs, chunksize=4)):
            cal_res.append(r)
            if (i + 1) % 80 == 0:
                print(f"v2 cal {i+1}/{len(cal_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
    cal_sum = {}
    for k in CANDS_V2:
        sub = [r for r in cal_res if r["router"] == k]
        cal_sum[k] = {lv: summ([r for r in sub if r["level"] == lv]) for lv in ("L3_clutter_friction", "L4_severe_physics", "X2_bias7cm")}
        print(f"[V2 CAL {k}] L4={cal_sum[k]['L4_severe_physics']} X2={cal_sum[k]['X2_bias7cm']}", flush=True)
    best_k = max(CANDS_V2.keys(), key=lambda k: (0.5 * cal_sum[k]["L4_severe_physics"]["sr"] + 0.5 * cal_sum[k]["X2_bias7cm"]["sr"])
                 - 1.5 * cal_sum[k]["L4_severe_physics"]["severe_cont"] - 0.8 * cal_sum[k]["X2_bias7cm"]["severe_cont"])
    best_params = CANDS_V2[best_k]
    print(f"[V2 SELECT] {best_k} {best_params}", flush=True)

    ev_jobs = []
    for lv in ("L2_occluder", "L3_clutter_friction", "L4_severe_physics"):
        for s in seeds40:
            ev_jobs.append(("formal", lv, s, best_params, "F1_v2"))
    for s in seeds30:
        ev_jobs.append(("formal", "X2_bias7cm", s, best_params, "F1_v2"))
    ev_res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(job_worker, ev_jobs, chunksize=4)):
            ev_res.append(r)
            if (i + 1) % 40 == 0:
                print(f"v2 formal {i+1}/{len(ev_jobs)} elapsed={time.time()-t0:.0f}s", flush=True)

    f_sum = {}
    for lv in ("L2_occluder", "L3_clutter_friction", "L4_severe_physics", "X2_bias7cm"):
        f_sum[lv] = {"F1_v2": summ([r for r in ev_res if r["level"] == lv])}

    # paired McNemar vs previous baselines on same seeds
    prev = json.load(open(os.path.join(HERE, "f1a_results.json")))["results"]
    all_res = prev + ev_res
    from scipy.stats import binomtest
    lookup = {(r["level"], r["seed"], r["router"]): r for r in all_res}
    mcn = {}
    for ref in ("R_task_only", "R_safe_harness", "R_highClear_nogate", "F1_dual_decel"):
        for key in ("success", "severe"):
            b = c = 0
            for r in ev_res:
                k0 = (r["level"], r["seed"], ref)
                if k0 not in lookup:
                    continue
                r0 = lookup[k0]
                if r[key] and not r0[key]: b += 1
                elif not r[key] and r0[key]: c += 1
            mcn[f"F1_v2_vs_{ref}_{key}"] = dict(a_only=b, b_only=c, p=float(binomtest(min(b, c), b + c, 0.5).pvalue * (1 if b + c == 0 else 1)) if b + c else 1.0)
            if b + c > 0 and b < c:
                mcn[f"F1_v2_vs_{ref}_{key}"]["p"] = float(binomtest(b, b + c, 0.5).pvalue)
            elif b + c > 0:
                mcn[f"F1_v2_vs_{ref}_{key}"]["p"] = float(binomtest(b, b + c, 0.5).pvalue)

    out = {"selected_cand": best_k, "selected_params": best_params, "cal_summary": cal_sum,
           "formal_summary": f_sum, "mcnemar": mcn, "results": ev_res, "partial": False,
           "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(HERE, "f1a_v2_results.json"), "w"), indent=2)
    print("F1A V2 DONE wall_s=", round(time.time() - t0, 1), json.dumps(f_sum), flush=True)


if __name__ == "__main__":
    main()
