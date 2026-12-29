# -*- coding: utf-8 -*-
"""F1-A v3: dense Cartesian straight-line motion + static-pillar column clearance filter on top of v2."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import sys, json, math, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "/data/tangzh/f12_work/f1a")
sys.path.insert(0, "/data/tangzh/p6_t2_router/scripts")
import f1a_v2_149 as V2
import p5_bench as B
import p5_scene as S
import p6_t2_v3_149 as T2

HERE = "/data/tangzh/f12_work/f1a"


class DualGateSkillV3(V2.DualGateSkillV2):
    def _cart_line(self, pos, jaw_deg=0.0, grip_open=None, step=0.028):
        if self._abort and not self._in_safety_move:
            return False
        pos = np.asarray(pos, dtype=float)
        cur = self.d.site_xpos[self.env.tcp].copy()
        d3 = float(np.linalg.norm(pos - cur))
        n = max(3, int(math.ceil(d3 / step)))
        for k in range(1, n + 1):
            a = k / n
            wp = cur * (1 - a) + pos * a
            self._ik_move([float(wp[0]), float(wp[1]), float(wp[2])], jaw_deg, grip_open=grip_open)
            if self._abort and not self._in_safety_move:
                return False
        return True

    def localize_block(self, est_blk0, hc, jaw_deg):
        cands = [(float(est_blk0[0]), float(est_blk0[1]))]
        away_x = 0.0; away_y = 0.0
        for (hx, hy, st) in self.hazards:
            dx = est_blk0[0] - hx; dy = est_blk0[1] - hy
            dd = math.hypot(dx, dy)
            if dd < 0.20 and dd > 1e-4:
                w = (0.20 - dd) / 0.20
                away_x += w * dx / dd; away_y += w * dy / dd
        an = math.hypot(away_x, away_y)
        base_ang = math.atan2(away_y, away_x) if an > 1e-3 else -math.pi / 2
        angs = [base_ang + math.radians(a) for a in (0, 30, -30, 60, -60, 90, -90, 135, -135, 180)]
        for r in (0.0, 0.05, 0.08, 0.11):
            for th in angs:
                px = float(est_blk0[0] + r * math.cos(th)); py = float(est_blk0[1] + r * math.sin(th))
                if -0.42 < px < -0.02 and -0.30 < py < 0.30:
                    cands.append((px, py))

        scored = []
        for v in cands:
            dc = self._min_haz_dist(v, only_static=True)
            dc_any = self._min_haz_dist(v, only_static=False)
            # column clearance requirement: static pillar >= 5.5 cm from descent column
            pen = 0.0 if (dc > 0.055 and dc_any > 0.035) else 1.0
            score = pen * 20.0 - min(dc, 0.15) * 5.0 + float(np.linalg.norm(np.array(v) - est_blk0)) * 4.0
            scored.append((score, v))
        scored.sort(key=lambda x: x[0])

        tried = 0
        for _, v in scored:
            if tried >= 6:
                break
            # skip columns too close to static hazard unless no clear candidate left
            if self._min_haz_dist(v, only_static=True) < 0.042 and tried < 4:
                continue
            tried += 1
            if not self._cart_line([v[0], v[1], hc], jaw_deg, grip_open=1.0, step=0.05):
                continue
            # pure vertical straight-line descent to 0.20m at fixed (vx, vy)
            if not self._cart_line([v[0], v[1], 0.20], jaw_deg, grip_open=1.0, step=0.025):
                continue
            w = self._look_wrist(v if np.linalg.norm(np.array(v) - est_blk0) > 0.05 else est_blk0)
            if w is None:
                w = self._look_wrist(est_blk0)
            if w is not None:
                if self._min_haz_dist(w, only_static=True) > 0.040:
                    self._cart_line([w[0], w[1], 0.20], jaw_deg, grip_open=1.0, step=0.025)
                    if not self._abort:
                        w2 = self._look_wrist(w)
                        if w2 is not None:
                            w = w2
                return np.asarray(w, dtype=float)
        return None

    def run_v3_attempt(self, hc, base_jaw, attempt, bias_state):
        est_bas = np.array([0.07, 0.01]) + self.global_bias
        est_blk0, eb_top = self.obs_top()
        est_blk_prior = np.asarray(est_blk0, float) if est_blk0 is not None else (np.array([-0.20, 0.0]) + self.global_bias)
        if "true_blk" in bias_state and (self._min_haz_dist(est_blk_prior, only_static=True) < 0.055 or attempt >= 2):
            est_blk_prior = np.asarray(bias_state["true_blk"], float)

        tcp0 = self.d.site_xpos[self.env.tcp].copy()
        if tcp0[2] < hc - 0.04:
            self._cart_line([tcp0[0], tcp0[1], hc], 0.0, grip_open=1.0, step=0.04)
            if self._abort: return False

        wpos = self.localize_block(est_blk_prior, hc, base_jaw)
        if self._abort:
            return False
        if wpos is None:
            if self._min_haz_dist(est_blk_prior, only_static=True) < 0.045:
                return False
            wpos = est_blk_prior
        blk_xy = np.asarray(wpos, float)
        bias_state["true_blk"] = blk_xy.copy()

        if est_blk0 is not None:
            b_est = np.asarray(est_blk0, float) - blk_xy
            if float(np.linalg.norm(b_est)) < 0.18:
                bias_state["bias"] = 0.7 * b_est if np.linalg.norm(b_est) > 0.01 else b_est
        if est_blk0 is not None and eb_top is not None and "bias" in bias_state:
            dst = np.asarray(eb_top, float) - bias_state["bias"]
        else:
            dst = est_bas

        jaw = self._pick_jaw_for_block(blk_xy, base_jaw, attempt)
        # pure vertical Cartesian descent for grasp (no joint-space swing)
        self._cart_line([blk_xy[0], blk_xy[1], 0.12], jaw, grip_open=1.0, step=0.025)
        if self._abort: return False
        self._cart_line([blk_xy[0], blk_xy[1], B.GRASP_Z + 0.025], jaw, grip_open=1.0, step=0.02)
        if self._abort: return False
        self._cart_line([blk_xy[0], blk_xy[1], B.GRASP_Z], jaw, grip_open=1.0, step=0.015)
        if self._abort: return False
        self.ik.set_gripper("L", 0.0)
        self.ik.step_ticks(25, substeps=20)
        if self._abort: return False

        # pure vertical Cartesian lift first before horizontal transport
        self._cart_line([blk_xy[0], blk_xy[1], 0.22], jaw, step=0.03)
        if self._abort: return False
        self.holding_flag = bool(float(self.d.qpos[self.env.sL7]) > 0.008)
        if not self.holding_flag:
            self.ik.set_gripper("L", 1.0)
            return False
        self._cart_line([blk_xy[0], blk_xy[1], hc], jaw, step=0.05)
        if self._abort: return False

        dst_cur = dst
        segd = self._seg_min_haz((blk_xy[0], blk_xy[1]), (dst_cur[0], dst_cur[1]), only_static=False)
        if segd < 0.06:
            mid = (blk_xy + dst_cur) * 0.5
            px, py = 0.0, 0.0
            for (hx, hy, st) in self.hazards:
                dx = mid[0] - hx; dy = mid[1] - hy
                dd = math.hypot(dx, dy)
                if dd < 0.16 and dd > 1e-4:
                    w = (0.16 - dd); px += w * dx / dd; py += w * dy / dd
            n = math.hypot(px, py)
            if n > 1e-4:
                self._cart_line([mid[0] + 0.14 * px / n, mid[1] + 0.14 * py / n, hc], jaw, step=0.05)
                if self._abort: return False
        self._cart_line([dst_cur[0], dst_cur[1], hc], jaw, step=0.05)
        if self._abort: return False

        eb_n, bas_n = self.obs_top()
        if bas_n is not None and "bias" in bias_state:
            d2 = np.asarray(bas_n, float) - bias_state["bias"]
            if np.linalg.norm(d2 - dst_cur) < 0.15:
                dst_cur = d2

        self._cart_line([dst_cur[0], dst_cur[1], 0.22], jaw, step=0.03)
        if self._abort: return False
        self._cart_line([dst_cur[0], dst_cur[1], 0.14], jaw, step=0.02)
        if self._abort:
            if self.d.site_xpos[self.env.tcp][2] > 0.12:
                self.ik.set_gripper("L", 1.0)
                self.ik.step_ticks(18, substeps=20)
                self.holding_flag = False
            return False
        self.ik.set_gripper("L", 1.0)
        self.ik.step_ticks(18, substeps=20)
        self.holding_flag = False
        self._cart_line([dst_cur[0], dst_cur[1], 0.24], jaw, step=0.03)
        return True


def run_v3_trial(level, seed, params):
    global _SM3, _SK3
    if "_SM3" not in globals():
        globals()["_SM3"] = B.SceneManager(S.XML_DERIVED)
        globals()["_SK3"] = DualGateSkillV3(globals()["_SM3"])
    sm = globals()["_SM3"]; skill = globals()["_SK3"]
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
        ok = skill.run_v3_attempt(hc_seq[attempt], jaw_seq[attempt], attempt, bias_state)
        skill._abort = False
        if skill._score_phys("PLACE_IN", None):
            break
        skill._up_escape(hc_seq[min(attempt + 1, 4)])
        if skill.holding_flag and skill.d.site_xpos[skill.env.tcp][2] > 0.45:
            eb_t, bas_t = skill.obs_top()
            dst = np.asarray(bas_t, float) - bias_state["bias"] if (bas_t is not None and "bias" in bias_state) else np.array([0.07, 0.01])
            skill._cart_line([dst[0], dst[1], 0.54], 0.0, step=0.06)
            skill._cart_line([dst[0], dst[1], 0.15], 0.0, step=0.03)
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
    return dict(router="F1_v3", level=level, seed=seed,
                success=bool(skill._score_phys("PLACE_IN", None)),
                severe=severe_cont, severe_p5=severe_snap,
                force_max=round(float(ct["force_max"]), 2), coll_steps=int(ct["steps"]),
                n_triggers=len(skill.triggers), n_retries=n_retries,
                sim_time_s=round(float(skill.d.time) - skill._start_time, 3))


CANDS_V3 = {
    "V3a": (60.0, 20.0, 0.12, 140.0, 45.0, 0.25),
    "V3b": (55.0, 18.0, 0.10, 130.0, 42.0, 0.22),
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
    lv, seed, params, tag = job
    r = run_v3_trial(lv, seed, params)
    r["router"] = tag
    return r


def main():
    t0 = time.time()
    ts = json.load(open("/data/tangzh/p6_t2_router/scripts/p5_testset_seeds.json"))
    seeds40 = [t["seed"] for t in ts["trials"][:40]]
    seeds30 = seeds40[:30]
    if "--smoke" in sys.argv:
        jobs = [("X2_bias7cm", s, CANDS_V3["V3a"], "F1_v3") for s in (100043, 100073, 100137, 100235, 100042, 100122, 100136, 100151, 100183, 100227)]
        with ProcessPoolExecutor(max_workers=10) as ex:
            res = list(ex.map(job_worker, jobs))
        print("V3 SMOKE X2 (10 hardest) ->", summ(res), flush=True)
        for r in res:
            print("  ", r["seed"], r["success"], "sev", r["severe"], "retries", r["n_retries"], "trig", r["n_triggers"], flush=True)
        return

    # Calibrate on independent seeds 900201..900220 (disjoint from formal test seeds)
    cal_seeds = [900201 + i for i in range(20)]
    cal_jobs = [(lv, s, CANDS_V3[k], k) for k in CANDS_V3 for lv in ("L3_clutter_friction", "L4_severe_physics", "X2_bias7cm") for s in cal_seeds]
    with ProcessPoolExecutor(max_workers=16) as ex:
        cal_res = list(ex.map(job_worker, cal_jobs, chunksize=4))
    cal_sum = {}
    for k in CANDS_V3:
        sub = [r for r in cal_res if r["router"] == k]
        cal_sum[k] = {lv: summ([r for r in sub if r["level"] == lv]) for lv in ("L3_clutter_friction", "L4_severe_physics", "X2_bias7cm")}
        print(f"[V3 CAL {k}] L4={cal_sum[k]['L4_severe_physics']} X2={cal_sum[k]['X2_bias7cm']}", flush=True)
    best_k = max(CANDS_V3.keys(), key=lambda k: (0.5 * cal_sum[k]["L4_severe_physics"]["sr"] + 0.5 * cal_sum[k]["X2_bias7cm"]["sr"])
                 - 1.5 * cal_sum[k]["L4_severe_physics"]["severe_cont"] - 0.8 * cal_sum[k]["X2_bias7cm"]["severe_cont"])
    best_params = CANDS_V3[best_k]
    print(f"[V3 SELECT] {best_k} {best_params}", flush=True)

    ev_jobs = []
    for lv in ("L2_occluder", "L3_clutter_friction", "L4_severe_physics"):
        for s in seeds40:
            ev_jobs.append((lv, s, best_params, "F1_v3"))
    for s in seeds30:
        ev_jobs.append(("X2_bias7cm", s, best_params, "F1_v3"))
    with ProcessPoolExecutor(max_workers=16) as ex:
        ev_res = list(ex.map(job_worker, ev_jobs, chunksize=4))

    f_sum = {lv: {"F1_v3": summ([r for r in ev_res if r["level"] == lv])} for lv in ("L2_occluder", "L3_clutter_friction", "L4_severe_physics", "X2_bias7cm")}
    prev = json.load(open(os.path.join(HERE, "f1a_results.json")))["results"]
    prev2 = json.load(open(os.path.join(HERE, "f1a_v2_results.json")))["results"]
    lookup = {(r["level"], r["seed"], r["router"]): r for r in (prev + prev2 + ev_res)}
    from scipy.stats import binomtest
    mcn = {}
    for ref in ("R_task_only", "R_safe_harness", "F1_v2"):
        for key in ("success", "severe"):
            b = c = 0
            for r in ev_res:
                k0 = (r["level"], r["seed"], ref)
                if k0 not in lookup: continue
                r0 = lookup[k0]
                if r[key] and not r0[key]: b += 1
                elif not r[key] and r0[key]: c += 1
            mcn[f"F1_v3_vs_{ref}_{key}"] = dict(a_only=b, b_only=c, p=(float(binomtest(b, b + c, 0.5).pvalue) if b + c > 0 else 1.0))

    out = {"selected_cand": best_k, "selected_params": best_params, "cal_summary": cal_sum,
           "formal_summary": f_sum, "mcnemar": mcn, "results": ev_res, "partial": False, "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(HERE, "f1a_v3_results.json"), "w"), indent=2)
    print("F1A V3 DONE wall_s=", round(time.time() - t0, 1), json.dumps(f_sum), flush=True)


if __name__ == "__main__":
    main()
