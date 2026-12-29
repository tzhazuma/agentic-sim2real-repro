# -*- coding: utf-8 -*-
"""F2-A common harness: unified env runner, force safety shell, latency protocols, AT metric, stats."""
import os, sys, time, math, json, collections
os.environ.setdefault("MUJOCO_GL", "egl")
SCRIPTS = "/home/fourdvlab/tzh_f2a/scripts"
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import numpy as np
import mujoco
from vision_policy_v3_149 import VisionPolicyRunnerV3
from geo_expert_149 import GeoExpert, build_sets, bounds_at, sample_from_bounds

XML = "/home/fourdvlab/tzh_f2a/assets/07_scene.xml"
WORK = "/home/fourdvlab/tzh_f2a/work/f2a"
os.makedirs(WORK, exist_ok=True)

DT_CTRL = 0.08            # 40 substeps * 0.002 s
MAX_STEPS = 150
T_MAX = MAX_STEPS * DT_CTRL   # 12.0 s sim horizon
H_CHUNK = 4               # action chunk length for route 2 / route 3
TEACHER_GZ = 0.035        # tuned grasp height for this scene (see report)
F_GATE = 3.0              # N, overwritten by calibration JSON if present
RETREAT_STEPS = 6
IMG_SIZE = 84

AT_FORMULA = "AT = success * max(0.0, 1.0 - sim_time_s / T_MAX); sim_time_s = n_sim_steps * 0.08 (includes hold/retreat steps); T_MAX = 12.0 s"


class TeacherPolicy:
    """GeoExpert geometric teacher / route-1 policy (obs-vector only, no vision model)."""
    name = "route1_geo_expert"

    def __init__(self, grasp_z=TEACHER_GZ):
        self.grasp_z = grasp_z
        self.ex = GeoExpert(grasp_z=grasp_z)

    def reset(self):
        self.ex = GeoExpert(grasp_z=self.grasp_z)
        self.ex.reset()

    def query(self, o, runner):
        return [self.ex.act(o, runner.r.env.p_ref.copy())]


class ForceMonitor:
    """Collision contact force monitor.

    A contact is counted as a collision if it involves a left-arm body (baseL/L_link1..8) and is NOT:
      - finger-block grasp contact (L_link7 or L_link8 vs yellow_block)
      - object resting/placement contact: yellow_block vs world(plane) or white_basket, white_basket vs world,
        orange_block vs world
      - finger-finger self contact (L_link7 vs L_link8)
    Peak collision force = max over collision contacts of ||contact force|| (3D), per control step.
    """
    FINGERS = {"L_link7", "L_link8"}
    ROBOT = {"baseL", "L_link1", "L_link2", "L_link3", "L_link4", "L_link5", "L_link6", "L_link7", "L_link8"}

    def __init__(self, m):
        self.m = m
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        self.cf = np.zeros(6)

    def step(self, d):
        peak = 0.0
        pair = None
        for i in range(d.ncon):
            c = d.contact[i]
            n1 = self.names[self.m.geom_bodyid[c.geom1]]
            n2 = self.names[self.m.geom_bodyid[c.geom2]]
            if n1 == n2:
                continue
            if n1 not in self.ROBOT and n2 not in self.ROBOT:
                continue
            s = {n1, n2}
            if s == {"L_link7", "L_link8"}:
                continue
            if ("yellow_block" in s) and (s & self.FINGERS):
                continue
            if "yellow_block" in s and ("world" in s or "white_basket" in s):
                continue
            if s == {"white_basket", "world"} or s == {"orange_block", "world"}:
                continue
            mujoco.mj_contactForce(self.m, d, i, self.cf)
            fn = float(np.linalg.norm(self.cf[:3]))
            if fn > peak:
                peak = fn
                pair = (n1, n2)
        return peak, pair


class EnvRunner:
    def __init__(self):
        self.r = VisionPolicyRunnerV3(XML)
        self.m = self.r.env.m
        self.d = self.r.env.datas[0]
        self.fm = ForceMonitor(self.m)
        self.renderer = mujoco.Renderer(self.m, width=IMG_SIZE, height=IMG_SIZE)
        self.topcam_id = self.m.camera("topcam").id

    def reset(self, params):
        return self.r.reset(list(params))

    def render84(self):
        self.renderer.update_scene(self.d, camera=self.topcam_id)
        return self.renderer.render()


def _grip_sign(a):
    return 1.0 if a[3] >= 0.0 else -1.0


def hold_action(prev_a):
    return np.array([0.0, 0.0, 0.0, _grip_sign(prev_a), 0.0, 0.0])


def retreat_action(prev_a):
    return np.array([0.0, 0.0, 1.0, _grip_sign(prev_a), 0.0, 0.0])


def run_episode(runner, policy, params, protocol="offline", f_gate=F_GATE,
                retreat_steps=RETREAT_STEPS, max_steps=MAX_STEPS, verbose=False):
    r = runner.r
    fm = runner.fm
    o = runner.reset(params)
    policy.reset()
    prev_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    chunk = []
    ci = 0
    shell_active = False
    shell_left = 0
    triggers = 0
    shell_steps = 0
    hold_steps = 0
    peak_ep = 0.0
    peak_pair = None
    wall_list = []
    n_queries = 0
    steps = 0
    done = False
    info = {"success": False, "oob": False, "timeout": False}
    first_trigger_step = None
    t_ep0 = time.perf_counter()
    while steps < max_steps and not done:
        if shell_active:
            a = retreat_action(prev_a)
        else:
            if ci >= len(chunk):
                t0 = time.perf_counter()
                chunk = policy.query(o, runner)
                wall = time.perf_counter() - t0
                wall_list.append(wall)
                n_queries += 1
                ci = 0
                if protocol == "rt_1.0":
                    n_hold = int(round(wall / DT_CTRL))
                    for _ in range(n_hold):
                        if steps >= max_steps or done:
                            break
                        a_h = hold_action(prev_a)
                        o, rw, done, info = r.step(a_h)
                        steps += 1
                        hold_steps += 1
                        pk, pair = fm.step(runner.d)
                        if pk > peak_ep:
                            peak_ep = pk; peak_pair = pair
                        if pk > f_gate:
                            if not shell_active:
                                triggers += 1
                                if first_trigger_step is None:
                                    first_trigger_step = steps
                            shell_active = True
                            shell_left = retreat_steps
                            chunk = []
                            ci = 0
                        prev_a = a_h
                    if done:
                        break
                    if shell_active:
                        continue
            a = chunk[ci]
            ci += 1
        o, rw, done, info = r.step(a)
        steps += 1
        pk, pair = fm.step(runner.d)
        if pk > peak_ep:
            peak_ep = pk; peak_pair = pair
        if shell_active:
            shell_steps += 1
        if pk > f_gate:
            if not shell_active:
                triggers += 1
                if first_trigger_step is None:
                    first_trigger_step = steps
            shell_active = True
            shell_left = retreat_steps
            chunk = []
            ci = 0
        elif shell_active:
            shell_left -= 1
            if shell_left <= 0:
                shell_active = False
        prev_a = a
        if verbose and (steps % 20 == 0):
            print(f"  step {steps} tcp={np.round(runner.d.site_xpos[r.env.tcp],3)} pk={pk:.2f}", flush=True)
    wall_ep = time.perf_counter() - t_ep0
    sim_time = steps * DT_CTRL
    success = bool(info.get("success", False))
    at = float(success) * max(0.0, 1.0 - sim_time / T_MAX)
    infer_ms = float(np.mean(wall_list) * 1000.0) if wall_list else 0.0
    return {
        "success": success,
        "oob": bool(info.get("oob", False)),
        "timeout": bool(info.get("timeout", False)),
        "steps": int(steps),
        "sim_time_s": round(sim_time, 4),
        "at": round(at, 5),
        "n_queries": int(n_queries),
        "mean_infer_ms": round(infer_ms, 4),
        "total_infer_s": round(float(np.sum(wall_list)), 4),
        "hold_steps": int(hold_steps),
        "triggers": int(triggers),
        "trigger_ep": bool(triggers > 0),
        "first_trigger_step": first_trigger_step,
        "shell_steps": int(shell_steps),
        "peak_collision_force_N": round(float(peak_ep), 4),
        "peak_pair": list(peak_pair) if peak_pair else None,
        "wall_episode_s": round(wall_ep, 3),
    }


def get_test_seeds():
    """32 paired test scenes: 16 E_mid + 16 E_hard (fixed seeds from build_sets)."""
    sets = build_sets()
    return [("mid_%02d" % i, sets["E_mid"][i]) for i in range(16)] + \
           [("hard_%02d" % i, sets["E_hard"][i]) for i in range(16)]


def get_train_seeds(n=60, seed=20261229):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        u = k % 4
        b = bounds_at(1.0) if u < 2 else (bounds_at(0.5) if u == 2 else bounds_at(0.75))
        out.append(sample_from_bounds(rng, b))
    return out


def get_calib_seeds(n=24, seed=77001):
    rng = np.random.default_rng(seed)
    return [sample_from_bounds(rng, bounds_at(0.75)) for _ in range(n)]


def load_f_gate(default=F_GATE):
    p = os.path.join(WORK, "force_calibration.json")
    if os.path.exists(p):
        try:
            d = json.load(open(p)); return float(d.get("F_gate_N", d.get("F_gate", default)))
        except Exception:
            pass
    return default


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired binary outcomes a,b (lists of 0/1)."""
    b01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    try:
        from scipy.stats import binomtest
        p = float(binomtest(min(b01, b10), n, 0.5).pvalue * 2.0)
        p = min(1.0, p)
    except Exception:
        # exact two-sided binomial p-value
        from math import comb
        k = min(b01, b10)
        tail = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
        p = min(1.0, 2.0 * tail)
    return p, b01, b10


def wilcoxon_p(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    d = a - b
    if np.allclose(d, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    except Exception:
        try:
            from scipy.stats import ttest_rel
            return float(ttest_rel(a, b).pvalue)
        except Exception:
            return float("nan")


def summarize_episodes(eps):
    n = len(eps)
    succ = [1 if e["success"] else 0 for e in eps]
    ats = [e["at"] for e in eps]
    trig = [1 if e["trigger_ep"] else 0 for e in eps]
    trig_succ = [1 for e in eps if e["trigger_ep"] and e["success"]]
    return {
        "n": n,
        "sr": round(float(np.mean(succ)), 4),
        "n_success": int(sum(succ)),
        "mean_at": round(float(np.mean(ats)), 4),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 2),
        "mean_sim_time_s": round(float(np.mean([e["sim_time_s"] for e in eps])), 3),
        "mean_infer_ms": round(float(np.mean([e["mean_infer_ms"] for e in eps if e["n_queries"] > 0])), 4) if any(e["n_queries"] > 0 for e in eps) else 0.0,
        "mean_queries_per_ep": round(float(np.mean([e["n_queries"] for e in eps])), 2),
        "mean_hold_steps": round(float(np.mean([e["hold_steps"] for e in eps])), 2),
        "trigger_rate": round(float(np.mean(trig)), 4),
        "n_trigger_episodes": int(sum(trig)),
        "mean_peak_collision_force_N": round(float(np.mean([e["peak_collision_force_N"] for e in eps])), 4),
        "max_peak_collision_force_N": round(float(np.max([e["peak_collision_force_N"] for e in eps])), 4),
        "post_trigger_recovery_sr": round(float(len(trig_succ) / max(1, sum(trig))), 4),
        "mean_wall_episode_s": round(float(np.mean([e["wall_episode_s"] for e in eps])), 3),
    }
