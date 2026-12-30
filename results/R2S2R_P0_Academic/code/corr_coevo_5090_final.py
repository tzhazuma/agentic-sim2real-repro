# -*- coding: utf-8 -*-
"""F-CORR (experiment #3): failure-attribution-driven corrective trajectory generation
+ weight post-training on the previous student (with replay) under a Playground / isolated-Exam split.

Arms (2 training seeds x 2 generations):
  B0              : initial student PI0 (fixed)
  U-WT            : uniform Playground teacher demos + weight post-training (replay 25%)
  C-Demo          : failure-concentrated bucket teacher demos (full successful trajectories)
                    + identical weight post-training (replay 25%)
  C-State         : state-level teacher action relabeling of real student-visited Playground
                    trajectories (75% failed / 25% success states), failure critical-window
                    weighted loss (2.5x) + identical weight post-training (replay 25%)
  C-State-Scratch : same C-State data, but every generation retrains from PI0 init on the
                    cumulative supervision set with identical epochs (same cumulative optimizer steps)

Isolated fixed Exam sets (generated once, seeds disjoint from all Playground collection):
  main  : s_env in {1.0,1.4,1.8,2.2,2.6} (n=30 each) + PhysHard (n=60) + PhysStress (n=30)
          -> identical generation code and RNG seeds to tfs_coevo.make_fixed_sets (comparable to tfs_results.json)
  heldout: mu_scale in [1.25,1.45] (excluded from Playground mu_range [0.70,1.25]), n=80
  playground_eval: fixed in-domain Playground items, n=36

Attribution: local OpenAI-compatible LLM endpoint (llama-swap 127.0.0.1:18083, qwen4-basalt)
on a batch of failed student trajectories (structured trajectory summary -> strict JSON),
plus a multi-dimensional trajectory-signature rule attributor on all failed trajectories
(rule windows used where LLM unavailable/invalid). Action supervision labels ALWAYS come from
the simulation teacher GeoExpert, never from the LLM.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import sys, json, time, copy, math, urllib.request
from math import comb
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import torch
torch.set_num_threads(4)
sys.path.insert(0, "/data/tangzh/r2s2r_evo_e1/pylibs")
SCRIPTS_DIR = "/home/fourdvlab/tzh_f2a/scripts"
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from nets import load_actor, actor_to_numpy, numpy_actor_det, save_ckpt, Actor
from geo_expert_149 import bounds_at, sample_from_bounds, GeoExpert
import mujoco

BASE = "/home/fourdvlab/tzh_f2a"
XML = BASE + "/assets/07_scene.xml"
PI0 = BASE + "/ckpts/formal_s0_r1.pt"
BASE_DATA = BASE + "/data/v3_teacher_demos.npz"
OUT_DIR = "/home/fourdvlab/tzh_f_corr_v2"

LEVELS = [1.0, 1.4, 1.8, 2.2, 2.6]
MU_RANGE = (0.7, 1.45)
MASS_RANGE = (0.8, 1.35)
PHYS_STRESS_S = (1.6, 2.2)
PHYS_STRESS_MU = (0.5, 0.8)
PHYS_STRESS_MASS = (0.9, 1.35)

PLAYGROUND = dict(s_range=(0.6, 2.6), mu_range=(0.70, 1.25), m_range=(0.80, 1.35))
HELDOUT_EXAM = dict(mu_range=(1.25, 1.45), m_range=(0.80, 1.35), s_range=(0.6, 2.6), n=80,
                    rng_p5_seed=951201, rng_phys_seed=951202)
PLAY_EVAL = dict(mu_range=(0.70, 1.25), m_range=(0.80, 1.35), s_range=(0.6, 2.6), n=36,
                 rng_p5_seed=961201, rng_phys_seed=961202)

FAIL_TYPES = ["no_lift", "lifted_not_delivered", "in_basket_unsettled", "oob"]

# Playground 12 diagnostic buckets (3 position-scale x 2 mu x 2 mass)
SBINS = [("P0", 0.6, 1.2), ("P1", 1.2, 1.8), ("P2", 1.8, 2.6)]
PMUBINS = [("muL", PLAYGROUND["mu_range"][0], 0.975), ("muH", 0.975, PLAYGROUND["mu_range"][1])]
PMBINS = [("mL", PLAYGROUND["m_range"][0], 1.075), ("mH", 1.075, PLAYGROUND["m_range"][1])]
PBUCKETS = []
for _sn, _slo, _shi in SBINS:
    for _mn, _mlo, _mhi in PMUBINS:
        for _gn, _glo, _ghi in PMBINS:
            PBUCKETS.append(dict(id=len(PBUCKETS), label="%s_%s_%s" % (_sn, _mn, _gn),
                                 s_bin=_sn, mu_bin=_mn, m_bin=_gn,
                                 s_lo=_slo, s_hi=_shi, mu_lo=_mlo, mu_hi=_mhi, m_lo=_glo, m_hi=_ghi))

CFG = dict(
    n_per_level=30, n_physhard=60, n_physstress=30,
    n_new_transitions=8000,
    c_state_success_state_frac=0.25,
    critical_window_weight=2.5,
    replay_frac=0.25,
    replay_rng_seed=5242,
    n_replay=None,  # filled below: round(n_new * frac/(1-frac)) = 2667
    epochs=25, lr=2e-4, batch=512, ema=0.99,
    training_seeds=[0, 1], generations=[1, 2],
    n_workers=16,
    c_demo_n_probe_per_bucket=8,
    c_demo_feas_min=0.30,
    c_state_rollout_round_size=64,
    c_state_max_rollout_rounds=16,
    c_state_min_fail_states=6000,
    c_state_min_succ_states=2000,
    n_llm_per_run=15,
    llm=dict(base_url="http://127.0.0.1:18083/v1/chat/completions", model="qwen4-basalt",
             api_key="basalt", timeout_s=90, max_tokens=260),
    failure_classifier=dict(no_lift_max_z=0.06, basket_x_tol=0.135, basket_y_tol=0.155, basket_z_max=0.085),
)
CFG["n_replay"] = int(round(CFG["n_new_transitions"] * CFG["replay_frac"] / (1.0 - CFG["replay_frac"])))
MAIN_SETS = [str(s) for s in LEVELS] + ["PhysHard", "PhysStress"]
SUITE_SETS = MAIN_SETS + ["HeldoutExam", "PlaygroundEval"]

FAILURE_STAGES = ["approach", "grasp_close", "lift", "carry", "release", "settle", "oob", "unknown"]
ROOT_CAUSES = [
    "approach_offset_never_aligned",
    "close_misaligned_early",
    "close_too_late_or_empty_grasp",
    "lift_insufficient_or_slip",
    "low_friction_carry_drop",
    "carry_path_deviation",
    "release_position_error",
    "post_place_unsettled",
    "oob_drop",
    "timeout_unclassified",
]
ROOT_CAUSE_ZH = {
    "approach_offset_never_aligned": "接近阶段XY偏差过大，从未对准方块",
    "close_misaligned_early": "夹爪尚未对准就提前闭合/下降偏差",
    "close_too_late_or_empty_grasp": "闭合时机过晚或空抓(夹爪未夹住方块)",
    "lift_insufficient_or_slip": "抬升不足或夹持滑脱",
    "low_friction_carry_drop": "低摩擦搬运途中滑落",
    "carry_path_deviation": "搬运/下降路径偏离篮子",
    "release_position_error": "释放位置偏离篮子",
    "post_place_unsettled": "放入篮子后未稳定(超时未满足成功条件)",
    "oob_drop": "方块掉出工作区域(out of bounds)",
    "timeout_unclassified": "其他超时失败",
}


# ----------------------------------------------------------------------------- env helpers
_R = None


def _get_r():
    global _R
    if _R is None:
        from vision_policy_v3_149 import VisionPolicyRunnerV3
        _R = VisionPolicyRunnerV3(XML)
        m = _R.env.m
        bg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == int(_R.env.b_blk)]
        _R._blk_geoms = bg
        _R._base_mu = np.array([m.geom_friction[g, 0] for g in bg])
        _R._base_mass = float(m.body_mass[_R.env.b_blk])
        _R._base_iner = np.array(m.body_inertia[_R.env.b_blk], dtype=float).copy()
    return _R


def _apply_phys(r, mu_s, m_s):
    m = r.env.m; d = r.env.datas[0]
    for k, g in enumerate(r._blk_geoms):
        m.geom_friction[g, 0] = float(r._base_mu[k]) * float(mu_s)
    m.body_mass[r.env.b_blk] = r._base_mass * float(m_s)
    m.body_inertia[r.env.b_blk] = r._base_iner * float(m_s)
    mujoco.mj_setConst(m, d)


def _setup_runner(r):
    r.global_bias = np.zeros(2)
    r.topcam_glare = False
    r.topcam_noise = 0.0
    r.env.perception_mode = "custom"


def _classify_fail(ok, info, max_z, blk, bas):
    if ok:
        return "success"
    if info.get("oob"):
        return "oob"
    if max_z < 0.06:
        return "no_lift"
    in_x = abs(blk[0] - bas[0]) < 0.135
    in_y = abs(blk[1] - bas[1]) < 0.155
    if in_x and in_y and 0.0 < blk[2] < 0.085:
        return "in_basket_unsettled"
    return "lifted_not_delivered"


def _sample_playground(rng):
    s = float(rng.uniform(*PLAYGROUND["s_range"]))
    p5 = sample_from_bounds(rng, bounds_at(s))
    mu = float(rng.uniform(*PLAYGROUND["mu_range"]))
    m = float(rng.uniform(*PLAYGROUND["m_range"]))
    return p5 + [mu, m]


def _sample_bucket(rng, b):
    s = float(rng.uniform(b["s_lo"], b["s_hi"]))
    p5 = sample_from_bounds(rng, bounds_at(s))
    mu = float(rng.uniform(b["mu_lo"], b["mu_hi"]))
    m = float(rng.uniform(b["m_lo"], b["m_hi"]))
    return p5 + [mu, m]


def state_teacher_act(o, p_ref):
    """State-conditioned deterministic geometric teacher action (state-aligned interface).

    Uses the same waypoints/phase logic as GeoExpert but infers the task phase strictly from
    the current observation (block held / in basket / aligned-low -> close / approach), so the
    label a_teacher(o_t, p_ref_t) is a pure function of the student-visited state instead of
    depending on an internal phase-history that can desynchronize from the student.
    """
    o = np.asarray(o, dtype=np.float64)
    tcp_z = float(o[14])
    b_rel = o[16:19]
    bas_rel = o[19:21]
    jaw = float(o[15])
    bxy = math.hypot(float(b_rel[0]), float(b_rel[1]))
    basxy = math.hypot(float(bas_rel[0]), float(bas_rel[1]))
    blk_z = float(o[23])
    blk_bas = math.hypot(float(b_rel[0]) - float(bas_rel[0]), float(b_rel[1]) - float(bas_rel[1]))
    gripped = (0.17 < jaw < 0.85) and bxy < 0.05 and tcp_z > 0.045
    held = gripped or (blk_z > 0.065 and bxy < 0.05)
    in_basket = (not held) and blk_bas < 0.14 and 0.0 < blk_z < 0.085
    if held:
        if basxy > 0.035 and tcp_z < 0.165:
            goal = np.array([o[12] + 0.2 * float(b_rel[0]), o[13] + 0.2 * float(b_rel[1]), 0.20])
            grip = -1.0
        elif basxy < 0.035 and tcp_z < 0.145:
            goal = np.array([o[12], o[13], 0.22]); grip = 1.0
        else:
            tz = 0.20 if basxy > 0.022 else 0.125
            goal = np.array([o[12] + float(bas_rel[0]), o[13] + float(bas_rel[1]), tz])
            grip = -1.0
    elif in_basket:
        goal = np.array([o[12], o[13], 0.22]); grip = 1.0
    else:
        if bxy < 0.012 and tcp_z < 0.056:
            if jaw < 0.17:
                goal = np.array([o[12] + float(b_rel[0]), o[13] + float(b_rel[1]), 0.044]); grip = 1.0
            else:
                bxr = float(b_rel[0]) if bxy > 0.003 else 0.0
                byr = float(b_rel[1]) if bxy > 0.003 else 0.0
                goal = np.array([o[12] + 0.5 * bxr, o[13] + 0.5 * byr, 0.044]); grip = -1.0
        else:
            tz = 0.044 if bxy < 0.012 else 0.135
            goal = np.array([o[12] + float(b_rel[0]), o[13] + float(b_rel[1]), tz]); grip = 1.0
    a_xyz = np.clip((goal - np.asarray(p_ref, dtype=np.float64)) / 0.015, -1.0, 1.0)
    return np.array([a_xyz[0], a_xyz[1], a_xyz[2], grip, 0.0, 0.0], dtype=np.float32)


# ----------------------------------------------------------------------------- fixed sets
def make_fixed_sets(n_per=30, n_hard=60, n_stress=30):
    """Identical to tfs_coevo.make_fixed_sets (same RNG seeds) for comparability."""
    sets = {}
    for li, s in enumerate(LEVELS):
        r = np.random.default_rng(910000 + li * 1009)
        rp = np.random.default_rng(920000 + li * 1009)
        b = bounds_at(float(s))
        items = []
        for _ in range(n_per):
            p5 = sample_from_bounds(r, b)
            items.append(p5 + [float(rp.uniform(*MU_RANGE)), float(rp.uniform(*MASS_RANGE))])
        sets[str(s)] = items
    rh = np.random.default_rng(930777)
    hard = []
    for _ in range(n_hard):
        s = float(rh.uniform(1.6, 2.4))
        p5 = sample_from_bounds(rh, bounds_at(s))
        hard.append(p5 + [float(rh.uniform(0.6, 1.6)), float(rh.uniform(0.75, 1.4))])
    sets["PhysHard"] = hard
    rs = np.random.default_rng(940777)
    rsp = np.random.default_rng(940778)
    stress = []
    for _ in range(n_stress):
        s = float(rs.uniform(*PHYS_STRESS_S))
        p5 = sample_from_bounds(rsp, bounds_at(s))
        stress.append(p5 + [float(rs.uniform(*PHYS_STRESS_MU)), float(rs.uniform(*PHYS_STRESS_MASS))])
    sets["PhysStress"] = stress
    return sets


def make_heldout_exam(spec):
    rng_p = np.random.default_rng(spec["rng_p5_seed"])
    rng_ph = np.random.default_rng(spec["rng_phys_seed"])
    items = []
    for _ in range(spec["n"]):
        s = float(rng_p.uniform(*spec["s_range"]))
        p5 = sample_from_bounds(rng_p, bounds_at(s))
        items.append(p5 + [float(rng_ph.uniform(*spec["mu_range"])), float(rng_ph.uniform(*spec["m_range"]))])
    return items


def make_playground_eval(spec):
    rng_p = np.random.default_rng(spec["rng_p5_seed"])
    rng_ph = np.random.default_rng(spec["rng_phys_seed"])
    items = []
    for _ in range(spec["n"]):
        s = float(rng_p.uniform(*spec["s_range"]))
        p5 = sample_from_bounds(rng_p, bounds_at(s))
        items.append(p5 + [float(rng_ph.uniform(*spec["mu_range"])), float(rng_ph.uniform(*spec["m_range"]))])
    return items


# ----------------------------------------------------------------------------- student evaluation
def _eval_chunk(task):
    mi, w, items = task
    r = _get_r()
    _setup_runner(r)
    out = []
    for idx, p in items:
        mu_s, m_s = (p[5], p[6]) if len(p) >= 7 else (1.0, 1.0)
        _apply_phys(r, mu_s, m_s)
        o = r.reset([p[0], p[1], p[2], p[3], p[4]])
        info = {"success": False, "oob": False}
        max_z = 0.0
        nst = 0
        for t in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, _, done, info = r.step(a)
            nst = t + 1
            z = float(r.env.datas[0].xpos[r.env.b_blk][2])
            if z > max_z:
                max_z = z
            if done:
                break
        d = r.env.datas[0]
        blk = d.xpos[r.env.b_blk].copy()
        bas = d.xpos[r.env.b_bas].copy()
        ok = bool(info["success"])
        ft = _classify_fail(ok, info, max_z, blk, bas)
        out.append((idx, ok, ft, float(max_z), int(nst)))
    return mi, out


def eval_many(w_list, items, workers=14, chunk_size=4):
    """Evaluate a list of models (numpy weight dicts) on the same flat item list."""
    chunks = []
    for mi, w in enumerate(w_list):
        for st in range(0, len(items), chunk_size):
            sub = [(i, items[i]) for i in range(st, min(len(items), st + chunk_size))]
            chunks.append((mi, w, sub))
    res = [[None] * len(items) for _ in w_list]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for mi, sub in ex.map(_eval_chunk, chunks):
            for idx, ok, ft, mz, nst in sub:
                res[mi][idx] = (bool(ok), ft, float(mz), int(nst))
    return res


def build_suite_items(fixed):
    flat = []
    spans = {}
    for sname in SUITE_SETS:
        st = len(flat)
        flat.extend(fixed[sname])
        spans[sname] = (st, len(flat))
    return flat, spans


def summarize_suite(res, fixed):
    out = {}
    for sname in SUITE_SETS:
        st, en = spans_of[sname]
        pl = fixed[sname]
        succ = []
        fails = {k: 0 for k in FAIL_TYPES}
        for i in range(len(pl)):
            ok, ft, mz, nst = res[st + i]
            succ.append(1 if ok else 0)
            if not ok:
                fails[ft if ft in fails else "oob"] += 1
        out[sname] = dict(n=len(pl), sr=round(sum(succ) / max(1, len(succ)), 4),
                          successes=succ, fail_counts=fails)
    return out


spans_of = None


# ----------------------------------------------------------------------------- teacher demo collection
def _teacher_chunk(jobs):
    r = _get_r()
    _setup_runner(r)
    out = []
    for p in jobs:
        _apply_phys(r, p[5], p[6])
        o = r.reset([p[0], p[1], p[2], p[3], p[4]])
        ex = GeoExpert(); ex.reset()
        obs_l, act_l = [], []
        ok = False
        for _ in range(150):
            a = ex.act(o, r.env.p_ref.copy())
            obs_l.append(np.asarray(o, dtype=np.float32))
            act_l.append(np.asarray(a, dtype=np.float32))
            o, _, done, info = r.step(a)
            if info.get("success"):
                ok = True
            if done and ok:
                break
        if ok and len(obs_l) > 5:
            out.append((True, np.asarray(obs_l, dtype=np.float32).reshape(-1, 27),
                        np.asarray(act_l, dtype=np.float32).reshape(-1, 6)))
        else:
            out.append((False, None, None))
    return out


def _expert_ok_chunk(jobs):
    r = _get_r()
    _setup_runner(r)
    oks = []
    for p in jobs:
        _apply_phys(r, p[5], p[6])
        o = r.reset([p[0], p[1], p[2], p[3], p[4]])
        ex = GeoExpert(); ex.reset()
        ok = False
        for _ in range(150):
            a = ex.act(o, r.env.p_ref.copy())
            o, _, done, info = r.step(a)
            if info.get("success"):
                ok = True
            if done and ok:
                break
        oks.append(bool(ok))
    return oks


def expert_probe(items, workers=14, chunk_size=6):
    jobs = [[p[0], p[1], p[2], p[3], p[4], p[5], p[6]] for p in items]
    chunks = [jobs[i:i + chunk_size] for i in range(0, len(jobs), chunk_size)]
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for oks in ex.map(_expert_ok_chunk, chunks):
            res.extend(oks)
    return res


def collect_teacher(sampler, target_transitions, seed, workers=14, chunk_size=8, max_rounds=16):
    """Collect successful teacher trajectories until >= target transitions; trim tail to exact target."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    obs_l, act_l = [], []
    n_trans = 0
    n_att = 0
    n_succ = 0
    rounds_meta = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rnd in range(max_rounds):
            if n_trans >= target_transitions:
                break
            rem = target_transitions - n_trans
            n_cand = max(8, min(160, int(rem / 62.0 * 1.35) + 8))
            params = [sampler(rng) for _ in range(n_cand)]
            chunks = [params[i:i + chunk_size] for i in range(0, len(params), chunk_size)]
            r_att = 0; r_succ = 0; r_tr = 0
            for res in ex.map(_teacher_chunk, chunks):
                for ok, ob, ac in res:
                    r_att += 1
                    if ok:
                        r_succ += 1
                        r_tr += len(ob)
                        obs_l.append(ob); act_l.append(ac)
            n_att += r_att; n_succ += r_succ; n_trans += r_tr
            rounds_meta.append(dict(round=rnd, candidates=n_cand, attempted=r_att, success=r_succ, transitions=r_tr))
    if obs_l:
        obs = np.concatenate(obs_l, axis=0).astype(np.float32)
        act = np.concatenate(act_l, axis=0).astype(np.float32)
    else:
        obs = np.zeros((0, 27), np.float32); act = np.zeros((0, 6), np.float32)
    raw_trans = int(len(obs))
    trimmed = 0
    if raw_trans > target_transitions:
        trimmed = raw_trans - target_transitions
        obs = obs[:target_transitions]
        act = act[:target_transitions]
    return obs, act, dict(
        n_new_transitions=int(len(obs)), raw_transitions=raw_trans, trimmed_tail_steps=int(trimmed),
        n_new_trajectories=int(n_succ), teacher_attempts=int(n_att), teacher_success_trajs=int(n_succ),
        teacher_sr=round(n_succ / max(1, n_att), 4), wall_s=round(time.time() - t0, 1), rounds=rounds_meta)


# ----------------------------------------------------------------------------- student rollout (C-State harvesting)
def _student_chunk(task):
    w, jobs = task
    r = _get_r()
    _setup_runner(r)
    out = []
    for ep_id, p in jobs:
        _apply_phys(r, p[5], p[6])
        o = r.reset([p[0], p[1], p[2], p[3], p[4]])
        obs_l = []; at_l = []; as_l = []
        tcp_l = []; blk_l = []; jaw_l = []; grip_l = []
        ok = False; info = {"success": False, "oob": False}
        max_z = 0.0; nst = 0
        for t in range(150):
            d0 = r.env.datas[0]
            obs_l.append(np.asarray(o, dtype=np.float32))
            pref = r.env.p_ref.copy()
            a_t = state_teacher_act(o, pref)
            at_l.append(np.asarray(a_t, dtype=np.float32))
            a = numpy_actor_det(w, o[None])[0]
            as_l.append(np.asarray(a, dtype=np.float32))
            tcp_l.append(d0.site_xpos[r.env.tcp].copy())
            blk_l.append(d0.xpos[r.env.b_blk].copy())
            jaw_l.append(float(o[15]))
            grip_l.append(float(o[25]))
            o, _, done, info = r.step(a)
            z = float(r.env.datas[0].xpos[r.env.b_blk][2])
            if z > max_z:
                max_z = z
            nst = t + 1
            if done:
                break
        d = r.env.datas[0]
        blk_final = d.xpos[r.env.b_blk].copy()
        bas_final = d.xpos[r.env.b_bas].copy()
        ok = bool(info.get("success"))
        ft = _classify_fail(ok, info, max_z, blk_final, bas_final)
        out.append(dict(
            ep_id=int(ep_id), p=[float(x) for x in p], ok=ok, failure_class=ft,
            max_z=float(max_z), nst=int(nst), oob=bool(info.get("oob")),
            obs=np.stack(obs_l).astype(np.float32), act_teach=np.stack(at_l).astype(np.float32),
            act_stu=np.stack(as_l).astype(np.float32),
            tcp=np.stack(tcp_l).astype(np.float32), blk=np.stack(blk_l).astype(np.float32),
            jaw=np.asarray(jaw_l, dtype=np.float32), grip=np.asarray(grip_l, dtype=np.float32)))
    return out


def student_rollout_batch(w, items, workers=14, chunk_size=4, ep_id0=0):
    tasks = []
    for st in range(0, len(items), chunk_size):
        sub = [(ep_id0 + st + k, items[st + k]) for k in range(min(chunk_size, len(items) - st))]
        tasks.append((w, sub))
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for episodes in ex.map(_student_chunk, tasks):
            res.extend(episodes)
    return res


# ----------------------------------------------------------------------------- rule attribution
def _r3(x):
    return round(float(x), 4)


def extract_features(ep):
    tcp = ep["tcp"].astype(float)
    blk = ep["blk"].astype(float)
    bas = np.array([ep["p"][3], ep["p"][4]], dtype=float)
    grip = ep["grip"].astype(float)
    jaw = ep["jaw"].astype(float)
    T = int(len(tcp))
    bxy = np.linalg.norm(blk[:, :2] - tcp[:, :2], axis=1)
    dbas = np.linalg.norm(blk[:, :2] - bas[None, :], axis=1)
    tcp_z = tcp[:, 2]
    blk_z = blk[:, 2]
    close_idx = np.where(grip < 0.3)[0]
    t_close = int(close_idx[0]) if len(close_idx) else None
    align_idx = np.where((bxy < 0.012) & (tcp_z < 0.08))[0]
    t_align = int(align_idx[0]) if len(align_idx) else None
    lift_idx = np.where(blk_z > 0.06)[0]
    t_lift = int(lift_idx[0]) if len(lift_idx) else None
    t_release = None
    if t_close is not None:
        rel_idx = np.where((np.arange(T) > t_close) & (grip > 0.5))[0]
        if len(rel_idx):
            t_release = int(rel_idx[0])
    t_drop = None
    if t_lift is not None:
        for t in range(t_lift + 1, T):
            if blk_z[t] < 0.05 and grip[t] < 0.3 and (t_release is None or t < t_release):
                t_drop = int(t)
                break
    carry_track_err = 0.0
    if t_lift is not None:
        end = t_release if t_release is not None else T
        if end > t_lift:
            carry_track_err = float(bxy[t_lift:end].max())
    oob_step = None
    for t in range(T):
        if blk_z[t] < -0.03 or abs(blk[t, 0]) > 0.6 or abs(blk[t, 1]) > 0.45:
            oob_step = int(t)
            break
    feat = dict(
        T=T,
        t_close=t_close, t_align=t_align, t_lift=t_lift, t_release=t_release, t_drop=t_drop,
        t_bxy_min=int(bxy.argmin()), bxy_min=float(bxy.min()),
        bxy_at_close=(float(bxy[t_close]) if t_close is not None else None),
        jaw_at_close_end=(float(jaw[min(T - 1, t_close + 12)]) if t_close is not None else None),
        jaw_min=float(jaw.min()),
        max_blk_z=float(blk_z.max()),
        carry_track_err=float(carry_track_err),
        release_xy_err=(float(dbas[t_release]) if t_release is not None else None),
        final_dbas=float(dbas[-1]),
        final_blk_z=float(blk_z[-1]),
        oob_step=oob_step,
    )
    return feat


def rule_attribution(ep, feat=None):
    if feat is None:
        feat = extract_features(ep)
    if ep["ok"]:
        return None
    T = feat["T"]
    fc = ep["failure_class"]
    if fc == "oob" or feat["oob_step"] is not None:
        to = feat["oob_step"] if feat["oob_step"] is not None else T - 1
        root = "oob_drop"; stage = "oob"; win = [max(0, to - 25), min(T - 1, to)]
    elif fc == "no_lift":
        if feat["t_close"] is None:
            if feat["bxy_min"] > 0.025:
                root = "approach_offset_never_aligned"; stage = "approach"
                tb = feat["t_bxy_min"]; win = [max(0, tb - 10), min(T - 1, tb + 15)]
            else:
                root = "close_too_late_or_empty_grasp"; stage = "grasp_close"
                ta = feat["t_align"] if feat["t_align"] is not None else feat["t_bxy_min"]
                win = [max(0, ta - 5), min(T - 1, ta + 20)]
        else:
            tc = feat["t_close"]
            if feat["bxy_at_close"] is not None and feat["bxy_at_close"] > 0.020:
                root = "close_misaligned_early"; stage = "grasp_close"
                win = [max(0, tc - 3), min(T - 1, tc + 15)]
            elif feat["jaw_at_close_end"] is not None and feat["jaw_at_close_end"] > 0.17:
                root = "close_too_late_or_empty_grasp"; stage = "grasp_close"
                win = [max(0, tc - 3), min(T - 1, tc + 18)]
            else:
                root = "lift_insufficient_or_slip"; stage = "lift"
                win = [max(0, tc), min(T - 1, tc + 25)]
    elif fc == "in_basket_unsettled":
        root = "post_place_unsettled"; stage = "settle"
        if feat["t_release"] is None:
            win = [max(0, T - 20), T - 1]
        else:
            tr = feat["t_release"]; win = [max(0, tr - 3), min(T - 1, tr + 15)]
    else:  # lifted_not_delivered
        if feat["t_drop"] is not None:
            if ep["p"][5] < 1.05:
                root = "low_friction_carry_drop"; stage = "carry"
            else:
                root = "lift_insufficient_or_slip"; stage = "lift"
            td = feat["t_drop"]; win = [max(0, td - 15), min(T - 1, td + 8)]
        elif feat["t_release"] is not None:
            tr = feat["t_release"]
            if feat["release_xy_err"] is not None and feat["release_xy_err"] > 0.09:
                root = "release_position_error"; stage = "release"
                win = [max(0, tr - 12), min(T - 1, tr + 8)]
            elif feat["carry_track_err"] > 0.05:
                root = "carry_path_deviation"; stage = "carry"
                win = [max(0, tr - 20), min(T - 1, tr + 5)]
            else:
                root = "release_position_error"; stage = "release"
                win = [max(0, tr - 12), min(T - 1, tr + 8)]
        else:
            if feat["final_dbas"] > 0.09:
                root = "carry_path_deviation"; stage = "carry"
                win = [max(0, T - 25), T - 1]
            else:
                root = "release_position_error"; stage = "release"
                win = [max(0, T - 20), T - 1]
    win = [int(max(0, min(T - 1, win[0]))), int(max(0, min(T - 1, win[1])))]
    if win[1] < win[0]:
        win[1] = win[0]
    return dict(method="rule", failure_stage=stage, root_cause_type=root,
                critical_phase_window=win, confidence=1.0,
                explanation_zh=ROOT_CAUSE_ZH.get(root, root))


# ----------------------------------------------------------------------------- LLM attribution
def build_llm_prompt(ep, feat):
    T = feat["T"]
    tcp = ep["tcp"].astype(float); blk = ep["blk"].astype(float)
    bas = np.array([ep["p"][3], ep["p"][4]], dtype=float)
    grip = ep["grip"].astype(float); jaw = ep["jaw"].astype(float)
    key_idx = [0, T - 1]
    for frac in (0.15, 0.3, 0.5, 0.7, 0.85):
        key_idx.append(int(frac * (T - 1)))
    for k in ("t_close", "t_align", "t_lift", "t_drop", "t_release", "t_bxy_min"):
        if feat.get(k) is not None:
            key_idx.append(int(feat[k]))
    idxs = sorted(set(max(0, min(T - 1, i)) for i in key_idx))
    lines = []
    for t in idxs:
        bxy_mm = 1000.0 * float(np.linalg.norm(blk[t, :2] - tcp[t, :2]))
        dbas_mm = 1000.0 * float(np.linalg.norm(blk[t, :2] - bas))
        lines.append("t=%d tcp=(%.1f,%.1f,%.1f)mm blk=(%.1f,%.1f,%.1f)mm bxy=%.1fmm dbas=%.1fmm jaw=%.2f grip=%.2f" % (
            t, 1000 * tcp[t, 0], 1000 * tcp[t, 1], 1000 * tcp[t, 2],
            1000 * blk[t, 0], 1000 * blk[t, 1], 1000 * blk[t, 2], bxy_mm, dbas_mm, jaw[t], grip[t]))
    p = ep["p"]
    txt = (
        "你是机器人操作失败归因分析器。任务：机械臂夹爪抓取黄色方块，抬升并搬运到白色篮子内释放并稳定。"
        "成功判据：方块中心在篮子xy容差(0.135,0.155)m内、高度0<z<0.085m、已释放且速度<0.15m/s。\n"
        "回合参数：bx=%.3f by=%.3f yaw=%.1f tx=%.3f ty=%.3f mu_scale=%.3f m_scale=%.3f；总步数T=%d；"
        "结果: 失败, failure_class=%s, max_blk_z=%.3fm。\n"
        "轨迹摘要（单位mm；bxy=夹爪与方块水平距离, dbas=方块与篮子水平距离；jaw=夹爪开合, grip=夹爪指令):\n%s\n"
        "统计特征：first_close_step=%s, bxy_at_close=%s, max_blk_z=%.3f, first_lift_step=%s, "
        "first_release_step=%s, slip_drop_step=%s, release_xy_err_mm=%s, final_dbas_mm=%.1f, carry_track_err_mm=%.1f。\n"
        "请只输出一个严格 JSON 对象（不要 markdown 代码块，不要额外文字），字段如下：\n"
        "{\"failure_stage\": 从 %s 中选一个, \"root_cause_type\": 从 %s 中选一个, "
        "\"critical_phase_window\": [t0, t1] (0<=t0<=t1<=%d 的整数，失败发生前最关键的相位窗口), "
        "\"confidence\": 0到1的小数, \"explanation_zh\": 不超过80字的中文解释}"
    ) % (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], T, ep["failure_class"], feat["max_blk_z"],
        "\n".join(lines),
        str(feat["t_close"]), ("%.1fmm" % (1000 * feat["bxy_at_close"]) if feat["bxy_at_close"] is not None else "None"),
        feat["max_blk_z"], str(feat["t_lift"]), str(feat["t_release"]), str(feat["t_drop"]),
        ("%.1f" % (1000 * feat["release_xy_err"]) if feat["release_xy_err"] is not None else "None"),
        1000 * feat["final_dbas"], 1000 * feat["carry_track_err"],
        json.dumps(FAILURE_STAGES, ensure_ascii=False), json.dumps(ROOT_CAUSES, ensure_ascii=False), T - 1)
    return txt


def llm_call(prompt, llm_cfg):
    payload = dict(model=llm_cfg["model"],
                   messages=[dict(role="user", content=prompt)],
                   temperature=0.0, max_tokens=int(llm_cfg["max_tokens"]),
                   stream=False, enable_thinking=False)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(llm_cfg["base_url"], data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + llm_cfg["api_key"]})
    with urllib.request.urlopen(req, timeout=float(llm_cfg["timeout_s"])) as resp:
        d = json.loads(resp.read().decode())
    content = d["choices"][0]["message"].get("content", "")
    return content


def parse_llm_attribution(content, T):
    if not isinstance(content, str):
        return None
    s = content.strip()
    if s.startswith("```"):
        s = s.strip("`")
    i = s.find("{"); j = s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(s[i:j + 1])
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    root = d.get("root_cause_type")
    stage = d.get("failure_stage")
    win = d.get("critical_phase_window")
    if root not in ROOT_CAUSES or stage not in FAILURE_STAGES:
        return None
    if not (isinstance(win, (list, tuple)) and len(win) == 2):
        return None
    try:
        t0 = int(round(float(win[0]))); t1 = int(round(float(win[1])))
    except Exception:
        return None
    t0 = max(0, min(T - 1, t0)); t1 = max(0, min(T - 1, t1))
    if t1 < t0:
        t0, t1 = t1, t0
    conf = d.get("confidence", None)
    try:
        conf = float(conf)
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = None
    exp = d.get("explanation_zh", "")
    if not isinstance(exp, str):
        exp = str(exp)
    return dict(method="llm", failure_stage=stage, root_cause_type=root,
                critical_phase_window=[int(t0), int(t1)], confidence=conf,
                explanation_zh=exp[:240])


def llm_status(llm_cfg):
    url = llm_cfg["base_url"].replace("/chat/completions", "/models")
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + llm_cfg["api_key"]})
    with urllib.request.urlopen(req, timeout=10) as r:
        d = json.loads(r.read().decode())
    for m in d.get("data", []):
        if m.get("id") == llm_cfg["model"]:
            st = m.get("status") or {}
            return str(st.get("value", "unknown")) if isinstance(st, dict) else str(st)
    return "unknown"


def ensure_llm_ready(llm_cfg):
    try:
        st = llm_status(llm_cfg)
    except Exception as e:
        return False, "status_err:" + repr(e)
    if st == "loaded":
        return True, "loaded"
    payload = dict(model=llm_cfg["model"],
                   messages=[dict(role="user", content='Reply with only: {"ok": true}')],
                   temperature=0.0, max_tokens=16, stream=False, enable_thinking=False)
    req = urllib.request.Request(llm_cfg["base_url"], data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + llm_cfg["api_key"]})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            resp.read()
        return True, "warmup_ok_from_" + st
    except Exception as e:
        return False, "warmup_err:" + repr(e)


# ----------------------------------------------------------------------------- training
def train_weighted(init_state_dict, obs, act, w, seed, epochs=25, lr=2e-4, batch=512, ema=0.99,
                   ckpt_path=None, torch_threads=4, w0_ref=None):
    t0 = time.time()
    torch.set_num_threads(torch_threads)
    torch.manual_seed(seed)
    actor = Actor()
    actor.load_state_dict({k: v.detach().clone() if torch.is_tensor(v) else v for k, v in init_state_dict.items()})
    actor.train()
    shadow = {k: torch.zeros_like(v) for k, v in actor.named_parameters()}
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    ot = torch.from_numpy(obs.astype(np.float32))
    at = torch.from_numpy(act.astype(np.float32))
    wt = torch.from_numpy(w.astype(np.float32))
    batch = min(int(batch), len(ot))
    idx_diag = torch.randperm(len(ot))[:min(4096, len(ot))]
    with torch.no_grad():
        mu_b, _ = actor(ot[idx_diag])
        se = ((mu_b[:, :5] - at[idx_diag][:, :5]) ** 2).mean(dim=1)
        loss_before = float((se * wt[idx_diag]).sum() / wt[idx_diag].sum())
    step = 0
    for _ in range(epochs):
        perm = torch.randperm(len(ot))
        for s in range(0, len(ot) - batch + 1, batch):
            b = perm[s:s + batch]
            mu, _ = actor(ot[b])
            se = ((mu[:, :5] - at[b][:, :5]) ** 2).mean(dim=1)
            loss = (se * wt[b]).sum() / wt[b].sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in actor.named_parameters():
                    shadow[k].mul_(ema).add_(v.detach(), alpha=1.0 - ema)
            step += 1
    bc = 1.0 - ema ** max(1, step)
    model_ema = copy.deepcopy(actor).eval()
    with torch.no_grad():
        for k, v in model_ema.named_parameters():
            v.copy_(shadow[k] / bc)
        mu_a, _ = model_ema(ot[idx_diag])
        se = ((mu_a[:, :5] - at[idx_diag][:, :5]) ** 2).mean(dim=1)
        loss_after = float((se * wt[idx_diag]).sum() / wt[idx_diag].sum())
    if ckpt_path is not None:
        save_ckpt(ckpt_path, model_ema, meta=dict(seed=int(seed), n_obs=int(len(ot)), steps=int(step)))
    w_np = actor_to_numpy(model_ema)
    p_l2 = None
    if w0_ref is not None:
        p_l2 = float(np.sqrt(sum(float(((w_np[k] - w0_ref[k]) ** 2).sum()) for k in ("W1", "b1", "W2", "b2", "Wmu", "bmu"))))
    diag = dict(seed=int(seed), n_obs=int(len(ot)), steps=int(step),
                loss_before=round(loss_before, 6), loss_after=round(loss_after, 6),
                param_l2_diff_from_pi0=(None if p_l2 is None else round(p_l2, 4)),
                train_s=round(time.time() - t0, 2))
    return w_np, {k: v.detach().clone() for k, v in model_ema.state_dict().items()}, diag


# ----------------------------------------------------------------------------- statistics
def mcnemar_exact(b, c):
    b = int(b); c = int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_lo = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p_hi = sum(comb(n, i) for i in range(n - k, n + 1)) / (2 ** n)
    return float(min(1.0, p_lo + p_hi))


def _pair_stats(rawA, rawB, sname, n_seeds=2):
    n = len(rawA["0"][sname])
    b = c = 0
    a_tot = bb_tot = 0
    per_seed = {}
    for sd in range(n_seeds):
        a = rawA[str(sd)][sname]; bb = rawB[str(sd)][sname]
        bs = sum(1 for i in range(n) if a[i] and not bb[i])
        cs = sum(1 for i in range(n) if (not a[i]) and bb[i])
        per_seed[str(sd)] = dict(b=int(bs), c=int(cs), p=round(mcnemar_exact(bs, cs), 6), n=int(n),
                                 A_sr=round(sum(a) / n, 4), B_sr=round(sum(bb) / n, 4))
        b += bs; c += cs
        a_tot += sum(a); bb_tot += sum(bb)
    return dict(b=int(b), c=int(c), p=round(mcnemar_exact(b, c), 6), n_pairs=int(n_seeds * n),
                A_sr_pooled=round(a_tot / (n_seeds * n), 4), B_sr_pooled=round(bb_tot / (n_seeds * n), 4),
                per_seed=per_seed)


def _pooled_main_stats(rawA, rawB, n_seeds=2):
    b = c = 0
    a_tot = bb_tot = 0
    n_tot = 0
    per_seed = {}
    for sd in range(n_seeds):
        a = []; bb = []
        for sname in MAIN_SETS:
            a.extend(rawA[str(sd)][sname]); bb.extend(rawB[str(sd)][sname])
        n = len(a)
        bs = sum(1 for i in range(n) if a[i] and not bb[i])
        cs = sum(1 for i in range(n) if (not a[i]) and bb[i])
        per_seed[str(sd)] = dict(b=int(bs), c=int(cs), p=round(mcnemar_exact(bs, cs), 6), n=int(n),
                                 A_sr=round(sum(a) / n, 4), B_sr=round(sum(bb) / n, 4))
        b += bs; c += cs; a_tot += sum(a); bb_tot += sum(bb); n_tot += n
    return dict(b=int(b), c=int(c), p=round(mcnemar_exact(b, c), 6), n_pairs=int(n_tot),
                A_sr_pooled=round(a_tot / n_tot, 4), B_sr_pooled=round(bb_tot / n_tot, 4),
                per_seed=per_seed)


def compare_arms(rawA, rawB):
    out = {}
    for sname in SUITE_SETS:
        out[sname] = _pair_stats(rawA, rawB, sname)
    out["_ALL_MAIN_EXAM_POOLED"] = _pooled_main_stats(rawA, rawB)
    return out


# ----------------------------------------------------------------------------- main
def main(out_dir=OUT_DIR, smoke=False):
    global spans_of
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "corr_results.json")
    t_start = time.time()
    workers = CFG["n_workers"]
    if smoke:
        workers = 8

    # ---------------- fixed isolated exam sets
    fixed = make_fixed_sets(n_per=CFG["n_per_level"], n_hard=CFG["n_physhard"], n_stress=CFG["n_physstress"])
    fixed["HeldoutExam"] = make_heldout_exam(HELDOUT_EXAM)
    fixed["PlaygroundEval"] = make_playground_eval(PLAY_EVAL)
    flat_items, spans_of = build_suite_items(fixed)

    # ---------------- PI0 baseline
    a0, _, _ = load_actor(PI0, map_location="cpu")
    w0 = actor_to_numpy(a0)
    pi0_state = {k: v.detach().clone() for k, v in a0.state_dict().items()}
    w0_ref = {k: np.array(w0[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2", "Wmu", "bmu")}
    t0 = time.time()
    res0 = eval_many([w0], flat_items, workers=workers)[0]
    b0 = summarize_suite(res0, fixed)
    b0_raw = {str(sd): {sname: b0[sname]["successes"] for sname in SUITE_SETS} for sd in (0, 1)}
    pi0_sr_map = {k: b0[k]["sr"] for k in SUITE_SETS}
    critical_levels = [k for k in [str(s) for s in LEVELS] if 0.2 <= pi0_sr_map[k] <= 0.8]
    print("PI0 fixed SRs:", pi0_sr_map, "critical:", critical_levels, "wall", round(time.time() - t0, 1), flush=True)

    split_spec = dict(
        playground=dict(s_range=list(PLAYGROUND["s_range"]), mu_range=list(PLAYGROUND["mu_range"]),
                        m_range=list(PLAYGROUND["m_range"]),
                        note="only domain used for ALL corrective/training data collection (uniform sampling, "
                             "C-Demo bucket sampling, C-State student rollouts); mu_scale strictly <= 0.70..1.25"),
        heldout_exam=dict(mu_range=list(HELDOUT_EXAM["mu_range"]), m_range=list(HELDOUT_EXAM["m_range"]),
                          s_range=list(HELDOUT_EXAM["s_range"]), n=HELDOUT_EXAM["n"],
                          rng_p5_seed=HELDOUT_EXAM["rng_p5_seed"], rng_phys_seed=HELDOUT_EXAM["rng_phys_seed"],
                          note="mu_scale band [1.25,1.45] is completely excluded from Playground: never rolled out, "
                               "never attributed, never trained on; PI0 fixed once before any collection"),
        main_exam=dict(levels=LEVELS, n_per_level=CFG["n_per_level"], n_physhard=CFG["n_physhard"],
                       n_physstress=CFG["n_physstress"],
                       note="identical generator & RNG seeds to tfs_coevo.make_fixed_sets for comparability"),
        playground_eval=dict(n=PLAY_EVAL["n"], rng_p5_seed=PLAY_EVAL["rng_p5_seed"],
                             rng_phys_seed=PLAY_EVAL["rng_phys_seed"]),
        diagnostics=dict(n_per_bucket=CFG["c_demo_n_probe_per_bucket"],
                         seed_schemes=dict(
                             c_demo_diag="710000 + g*1000 + sd*100 + bid",
                             c_state_rollout="720000 + g*1000 + sd*100 + round*1009",
                             c_state_state_sample="730000 + g*100 + sd",
                             u_collect="700000 + g*100 + sd",
                             c_demo_collect="705000 + g*100 + sd",
                             c_state_llm_select="735000 + g*100 + sd")),
    )
    rec = dict(
        experiment="F-CORR: failure-attribution-driven corrective trajectories + weight post-training (Playground vs isolated Exam)",
        config=dict(
            levels=LEVELS, mu_range=list(MU_RANGE), mass_range=list(MASS_RANGE),
            phys_stress=dict(s=PHYS_STRESS_S, mu=PHYS_STRESS_MU, mass=PHYS_STRESS_MASS),
            playground=dict(s_range=list(PLAYGROUND["s_range"]), mu_range=list(PLAYGROUND["mu_range"]),
                            m_range=list(PLAYGROUND["m_range"])),
            heldout_exam=HELDOUT_EXAM, playground_eval=PLAY_EVAL,
            crit_window_weight=CFG["critical_window_weight"],
            c_state_success_state_frac=CFG["c_state_success_state_frac"],
            train_budget=dict(n_new_transitions=CFG["n_new_transitions"], replay_frac=CFG["replay_frac"],
                              n_replay=CFG["n_replay"], n_train_total=CFG["n_new_transitions"] + CFG["n_replay"],
                              note="n_new_transitions matched EXACTLY across U-WT/C-Demo/C-State (tail-trimmed for "
                                   "teacher demo collections, sampled exactly for C-State); replay set fixed (base "
                                   "teacher demos from v3_teacher_demos.npz sampled with rng seed 5242)."),
            train_hparams=dict(epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"], ema=CFG["ema"],
                               optimizer="Adam", grad_clip=1.0, loss="weighted MSE on action dims 0:5",
                               init_rule="WT arms start from previous-gen same-arm/same-seed weights (gen1 from PI0); "
                                         "C-State-Scratch starts from PI0 init each gen and trains on cumulative data "
                                         "with same epochs (= same cumulative optimizer steps)"),
            training_seeds=CFG["training_seeds"], generations=CFG["generations"],
            arms=["B0", "U-WT", "C-Demo", "C-State", "C-State-Scratch"],
            failure_types=FAIL_TYPES, failure_classifier=CFG["failure_classifier"],
            failure_stages=FAILURE_STAGES, root_causes=ROOT_CAUSES,
            p_buckets=[{k: b[k] for k in ("id", "label", "s_lo", "s_hi", "mu_lo", "mu_hi", "m_lo", "m_hi")} for b in PBUCKETS],
            llm=dict(base_url=CFG["llm"]["base_url"], model=CFG["llm"]["model"], enable_thinking=False,
                     n_llm_per_run=CFG["n_llm_per_run"], max_tokens=CFG["llm"]["max_tokens"]),
            n_workers=workers,
            notes=("Playground = uniform domain s in [0.6,2.6], mu in [0.70,1.25], m in [0.80,1.35]; "
                   "HeldoutExam mu in [1.25,1.45] never enters any collection/attribution/training. "
                   "C-State teacher labels: state-conditioned memoryless geometric teacher (same waypoints/phase "
                   "logic as GeoExpert, phase inferred from the current observation rather than phase history) "
                   "queried on each student-visited observation with the student controller's recorded p_ref_t "
                   "(strictly state-aligned a_teacher(o_t, p_ref_t)); LLM never supplies actions."),
        ),
        split_spec=split_spec,
        attribution=dict(
            method="pending",
            llm_calls=0, llm_json_valid=0, llm_used=0, rule_episodes=0,
            agreement=dict(n_compared=0, root_cause_match=0, stage_match=0, window_iou_mean=None,
                           root_cause_match_rate=None, stage_match_rate=None),
            llm_raw_calls=[], evidence_examples=[], errors=[]),
        b0=dict(summary={k: dict(n=b0[k]["n"], sr=b0[k]["sr"], fail_counts=b0[k]["fail_counts"]) for k in SUITE_SETS},
                raw_bool=b0_raw,
                ladder_mean=round(float(np.mean([b0[str(s)]["sr"] for s in LEVELS])), 4),
                critical_band_sr=round(float(np.mean([b0[k]["sr"] for k in critical_levels])), 4) if critical_levels else None,
                phys_hard_sr=b0["PhysHard"]["sr"], phys_stress_sr=b0["PhysStress"]["sr"],
                main_exam_pooled_sr=round(float(np.mean([x for k in MAIN_SETS for x in b0[k]["successes"]])), 4),
                heldout_sr=b0["HeldoutExam"]["sr"], playground_sr=b0["PlaygroundEval"]["sr"]),
        critical_levels=critical_levels,
        generations=[],
    )
    json.dump(rec, open(res_path, "w"), indent=2)

    # ---------------- replay pool (fixed)
    z = np.load(BASE_DATA)
    n_rep = CFG["n_replay"]
    rep_idx = np.random.default_rng(CFG["replay_rng_seed"]).choice(len(z["obs"]), size=n_rep, replace=False)
    replay_obs = z["obs"][rep_idx].astype(np.float32)
    replay_act = z["act"][rep_idx].astype(np.float32)
    replay_w = np.ones(len(replay_obs), dtype=np.float32)

    # ---------------- state across generations
    prev_models = {}   # (arm, sd) -> numpy w
    prev_states = {}   # (arm, sd) -> state_dict
    cstate_cumulative = {sd: {"obs": [], "act": [], "w": []} for sd in CFG["training_seeds"]}
    llm_state = dict(available=True)
    evidence_count = 0

    def llm_attrib_episodes(fail_pool, rng_seed, run_label, max_n, rng_for_states=None):
        """Attach attribution to failed episodes: rule everywhere + LLM on stratified subset."""
        nonlocal evidence_count
        att = rec["attribution"]
        att.setdefault("llm_warmup", []).append(dict(run=run_label, status=("pending" if llm_state["available"] else "disabled")))
        if llm_state["available"]:
            ok_llm, why_llm = ensure_llm_ready(CFG["llm"])
            att["llm_warmup"][-1]["result"] = why_llm
            if not ok_llm:
                llm_state["available"] = False
                att["errors"].append(dict(run=run_label, err=why_llm))
        # rule attribution for all failed episodes
        for ep in fail_pool:
            ep["feat"] = extract_features(ep)
            ep["_attr"] = rule_attribution(ep, ep["feat"])
        att["rule_episodes"] += len(fail_pool)
        if not llm_state["available"] or max_n <= 0:
            return
        # stratified round-robin by failure class
        groups = {}
        for ep in fail_pool:
            groups.setdefault(ep["failure_class"], []).append(ep)
        for k in groups:
            groups[k].sort(key=lambda e: e["ep_id"])
        order = sorted(groups.keys())
        sel = []
        ptr = {k: 0 for k in order}
        while len(sel) < max_n:
            added = False
            for k in order:
                if ptr[k] < len(groups[k]) and len(sel) < max_n:
                    sel.append(groups[k][ptr[k]]); ptr[k] += 1; added = True
            if not added:
                break
        for ep in sel:
            if not llm_state["available"]:
                break
            prompt = build_llm_prompt(ep, ep["feat"])
            content = None
            err = None
            for attempt in range(2):
                try:
                    content = llm_call(prompt, CFG["llm"])
                    err = None
                    break
                except Exception as e:
                    err = repr(e)
                    time.sleep(1.0)
            if content is None:
                att["errors"].append(dict(run=run_label, ep_id=ep["ep_id"], err=err))
                # if first failure is a timeout, disable LLM for the rest to avoid long stalls
                if "timed out" in (err or "") or "Timeout" in (err or ""):
                    llm_state["available"] = False
                continue
            att["llm_calls"] += 1
            parsed = parse_llm_attribution(content, ep["nst"])
            rule_attr = ep["_attr"]
            if parsed is not None:
                att["llm_json_valid"] += 1
                att["llm_used"] += 1
                llm_rec = dict(run=run_label, ep_id=ep["ep_id"], failure_class=ep["failure_class"],
                               parsed=parsed, rule={k: rule_attr[k] for k in ("failure_stage", "root_cause_type", "critical_phase_window")},
                               raw_output=content[:1200])
                att["llm_raw_calls"].append(llm_rec)
                # agreement stats
                ag = att["agreement"]
                ag["n_compared"] += 1
                ag["root_cause_match"] += 1 if parsed["root_cause_type"] == rule_attr["root_cause_type"] else 0
                ag["stage_match"] += 1 if parsed["failure_stage"] == rule_attr["failure_stage"] else 0
                w1 = parsed["critical_phase_window"]; w2 = rule_attr["critical_phase_window"]
                inter = max(0, min(w1[1], w2[1]) - max(w1[0], w2[0]) + 1)
                union = max(w1[1], w2[1]) - min(w1[0], w2[0]) + 1
                ag.setdefault("_ious", []).append(inter / max(1, union))
                # evidence: store full raw prompt/output for first 5
                if evidence_count < 5:
                    att["evidence_examples"].append(dict(
                        run=run_label, ep_id=ep["ep_id"], failure_class=ep["failure_class"],
                        params=[round(float(x), 4) for x in ep["p"]], nsteps=ep["nst"],
                        input_prompt=prompt, raw_output=content,
                        parsed=parsed, rule_attribution=llm_rec["rule"]))
                    evidence_count += 1
                # use LLM attribution for this episode
                ep["_attr"] = dict(parsed)
                ep["_attr"]["method"] = "llm"
            else:
                att["errors"].append(dict(run=run_label, ep_id=ep["ep_id"], err="json_parse_failed",
                                          raw_output=content[:500]))

    def collect_u_wt(tag, g, sd):
        seed = 700000 + g * 100 + sd
        sampler = lambda rng: _sample_playground(rng)
        obs, act, meta = collect_teacher(sampler, CFG["n_new_transitions"], seed, workers=workers)
        meta["diagnostic_cost"] = dict(student_rollout_episodes=0, student_env_steps=0, teacher_feas_probe_attempts=0)
        meta["n_replay_transitions"] = int(len(replay_obs))
        meta["n_train_total"] = int(len(obs) + len(replay_obs))
        meta["replay_frac_actual"] = round(len(replay_obs) / max(1, len(obs) + len(replay_obs)), 4)
        meta["sampling_mode"] = "uniform_playground"
        return dict(obs=obs, act=act, w=np.ones(len(obs), dtype=np.float32), meta=meta)

    def collect_c_demo(w_student, tag, g, sd):
        t0 = time.time()
        rng = np.random.default_rng(710000 + g * 1000 + sd * 100)
        diag_items, diag_bids = [], []
        for b in PBUCKETS:
            rb = np.random.default_rng(710000 + g * 1000 + sd * 100 + b["id"])
            for _ in range(CFG["c_demo_n_probe_per_bucket"]):
                diag_items.append(_sample_bucket(rb, b)); diag_bids.append(b["id"])
        res = eval_many([w_student], diag_items, workers=workers)[0]
        bstat = {b["id"]: dict(n=0, succ=0, fails={k: 0 for k in FAIL_TYPES}) for b in PBUCKETS}
        diag_steps = 0
        for i, p in enumerate(diag_items):
            bid = diag_bids[i]
            ok, ft, mz, nst = res[i]
            bstat[bid]["n"] += 1
            if ok:
                bstat[bid]["succ"] += 1
            else:
                bstat[bid]["fails"][ft if ft in FAIL_TYPES else "oob"] += 1
            diag_steps += nst
        rows = []
        for b in PBUCKETS:
            st = bstat[b["id"]]
            sr = st["succ"] / max(1, st["n"])
            dom = max(st["fails"].items(), key=lambda kv: kv[1])[0] if sum(st["fails"].values()) > 0 else "none"
            rows.append(dict(bid=b["id"], label=b["label"], n=st["n"], succ=st["succ"], sr=round(sr, 4),
                             fails=st["fails"], dom_fail=dom, fail_count=st["n"] - st["succ"]))
        cand = sorted([r for r in rows if r["fail_count"] > 0], key=lambda r: (-r["fail_count"], r["sr"]))[:3]
        if not cand:
            cand = sorted(rows, key=lambda r: r["sr"])[:1]
        feas_probe_attempts = 0
        for r in cand:
            bid = r["bid"]
            sub_items = [diag_items[i] for i in range(len(diag_items)) if diag_bids[i] == bid]
            oks = expert_probe(sub_items, workers=workers)
            feas_probe_attempts += len(oks)
            r["teacher_feas"] = round((sum(oks) + 1.0) / (len(oks) + 2.0), 4)
        chosen = None
        for r in cand:
            if r["teacher_feas"] >= CFG["c_demo_feas_min"]:
                chosen = r; break
        if chosen is None:
            chosen = cand[0]
        bmap = {b["id"]: b for b in PBUCKETS}
        tb = bmap[chosen["bid"]]
        seed = 705000 + g * 100 + sd
        sampler = (lambda rng, _b=tb: _sample_bucket(rng, _b))
        obs, act, meta = collect_teacher(sampler, CFG["n_new_transitions"], seed, workers=workers)
        meta["diagnostic_cost"] = dict(student_rollout_episodes=len(diag_items), student_env_steps=int(diag_steps),
                                       teacher_feas_probe_attempts=int(feas_probe_attempts),
                                       diag_wall_s=round(time.time() - t0 - meta["wall_s"], 1))
        meta["n_replay_transitions"] = int(len(replay_obs))
        meta["n_train_total"] = int(len(obs) + len(replay_obs))
        meta["replay_frac_actual"] = round(len(replay_obs) / max(1, len(obs) + len(replay_obs)), 4)
        meta["sampling_mode"] = "failure_bucket_teacher_demos"
        meta["diag_table"] = rows
        meta["selected_bucket"] = dict(bid=chosen["bid"], label=chosen["label"], fail_count=chosen["fail_count"],
                                       sr=chosen["sr"], teacher_feas=chosen["teacher_feas"])
        return dict(obs=obs, act=act, w=np.ones(len(obs), dtype=np.float32), meta=meta)

    def collect_c_state(w_student, tag, g, sd):
        t0 = time.time()
        rng = np.random.default_rng(720000 + g * 1000 + sd * 100)
        fail_pool, succ_pool = [], []
        fail_states = succ_states = 0
        n_ep_total = 0
        steps_total = 0
        rounds_meta = []
        ep_id = 0
        for rnd in range(CFG["c_state_max_rollout_rounds"]):
            if (fail_states >= CFG["c_state_min_fail_states"] and succ_states >= CFG["c_state_min_succ_states"]):
                # keep at least 15 failed episodes for attribution coverage
                if len(fail_pool) >= 15:
                    break
            items = [_sample_playground(rng) for _ in range(CFG["c_state_rollout_round_size"])]
            eps = student_rollout_batch(w_student, items, workers=workers, chunk_size=4, ep_id0=ep_id)
            ep_id += len(items)
            n_ep_total += len(eps)
            r_steps = sum(e["nst"] for e in eps)
            steps_total += r_steps
            for e in eps:
                if e["ok"]:
                    succ_pool.append(e); succ_states += e["nst"]
                else:
                    fail_pool.append(e); fail_states += e["nst"]
            rounds_meta.append(dict(round=rnd, episodes=len(eps), steps=r_steps,
                                    fail_eps_total=len(fail_pool), succ_eps_total=len(succ_pool),
                                    fail_states=fail_states, succ_states=succ_states))
            if n_ep_total >= 1200 and fail_states >= 3000:
                break
        t_roll = time.time() - t0
        # attribution (rule + LLM subset)
        t_attr0 = time.time()
        llm_attrib_episodes(fail_pool, 735000 + g * 100 + sd, tag, CFG["n_llm_per_run"])
        t_attr = time.time() - t_attr0
        # sample states: 75% failed trajectories + 25% successful trajectories
        N = CFG["n_new_transitions"]
        n_fail_target = int(round(N * (1.0 - CFG["c_state_success_state_frac"])))
        n_succ_target = N - n_fail_target
        rng_s = np.random.default_rng(730000 + g * 100 + sd)
        fail_idx = [(ei, t) for ei, e in enumerate(fail_pool) for t in range(e["nst"])]
        succ_idx = [(ei, t) for ei, e in enumerate(succ_pool) for t in range(e["nst"])]
        n_fail_avail = len(fail_idx)
        n_succ_avail = len(succ_idx)
        nf = min(n_fail_target, n_fail_avail)
        ns = min(n_succ_target + (n_fail_target - nf), n_succ_avail)
        if nf + ns < N:
            ns = min(n_succ_avail, N - nf)
        sel_fail = [fail_idx[i] for i in rng_s.choice(n_fail_avail, size=nf, replace=False)] if nf > 0 else []
        sel_succ = [succ_idx[i] for i in rng_s.choice(n_succ_avail, size=ns, replace=False)] if ns > 0 else []
        obs_l, act_l, w_l = [], [], []
        n_weighted = 0
        root_counts = {}
        selected_eps = set()
        crit_w = float(CFG["critical_window_weight"])
        for ei, t in sel_fail:
            e = fail_pool[ei]
            obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t])
            attr = e["_attr"]
            t0w, t1w = attr["critical_phase_window"]
            if t0w <= t <= t1w:
                w_l.append(crit_w); n_weighted += 1
            else:
                w_l.append(1.0)
            root_counts[attr["root_cause_type"]] = root_counts.get(attr["root_cause_type"], 0) + 1
            selected_eps.add(("fail", ei))
        for ei, t in sel_succ:
            e = succ_pool[ei]
            obs_l.append(e["obs"][t]); act_l.append(e["act_teach"][t]); w_l.append(1.0)
            selected_eps.add(("succ", ei))
        obs = np.asarray(obs_l, dtype=np.float32)
        act = np.asarray(act_l, dtype=np.float32)
        w = np.asarray(w_l, dtype=np.float32)
        fc_counts = {}
        for e in fail_pool:
            fc_counts[e["failure_class"]] = fc_counts.get(e["failure_class"], 0) + 1
        llm_cnt = sum(1 for e in fail_pool if e["_attr"].get("method") == "llm")
        meta = dict(
            n_new_transitions=int(len(obs)), n_new_trajectories=int(len(selected_eps)),
            n_fail_states_selected=int(nf), n_succ_states_selected=int(ns),
            n_fail_states_pool=int(n_fail_avail), n_succ_states_pool=int(n_succ_avail),
            n_weighted_critical_states=int(n_weighted),
            frac_weighted_critical=round(n_weighted / max(1, len(obs)), 4),
            critical_weight=crit_w,
            selected_root_cause_counts=root_counts,
            fail_pool_failure_class_counts=fc_counts,
            fail_pool_llm_attributed=int(llm_cnt),
            student_rollout_episodes=int(n_ep_total), student_env_steps=int(steps_total),
            rollout_rounds=rounds_meta,
            teacher_attempts=0, teacher_success_trajs=0, teacher_sr=None,
            wall_s=round(time.time() - t0, 1), wall_rollout_s=round(t_roll, 1), wall_attr_s=round(t_attr, 1),
            diagnostic_cost=dict(student_rollout_episodes=int(n_ep_total), student_env_steps=int(steps_total),
                                 teacher_feas_probe_attempts=0),
            n_replay_transitions=int(len(replay_obs)),
            n_train_total=int(len(obs) + len(replay_obs)),
            replay_frac_actual=round(len(replay_obs) / max(1, len(obs) + len(replay_obs)), 4),
            sampling_mode="student_visited_states_teacher_relabel",
        )
        return dict(obs=obs, act=act, w=w, meta=meta)

    # ---------------- generation loop
    for g in CFG["generations"]:
        tg = time.time()
        gen_rec = dict(gen=int(g), arms={}, mcnemar={}, timing={}, budget={})
        gen_datasets = {}   # (arm, sd) -> dict(obs, act, w, meta)
        t_gen = {}

        # ---- data collection per arm / seed
        for arm in ("U-WT", "C-Demo", "C-State"):
            for sd in CFG["training_seeds"]:
                t0 = time.time()
                if g == 1:
                    w_prev = w0
                else:
                    w_prev = prev_models[(arm, sd)]
                if arm == "U-WT":
                    d = collect_u_wt(f"{arm}_g{g}_sd{sd}", g, sd)
                elif arm == "C-Demo":
                    d = collect_c_demo(w_prev, f"{arm}_g{g}_sd{sd}", g, sd)
                else:
                    d = collect_c_state(w_prev, f"{arm}_g{g}_sd{sd}", g, sd)
                d["meta"]["collect_wall_s"] = round(time.time() - t0, 1)
                gen_datasets[(arm, sd)] = d
                gen_rec["budget"].setdefault(arm, {})[str(sd)] = d["meta"]
                print("[GEN %d][%s sd%d] collected: %s" % (
                    g, arm, sd, {k: d["meta"].get(k) for k in ("n_new_transitions", "n_new_trajectories",
                                                               "student_env_steps", "teacher_attempts", "teacher_success_trajs",
                                                               "frac_weighted_critical", "selected_bucket", "collect_wall_s")}), flush=True)
                # persist incremental budget/attribution
                rec["attribution"]["method"] = ("local_llm_qwen4-basalt (llama-swap 127.0.0.1:18083, enable_thinking=false) "
                                                "on stratified failed student trajectories + trajectory_signature_rule_attribution "
                                                "for all failed trajectories; action labels always from simulation geometric teacher (state-conditioned for C-State)")
                if rec["attribution"]["agreement"].get("_ious"):
                    ious = rec["attribution"]["agreement"]["_ious"]
                    rec["attribution"]["agreement"]["window_iou_mean"] = round(float(np.mean(ious)), 4)
                ag = rec["attribution"]["agreement"]
                if ag["n_compared"] > 0:
                    ag["root_cause_match_rate"] = round(ag["root_cause_match"] / ag["n_compared"], 4)
                    ag["stage_match_rate"] = round(ag["stage_match"] / ag["n_compared"], 4)
                if not llm_state["available"]:
                    rec["attribution"]["method"] = ("trajectory_signature_rule_attribution (local LLM endpoint unavailable/failed at runtime); "
                                                    "action labels always from simulation geometric teacher (state-conditioned for C-State)")
                json.dump(rec, open(res_path, "w"), indent=2)

        # ---- training (2 seeds per arm)
        t_tr0 = time.time()
        all_new_models = {}   # (arm, sd) -> (w_np, state_dict, diag)
        for sd in CFG["training_seeds"]:
            # U-WT, C-Demo, C-State weight post-training from prev weights
            for arm in ("U-WT", "C-Demo", "C-State"):
                d = gen_datasets[(arm, sd)]
                init_state = pi0_state if g == 1 else prev_states[(arm, sd)]
                obs_tr = np.concatenate([replay_obs, d["obs"]], axis=0)
                act_tr = np.concatenate([replay_act, d["act"]], axis=0)
                w_tr = np.concatenate([replay_w, d["w"]], axis=0)
                ck = os.path.join(ckpt_dir, "g%d_%s_sd%d.pt" % (g, arm.replace("-", ""), sd))
                w_np, st, diag = train_weighted(init_state, obs_tr, act_tr, w_tr, seed=1000 * g + 10 * sd,
                                                epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"], ema=CFG["ema"],
                                                ckpt_path=ck, w0_ref=w0_ref)
                diag["init_from"] = "PI0" if g == 1 else "prev_gen_same_arm"
                diag["n_replay"] = int(len(replay_obs)); diag["n_new"] = int(len(d["obs"]))
                all_new_models[(arm, sd)] = (w_np, st, diag)
                gen_rec["budget"][arm][str(sd)]["train"] = diag
            # C-State-Scratch: from PI0 init on cumulative C-State data for this seed
            d = gen_datasets[("C-State", sd)]
            cstate_cumulative[sd]["obs"].append(d["obs"])
            cstate_cumulative[sd]["act"].append(d["act"])
            cstate_cumulative[sd]["w"].append(d["w"])
            obs_c = np.concatenate([replay_obs] + cstate_cumulative[sd]["obs"], axis=0)
            act_c = np.concatenate([replay_act] + cstate_cumulative[sd]["act"], axis=0)
            w_c = np.concatenate([replay_w] + cstate_cumulative[sd]["w"], axis=0)
            ck = os.path.join(ckpt_dir, "g%d_CStateScratch_sd%d.pt" % (g, sd))
            w_np, st, diag = train_weighted(pi0_state, obs_c, act_c, w_c, seed=2000 * g + 10 * sd,
                                            epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"], ema=CFG["ema"],
                                            ckpt_path=ck, w0_ref=w0_ref)
            diag["init_from"] = "PI0_init_each_gen_cumulative_data"
            diag["n_replay"] = int(len(replay_obs)) * g
            diag["n_new"] = int(sum(len(x) for x in cstate_cumulative[sd]["obs"]))
            all_new_models[("C-State-Scratch", sd)] = (w_np, st, diag)
            gen_rec["budget"].setdefault("C-State-Scratch", {})[str(sd)] = dict(
                n_new_transitions=int(diag["n_new"]), n_new_trajectories=None,
                n_cumulative_generations=int(g), n_replay_transitions=int(diag["n_replay"]),
                n_train_total=int(diag["n_obs"]), reuse_of="C-State data (identical states, labels, weights)",
                sampling_mode="same_data_as_C-State", train=diag)
        t_gen["train_wall_s"] = round(time.time() - t_tr0, 1)

        # update prev models
        for (arm, sd), (w_np, st, diag) in all_new_models.items():
            if arm != "C-State-Scratch":
                prev_models[(arm, sd)] = w_np
                prev_states[(arm, sd)] = st

        # ---- evaluation of all models this gen in one pool
        t_ev = time.time()
        arms_order = ["U-WT", "C-Demo", "C-State", "C-State-Scratch"]
        model_keys = [(arm, sd) for arm in arms_order for sd in CFG["training_seeds"]]
        w_list = [all_new_models[k][0] for k in model_keys]
        all_res = eval_many(w_list, flat_items, workers=workers)
        ev_map = {k: all_res[i] for i, k in enumerate(model_keys)}
        t_gen["eval_s"] = round(time.time() - t_ev, 1)

        for arm in arms_order:
            runs = []
            raw_bool = {}
            for sd in CFG["training_seeds"]:
                res = ev_map[(arm, sd)]
                summ = summarize_suite(res, fixed)
                raw_bool[str(sd)] = {sname: summ[sname]["successes"] for sname in SUITE_SETS}
                lad = round(float(np.mean([summ[str(s)]["sr"] for s in LEVELS])), 4)
                crit = round(float(np.mean([summ[k]["sr"] for k in critical_levels])), 4) if critical_levels else None
                main_pooled = round(float(np.mean([x for k in MAIN_SETS for x in summ[k]["successes"]])), 4)
                lvl1 = summ["1.0"]["sr"]
                run = dict(
                    sd=int(sd), per_level={str(s): summ[str(s)]["sr"] for s in LEVELS},
                    ladder_mean=lad, critical_band_sr=crit,
                    phys_hard_sr=summ["PhysHard"]["sr"], phys_stress_sr=summ["PhysStress"]["sr"],
                    main_exam_pooled_sr=main_pooled,
                    heldout_sr=summ["HeldoutExam"]["sr"],
                    playground_sr=summ["PlaygroundEval"]["sr"],
                    level1_sr=lvl1,
                    level1_delta_vs_B0=round(lvl1 - b0["1.0"]["sr"], 4),
                    heldout_delta_vs_B0=round(summ["HeldoutExam"]["sr"] - b0["HeldoutExam"]["sr"], 4),
                    fail_counts={k: summ[k]["fail_counts"] for k in SUITE_SETS},
                    train=all_new_models[(arm, sd)][2],
                )
                runs.append(run)
            agg = dict(
                runs=runs, raw_bool=raw_bool,
                ladder_mean=round(float(np.mean([r["ladder_mean"] for r in runs])), 4),
                critical_band_sr=round(float(np.mean([r["critical_band_sr"] for r in runs])), 4) if critical_levels else None,
                phys_hard_sr=round(float(np.mean([r["phys_hard_sr"] for r in runs])), 4),
                phys_stress_sr=round(float(np.mean([r["phys_stress_sr"] for r in runs])), 4),
                main_exam_pooled_sr=round(float(np.mean([r["main_exam_pooled_sr"] for r in runs])), 4),
                heldout_sr=round(float(np.mean([r["heldout_sr"] for r in runs])), 4),
                playground_sr=round(float(np.mean([r["playground_sr"] for r in runs])), 4),
                level1_sr=round(float(np.mean([r["level1_sr"] for r in runs])), 4),
                level1_delta_vs_B0=round(float(np.mean([r["level1_delta_vs_B0"] for r in runs])), 4),
                heldout_delta_vs_B0=round(float(np.mean([r["heldout_delta_vs_B0"] for r in runs])), 4),
            )
            gen_rec["arms"][arm] = agg

        # ---- McNemar comparisons this gen
        def raw_of(name):
            if name == "B0":
                return b0_raw
            return gen_rec["arms"][name]["raw_bool"]
        pairs = [("U-WT", "B0"), ("C-Demo", "U-WT"), ("C-State", "U-WT"), ("C-State", "C-Demo"),
                 ("C-State", "B0"), ("C-State-Scratch", "C-State"), ("C-State-Scratch", "B0"),
                 ("C-Demo", "B0"), ("C-State-Scratch", "U-WT")]
        for A, B in pairs:
            gen_rec["mcnemar"]["%s_vs_%s" % (A, B)] = compare_arms(raw_of(A), raw_of(B))

        gen_rec["timing"] = dict(gen_wall_s=round(time.time() - tg, 1),
                                 collect_wall_s={f"{a}_sd{sd}": gen_datasets[(a, sd)]["meta"]["collect_wall_s"]
                                                 for a in ("U-WT", "C-Demo", "C-State") for sd in CFG["training_seeds"]},
                                 train_wall_s=t_gen["train_wall_s"],
                                 train_s_sum=round(float(sum(all_new_models[k][2]["train_s"] for k in all_new_models)), 1),
                                 eval_s=t_gen["eval_s"])
        rec["generations"].append(gen_rec)
        json.dump(rec, open(res_path, "w"), indent=2)
        # compact log line
        for arm in arms_order:
            a = gen_rec["arms"][arm]
            print("[GEN %d] %-14s ladder=%.4f crit=%.4f hard=%.4f stress=%.4f main_pool=%.4f heldout=%.4f play=%.4f lvl1=%.4f (d=%+.4f)" % (
                g, arm, a["ladder_mean"], a["critical_band_sr"] or -1, a["phys_hard_sr"], a["phys_stress_sr"],
                a["main_exam_pooled_sr"], a["heldout_sr"], a["playground_sr"], a["level1_sr"], a["level1_delta_vs_B0"]), flush=True)
        print("[GEN %d] wall=%.0fs" % (g, gen_rec["timing"]["gen_wall_s"]), flush=True)

    # ---------------- final summary
    last = rec["generations"][-1]
    ag = rec["attribution"]["agreement"]
    ious = ag.pop("_ious", None)
    if ious:
        ag["window_iou_mean"] = round(float(np.mean(ious)), 4)
        ag["root_cause_match_rate"] = round(ag["root_cause_match"] / max(1, ag["n_compared"]), 4)
        ag["stage_match_rate"] = round(ag["stage_match"] / max(1, ag["n_compared"]), 4)
    coll = {}
    for arm in ("U-WT", "C-Demo", "C-State", "C-State-Scratch"):
        per_gen = []
        for gg in rec["generations"]:
            for sd_s, md in gg["budget"].get(arm, {}).items():
                per_gen.append(md)
        coll[arm] = dict(
            total_new_transitions=float(sum(m.get("n_new_transitions", 0) for m in per_gen)),
            total_replay_transitions=float(sum(m.get("n_replay_transitions", 0) for m in per_gen)),
            total_train_samples=float(sum(m.get("n_train_total", 0) for m in per_gen)),
            total_teacher_attempts=int(sum(m.get("teacher_attempts", 0) for m in per_gen)),
            total_teacher_success_trajs=int(sum(m.get("teacher_success_trajs", 0) for m in per_gen)),
            total_student_rollout_episodes=int(sum(m.get("student_rollout_episodes", 0) for m in per_gen)),
            total_student_env_steps=int(sum(m.get("student_env_steps", 0) for m in per_gen)),
            total_collect_wall_s=round(float(sum(m.get("collect_wall_s", 0) for m in per_gen)), 1),
            total_train_wall_s=round(float(sum(m.get("train", {}).get("train_s", 0) for m in per_gen if isinstance(m.get("train"), dict))), 1),
        )
    rec["collection_cost"] = coll
    rec["diagnostic_cost"] = {
        arm: dict(total_student_rollout_episodes=coll[arm]["total_student_rollout_episodes"],
                  total_student_env_steps=coll[arm]["total_student_env_steps"])
        for arm in coll}
    rec["timing"] = dict(total_wall_s=round(time.time() - t_start, 1),
                         per_gen_wall_s=[gg["timing"]["gen_wall_s"] for gg in rec["generations"]],
                         per_gen_eval_s=[gg["timing"]["eval_s"] for gg in rec["generations"]])
    json.dump(rec, open(res_path, "w"), indent=2)
    print("=== FINAL GEN %d ===" % last["gen"], flush=True)
    for arm in ("U-WT", "C-Demo", "C-State", "C-State-Scratch"):
        a = last["arms"][arm]
        print(" %-14s ladder=%.4f crit=%.4f heldout=%.4f play=%.4f lvl1_delta=%+.4f" % (
            arm, a["ladder_mean"], a["critical_band_sr"] or -1, a["heldout_sr"], a["playground_sr"],
            a["level1_delta_vs_B0"]), flush=True)
    print("CORR ALL DONE wall_s=", rec["timing"]["total_wall_s"], flush=True)
    return rec


if __name__ == "__main__":
    main()
