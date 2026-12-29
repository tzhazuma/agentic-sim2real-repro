# -*- coding: utf-8 -*-
"""F1-E v2: Model-Scene-Eval Co-Evolution with critical-learning-zone sampling and expanded physical failure dims.
Changes vs P6 N1:
  - E sampling weight peaked at critical learning zone SR~0.45: w(s) = exp(-((SR(s)-0.45)/0.22)^2) + 0.02
    (P6 N1 used (0.90-SR)+ which concentrated on near-0%-SR unlearnable extreme levels).
  - Physical failure dimensions added to both training expansion and fixed evaluation: block friction mu_scale
    and mass_scale (fixed per-condition on evaluation sets so test set is frozen and paired).
  - Same s_env envelope and successful-demo budget (N_success=220/gen) for E and U, 2 training seeds each,
    paired McNemar test on fixed evaluation sets. MLP training runs on CPU (no GPU training contention).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import sys, json, time, copy
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = "/data/tangzh/visdagger_p5_1/scripts"
sys.path.insert(0, HERE)
import torch
torch.set_num_threads(4)
from nets import load_actor, actor_to_numpy, numpy_actor_det
from geo_expert_149 import bounds_at, sample_from_bounds, GeoExpert
import mujoco

BASE = "/data/tangzh/visdagger_p5_1"
XML = BASE + "/assets/07_scene.xml"
PI0 = BASE + "/ckpts/formal_s0_r1.pt"
BASE_DATA = BASE + "/data/v3_teacher_demos.npz"
OUT_DIR = "/data/tangzh/f1e_coevo_v2"
os.makedirs(OUT_DIR, exist_ok=True)

LEVELS = [1.0, 1.4, 1.8, 2.2, 2.6]
S_ENV = {1: 1.6, 2: 2.1, 3: 2.6}
MU_RANGE = (0.7, 1.45)
MASS_RANGE = (0.8, 1.35)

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


def make_fixed_sets(n_per=30):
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
    # PhysHard: difficult band s in [1.6, 2.4] with wider physical perturbation
    rh = np.random.default_rng(930777)
    hard = []
    for _ in range(60):
        s = float(rh.uniform(1.6, 2.4))
        p5 = sample_from_bounds(rh, bounds_at(s))
        hard.append(p5 + [float(rh.uniform(0.6, 1.6)), float(rh.uniform(0.75, 1.4))])
    sets["PhysHard"] = hard
    return sets


def _eval_chunk(task):
    w, items = task
    r = _get_r()
    r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
    r.env.perception_mode = "custom"
    out = []
    for idx, p in items:
        mu_s, m_s = (p[5], p[6]) if len(p) >= 7 else (1.0, 1.0)
        o = r.reset([p[0], p[1], p[2], p[3], p[4]])
        _apply_phys(r, mu_s, m_s)
        for _ in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, _, done, info = r.step(a)
            if done:
                break
        out.append((idx, bool(info["success"])))
    return out


def eval_sets_bool(w_np, sets, workers=10):
    flat = []; mapping = []
    for sname, pl in sets.items():
        csz = max(5, len(pl) // 5)
        for st in range(0, len(pl), csz):
            chunk = [(i, pl[i]) for i in range(st, min(len(pl), st + csz))]
            flat.append(chunk); mapping.append(sname)
    res_by = {k: {} for k in sets}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, sub in zip(mapping, ex.map(_eval_chunk, [(w_np, c) for c in flat])):
            for idx, ok in sub:
                res_by[sname][idx] = ok
    summ = {}
    for k, pl in sets.items():
        arr = [res_by[k][i] for i in range(len(pl))]
        summ[k] = dict(n=len(arr), sr=round(sum(arr) / max(1, len(arr)), 4), successes=[1 if x else 0 for x in arr])
    return summ


def _expert_chunk(jobs):
    # jobs: list of (params5, mu_s, m_s)
    r = _get_r()
    r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
    r.env.perception_mode = "custom"
    obs_all, act_all = [], []
    n_att = 0; n_ok = 0
    for p5, mu_s, m_s in jobs:
        o = r.reset(p5)
        _apply_phys(r, mu_s, m_s)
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
        n_att += 1
        if ok and len(obs_l) > 5:
            obs_all.extend(obs_l); act_all.extend(act_l); n_ok += 1
    return (np.asarray(obs_all, dtype=np.float32).reshape(-1, 27) if obs_all else np.zeros((0, 27), np.float32),
            np.asarray(act_all, dtype=np.float32).reshape(-1, 6) if act_all else np.zeros((0, 6), np.float32),
            n_att, n_ok)


def collect_demos(s_sampler, n_target, seed, workers=10):
    rng = np.random.default_rng(seed)
    aobs, aact = [], []
    n_succ = 0; n_att = 0
    for _round in range(12):
        if n_succ >= n_target:
            break
        n_cand = min(240, max(60, int((n_target - n_succ) * 1.6)))
        batch_jobs = []
        for _ in range(n_cand):
            s = float(s_sampler(rng))
            p5 = sample_from_bounds(rng, bounds_at(s))
            batch_jobs.append((p5, float(rng.uniform(*MU_RANGE)), float(rng.uniform(*MASS_RANGE))))
        chunks = [batch_jobs[i:i + 15] for i in range(0, len(batch_jobs), 15)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for obs, act, na, nok in ex.map(_expert_chunk, chunks):
                n_att += na; n_succ += nok
                if len(obs):
                    aobs.append(obs); aact.append(act)
    obs_c = np.concatenate(aobs, axis=0) if aobs else np.zeros((0, 27), np.float32)
    act_c = np.concatenate(aact, axis=0) if aact else np.zeros((0, 6), np.float32)
    return obs_c, act_c, dict(success_demos=n_succ, attempted=n_att, teacher_sr=round(n_succ / max(1, n_att), 4),
                              transitions=int(len(obs_c)))


def train_cpu(base_obs, base_act, extra_obs, extra_act, seed, lr=2e-4, epochs=12, batch=512, ema=0.99):
    import sys
    sys.path.insert(0, HERE)
    obs = np.concatenate([base_obs, extra_obs], axis=0).astype(np.float32)
    act = np.concatenate([base_act, extra_act], axis=0).astype(np.float32)
    torch.manual_seed(seed)
    actor = copy.deepcopy(load_actor(PI0, map_location="cpu")[0]).to("cpu").train()
    shadow = {k: v.detach().clone() for k, v in actor.named_parameters()}
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    ot = torch.from_numpy(obs); at = torch.from_numpy(act)
    torch.set_num_threads(8)
    step = 0
    for _ in range(epochs):
        perm = torch.randperm(len(ot))
        for s in range(0, len(ot) - batch + 1, batch):
            b = perm[s:s + batch]
            mu, _ = actor(ot[b])
            loss = ((mu[:, :5] - at[b][:, :5]) ** 2).mean()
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
    w_np = actor_to_numpy(model_ema)
    torch.set_num_threads(4)
    return w_np


def mcnemar_p(b, c):
    from math import comb
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    # two-sided exact binomial p via scipy if available else exact sum
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, 0.5).pvalue)
    except Exception:
        p_lo = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        p_hi = sum(comb(n, i) for i in range(n - k, n + 1)) / (2 ** n)
        return min(1.0, p_lo + p_hi)


def main():
    t0 = time.time()
    fixed = make_fixed_sets(n_per=30)
    a0, _, _ = load_actor(PI0, map_location="cpu")
    w0 = actor_to_numpy(a0)
    pi0_eval = eval_sets_bool(w0, fixed, workers=10)
    pi0_sr_map = {k: pi0_eval[k]["sr"] for k in fixed}
    critical_levels = [k for k in [str(s) for s in LEVELS] if 0.2 <= pi0_sr_map[k] <= 0.8]
    rec = dict(levels=LEVELS, s_env_schedule=S_ENV, mu_range=MU_RANGE, mass_range=MASS_RANGE,
               pi0_summary={k: v["sr"] for k, v in pi0_eval.items()}, critical_levels=critical_levels,
               n_success_target=220, training_seeds=[0, 1], generations=[])
    print("PI0 fixed SRs:", pi0_sr_map, "critical levels:", critical_levels, flush=True)
    json.dump(rec, open(os.path.join(OUT_DIR, "f1e_results.json"), "w"), indent=2)

    z = np.load(BASE_DATA)
    b_idx = np.random.default_rng(4242).choice(len(z["obs"]), size=20000, replace=False)
    base_obs = z["obs"][b_idx].astype(np.float32); base_act = z["act"][b_idx].astype(np.float32)

    acc = {"E": {"obs": [], "act": []}, "U": {"obs": [], "act": []}}
    # band SR tracking for E critical learning zone
    prev_sr_ladder = {str(k): pi0_sr_map[str(k)] for k in LEVELS}

    for g in (1, 2, 3):
        s_env = S_ENV[g]
        nb = 12
        edges = np.linspace(0.6, s_env, nb + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        lvals = np.array(LEVELS, dtype=float)
        lsr = np.array([prev_sr_ladder[str(k)] for k in LEVELS], dtype=float)
        interp_sr = np.interp(mids, lvals, lsr)
        crit_w = np.exp(-((interp_sr - 0.45) / 0.22) ** 2) + 0.02
        crit_w = crit_w / crit_w.sum()

        def e_sampler(rng):
            if rng.random() < 0.8:
                bi = int(rng.choice(nb, p=crit_w))
                return float(rng.uniform(edges[bi], edges[bi + 1]))
            return float(rng.uniform(0.6, s_env))

        def u_sampler(rng):
            return float(rng.uniform(0.6, s_env))

        eo, ea, ei = collect_demos(e_sampler, 220, seed=202600 + g, workers=10)
        uo, ua, ui = collect_demos(u_sampler, 220, seed=202700 + g, workers=10)
        acc["E"]["obs"].append(eo); acc["E"]["act"].append(ea)
        acc["U"]["obs"].append(uo); acc["U"]["act"].append(ua)

        gen_rec = dict(gen=g, s_env=s_env, E_collect=ei, U_collect=ui, E={}, U={})
        for branch in ("E", "U"):
            eo_all = np.concatenate(acc[branch]["obs"], axis=0)
            ea_all = np.concatenate(acc[branch]["act"], axis=0)
            lad_runs, hard_runs, raw_bool = [], [], {}
            for sd in (0, 1):
                w_np = train_cpu(base_obs, base_act, eo_all, ea_all, seed=100 * g + sd)
                ev = eval_sets_bool(w_np, fixed, workers=10)
                lad_mean = float(np.mean([ev[str(k)]["sr"] for k in LEVELS]))
                hard_sr = float(ev["PhysHard"]["sr"])
                crit_sr = float(np.mean([ev[k]["sr"] for k in critical_levels])) if critical_levels else lad_mean
                lad_runs.append(dict(sd=sd, per_level={str(k): ev[str(k)]["sr"] for k in LEVELS}, ladder_mean=round(lad_mean, 4),
                                     phys_hard_sr=round(hard_sr, 4), critical_band_sr=round(crit_sr, 4)))
                raw_bool[str(sd)] = {k: ev[k]["successes"] for k in fixed}
            lad_mean_avg = round(float(np.mean([r["ladder_mean"] for r in lad_runs])), 4)
            hard_avg = round(float(np.mean([r["phys_hard_sr"] for r in lad_runs])), 4)
            crit_avg = round(float(np.mean([r["critical_band_sr"] for r in lad_runs])), 4)
            gen_rec[branch] = dict(runs=lad_runs, ladder_mean=lad_mean_avg, phys_hard_sr=hard_avg, critical_band_sr=crit_avg,
                                   raw_bool=raw_bool)
        # update ladder SR estimate for next gen E weights (use mean of E & U? use E model SR as current model progress)
        mean_e_lvl = [float(np.mean([gen_rec["E"]["runs"][sd]["per_level"][str(k)] for sd in (0, 1)])) for k in LEVELS]
        prev_sr_ladder = {str(k): mean_e_lvl[i] for i, k in enumerate(LEVELS)}
        rec["generations"].append(gen_rec)
        print(f"[F1E GEN {g}] E lad={gen_rec['E']['ladder_mean']} crit={gen_rec['E']['critical_band_sr']} hard={gen_rec['E']['phys_hard_sr']} | "
              f"U lad={gen_rec['U']['ladder_mean']} crit={gen_rec['U']['critical_band_sr']} hard={gen_rec['U']['phys_hard_sr']}", flush=True)
        json.dump(rec, open(os.path.join(OUT_DIR, "f1e_results.json"), "w"), indent=2)

    # Paired McNemar E vs U at generation 3 (pool across 2 seeds for each fixed set)
    g3 = rec["generations"][-1]
    mcn = {}
    for setname in fixed:
        n = len(fixed[setname])
        b = c = 0
        # proper per-seed pair test pooled over both seeds (n_pairs = 2*n independent trials)
        b = sum(g3["E"]["raw_bool"][str(sd)][setname][i] and not g3["U"]["raw_bool"][str(sd)][setname][i] for sd in (0, 1) for i in range(n))
        c = sum((not g3["E"]["raw_bool"][str(sd)][setname][i]) and g3["U"]["raw_bool"][str(sd)][setname][i] for sd in (0, 1) for i in range(n))
        mcn[setname] = dict(a_only_E_win=int(b), b_only_U_win=int(c), p=mcnemar_p(int(b), int(c)), n_pairs_pooled=2 * n)
    rec["mcnemar_gen3_E_vs_U"] = mcn
    rec["total_wall_s"] = round(time.time() - t0, 1)
    json.dump(rec, open(os.path.join(OUT_DIR, "f1e_results.json"), "w"), indent=2)
    print("F1E ALL DONE wall_s=", rec["total_wall_s"], "mcnemar:", json.dumps(mcn), flush=True)


if __name__ == "__main__":
    main()
