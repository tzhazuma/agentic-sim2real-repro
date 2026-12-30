# -*- coding: utf-8 -*-
"""F-TFS: Targeted Failure-Cluster Sampling (TFS) co-evolution vs Uniform sampling (U).

Self-evolving scene sampling over a 7-dim scene-parameter vector
    x = [bx, by, yaw, tx, ty, mu_scale, m_scale]
where (bx, by, yaw, tx, ty) = sample_from_bounds(bounds_at(s)) for the position-envelope
scale s, and mu_scale in MU_RANGE, m_scale in MASS_RANGE perturb block friction / mass.

Buckets: 3 position-scale bins x 2 friction bins x 2 mass bins = 12 failure clusters.
TFS weighting per generation (see TFS_CFG and gen["E_tfs_table"] in tfs_results.json):
    p_b     : student probe SR in bucket b (Laplace smoothed, EMA with previous gen)
    t_b     : teacher feasibility SR in bucket b (Laplace smoothed from teacher probes + U collection)
    band_b  = 1 inside student target learning band [0.15, 0.70], Gaussian decay outside
              (upper sigma 0.12, lower sigma 0.15)
    easy_b  = 0 if p_b > 0.90 else 1
    feas_b  = 1 inside teacher moderate-success band [0.20, 0.80], Gaussian decay outside
              (upper sigma 0.12, lower sigma 0.15), floored at 0.15
    boost_b = 1 + 0.25*I[dom_fail==no_lift] + 0.35*I[no_lift & low-mu bin]
                + 0.25*I[lifted_not_delivered & P2] + 0.15*I[in_basket_unsettled]
    score_b = band_b * easy_b * feas_b * boost_b
    w_b ∝ pi_b * score_b^beta, beta adapted so max/min weight ratio is in [3, 12]
Sampling: 85% from bucket weights (with within-bucket bias toward low mu for no_lift-dominant
buckets and toward upper half of s for lifted_not_delivered-dominant P2 buckets), 15% uniform global.
U samples x uniformly (s ~ U(0.6, s_env), p5 ~ bounds_at(s), mu ~ U(MU_RANGE), m ~ U(MASS_RANGE)).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
import sys
sys.path.insert(0, "/data/tangzh/r2s2r_evo_e1/pylibs")
HERE = "/data/tangzh/visdagger_p5_1/scripts"
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import json, time, copy
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import torch
torch.set_num_threads(4)
from nets import load_actor, actor_to_numpy, numpy_actor_det, save_ckpt
from geo_expert_149 import bounds_at, sample_from_bounds, GeoExpert
import mujoco

BASE = "/data/tangzh/visdagger_p5_1"
XML = BASE + "/assets/07_scene.xml"
PI0 = BASE + "/ckpts/formal_s0_r1.pt"
BASE_DATA = BASE + "/data/v3_teacher_demos.npz"
OUT_DIR = "/data/tangzh/f_tfs"

LEVELS = [1.0, 1.4, 1.8, 2.2, 2.6]
S_ENV = {1: 1.6, 2: 2.1, 3: 2.6}
MU_RANGE = (0.7, 1.45)
MASS_RANGE = (0.8, 1.35)
PHYS_STRESS_S = (1.6, 2.2)
PHYS_STRESS_MU = (0.5, 0.8)
PHYS_STRESS_MASS = (0.9, 1.35)

FAIL_TYPES = ["no_lift", "lifted_not_delivered", "in_basket_unsettled", "oob"]

SBINS = [("P0", 0.6, 1.2), ("P1", 1.2, 1.8), ("P2", 1.8, 2.6)]
MUBINS = [("muL", 0.7, 0.975), ("muH", 0.975, 1.45)]
MBINS = [("mL", 0.8, 1.075), ("mH", 1.075, 1.35)]
BUCKETS = []
for _sn, _slo, _shi in SBINS:
    for _mn, _mlo, _mhi in MUBINS:
        for _gn, _glo, _ghi in MBINS:
            BUCKETS.append(dict(id=len(BUCKETS), label="%s_%s_%s" % (_sn, _mn, _gn),
                                s_bin=_sn, mu_bin=_mn, m_bin=_gn,
                                s_lo=_slo, s_hi=_shi, mu_lo=_mlo, mu_hi=_mhi, m_lo=_glo, m_hi=_ghi))

TFS_CFG = dict(
    band_low=0.15, band_high=0.70, band_sigma_high=0.12, band_sigma_low=0.15,
    easy_threshold=0.90,
    teacher_band=(0.20, 0.80), teacher_sigma_high=0.12, teacher_sigma_low=0.15, teacher_floor=0.15,
    boost=dict(no_lift=0.25, no_lift_low_mu=0.35, lifted_not_delivered_big_pos=0.25, in_basket_unsettled=0.15),
    beta_init=1.0, beta_step=0.25, beta_min=0.25, beta_max=6.0,
    min_weight_ratio=3.0, max_weight_ratio=12.0,
    explore_frac=0.15, ema_alpha=0.5,
    within_bucket_bias=dict(no_lift_low_mu_prob=0.6, no_lift_mu_power=1.6, lifted_not_delivered_upper_s_prob=0.6),
    n_probe=10, prior_student=(1.0, 2.0), prior_teacher=(1.0, 2.0),
    failure_types=FAIL_TYPES,
    failure_classifier=dict(no_lift_max_z=0.06, basket_x_tol=0.135, basket_y_tol=0.155, basket_z_max=0.085),
)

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


def bucket_active(b, s_env):
    return (min(b["s_hi"], s_env) - b["s_lo"]) > 1e-6


def bucket_id_of(s, mu, m):
    for sn, slo, shi in SBINS:
        if slo - 1e-9 <= s <= shi + 1e-9:
            sbin = sn
            break
    else:
        sbin = SBINS[-1][0]
    mubin = "muL" if mu < MUBINS[0][2] else "muH"
    mbin = "mL" if m < MBINS[0][2] else "mH"
    for b in BUCKETS:
        if b["s_bin"] == sbin and b["mu_bin"] == mubin and b["m_bin"] == mbin:
            return b["id"]
    return None


def make_fixed_sets(n_per=30, n_hard=60, n_stress=30, n_phys=30):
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


def _eval_chunk(task):
    w, items = task
    r = _get_r()
    r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
    r.env.perception_mode = "custom"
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
    return out


def eval_items(w_np, items, workers=10, chunk_size=4):
    chunks = []
    for st in range(0, len(items), chunk_size):
        sub = [(i, items[i]) for i in range(st, min(len(items), st + chunk_size))]
        chunks.append((w_np, sub))
    res = [None] * len(items)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sub in ex.map(_eval_chunk, chunks):
            for idx, ok, ft, mz, stp in sub:
                res[idx] = (bool(ok), ft, float(mz), int(stp))
    return res


def eval_fixed(w_np, fixed, workers=10):
    keys = list(fixed.keys())
    flat = []
    pos = {}
    for sname in keys:
        for i, p in enumerate(fixed[sname]):
            pos[(sname, i)] = len(flat)
            flat.append(p)
    res = eval_items(w_np, flat, workers=workers)
    out = {}
    for sname in keys:
        pl = fixed[sname]
        succ = []
        fails = {k: 0 for k in FAIL_TYPES}
        for i in range(len(pl)):
            ok, ft, mz, stp = res[pos[(sname, i)]]
            succ.append(1 if ok else 0)
            if not ok:
                fails[ft if ft in fails else "oob"] += 1
        out[sname] = dict(n=len(pl), sr=round(sum(succ) / max(1, len(succ)), 4),
                          successes=succ, fail_counts=fails)
    return out


def _expert_chunk(jobs):
    r = _get_r()
    r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
    r.env.perception_mode = "custom"
    obs_all, act_all, oks = [], [], []
    for p5, mu_s, m_s in jobs:
        _apply_phys(r, mu_s, m_s)
        o = r.reset(p5)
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
        oks.append(bool(ok))
        if ok and len(obs_l) > 5:
            obs_all.extend(obs_l); act_all.extend(act_l)
    return (np.asarray(obs_all, dtype=np.float32).reshape(-1, 27) if obs_all else np.zeros((0, 27), np.float32),
            np.asarray(act_all, dtype=np.float32).reshape(-1, 6) if act_all else np.zeros((0, 6), np.float32),
            oks)


def _expert_ok_chunk(jobs):
    r = _get_r()
    r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
    r.env.perception_mode = "custom"
    oks = []
    for p5, mu_s, m_s in jobs:
        _apply_phys(r, mu_s, m_s)
        o = r.reset(p5)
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


def expert_probe(items, worker_items=None, workers=10, chunk_size=6):
    jobs = [(p[0:5], p[5], p[6]) if len(p) >= 7 else (p[0:5], 1.0, 1.0) for p in items]
    chunks = [jobs[i:i + chunk_size] for i in range(0, len(jobs), chunk_size)]
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for oks in ex.map(_expert_ok_chunk, chunks):
            res.extend(oks)
    return res


def collect_demos(sampler, n_target, seed, workers=10, s_env=None):
    t_start = time.time()
    rng = np.random.default_rng(seed)
    aobs, aact = [], []
    n_succ = 0; n_att = 0
    b_att = {}; b_succ = {}
    mode_counts = {}
    rounds_meta = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _round in range(12):
            if n_succ >= n_target:
                break
            n_cand = min(240, max(60, int((n_target - n_succ) * 1.6)))
            batch_jobs = []; batch_bid = []; batch_mode = []
            for _ in range(n_cand):
                x, meta = sampler(rng)
                batch_jobs.append((x[0:5], x[5], x[6]))
                bid = meta.get("bucket_id")
                if bid is None and s_env is not None:
                    bid = bucket_id_of(meta["s"], x[5], x[6])
                batch_bid.append(bid)
                md = meta.get("mode", "unknown")
                mode_counts[md] = mode_counts.get(md, 0) + 1
                batch_mode.append(md)
            chunks = []
            for st in range(0, len(batch_jobs), 15):
                chunks.append((st, batch_jobs[st:st + 15]))
            r_att = 0; r_succ = 0
            for (st, cj), (obs, act, oks) in zip(chunks, ex.map(_expert_chunk, [c[1] for c in chunks])):
                r_att += len(oks)
                for k, ok in enumerate(oks):
                    bid = batch_bid[st + k]
                    if bid is not None:
                        b_att[bid] = b_att.get(bid, 0) + 1
                        if ok:
                            b_succ[bid] = b_succ.get(bid, 0) + 1
                    if ok:
                        r_succ += 1
                if len(obs):
                    aobs.append(obs); aact.append(act)
            n_att += r_att; n_succ += r_succ
            rounds_meta.append(dict(round=_round, candidates=n_cand, attempted=r_att, success=r_succ))
    obs_c = np.concatenate(aobs, axis=0) if aobs else np.zeros((0, 27), np.float32)
    act_c = np.concatenate(aact, axis=0) if aact else np.zeros((0, 6), np.float32)
    return obs_c, act_c, dict(
        success_demos=int(n_succ), attempted=int(n_att),
        teacher_sr=round(n_succ / max(1, n_att), 4), transitions=int(len(obs_c)),
        wall_s=round(time.time() - t_start, 1),
        bucket_attempts={str(k): int(v) for k, v in sorted(b_att.items())},
        bucket_successes={str(k): int(b_succ.get(k, 0)) for k in sorted(b_att.keys())},
        mode_counts=mode_counts, rounds=rounds_meta)


def train_cpu(base_obs, base_act, extra_obs, extra_act, seed, ckpt_path=None,
              lr=2e-4, epochs=12, batch=512, ema=0.99, w0_ref=None):
    t0 = time.time()
    obs = np.concatenate([base_obs, extra_obs], axis=0).astype(np.float32)
    act = np.concatenate([base_act, extra_act], axis=0).astype(np.float32)
    torch.manual_seed(seed)
    actor = copy.deepcopy(load_actor(PI0, map_location="cpu")[0]).to("cpu").train()
    shadow = {k: v.detach().clone() for k, v in actor.named_parameters()}
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    ot = torch.from_numpy(obs); at = torch.from_numpy(act)
    torch.set_num_threads(8)
    step = 0
    batch = min(int(batch), len(ot))
    idx_diag = torch.randperm(len(ot))[:min(4096, len(ot))]
    with torch.no_grad():
        mu_b, _ = actor(ot[idx_diag])
        loss_before = float(((mu_b[:, :5] - at[idx_diag][:, :5]) ** 2).mean())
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
        mu_a, _ = model_ema(ot[idx_diag])
        loss_after = float(((mu_a[:, :5] - at[idx_diag][:, :5]) ** 2).mean())
    w_np = actor_to_numpy(model_ema)
    torch.set_num_threads(4)
    if ckpt_path is not None:
        save_ckpt(ckpt_path, model_ema, meta=dict(seed=seed, n_obs=int(len(ot))))
    p_l2 = None
    if w0_ref is not None:
        p_l2 = float(np.sqrt(sum(float(((w_np[k] - w0_ref[k]) ** 2).sum()) for k in ("W1", "b1", "W2", "b2", "Wmu", "bmu"))))
    return w_np, dict(seed=int(seed), n_obs=int(len(ot)), steps=int(step),
                      loss_before=round(loss_before, 6), loss_after=round(loss_after, 6),
                      param_l2_diff_from_pi0=(None if p_l2 is None else round(p_l2, 4)),
                      train_s=round(time.time() - t0, 1))


def probe_items_for_gen(g, s_env, n_probe):
    items = []; bids = []; ss = []
    for b in BUCKETS:
        if not bucket_active(b, s_env):
            continue
        shi = min(b["s_hi"], s_env)
        rng = np.random.default_rng(770000 + g * 1000 + b["id"] * 17)
        for _ in range(n_probe):
            s = float(rng.uniform(b["s_lo"], shi))
            p5 = sample_from_bounds(rng, bounds_at(s))
            mu = float(rng.uniform(b["mu_lo"], b["mu_hi"]))
            m = float(rng.uniform(b["m_lo"], b["m_hi"]))
            items.append(p5 + [mu, m]); bids.append(b["id"]); ss.append(s)
    return items, bids, ss


def build_tfs_table(g, s_env, probe_stats, prev_ema, teacher_counts, cfg):
    active = [b for b in BUCKETS if bucket_active(b, s_env)]
    rows = []
    for b in active:
        bid = b["id"]
        shi = min(b["s_hi"], s_env)
        st = probe_stats[bid]
        n = st["n"]; succ = st["succ"]
        p_raw = (succ + cfg["prior_student"][0]) / (n + cfg["prior_student"][1])
        prev = prev_ema.get(bid)
        p_ema = p_raw if prev is None else cfg["ema_alpha"] * p_raw + (1.0 - cfg["ema_alpha"]) * prev
        fails = st["fails"]
        tot_f = sum(fails.values())
        dom = max(fails.items(), key=lambda kv: kv[1])[0] if tot_f > 0 else "none"
        tc = teacher_counts.get(bid, {"att": 0, "succ": 0})
        t_b = (tc["succ"] + cfg["prior_teacher"][0]) / (tc["att"] + cfg["prior_teacher"][1])
        if cfg["band_low"] <= p_ema <= cfg["band_high"]:
            band = 1.0
        elif p_ema > cfg["band_high"]:
            band = float(np.exp(-((p_ema - cfg["band_high"]) / cfg["band_sigma_high"]) ** 2))
        else:
            band = float(np.exp(-((cfg["band_low"] - p_ema) / cfg["band_sigma_low"]) ** 2))
        easy = 0.0 if p_ema > cfg["easy_threshold"] else 1.0
        tlo, thi = cfg["teacher_band"]
        if tlo <= t_b <= thi:
            feas = 1.0
        elif t_b > thi:
            feas = max(cfg["teacher_floor"], float(np.exp(-((t_b - thi) / cfg["teacher_sigma_high"]) ** 2)))
        else:
            feas = max(cfg["teacher_floor"], float(np.exp(-((tlo - t_b) / cfg["teacher_sigma_low"]) ** 2)))
        boost = 1.0
        bc = cfg["boost"]
        if dom == "no_lift":
            boost += bc["no_lift"]
            if b["mu_bin"] == "muL":
                boost += bc["no_lift_low_mu"]
        if dom == "lifted_not_delivered" and b["s_bin"] == "P2":
            boost += bc["lifted_not_delivered_big_pos"]
        if dom == "in_basket_unsettled":
            boost += bc["in_basket_unsettled"]
        pi = (shi - b["s_lo"]) * (b["mu_hi"] - b["mu_lo"]) * (b["m_hi"] - b["m_lo"])
        rows.append(dict(bid=bid, label=b["label"], s_bin=b["s_bin"], mu_bin=b["mu_bin"], m_bin=b["m_bin"],
                         s_range=[b["s_lo"], round(shi, 3)], mu_range=[b["mu_lo"], b["mu_hi"]],
                         m_range=[b["m_lo"], b["m_hi"]], pi=round(pi, 6),
                         n=int(n), succ=int(succ), p_raw=round(p_raw, 4),
                         p_ema_prev=(None if prev is None else round(prev, 4)), p_ema=round(p_ema, 4),
                         fails=fails, dom_fail=dom,
                         teacher_att=int(tc["att"]), teacher_succ=int(tc["succ"]), t_b=round(t_b, 4),
                         band=round(band, 4), easy=easy, feas=round(feas, 4), boost=round(boost, 4)))
    score = [r["band"] * r["easy"] * r["feas"] * r["boost"] for r in rows]

    def _weights(beta):
        return np.array([r["pi"] * (s ** beta if s > 0 else 0.0) for r, s in zip(rows, score)], dtype=float)

    def _ratio(w):
        nz = w[w > 0]
        return (float(nz.max() / nz.min()) if (len(nz) > 1 and nz.min() > 0) else None)

    beta = float(cfg["beta_init"])
    w = _weights(beta)
    ratio = _ratio(w)
    # sharpen until max/min >= min_weight_ratio (if achievable)
    while ratio is not None and ratio < cfg["min_weight_ratio"] and beta < cfg["beta_max"]:
        beta = round(beta + cfg["beta_step"], 4)
        w = _weights(beta)
        ratio = _ratio(w)
    # soften if over-concentrated beyond max_weight_ratio (avoid single-bucket collapse)
    while ratio is not None and ratio > cfg["max_weight_ratio"] and beta > cfg["beta_min"]:
        beta = round(beta - cfg["beta_step"], 4)
        w = _weights(beta)
        ratio = _ratio(w)
    if w.sum() <= 0:
        w = np.array([r["pi"] for r in rows], dtype=float)
        beta = 0.0
    w = w / w.sum()
    for r, s, wi in zip(rows, score, w):
        r["beta"] = float(beta)
        r["score"] = round(float(s), 5)
        r["weight"] = round(float(wi), 5)
    nz = w[w > 0]
    ratio = round(float(nz.max() / nz.min()), 3) if (len(nz) > 1 and nz.min() > 0) else None
    return dict(gen=int(g), s_env=float(s_env), beta=float(beta), weight_ratio=ratio, rows=rows)


def make_tfs_sampler(table, s_env, cfg):
    rows = [r for r in table["rows"] if r["weight"] > 0]
    probs = np.array([r["weight"] for r in rows], dtype=float)
    probs = probs / probs.sum()
    bmap = {b["id"]: b for b in BUCKETS}
    wic = cfg["within_bucket_bias"]

    def sampler(rng):
        if rng.random() < cfg["explore_frac"]:
            s = float(rng.uniform(0.6, s_env))
            p5 = sample_from_bounds(rng, bounds_at(s))
            x = p5 + [float(rng.uniform(*MU_RANGE)), float(rng.uniform(*MASS_RANGE))]
            return x, {"mode": "explore", "bucket_id": bucket_id_of(s, x[5], x[6]), "s": s}
        r = rows[int(rng.choice(len(rows), p=probs))]
        b = bmap[r["bid"]]
        shi = min(b["s_hi"], s_env)
        s = float(rng.uniform(b["s_lo"], shi))
        mu = float(rng.uniform(b["mu_lo"], b["mu_hi"]))
        m = float(rng.uniform(b["m_lo"], b["m_hi"]))
        biased = []
        if r["dom_fail"] == "no_lift":
            if rng.random() < wic["no_lift_low_mu_prob"]:
                u = rng.random()
                mu = b["mu_lo"] + (b["mu_hi"] - b["mu_lo"]) * (u ** wic["no_lift_mu_power"])
                biased.append("low_mu")
        elif r["dom_fail"] == "lifted_not_delivered" and b["s_bin"] == "P2":
            if rng.random() < wic["lifted_not_delivered_upper_s_prob"]:
                s = float(rng.uniform(0.5 * (b["s_lo"] + shi), shi))
                biased.append("upper_s")
        p5 = sample_from_bounds(rng, bounds_at(s))
        x = p5 + [mu, m]
        return x, {"mode": "bucket", "bucket_id": b["id"], "s": s, "biased": biased}
    return sampler


def make_u_sampler(s_env):
    def sampler(rng):
        s = float(rng.uniform(0.6, s_env))
        p5 = sample_from_bounds(rng, bounds_at(s))
        x = p5 + [float(rng.uniform(*MU_RANGE)), float(rng.uniform(*MASS_RANGE))]
        return x, {"mode": "uniform", "bucket_id": bucket_id_of(s, x[5], x[6]), "s": s}
    return sampler


def mcnemar_exact(b, c):
    from math import comb
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, 0.5).pvalue)
    except Exception:
        p_lo = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        p_hi = sum(comb(n, i) for i in range(n - k, n + 1)) / (2 ** n)
        return min(1.0, p_lo + p_hi)


def main(n_per=30, n_hard=60, n_stress=30, n_target=220, epochs=12, gen_list=(1, 2, 3),
         n_probe=10, workers=10, base_n=20000, out_dir=OUT_DIR, cfg=None, save_ckpts=True):
    cfg = copy.deepcopy(TFS_CFG if cfg is None else cfg)
    cfg["n_probe"] = int(n_probe)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "ckpts")
    if save_ckpts:
        os.makedirs(ckpt_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "tfs_results.json")
    t0 = time.time()

    fixed = make_fixed_sets(n_per=n_per, n_hard=n_hard, n_stress=n_stress)
    a0, _, _ = load_actor(PI0, map_location="cpu")
    w0 = actor_to_numpy(a0)
    t_pi0 = time.time()
    pi0_eval = eval_fixed(w0, fixed, workers=workers)
    pi0_sr_map = {k: pi0_eval[k]["sr"] for k in fixed}
    critical_levels = [k for k in [str(s) for s in LEVELS] if 0.2 <= pi0_sr_map[k] <= 0.8]
    rec = dict(
        experiment="F-TFS vs U co-evolution",
        config=dict(levels=LEVELS, s_env_schedule={str(k): v for k, v in S_ENV.items()},
                    mu_range=list(MU_RANGE), mass_range=list(MASS_RANGE),
                    phys_stress=dict(s=PHYS_STRESS_S, mu=PHYS_STRESS_MU, mass=PHYS_STRESS_MASS,
                                     rng_seed=940777, rng_p5_seed=940778, n=n_stress),
                    n_per_level=n_per, n_physhard=n_hard, n_physstress=n_stress,
                    n_success_target=int(n_target), training_seeds=[0, 1],
                    base_samples=int(base_n), base_rng_seed=4242, epochs=int(epochs),
                    lr=2e-4, batch=512, ema=0.99,
                    generations=[int(g) for g in gen_list],
                    buckets=[{k: b[k] for k in ("id", "label", "s_bin", "mu_bin", "m_bin", "s_lo", "s_hi",
                                                "mu_lo", "mu_hi", "m_lo", "m_hi")} for b in BUCKETS],
                    tfs_cfg=cfg,
                    collect_seeds=dict(E=[202600 + g for g in gen_list], U=[202700 + g for g in gen_list]),
                    train_seeds=[100 * g + sd for g in gen_list for sd in (0, 1)],
                    notes=("E = TFS (Targeted Failure-Cluster Sampling); U = uniform sampling. "
                           "Both branches: same base data, same n_target successes per gen, same training seeds, "
                           "same fixed test sets; physics applied before env reset (settle uses episode physics).")),
        pi0_summary={k: pi0_eval[k]["sr"] for k in fixed},
        pi0_fail_counts={k: pi0_eval[k]["fail_counts"] for k in fixed},
        pi0_raw_bool={k: pi0_eval[k]["successes"] for k in fixed},
        critical_levels=critical_levels,
        generations=[])
    print("PI0 fixed SRs:", pi0_sr_map, "critical levels:", critical_levels,
          "pi0 eval wall:", round(time.time() - t_pi0, 1), flush=True)
    json.dump(rec, open(res_path, "w"), indent=2)

    z = np.load(BASE_DATA)
    b_idx = np.random.default_rng(4242).choice(len(z["obs"]), size=base_n, replace=False)
    base_obs = z["obs"][b_idx].astype(np.float32)
    base_act = z["act"][b_idx].astype(np.float32)

    acc = {"E": {"obs": [], "act": []}, "U": {"obs": [], "act": []}}
    prev_models = {}
    prev_student_ema = {}
    teacher_counts = {}   # unbiased teacher feasibility counts (probes + U-collection)
    for g in gen_list:
        tg = time.time()
        s_env = S_ENV[g]
        timing = {}

        # ---------------- E (TFS) sampling setup ----------------
        t_ps = time.time()
        p_items, p_bids, p_ss = probe_items_for_gen(g, s_env, n_probe)
        active_bids = sorted(set(p_bids))
        sparse = [bid for bid in active_bids if teacher_counts.get(bid, {"att": 0})["att"] < 12]
        teacher_probe_new = 0
        if sparse:
            sel_idx = [i for i, bid in enumerate(p_bids) if bid in set(sparse)]
            oks = expert_probe([p_items[i] for i in sel_idx], workers=workers)
            teacher_probe_new = len(sel_idx)
            for i, ok in zip(sel_idx, oks):
                bid = p_bids[i]
                tc = teacher_counts.setdefault(bid, {"att": 0, "succ": 0})
                tc["att"] += 1
                if ok:
                    tc["succ"] += 1
        # student probe on current student models (PI0 at gen 1, previous-gen E models afterwards)
        if g == min(gen_list) and not prev_models:
            probe_models = [w0]
            probe_model_names = ["PI0"]
        else:
            probe_models = [prev_models["E"][0], prev_models["E"][1]]
            probe_model_names = ["E_prev_sd0", "E_prev_sd1"]
        probe_stats = {bid: dict(n=0, succ=0, fails={k: 0 for k in FAIL_TYPES}) for bid in active_bids}
        probe_results_diag = []
        for mname, wm in zip(probe_model_names, probe_models):
            pres = eval_items(wm, p_items, workers=workers)
            n_ok = 0
            for i, (ok, ft, mz, stp) in enumerate(pres):
                bid = p_bids[i]
                probe_stats[bid]["n"] += 1
                if ok:
                    probe_stats[bid]["succ"] += 1
                    n_ok += 1
                else:
                    probe_stats[bid]["fails"][ft if ft in FAIL_TYPES else "oob"] += 1
            probe_results_diag.append(dict(model=mname, n=len(p_items), succ=int(n_ok),
                                           sr=round(n_ok / max(1, len(p_items)), 4)))
        table = build_tfs_table(g, s_env, probe_stats, prev_student_ema, teacher_counts, cfg)
        timing["probe_s"] = round(time.time() - t_ps, 1)
        timing["teacher_probe_attempts"] = int(teacher_probe_new)
        print("[GEN %d] TFS table beta=%.1f ratio=%s" % (g, table["beta"], table["weight_ratio"]), flush=True)
        for r in table["rows"]:
            print("  %-11s n=%d sr=%.3f ema=%.3f dom=%-22s t=%.2f band=%.2f feas=%.2f boost=%.2f w=%.3f" % (
                r["label"], r["n"], r["p_raw"], r["p_ema"], r["dom_fail"], r["t_b"], r["band"], r["feas"], r["boost"], r["weight"]), flush=True)

        # E collection
        e_sampler = make_tfs_sampler(table, s_env, cfg)
        eo, ea, ei = collect_demos(e_sampler, n_target, seed=202600 + g, workers=workers, s_env=s_env)
        timing["collectE_s"] = ei["wall_s"]
        # update student EMA for next gen
        prev_student_ema = {r["bid"]: r["p_ema"] for r in table["rows"]}
        # annotate table rows with realized sampling/teacher stats from E collection
        for r in table["rows"]:
            r["E_sampled"] = int(ei["bucket_attempts"].get(str(r["bid"]), 0))
            r["E_teacher_succ"] = int(ei["bucket_successes"].get(str(r["bid"]), 0))

        # ---------------- U sampling & collection ----------------
        u_sampler = make_u_sampler(s_env)
        uo, ua, ui = collect_demos(u_sampler, n_target, seed=202700 + g, workers=workers, s_env=s_env)
        timing["collectU_s"] = ui["wall_s"]
        # update unbiased teacher feasibility counts from U collection
        for bid_s, att in ui["bucket_attempts"].items():
            bid = int(bid_s)
            tc = teacher_counts.setdefault(bid, {"att": 0, "succ": 0})
            tc["att"] += int(att)
            tc["succ"] += int(ui["bucket_successes"].get(bid_s, 0))
        print("[GEN %d] collect E: %d/%d (%.3f, %.1fs) | U: %d/%d (%.3f, %.1fs)" % (
            g, ei["success_demos"], ei["attempted"], ei["teacher_sr"], ei["wall_s"],
            ui["success_demos"], ui["attempted"], ui["teacher_sr"], ui["wall_s"]), flush=True)

        acc["E"]["obs"].append(eo); acc["E"]["act"].append(ea)
        acc["U"]["obs"].append(uo); acc["U"]["act"].append(ua)

        gen_rec = dict(gen=int(g), s_env=float(s_env),
                       E_tfs_table=table, E_probe_models=probe_results_diag,
                       E_collect=ei, U_collect=ui,
                       teacher_feas_counts_snapshot={str(k): dict(teacher_counts[k]) for k in sorted(teacher_counts)},
                       E={}, U={}, timing=timing)

        for branch in ("E", "U"):
            tb = time.time()
            bo_all = np.concatenate(acc[branch]["obs"], axis=0)
            ba_all = np.concatenate(acc[branch]["act"], axis=0)
            runs = []
            raw_bool = {}
            models_here = []
            for sd in (0, 1):
                ck = os.path.join(ckpt_dir, "g%d_%s_sd%d.pt" % (g, branch, sd)) if save_ckpts else None
                w_np, diag = train_cpu(base_obs, base_act, bo_all, ba_all, seed=100 * g + sd,
                                       ckpt_path=ck, epochs=epochs, w0_ref=w0)
                ev = eval_fixed(w_np, fixed, workers=workers)
                lad_mean = float(np.mean([ev[str(k)]["sr"] for k in LEVELS]))
                hard_sr = float(ev["PhysHard"]["sr"])
                stress_sr = float(ev["PhysStress"]["sr"])
                crit_sr = float(np.mean([ev[k]["sr"] for k in critical_levels])) if critical_levels else lad_mean
                runs.append(dict(sd=int(sd), per_level={str(k): ev[str(k)]["sr"] for k in LEVELS},
                                 ladder_mean=round(lad_mean, 4),
                                 phys_hard_sr=round(hard_sr, 4),
                                 phys_stress_sr=round(stress_sr, 4),
                                 critical_band_sr=round(crit_sr, 4),
                                 fail_counts={k: ev[k]["fail_counts"] for k in fixed},
                                 train=diag))
                raw_bool[str(sd)] = {k: ev[k]["successes"] for k in fixed}
                models_here.append(w_np)
            gen_rec[branch] = dict(
                runs=runs, raw_bool=raw_bool,
                ladder_mean=round(float(np.mean([r["ladder_mean"] for r in runs])), 4),
                phys_hard_sr=round(float(np.mean([r["phys_hard_sr"] for r in runs])), 4),
                phys_stress_sr=round(float(np.mean([r["phys_stress_sr"] for r in runs])), 4),
                critical_band_sr=round(float(np.mean([r["critical_band_sr"] for r in runs])), 4))
            prev_models[branch] = models_here
            timing["train_eval_%s_s" % branch] = round(time.time() - tb, 1)

        timing["gen_wall_s"] = round(time.time() - tg, 1)
        rec["generations"].append(gen_rec)
        print("[TFS GEN %d] E lad=%.4f crit=%.4f hard=%.4f stress=%.4f | U lad=%.4f crit=%.4f hard=%.4f stress=%.4f | wall=%.0fs" % (
            g, gen_rec["E"]["ladder_mean"], gen_rec["E"]["critical_band_sr"], gen_rec["E"]["phys_hard_sr"], gen_rec["E"]["phys_stress_sr"],
            gen_rec["U"]["ladder_mean"], gen_rec["U"]["critical_band_sr"], gen_rec["U"]["phys_hard_sr"], gen_rec["U"]["phys_stress_sr"],
            timing["gen_wall_s"]), flush=True)
        json.dump(rec, open(res_path, "w"), indent=2)

    # ---------------- final statistics ----------------
    g3 = rec["generations"][-1]
    setnames = list(fixed.keys())
    mcn = {}
    for sname in setnames:
        n = len(fixed[sname])
        per_seed = {}
        b_tot = c_tot = 0
        for sd in (0, 1):
            eb = g3["E"]["raw_bool"][str(sd)][sname]
            ub = g3["U"]["raw_bool"][str(sd)][sname]
            b = sum(1 for i in range(n) if eb[i] and not ub[i])
            c = sum(1 for i in range(n) if (not eb[i]) and ub[i])
            per_seed[str(sd)] = dict(b_E_only=int(b), c_U_only=int(c), p=mcnemar_exact(b, c), n_pairs=int(n))
            b_tot += b; c_tot += c
        mcn[sname] = dict(b_E_only=int(b_tot), c_U_only=int(c_tot), p=mcnemar_exact(b_tot, c_tot),
                          n_pairs_pooled=int(2 * n), per_seed=per_seed,
                          E_sr_pooled=round(sum(sum(g3["E"]["raw_bool"][str(sd)][sname]) for sd in (0, 1)) / (2.0 * n), 4),
                          U_sr_pooled=round(sum(sum(g3["U"]["raw_bool"][str(sd)][sname]) for sd in (0, 1)) / (2.0 * n), 4))
    all_b = sum(v["b_E_only"] for v in mcn.values())
    all_c = sum(v["c_U_only"] for v in mcn.values())
    mcn["_ALL_SETS_POOLED"] = dict(b_E_only=int(all_b), c_U_only=int(all_c), p=mcnemar_exact(all_b, all_c),
                                   n_pairs_pooled=int(2 * sum(len(fixed[k]) for k in setnames)))
    rec["mcnemar_gen3_E_vs_U"] = dict(method=("two-sided exact binomial McNemar on discordant pairs; "
                                              "pooled = 2 training seeds x fixed paired items; per_seed on n items"),
                                      per_set=mcn)
    # paired summary across seeds / sets
    diffs = []
    per_set_diff = {}
    for sname in setnames:
        ds = []
        for sd in (0, 1):
            e = float(np.mean(g3["E"]["raw_bool"][str(sd)][sname]))
            u = float(np.mean(g3["U"]["raw_bool"][str(sd)][sname]))
            d = e - u
            ds.append(d); diffs.append(d)
        per_set_diff[sname] = dict(mean_diff=round(float(np.mean(ds)), 4), diffs=[round(x, 4) for x in ds])
    wal = None; wp = None
    try:
        from scipy.stats import wilcoxon
        nz = [d for d in diffs if abs(d) > 1e-12]
        if len(nz) > 0:
            wres = wilcoxon(diffs, zero_method="wilcox")
            wal = float(wres.statistic); wp = float(wres.pvalue)
    except Exception as e:
        wp = None
    rec["paired_gen3_E_vs_U"] = dict(per_set=per_set_diff,
                                     grand_mean_diff=round(float(np.mean(diffs)), 4),
                                     n_pairs=len(diffs), wilcoxon_stat=(None if wal is None else round(wal, 4)),
                                     wilcoxon_p=(None if wp is None else round(wp, 4)),
                                     note="paired units = (fixed set x training seed) SR differences, 7 sets x 2 seeds = 14")
    # diagnostic: gen3 vs PI0 (pooled over 2 seeds, PI0 paired twice)
    diag_pi0 = {}
    for sname in setnames:
        n = len(fixed[sname])
        p0 = rec["pi0_raw_bool"][sname]
        for branch in ("E", "U"):
            b = c = 0
            for sd in (0, 1):
                bb = g3[branch]["raw_bool"][str(sd)][sname]
                b += sum(1 for i in range(n) if bb[i] and not p0[i])
                c += sum(1 for i in range(n) if (not bb[i]) and p0[i])
            diag_pi0.setdefault(sname, {})[branch + "_vs_PI0"] = dict(
                b_model_only=int(b), c_pi0_only=int(c), p=mcnemar_exact(b, c))
    rec["mcnemar_gen3_vs_PI0"] = diag_pi0

    # aggregate teacher collection cost / timing
    cost = {}
    for branch, key in (("E", "E_collect"), ("U", "U_collect")):
        cost[branch] = dict(
            success_demos=[gg[key]["success_demos"] for gg in rec["generations"]],
            attempted=[gg[key]["attempted"] for gg in rec["generations"]],
            teacher_sr=[gg[key]["teacher_sr"] for gg in rec["generations"]],
            transitions=[gg[key]["transitions"] for gg in rec["generations"]],
            wall_s=[gg[key]["wall_s"] for gg in rec["generations"]],
            total_attempted=int(sum(gg[key]["attempted"] for gg in rec["generations"])),
            total_success=int(sum(gg[key]["success_demos"] for gg in rec["generations"])),
            total_wall_s=round(float(sum(gg[key]["wall_s"] for gg in rec["generations"])), 1))
    rec["collection_cost"] = cost
    rec["timing"] = dict(
        total_wall_s=round(time.time() - t0, 1),
        per_gen_wall_s=[gg["timing"]["gen_wall_s"] for gg in rec["generations"]],
        per_gen_probe_s=[gg["timing"]["probe_s"] for gg in rec["generations"]],
        per_gen_collectE_s=[gg["timing"]["collectE_s"] for gg in rec["generations"]],
        per_gen_collectU_s=[gg["timing"]["collectU_s"] for gg in rec["generations"]],
        per_gen_train_eval_E_s=[gg["timing"]["train_eval_E_s"] for gg in rec["generations"]],
        per_gen_train_eval_U_s=[gg["timing"]["train_eval_U_s"] for gg in rec["generations"]],
        per_gen_probe_teacher_attempts=[gg["timing"]["teacher_probe_attempts"] for gg in rec["generations"]])
    json.dump(rec, open(res_path, "w"), indent=2)

    print("=== FINAL GEN %d ===" % g3["gen"], flush=True)
    for b in ("E", "U"):
        print(" %s lad=%.4f crit=%.4f hard=%.4f stress=%.4f" % (
            b, g3[b]["ladder_mean"], g3[b]["critical_band_sr"], g3[b]["phys_hard_sr"], g3[b]["phys_stress_sr"]), flush=True)
    print("McNemar E vs U gen3:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in mcn.items()}), flush=True)
    print("Paired:", json.dumps(rec["paired_gen3_E_vs_U"]), flush=True)
    print("TFS ALL DONE wall_s=", rec["timing"]["total_wall_s"], flush=True)
    return rec


if __name__ == "__main__":
    main()
