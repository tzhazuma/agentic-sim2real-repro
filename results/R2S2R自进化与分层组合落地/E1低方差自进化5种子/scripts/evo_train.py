# -*- coding: utf-8 -*-
"""E1: Low-variance model self-evolution.
Fixed initial BC checkpoint pi0 + 3 rounds of DAgger incremental fine-tuning
(EMA weights) comparing Uniform sampling (U) vs Failure/difficulty-targeted
sampling (E) with paired seeds, same budget.

Subcommands:
  init      : generate base demos (800) and train fixed initial BC pi0 (old recipe, seed 0)
  pilot     : 1 round smoke/calibration on a separate calibration set (C_cal)
  main      : full 5-seed x 2-group x 3-round experiment
  eval      : evaluate a checkpoint on the fixed test sets
  summary   : recompute summary/statistics from logs/dagger_evo_results.json
"""
import os, sys, json, time, math, copy, argparse
import numpy as np
import multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
BASE = os.environ.get("R2S2R_BASE", os.path.normpath(os.path.join(_HERE, "..")))
DATA = os.path.join(BASE, "data")
CKPT = os.path.join(BASE, "ckpt")
LOGS = os.path.join(BASE, "logs")
for _d in (DATA, CKPT, LOGS):
    os.makedirs(_d, exist_ok=True)

import torch
import torch.nn as nn
from piper_env import sample_from_bounds, MAX_STEPS, GRIP_MAX, SUBSTEPS, YAW_MAX_DEG
from nets import Actor, actor_to_numpy, numpy_actor_det, save_ckpt, load_actor, OBS_DIM, ACT_DIM
import workers as W

# ---------------------------------------------------------------------------
# Scene difficulty family D(s): linear interpolation of sampling bounds from
# the nominal training distribution D(0) to the hard task space D(1)=P_task.
# ---------------------------------------------------------------------------
D0 = {"bx": (-0.25, -0.13), "by": (-0.07, 0.09), "yaw": (-20.0, 20.0), "tx": (0.03, 0.09), "ty": (-0.03, 0.04)}
D1 = {"bx": (-0.34, -0.085), "by": (-0.17, 0.17), "yaw": (-40.0, 40.0), "tx": (-0.005, 0.13), "ty": (-0.075, 0.075)}
D_OOD = {"bx": (-0.37, -0.06), "by": (-0.20, 0.20), "yaw": (-45.0, 45.0), "tx": (-0.02, 0.15), "ty": (-0.09, 0.09)}


def bounds_at(s):
    out = {}
    for k in D0:
        lo0, hi0 = D0[k]
        lo1, hi1 = D1[k]
        out[k] = (lo0 + (lo1 - lo0) * s, hi0 + (hi1 - hi0) * s)
    return out


TASK_BOUNDS = bounds_at(1.0)
DIFF_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]

# fixed evaluation set seeds (never touched by training)
SEED_E_MID, SEED_E_HARD, SEED_E_OOD = 50001, 50002, 50003
SEED_MAP_POOL, SEED_CAL, SEED_ROB = 60001, 55501, 50005
SEED_ROB_OFF = 70001

# hyper-parameters (defaults; overridable from CLI)
DEF_CFG = dict(rounds=3, n_new=200, t_new=8000, epochs=6, lr=5e-5, batch=512, ema_decay=0.9,
               random_start=12000, nw=20, eval_all=True)


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    return x


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# fixed test sets
# ---------------------------------------------------------------------------
def _sample_set(seed, n, bounds):
    r = np.random.default_rng(seed)
    return [list(sample_from_bounds(r, bounds)) for _ in range(n)]


def build_fixed_sets():
    sets = {}
    sets["E_mid"] = _sample_set(SEED_E_MID, 300, bounds_at(0.5))
    sets["E_hard"] = _sample_set(SEED_E_HARD, 500, bounds_at(1.0))
    sets["E_ood"] = _sample_set(SEED_E_OOD, 300, D_OOD)
    sets["map_pool"] = _sample_set(SEED_MAP_POOL, 450, bounds_at(1.0))
    sets["C_cal"] = _sample_set(SEED_CAL, 150, bounds_at(1.0))
    for s in DIFF_LEVELS:
        sets["diff_%.2f" % s] = _sample_set(61000 + int(round(s * 100)), 100, bounds_at(s))
    # robustness base conditions + precomputed perturbed sets (2 scenarios, L0..L3)
    rob_base = _sample_set(SEED_ROB, 120, bounds_at(0.4))
    rx = np.random.default_rng(SEED_ROB_OFF)
    theta_pos = rx.uniform(0.0, 2.0 * np.pi, size=len(rob_base))
    sign_yaw = np.where(rx.random(len(rob_base)) < 0.5, -1.0, 1.0)
    pos_cm = [0.0, 1.0, 2.0, 3.0]
    yaw_deg = [0.0, 10.0, 20.0, 30.0]
    for li, cm in enumerate(pos_cm):
        lst = []
        for k, (bx, by, yaw, tx, ty) in enumerate(rob_base):
            dx = cm / 100.0 * math.cos(theta_pos[k])
            dy = cm / 100.0 * math.sin(theta_pos[k])
            lst.append([bx + dx, by + dy, yaw, tx + dx, ty + dy])
        sets["rob_pos_L%d" % li] = lst
    for li, dg in enumerate(yaw_deg):
        lst = []
        for k, (bx, by, yaw, tx, ty) in enumerate(rob_base):
            y2 = float(np.clip(yaw + sign_yaw[k] * dg, -42.0, 42.0))
            lst.append([bx, by, y2, tx, ty])
        sets["rob_yaw_L%d" % li] = lst
    return sets


def get_fixed_sets():
    p = os.path.join(DATA, "fixed_sets.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    sets = build_fixed_sets()
    save_json(p, sets)
    return sets


def diff_score(p):
    bx, by, yaw, tx, ty = p
    u1 = (bx - (-0.2125)) / (0.5 * (-0.085 - (-0.34)))   # 0.1275
    u2 = (by - 0.0) / 0.17
    u3 = (yaw - 0.0) / 40.0
    return float(np.sqrt((u1 * u1 + u2 * u2 + u3 * u3) / 3.0))


def sampling_stats(params):
    a = np.asarray(params, dtype=np.float64)
    ds = np.array([diff_score(p) for p in params])
    return {
        "n": int(len(a)),
        "mean_bx": float(a[:, 0].mean()), "std_bx": float(a[:, 0].std()),
        "mean_abs_by": float(np.abs(a[:, 1]).mean()), "mean_abs_yaw": float(np.abs(a[:, 2]).mean()),
        "mean_abs_yaw_deg": float(np.abs(a[:, 2]).mean()),
        "mean_gap_tx_minus_bx": float((a[:, 3] - a[:, 0]).mean()),
        "mean_diff_score": float(ds.mean()), "std_diff_score": float(ds.std()),
        "p90_diff_score": float(np.percentile(ds, 90)),
        "frac_diff_ge_0.58": float((ds >= 0.58).mean()),
        "bx_min": float(a[:, 0].min()), "bx_max": float(a[:, 0].max()),
        "by_min": float(a[:, 1].min()), "by_max": float(a[:, 1].max()),
        "yaw_abs_max": float(np.abs(a[:, 2]).max()),
    }


# ---------------------------------------------------------------------------
# multiprocessing pool & evaluation
# ---------------------------------------------------------------------------
_POOL = None


def get_pool(nw):
    global _POOL
    if _POOL is None:
        _POOL = mp.get_context("fork").Pool(nw)
    return _POOL


def _chunk_tasks(params, nw):
    return [(i, params[i::nw]) for i in range(nw) if len(params[i::nw]) > 0]


def eval_weights(weights, params, nw=20, tag=None):
    pool = get_pool(nw)
    tasks = [(i, c, weights, MAX_STEPS) for i, c in _chunk_tasks(params, nw)]
    res = pool.map(W.eval_worker, tasks)
    succ = [0] * len(params)
    steps = [0] * len(params)
    for task, sub in zip(tasks, res):
        i = task[0]
        idxs = list(range(i, len(params), nw))
        assert len(idxs) == len(sub)
        for idx, r in zip(idxs, sub):
            succ[idx] = int(bool(r[0]))
            steps[idx] = int(r[1])
    fails = [params[i] for i in range(len(params)) if not succ[i]]
    return {
        "n": len(params),
        "success_rate": float(np.mean(succ)),
        "avg_steps": float(np.mean(steps)),
        "n_fail": int(len(fails)),
        "fail_params": [[round(float(x), 4) for x in f] for f in fails],
        "succ": succ,
    }


def eval_sets(weights, sets, keys, nw=20, keep_succ=False):
    out = {}
    t0 = time.time()
    for k in keys:
        r = eval_weights(weights, sets[k], nw=nw)
        if not keep_succ:
            r.pop("succ", None)
        out[k] = r
    out["_wall_s"] = time.time() - t0
    return out


def collect_demos(params, nw=20, verbose=True):
    pool = get_pool(nw)
    tasks = _chunk_tasks(params, nw)
    t0 = time.time()
    res = pool.map(W.demo_worker, tasks)
    episodes = []
    n_run = n_succ = 0
    for sub in res:
        eps, nr, ns = sub
        episodes.extend(eps)
        n_run += nr
        n_succ += ns
    if verbose:
        print(f"[demos] ran {n_run} expert episodes, success {n_succ} ({n_succ / max(1, n_run):.3f}), wall {time.time() - t0:.1f}s", flush=True)
    return episodes, {"n_run": int(n_run), "n_succ": int(n_succ), "wall_s": round(time.time() - t0, 2)}


def collect_expert_success_params(params, nw=20):
    pool = get_pool(nw)
    tasks = _chunk_tasks(params, nw)
    res = pool.map(W.expert_eval_worker, tasks)
    succ = [0] * len(params)
    for task, sub in zip(tasks, res):
        i = task[0]
        idxs = list(range(i, len(params), nw))
        for idx, r in zip(idxs, sub):
            succ[idx] = int(bool(r[0]))
    return succ


def collect_dagger(weights, params, nw, seed_sel, t_new):
    pool = get_pool(nw)
    tasks = [(i, c, weights, MAX_STEPS) for i, c in _chunk_tasks(params, nw)]
    res = pool.map(W.dagger_worker, tasks)
    eps = [None] * len(params)
    for task, sub in zip(tasks, res):
        i = task[0]
        idxs = list(range(i, len(params), nw))
        for idx, ep in zip(idxs, sub):
            eps[idx] = ep
    obs_list, act_list, succ, steps, lens = [], [], [], [], []
    for ep in eps:
        obs_list.append(ep["obs"])
        act_list.append(ep["act"])
        succ.append(int(bool(ep["success"])))
        steps.append(int(ep["steps"]))
        lens.append(int(len(ep["obs"])))
    obs_all = np.concatenate(obs_list, 0).astype(np.float32)
    act_all = np.concatenate(act_list, 0).astype(np.float32)
    n_total = len(obs_all)
    rng = np.random.default_rng(seed_sel)
    if n_total > t_new:
        sel = np.sort(rng.choice(n_total, size=t_new, replace=False))
        obs_keep = obs_all[sel]
        act_keep = act_all[sel]
    else:
        obs_keep, act_keep = obs_all, act_all
    stats = {
        "n_cond": int(len(params)),
        "n_transitions_collected": int(n_total),
        "n_transitions_kept": int(len(obs_keep)),
        "rollout_success_rate": float(np.mean(succ)),
        "rollout_succ_per_cond": succ,
        "rollout_avg_steps": float(np.mean(steps)),
        "rollout_max_steps": int(np.max(steps)),
        "rollout_mean_len": float(np.mean(lens)),
    }
    return obs_keep, act_keep, stats


def collect_expert_trajs(conds, nw, n_keep, seed_sel, t_new):
    """Run the scripted expert controller (same demonstrator as the base pool) on
    `conds`; keep the first n_keep successful expert trajectories in condition order
    and subsample exactly min(total, t_new) transitions with the shared RNG seed."""
    pool = get_pool(nw)
    tasks = _chunk_tasks(conds, nw)
    t0 = time.time()
    res = pool.map(W.demo_worker, tasks)
    eps_by_idx = {}
    n_run = n_succ = 0
    for task, sub in zip(tasks, res):
        i = task[0]
        sub_eps, nr, ns = sub
        n_run += nr
        n_succ += ns
        idxs = list(range(i, len(conds), nw))
        k = 0
        for idx in idxs:
            p = conds[idx]
            if k < len(sub_eps):
                ep = sub_eps[k]
                ep_p = ep["params"]
                if abs(ep_p[0] - p[0]) < 1e-5 and abs(ep_p[1] - p[1]) < 1e-5 and abs(ep_p[2] - p[2]) < 1e-4:
                    eps_by_idx[idx] = ep
                    k += 1
    kept = []
    for idx in sorted(eps_by_idx.keys()):
        kept.append((idx, eps_by_idx[idx]))
    kept = kept[:n_keep]
    obs_all = np.concatenate([e["obs"] for _, e in kept], 0).astype(np.float32)
    act_all = np.concatenate([e["act"] for _, e in kept], 0).astype(np.float32)
    n_total = len(obs_all)
    rng = np.random.default_rng(seed_sel)
    if n_total > t_new:
        sel = np.sort(rng.choice(n_total, size=t_new, replace=False))
        obs_keep = obs_all[sel]
        act_keep = act_all[sel]
    else:
        obs_keep, act_keep = obs_all, act_all
    stats = {
        "n_cond_sampled": int(len(conds)),
        "n_expert_attempted": int(n_run),
        "n_expert_success": int(n_succ),
        "expert_success_rate": float(n_succ / max(1, n_run)),
        "n_expert_trajectories_kept": int(len(kept)),
        "kept_cond_indices": [int(i) for i, _ in kept],
        "n_transitions_collected": int(n_total),
        "n_transitions_kept": int(len(obs_keep)),
        "avg_expert_traj_len": float(np.mean([len(e["obs"]) for _, e in kept])) if kept else 0.0,
        "wall_collect_s": round(time.time() - t0, 2),
    }
    return obs_keep, act_keep, stats


# ---------------------------------------------------------------------------
# failure map + targeted sampling
# ---------------------------------------------------------------------------
NX, NY = 4, 4


def _bins(lo, hi, nb):
    return np.linspace(lo, hi, nb + 1)


def build_failure_map(fail_params, map_pool):
    bx_lo, bx_hi = TASK_BOUNDS["bx"]
    by_lo, by_hi = TASK_BOUNDS["by"]
    n_c = [[0] * NY for _ in range(NX)]
    f_c = [[0] * NY for _ in range(NX)]
    for i, p in enumerate(map_pool):
        bx, by = p[0], p[1]
        ci = min(NX - 1, max(0, int((bx - bx_lo) / (bx_hi - bx_lo) * NX)))
        cj = min(NY - 1, max(0, int((by - by_lo) / (by_hi - by_lo) * NY)))
        n_c[ci][cj] += 1
        if fail_params[i]:
            f_c[ci][cj] += 1
    cells = []
    for ci in range(NX):
        for cj in range(NY):
            n = n_c[ci][cj]
            f = f_c[ci][cj]
            cells.append({
                "i": ci, "j": cj, "n": n, "fails": f,
                "fail_rate": float(f / n) if n > 0 else 0.0,
                "smoothed": float((f + 0.5) / (n + 1.0)),
                "bx_range": [float(bx_lo + ci * (bx_hi - bx_lo) / NX), float(bx_lo + (ci + 1) * (bx_hi - bx_lo) / NX)],
                "by_range": [float(by_lo + cj * (by_hi - by_lo) / NY), float(by_lo + (cj + 1) * (by_hi - by_lo) / NY)],
            })
    # marginal failure rates on 3 bins of |yaw|, ty, gap
    marg = {}
    for name, vals, edges in [
        ("abs_yaw", [abs(p[2]) for p in map_pool], _bins(0.0, D1["yaw"][1], 3)),
        ("ty", [p[4] for p in map_pool], _bins(D1["ty"][0], D1["ty"][1], 3)),
        ("gap", [p[3] - p[0] for p in map_pool], _bins(0.205, D1["tx"][1] - D1["bx"][0], 3)),
    ]:
        rows = []
        for b in range(3):
            lo, hi = edges[b], edges[b + 1]
            idx = [i for i, v in enumerate(vals) if lo <= v <= hi] if b == 2 else [i for i, v in enumerate(vals) if lo <= v < hi]
            n = len(idx)
            f = sum(1 for i in idx if fail_params[i])
            rows.append({"lo": float(lo), "hi": float(hi), "n": n, "fails": f,
                         "fail_rate": float(f / n) if n else 0.0,
                         "smoothed": float((f + 0.5) / (n + 1.0))})
        marg[name] = rows
    return {"grid_shape": [NX, NY], "cells": cells, "marginals": marg,
            "n": len(map_pool), "n_fail": int(sum(fail_params)),
            "overall_success_rate": float(1.0 - sum(fail_params) / max(1, len(map_pool)))}


def sample_targeted(rng, map_pool, fail_params, map_info, n, bounds=None):
    bounds = bounds or TASK_BOUNDS
    fails = [map_pool[i] for i, f in enumerate(fail_params) if f]
    cells = map_info["cells"]
    sm = np.array([c["smoothed"] for c in cells], dtype=np.float64)
    w_cells = sm ** 3
    w_cells = w_cells / w_cells.sum()
    # marginal bin weights (prefer high-fail bins)
    def bin_probs(name):
        rows = map_info["marginals"][name]
        w = np.array([r["smoothed"] for r in rows], dtype=np.float64) ** 3
        return w / w.sum(), rows
    p_yaw, rows_yaw = bin_probs("abs_yaw")
    p_ty, rows_ty = bin_probs("ty")
    p_gap, rows_gap = bin_probs("gap")
    out = []
    for k in range(n):
        u = rng.random()
        if u < 0.50 and len(fails) > 0:
            # local perturbation around a failing condition (failure-neighbourhood mining)
            f = fails[rng.integers(len(fails))]
            bx = float(np.clip(f[0] + rng.normal(0, 0.02), *bounds["bx"]))
            by = float(np.clip(f[1] + rng.normal(0, 0.02), *bounds["by"]))
            yaw = float(np.clip(f[2] + rng.normal(0, 8.0), *bounds["yaw"]))
            lo = max(bounds["tx"][0], bx + 0.205)
            hi = max(bounds["tx"][1], lo + 1e-6)
            tx = float(np.clip(f[3] + rng.normal(0, 0.015), lo, hi))
            ty = float(np.clip(f[4] + rng.normal(0, 0.015), *bounds["ty"]))
        elif u < 0.85:
            # uniform inside a high-failure (bx,by) cell, hardest yaw/ty/gap bins biased
            c = cells[int(rng.choice(len(cells), p=w_cells))]
            bx = float(rng.uniform(*c["bx_range"]))
            by = float(rng.uniform(*c["by_range"]))
            rb = rows_yaw[int(rng.choice(len(rows_yaw), p=p_yaw))]
            yaw = float(rng.uniform(rb["lo"], rb["hi"])) * float(rng.choice([-1.0, 1.0]))
            yaw = float(np.clip(yaw, *bounds["yaw"]))
            lo = max(bounds["tx"][0], bx + 0.205)
            hi = max(bounds["tx"][1], lo + 1e-6)
            rt = rows_ty[int(rng.choice(len(rows_ty), p=p_ty))]
            ty = float(np.clip(rng.uniform(rt["lo"], rt["hi"]), *bounds["ty"]))
            rg = rows_gap[int(rng.choice(len(rows_gap), p=p_gap))]
            tx = float(np.clip(bx + rng.uniform(rg["lo"], rg["hi"]), lo, hi))
        else:
            # high-difficulty envelope expansion
            for _ in range(200):
                p = sample_from_bounds(rng, bounds)
                if diff_score(p) >= 0.58:
                    break
            out.append([float(v) for v in p])
            continue
        lo = max(bounds["tx"][0], bx + 0.205)
        hi = max(bounds["tx"][1], lo + 1e-6)
        tx = float(np.clip(tx, lo, hi))
        out.append([float(bx), float(by), float(yaw), float(tx), float(ty)])
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_init_bc(obs, act, epochs=20, lr=1e-3, batch=512, seed=0, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N = len(obs)
    perm = np.random.permutation(N)
    n_val = max(1, int(N * 0.05))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    obs_t = torch.from_numpy(obs).to(device)
    act_t = torch.from_numpy(act).to(device)
    actor = Actor().to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        actor.train()
        idx = torch.from_numpy(np.random.permutation(tr_idx)).to(device)
        tot, nb = 0.0, 0
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            mu, _ = actor(obs_t[b])
            loss = ((mu[:, :5] - act_t[b][:, :5]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            print(f"[bc-init] ep {ep:2d} train_mse {tot / nb:.4f} t={time.time() - t0:.1f}s", flush=True)
    actor.eval()
    with torch.no_grad():
        muv, _ = actor(obs_t)
        resid = (act_t[:, :5] - muv[:, :5]).cpu().numpy()
        train_mse = float(np.mean((muv[tr_idx, :5] - act_t[tr_idx, :5]).cpu().numpy() ** 2))
        val_mse = float(np.mean((muv[val_idx, :5] - act_t[val_idx, :5]).cpu().numpy() ** 2))
    info = {"n_samples": int(N), "n_train": int(len(tr_idx)), "n_val": int(n_val), "epochs": epochs, "lr": lr,
            "batch": batch, "seed": seed, "train_mse": train_mse, "val_mse": val_mse,
            "residual_std5": [float(x) for x in resid.std(axis=0)],
            "wall_s": round(time.time() - t0, 2)}
    return actor, info


def finetune_ema(init_actor, obs_base, act_base, pool_obs, pool_act, seed, epochs=6, lr=5e-5, batch=512,
                 ema_decay=0.9, device="cuda"):
    """Incremental fine-tuning from init_actor on cumulative pool, per-step EMA(decay=0.9) with bias correction."""
    obs = np.concatenate([obs_base] + pool_obs, 0).astype(np.float32)
    act = np.concatenate([act_base] + pool_act, 0).astype(np.float32)
    torch.manual_seed(seed)
    actor = copy.deepcopy(init_actor).to(device)
    actor.train()
    ema = copy.deepcopy(init_actor).to(device).eval()
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    obs_t = torch.from_numpy(obs).to(device)
    act_t = torch.from_numpy(act).to(device)
    with torch.no_grad():
        shadow = {k: v.detach().clone() for k, v in actor.named_parameters()}
    step = 0
    losses = []
    nb = 0
    t0 = time.time()
    for ep in range(epochs):
        idx = torch.from_numpy(np.random.permutation(len(obs))).to(device)
        ep_loss, ep_nb = 0.0, 0
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            mu, _ = actor(obs_t[b])
            loss = ((mu[:, :5] - act_t[b][:, :5]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in actor.named_parameters():
                    shadow[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            step += 1
            ep_loss += float(loss.item())
            ep_nb += 1
            losses.append(float(loss.item()))
        nb = ep_nb
    bc = 1.0 - ema_decay ** max(1, step)
    with torch.no_grad():
        for k, v in ema.named_parameters():
            v.copy_(shadow[k] / bc)
    ema.eval()
    info = {
        "n_pool_transitions": int(len(obs)),
        "optimizer_steps": int(step),
        "batches_per_epoch": int(nb),
        "loss_first_batch": float(losses[0]),
        "loss_first_epoch": float(np.mean(losses[:nb])),
        "loss_last_epoch": float(np.mean(losses[-nb:])),
        "wall_train_s": round(time.time() - t0, 2),
    }
    return ema, info


# ---------------------------------------------------------------------------
# init stage
# ---------------------------------------------------------------------------
def do_init(device, nw=20, demo_seed=1001, n_run=1000, n_keep=800):
    from piper_env import TRAIN_BOUNDS
    sets = get_fixed_sets()
    demos_path = os.path.join(DATA, "demos_base.npz")
    meta_path = os.path.join(DATA, "demos_base_meta.json")
    if not os.path.exists(demos_path):
        rng = np.random.default_rng(demo_seed)
        params = [sample_from_bounds(rng, TRAIN_BOUNDS) for _ in range(n_run)]
        eps, st = collect_demos(params, nw=nw)
        eps = eps[:n_keep]
        obs = np.concatenate([e["obs"] for e in eps], 0).astype(np.float32)
        act = np.concatenate([e["act"] for e in eps], 0).astype(np.float32)
        lens = np.array([len(e["obs"]) for e in eps], dtype=np.int32)
        prm = np.stack([e["params"] for e in eps], 0).astype(np.float32)
        np.savez_compressed(demos_path, obs=obs, act=act, lens=lens, params=prm)
        save_json(meta_path, {"demo_seed": demo_seed, "n_run": n_run, "n_keep": int(len(eps)),
                              "transitions": int(len(obs)), "avg_len": float(lens.mean()), **st})
    else:
        z = np.load(demos_path)
        obs, act = z["obs"], z["act"]
    z = np.load(demos_path)
    obs, act = z["obs"].astype(np.float32), z["act"].astype(np.float32)
    print("[init] base demos transitions", len(obs), flush=True)

    pi0_path = os.path.join(CKPT, "init_pi0.pt")
    old_path = os.path.join(CKPT, "old_bc_148.pt")
    if not os.path.exists(pi0_path):
        if os.path.exists(old_path):
            # fixed pi0 = previous round's delivered ckpt/bc.pt (P2_训练_148策略RL/ckpt/bc.pt)
            a, om, _ = load_actor(old_path, map_location="cpu")
            save_ckpt(pi0_path, a, meta={"method": "bc_prev_round_ckpt", "source": "P2_训练_148策略RL/ckpt/bc.pt",
                                         "note": "fixed initial checkpoint pi0 shared by all seeds and both groups",
                                         "prev_meta": json.loads(json.dumps(to_jsonable(om)))})
        else:
            actor, info = train_init_bc(obs, act, epochs=20, lr=1e-3, batch=512, seed=0, device=device)
            save_ckpt(pi0_path, actor, meta={"method": "bc_init_seed0", "n_demos": int(len(z["lens"])),
                                             "transitions": int(len(obs)), **info})
            save_json(os.path.join(LOGS, "init_bc_log.json"), info)
    actor, meta, _ = load_actor(pi0_path, map_location="cpu")
    weights = actor_to_numpy(actor)
    ev = eval_sets(weights, sets, ["E_mid", "E_hard", "E_ood", "C_cal"], nw=nw)
    print("[init] pi0 eval:", {k: round(ev[k]["success_rate"], 4) for k in ("E_mid", "E_hard", "E_ood", "C_cal")}, flush=True)
    # expert ceiling on eval sets for reference
    expert = {}
    for k in ["E_mid", "E_hard", "E_ood"]:
        succ = collect_expert_success_params(sets[k], nw=nw)
        expert[k] = {"n": len(succ), "success_rate": float(np.mean(succ))}
    # independent same-recipe BC retrain (seed 0) on our 149 demo pool, for seed-variance context
    fresh_path = os.path.join(CKPT, "fresh_retrain_seed0.pt")
    fresh_ev = None
    if os.path.exists(fresh_path):
        fa, _, _ = load_actor(fresh_path, map_location="cpu")
        fresh_ev = eval_sets(actor_to_numpy(fa), sets, ["E_mid", "E_hard", "E_ood"], nw=nw)
        print("[init] fresh_retrain_seed0 eval:", {k: round(fresh_ev[k]["success_rate"], 4) for k in ("E_mid", "E_hard", "E_ood")}, flush=True)
    old_ev = None
    if os.path.exists(old_path) and os.path.abspath(old_path) != os.path.abspath(pi0_path):
        oa, _, _ = load_actor(old_path, map_location="cpu")
        old_ev = eval_sets(actor_to_numpy(oa), sets, ["E_mid", "E_hard", "E_ood"], nw=nw)
    out = {"pi0_meta": meta, "pi0_eval": ev, "expert_ceiling": expert,
           "fresh_retrain_seed0_eval": fresh_ev, "old_bc_148_eval": old_ev,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    save_json(os.path.join(LOGS, "init_eval.json"), out)
    return out


# ---------------------------------------------------------------------------
# main experiment
# ---------------------------------------------------------------------------
def _new_seed_record():
    return {"U": {"rounds": {}}, "E": {"rounds": {}}}


def run_main(args, device):
    assert torch.cuda.is_available(), "CUDA required"
    sets = get_fixed_sets()
    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[main] gpu={gpu_name} seeds={args.seeds} rounds={args.rounds} n_new={args.n_new} "
          f"t_new={args.t_new} epochs={args.epochs} lr={args.lr} ema={args.ema_decay} nw={args.nw}", flush=True)

    # ---- init assets ----
    init_eval_path = os.path.join(LOGS, "init_eval.json")
    if not os.path.exists(init_eval_path) or not os.path.exists(os.path.join(CKPT, "init_pi0.pt")):
        do_init(device, nw=args.nw)
    with open(init_eval_path, encoding="utf-8") as f:
        init_eval = json.load(f)
    pi0_actor, pi0_meta, _ = load_actor(os.path.join(CKPT, "init_pi0.pt"), map_location="cpu")
    pi0_meta = json.loads(json.dumps(to_jsonable(pi0_meta)))
    pi0_weights = actor_to_numpy(pi0_actor)
    z = np.load(os.path.join(DATA, "demos_base.npz"))
    base_obs, base_act = z["obs"].astype(np.float32), z["act"].astype(np.float32)
    print(f"[main] base pool transitions={len(base_obs)}  pi0 E_mid={init_eval['pi0_eval']['E_mid']['success_rate']:.4f} "
          f"E_hard={init_eval['pi0_eval']['E_hard']['success_rate']:.4f} E_ood={init_eval['pi0_eval']['E_ood']['success_rate']:.4f}", flush=True)

    out_path = os.path.join(LOGS, args.out_name if args.out_name else "dagger_evo_results.json")
    if os.path.exists(out_path) and not args.fresh:
        with open(out_path, encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {}
    results.setdefault("meta", {})
    results["meta"].update({
        "experiment": "E1 low-variance self-evolution: fixed pi0 + incremental EMA fine-tuning + paired seeds; U=uniform expert data on P_task, E=failure-map targeted expert data on P_task (reset-DAgger)",
        "server": "10.19.138.149", "hostname": "user-MD72-HB3-00",
        "gpu": gpu_name, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "mujoco": __import__("mujoco").__version__, "numpy": np.__version__,
        "python": sys.version.split()[0],
        "pi0": {"path": "ckpt/init_pi0.pt",
                "recipe": "previous round delivered BC checkpoint (P2_训练_148策略RL/ckpt/bc.pt): BC seed=0, 800 expert demos from D(0) train distribution, 20 epochs, lr 1e-3 cosine, batch 512, MSE(first 5 action dims)",
                "meta": pi0_meta},
        "pi0_eval": init_eval["pi0_eval"],
        "expert_ceiling": init_eval["expert_ceiling"],
        "fresh_retrain_seed0_eval": init_eval.get("fresh_retrain_seed0_eval"),
        "old_bc_148_eval": init_eval.get("old_bc_148_eval"),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    results["config"] = {
        "distribution_family": {"D0_train": D0, "D1_P_task_hard": D1, "D_ood_extrap": D_OOD,
                                "definition": "bounds linearly interpolated D(s) = D0 + s*(D1-D0); P_task = D(1.0)"},
        "test_sets": {"E_mid": {"n": 300, "seed": SEED_E_MID, "d": 0.5},
                      "E_hard": {"n": 500, "seed": SEED_E_HARD, "d": 1.0},
                      "E_ood": {"n": 300, "seed": SEED_E_OOD, "dist": "D_ood_extrap"},
                      "map_pool": {"n": 450, "seed": SEED_MAP_POOL, "d": 1.0},
                      "diff_curve": {"levels": DIFF_LEVELS, "n_per_level": 100, "seeds": [61000 + int(round(s * 100)) for s in DIFF_LEVELS]},
                      "robustness": {"n_base": 120, "seed": SEED_ROB, "base_d": 0.4,
                                     "pos_bias_cm": [0, 1, 2, 3], "yaw_bias_deg": [0, 10, 20, 30]}},
        "protocol": {
            "rounds": args.rounds, "seeds": list(args.seeds),
            "n_new_conditions_per_round": args.n_new, "t_new_transitions_per_round": args.t_new,
            "finetune_epochs": args.epochs, "lr": args.lr, "batch": args.batch, "optimizer": "Adam",
            "ema_decay": args.ema_decay, "ema_bias_correction": True, "eval_weights": "EMA",
            "optimizer_steps_per_round": None,
            "U_sampler": "uniform initial conditions over P_task = D(1.0); 215 sampled (200+15 buffer), expert controller rolled out, first 200 successful expert trajectories kept",
            "E_sampler": "70% failure-targeted within P_task (50% Gaussian-perturbed failure points from previous-round policy failure map sigma_xy=2cm, 35% uniform in high-failure 4x4 (bx,by) cells with yaw/ty/gap biased to high-failure bins, 15% high-difficulty region d>=0.58) + 30% uniform from P_task (shared common random numbers with U); 215 sampled, expert controller rolled out, first 200 successful expert trajectories kept",
            "data_generation": "both groups: expert script controller (the same stateful demonstrator that generated the base pool) is rolled out from the sampled initial conditions; the resulting N=200 successful expert trajectories are added (exactly t_new=8000 transitions subsampled with shared RNG) to the cumulative pool",
            "visited_state_dagger_note": "policy-visited-state DAgger labeling was tested in calibration (expert oracle state machine and kNN expert-bank labels) and consistently destroyed the brittle fixed pi0 when fine-tuned incrementally (see report + logs diag*.json); the main protocol therefore uses failure-targeted expert trajectories at failing initial conditions (reset-DAgger), which preserves the demonstrator's timing convention",
            "paired_design": "seed s shares: same fixed pi0 weights; same uniform condition stream (E's 30% uniform = prefix of U's uniform stream); same transition subsample RNG; same torch minibatch shuffle seed per round",
            "data_pool": "D0 (800 base expert demos, 43,606 transitions) + cumulative new expert trajectories; each round adds exactly t_new=8000 transitions and 200 trajectories for both groups",
        },
    }

    # round-0 failure map (shared by all seeds for E round 1)
    r0_map_path = os.path.join(LOGS, "round0_failure_map.json")
    if os.path.exists(r0_map_path):
        with open(r0_map_path, encoding="utf-8") as f:
            r0_map = json.load(f)
    else:
        w0 = pi0_weights
        r_map = eval_weights(w0, sets["map_pool"], nw=args.nw)
        fail_flags = [1 - s for s in r_map["succ"]]
        map_info = build_failure_map(fail_flags, sets["map_pool"])
        r0_map = {"map_info": map_info, "fail_flags": fail_flags}
        save_json(r0_map_path, r0_map)
        print(f"[main] round0 map: pi0 success on map_pool = {1 - map_info['n_fail'] / map_info['n']:.4f}", flush=True)
    results["round0_failure_map"] = r0_map["map_info"]

    eval_keys = ["E_mid", "E_hard", "E_ood"]
    diff_keys = ["diff_%.2f" % s for s in DIFF_LEVELS]
    results.setdefault("seeds", {})

    map_cache = {s: {"0": {"fail_flags": r0_map["fail_flags"], "map_info": r0_map["map_info"]}} for s in args.seeds}

    for s in args.seeds:
        s_key = str(s)
        if s_key not in results["seeds"]:
            results["seeds"][s_key] = _new_seed_record()
        for grp in ("U", "E"):
            rec = results["seeds"][s_key][grp]["rounds"]
            start_round = 1
            if not args.fresh:
                for rk in sorted(rec.keys(), key=lambda x: int(x)):
                    pass
                done_rounds = [int(x) for x in rec.keys() if "error" not in rec[x]]
                if done_rounds:
                    start_round = max(done_rounds) + 1
            if start_round > args.rounds:
                print(f"[main] seed {s} {grp} already complete, skipping", flush=True)
                continue
            # partial (seed, group) is restarted from round 1 to keep the data pool consistent
            if start_round > 1:
                rec.clear()
                start_round = 1
            cur_actor = copy.deepcopy(pi0_actor).to("cpu")
            pool_obs, pool_act = [], []
            for r in range(1, args.rounds + 1):
                t_r = time.time()
                cur_weights = actor_to_numpy(cur_actor)
                rng_u = np.random.default_rng(100000 + s * 100 + r)
                uniform_u = [list(sample_from_bounds(rng_u, TASK_BOUNDS)) for _ in range(args.n_new + 15)]
                rrec = {}
                n_extra = 15   # buffer so that exactly n_new successful expert trajectories can be kept
                if grp == "U":
                    conds = uniform_u
                    rrec_scheme = "uniform P_task (215 sampled initial conditions = 200 + 15 buffer; first 200 successful expert trajectories kept)"
                    targeted_part = None
                else:
                    n_target = int(round(0.7 * (args.n_new + n_extra)))
                    n_unif = (args.n_new + n_extra) - n_target
                    if r == 1:
                        prev = map_cache[s]["0"]
                    else:
                        prev = map_cache[s][str(r - 1)]
                    rng_t = np.random.default_rng(200000 + s * 100 + r)
                    targeted = sample_targeted(rng_t, sets["map_pool"], prev["fail_flags"], prev["map_info"], n_target, TASK_BOUNDS)
                    conds = uniform_u[:n_unif] + targeted
                    targeted_part = conds[n_unif:]
                    rrec_scheme = "70% failure-targeted within P_task (50% Gaussian-perturbed failure points sigma_xy=2cm, 35% uniform in high-failure 4x4 (bx,by) cells with yaw/ty/gap biased to high-failure bins, 15% high-difficulty d>=0.58) + 30% uniform P_task (shared common random numbers with U); 215 sampled initial conditions, first 200 successful expert trajectories kept"
                # --- how hard is this round's batch for the current policy? ---
                t_pb = time.time()
                pb = eval_weights(cur_weights, conds, nw=args.nw)
                pol_batch_sr = pb["success_rate"]
                # --- collect expert trajectories from the scripted expert controller ---
                obs_new, act_new, dg_stats = collect_expert_trajs(conds, args.nw, args.n_new, 300000 + s * 100 + r, args.t_new)
                dg_stats["wall_total_s"] = round(time.time() - t_pb, 2)
                dg_stats["policy_success_on_sampled_batch"] = pol_batch_sr
                rrec["sampling"] = {"scheme": rrec_scheme,
                                    "stats": sampling_stats(conds),
                                    "targeted_part_stats": sampling_stats(targeted_part) if targeted_part else None,
                                    "kept_stats": sampling_stats([conds[i] for i in dg_stats["kept_cond_indices"]]),
                                    "conds": [[round(float(x), 4) for x in c] for c in conds] if args.store_conds else None}
                if grp == "E":
                    rrec["failure_map_used"] = {
                        "source_round": 0 if r == 1 else r - 1,
                        "policy_success_on_map_pool": prev["map_info"]["overall_success_rate"],
                        "n_fail_on_map_pool": prev["map_info"]["n_fail"],
                        "map_info": prev["map_info"],
                    }
                pool_obs.append(obs_new)
                pool_act.append(act_new)
                # --- incremental EMA fine-tuning ---
                new_actor, tr_info = finetune_ema(cur_actor, base_obs, base_act, pool_obs, pool_act,
                                                 seed=400000 + s * 100 + r, epochs=args.epochs, lr=args.lr,
                                                 batch=args.batch, ema_decay=args.ema_decay, device=device)
                cur_actor = new_actor
                new_weights = actor_to_numpy(cur_actor)
                ckpt_path = os.path.join(CKPT, f"seed{s}_{grp}_r{r}.pt")
                save_ckpt(ckpt_path, cur_actor, meta={"seed": s, "group": grp, "round": r, "lr": args.lr,
                                                      "epochs": args.epochs, "ema_decay": args.ema_decay,
                                                      "n_pool_transitions": tr_info["n_pool_transitions"]})
                rrec["data_collection"] = dg_stats
                rrec["train"] = tr_info
                rrec["budget"] = {
                    "n_new_conditions_requested": args.n_new,
                    "n_expert_trajectories_kept": dg_stats["n_expert_trajectories_kept"],
                    "n_transitions_collected": dg_stats["n_transitions_collected"],
                    "n_transitions_kept": dg_stats["n_transitions_kept"],
                    "n_pool_transitions": tr_info["n_pool_transitions"],
                    "optimizer_steps": tr_info["optimizer_steps"],
                    "batches_per_epoch": tr_info["batches_per_epoch"],
                }
                # --- evaluation ---
                t_ev = time.time()
                ev = eval_sets(new_weights, sets, eval_keys, nw=args.nw)
                rrec["eval"] = ev
                if grp == "E" or r == args.rounds:
                    ev_d = eval_sets(new_weights, sets, diff_keys, nw=args.nw)
                    rrec["eval_diff_curve"] = ev_d
                rrec["eval_wall_s"] = round(time.time() - t_ev, 2)
                # --- failure map for E next round (also final map success record) ---
                if grp == "E":
                    r_map = eval_weights(new_weights, sets["map_pool"], nw=args.nw)
                    ff = [1 - x for x in r_map["succ"]]
                    mi = build_failure_map(ff, sets["map_pool"])
                    map_cache[s][str(r)] = {"fail_flags": ff, "map_info": mi}
                    rrec["post_round_failure_map"] = {"policy_success_on_map_pool": mi["overall_success_rate"],
                                                      "n_fail_on_map_pool": mi["n_fail"]}
                rrec["round_wall_s"] = round(time.time() - t_r, 2)
                rrec["cum_wall_s"] = round(time.time() - t_start, 2)
                rec[str(r)] = rrec
                print(f"[main] seed {s} {grp} r{r}: batch_policy_sr {dg_stats['policy_success_on_sampled_batch']:.3f} exp_succ {dg_stats['expert_success_rate']:.3f} "
                      f"kept_traj {dg_stats['n_expert_trajectories_kept']} kept {dg_stats['n_transitions_kept']} pool {tr_info['n_pool_transitions']} steps {tr_info['optimizer_steps']} "
                      f"| E_mid {ev['E_mid']['success_rate']:.4f} E_hard {ev['E_hard']['success_rate']:.4f} E_ood {ev['E_ood']['success_rate']:.4f} "
                      f"| map_succ {(rrec.get('post_round_failure_map') or {}).get('policy_success_on_map_pool', float('nan')):.3f} "
                      f"| {rrec['round_wall_s']:.1f}s (cum {rrec['cum_wall_s']:.0f}s)", flush=True)
                save_json(out_path, results)
    results["meta"]["peak_cuda_mem_allocated_mb"] = float(torch.cuda.max_memory_allocated() / 1024 ** 2)
    results["meta"]["wall_s_total"] = round(time.time() - t_start, 1)
    save_json(out_path, results)
    print(f"[main] finished all runs, wall {results['meta']['wall_s_total']}s; now robustness + summary", flush=True)

    run_robustness(results, args, device, sets, out_path)
    compute_summary(results)
    save_json(out_path, results)
    return results


def run_robustness(results, args, device, sets, out_path):
    """Evaluate pi0 + final U/E policies of each seed on L0-L3 pos/yaw bias scenarios."""
    rob_keys = [f"rob_pos_L{i}" for i in range(4)] + [f"rob_yaw_L{i}" for i in range(4)]
    rob = results.get("robustness", {})
    pi0_actor, _, _ = load_actor(os.path.join(CKPT, "init_pi0.pt"), map_location="cpu")
    pol_list = [("pi0", actor_to_numpy(pi0_actor))]
    for s in args.seeds:
        for grp in ("U", "E"):
            p = os.path.join(CKPT, f"seed{s}_{grp}_r{args.rounds}.pt")
            if os.path.exists(p):
                a, _, _ = load_actor(p, map_location="cpu")
                pol_list.append((f"s{s}_{grp}", actor_to_numpy(a)))
    for name, w in pol_list:
        if name in rob and len(rob[name]) == len(rob_keys):
            continue
        ev = eval_sets(w, sets, rob_keys, nw=args.nw)
        rob[name] = {k: {"success_rate": ev[k]["success_rate"], "n_fail": ev[k]["n_fail"], "n": ev[k]["n"]} for k in rob_keys}
        print(f"[rob] {name}: pos L0-L3 {[round(ev[f'rob_pos_L{i}']['success_rate'], 3) for i in range(4)]} "
              f"yaw L0-L3 {[round(ev[f'rob_yaw_L{i}']['success_rate'], 3) for i in range(4)]}", flush=True)
        results["robustness"] = rob
        save_json(out_path, results)


def compute_summary(results):
    """Aggregate mean/std across seeds, paired t-test / Wilcoxon (E vs U), relative to pi0."""
    from scipy import stats
    seeds = results["config"]["protocol"]["seeds"]
    rounds = results["config"]["protocol"]["rounds"]
    keys = ["E_mid", "E_hard", "E_ood"]
    summ = {"rounds": {}}
    pi0 = {k: results["meta"]["pi0_eval"][k]["success_rate"] for k in keys}

    def get_sr(s, grp, r, k):
        return results["seeds"][str(s)][grp]["rounds"][str(r)]["eval"][k]["success_rate"]

    def agg(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "std_sample": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                "per_seed": [float(v) for v in vals]}

    for r in range(1, rounds + 1):
        rr = {}
        for grp in ("U", "E"):
            g = {}
            for k in keys:
                vals = [get_sr(s, grp, r, k) for s in seeds]
                g[k] = agg(vals)
                g[k]["delta_vs_pi0"] = float(g[k]["mean"] - pi0[k])
            rr[grp] = g
        paired = {}
        for k in keys:
            u = np.array([get_sr(s, "U", r, k) for s in seeds])
            e = np.array([get_sr(s, "E", r, k) for s in seeds])
            d = e - u
            rec = {"E_minus_U_mean": float(d.mean()), "E_minus_U_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                   "per_seed_diff": [float(x) for x in d]}
            if np.all(d == 0):
                rec["ttest_p"] = 1.0
                rec["wilcoxon_p"] = 1.0
                rec["note"] = "all paired differences are exactly zero"
            else:
                try:
                    rec["ttest_p"] = float(stats.ttest_rel(e, u).pvalue)
                except Exception as ex:
                    rec["ttest_p"] = None
                try:
                    rec["wilcoxon_p"] = float(stats.wilcoxon(e, u, zero_method="wilcox").pvalue)
                except Exception as ex:
                    rec["wilcoxon_p"] = None
            if len(d) > 1 and d.std(ddof=1) > 1e-12:
                rec["cohens_dz"] = float(d.mean() / d.std(ddof=1))
            paired[k] = rec
        rr["paired_E_vs_U"] = paired
        summ["rounds"][str(r)] = rr
    summ["pi0_success_rates"] = pi0
    # degradation check on E_mid relative to pi0
    results["summary"] = summ
    return summ


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "pilot", "main", "eval", "summary"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-new", type=int, default=200)
    ap.add_argument("--t-new", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ema-decay", type=float, default=0.9)
    ap.add_argument("--nw", type=int, default=20)
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--store-conds", action="store_true")
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch {torch.__version__} cuda_available {torch.cuda.is_available()} "
          f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} device {device}", flush=True)

    if args.cmd == "init":
        out = do_init(device, nw=args.nw)
        print(json.dumps(to_jsonable(out), indent=1)[:4000])
    elif args.cmd == "main":
        run_main(args, device)
    elif args.cmd == "pilot":
        args.out_name = args.out_name or "pilot_results.json"
        run_main(args, device)
    elif args.cmd == "summary":
        p = os.path.join(LOGS, args.out_name or "dagger_evo_results.json")
        with open(p, encoding="utf-8") as f:
            res = json.load(f)
        s = compute_summary(res)
        save_json(p, res)
        print(json.dumps(s, indent=1))
    elif args.cmd == "eval":
        sets = get_fixed_sets()
        a, meta, _ = load_actor(args.ckpt, map_location="cpu")
        ev = eval_sets(actor_to_numpy(a), sets, ["E_mid", "E_hard", "E_ood"], nw=args.nw)
        print(json.dumps({k: {"success_rate": ev[k]["success_rate"], "n_fail": ev[k]["n_fail"]} for k in ("E_mid", "E_hard", "E_ood")}, indent=1))


if __name__ == "__main__":
    main()
