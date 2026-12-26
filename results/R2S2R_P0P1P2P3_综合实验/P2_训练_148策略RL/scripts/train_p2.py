# -*- coding: utf-8 -*-
"""P2 training driver: BC / PPO / BC+PPO / failure-targeted self-evolution on RTX 5090 (GPU2)."""
import os, sys, json, time, math, argparse, pickle
import numpy as np
import torch
import torch.nn as nn
import multiprocessing as mp

REMOTE_DIR = "/tmp/r2s2r_t1_148"
if REMOTE_DIR not in sys.path:
    sys.path.insert(0, REMOTE_DIR)

from piper_env import (PiperVecEnv, sample_params, MAX_STEPS, STEP_POS, GRIP_MAX, SUBSTEPS,
                       TRAIN_BLOCK_X, TRAIN_BLOCK_Y, TRAIN_BASKET_X, TRAIN_BASKET_Y, TRAIN_YAW_DEG,
                       HARD_BLOCK_X, HARD_BLOCK_Y, HARD_BASKET_X, HARD_BASKET_Y, HARD_YAW_DEG,
                       STRESS_BLOCK_X, STRESS_BLOCK_Y, STRESS_BASKET_X, STRESS_BASKET_Y, STRESS_YAW_DEG)
from nets import (Actor, Critic, actor_to_numpy, numpy_actor_det, save_ckpt, load_actor, norm_obs_np, ACT_DIM)

DATA = f"{REMOTE_DIR}/data"
LOGS = f"{REMOTE_DIR}/logs"
CKPT = f"{REMOTE_DIR}/ckpt"
for _d in (DATA, LOGS, CKPT):
    os.makedirs(_d, exist_ok=True)

TEST_TRAIN_SEED, TEST_TRAIN_N = 20241226, 100
HARD_POOL_SEED, HARD_POOL_N = 777, 500
HARD_HELD_SEED, HARD_HELD_N = 888, 300
STRESS_POOL_SEED, STRESS_POOL_N = 777, 600
STRESS_HELD_SEED, STRESS_HELD_N = 888, 300
DIST_CFG = {
    "hard": {"bx": HARD_BLOCK_X, "by": HARD_BLOCK_Y, "yaw": HARD_YAW_DEG, "tx": HARD_BASKET_X, "ty": HARD_BASKET_Y,
             "pool_n": HARD_POOL_N, "held_n": HARD_HELD_N},
    "stress": {"bx": STRESS_BLOCK_X, "by": STRESS_BLOCK_Y, "yaw": STRESS_YAW_DEG, "tx": STRESS_BASKET_X, "ty": STRESS_BASKET_Y,
               "pool_n": STRESS_POOL_N, "held_n": STRESS_HELD_N},
}

_POOL = None


def get_pool(n=32):
    global _POOL
    if _POOL is None:
        _POOL = mp.get_context("fork").Pool(n)
    return _POOL


def make_param_set(seed, n, dist):
    rng = np.random.default_rng(seed)
    return [sample_params(rng, dist) for _ in range(n)]


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    return x


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=1, ensure_ascii=False)


# =========================== demo collection ===========================
def collect_demos(param_list, workers=32, keep_max=None, verbose=True):
    """Run expert on param_list; returns list of successful episodes (may exceed keep_max slightly)."""
    from workers import demo_worker
    pool = get_pool(workers)
    chunks = [[] for _ in range(workers)]
    for i, p in enumerate(param_list):
        chunks[i % workers].append(p)
    t0 = time.time()
    res = pool.map(demo_worker, [(i, c) for i, c in enumerate(chunks) if len(c) > 0])
    episodes = []
    n_run = n_succ = 0
    for eps, nr, ns in res:
        episodes.extend(eps)
        n_run += nr
        n_succ += ns
    if verbose:
        print(f"[demos] ran {n_run} expert episodes, success {n_succ} ({n_succ/max(1,n_run):.3f}), wall {time.time()-t0:.1f}s")
    return episodes, {"n_run": n_run, "n_succ": n_succ, "success_rate": n_succ / max(1, n_run), "wall_s": time.time() - t0}


def episodes_to_arrays(episodes, max_n=None):
    if max_n is not None:
        episodes = episodes[:max_n]
    obs = np.concatenate([e["obs"] for e in episodes], axis=0).astype(np.float32)
    act = np.concatenate([e["act"] for e in episodes], axis=0).astype(np.float32)
    lens = np.array([len(e["obs"]) for e in episodes], dtype=np.int32)
    params = np.stack([e["params"] for e in episodes], axis=0).astype(np.float32)
    return obs, act, lens, params


def save_demos(path, episodes):
    obs, act, lens, params = episodes_to_arrays(episodes)
    np.savez_compressed(path, obs=obs, act=act, lens=lens, params=params)
    return obs.shape[0]


def load_demos(path):
    z = np.load(path)
    return z["obs"], z["act"], z["lens"], z["params"]


# =========================== evaluation ===========================
def evaluate_weights(weights, params, workers=32):
    from workers import eval_worker
    pool = get_pool(workers)
    chunks = [params[i::workers] for i in range(workers)]
    args = [(i, c, weights, MAX_STEPS) for i, c in enumerate(chunks) if len(c) > 0]
    res = pool.map(eval_worker, args)
    flat = [x for sub in res for x in sub]
    succ = [bool(x[0]) for x in flat]
    fails = [list(map(float, params[i])) for i in range(len(params)) if not succ[i]]
    return {
        "n": len(params),
        "success_rate": float(sum(succ) / max(1, len(params))),
        "avg_steps": float(np.mean([x[1] for x in flat])) if flat else 0.0,
        "fails": fails,
        "fail_blk_xy": [[round(x[3], 3), round(x[4], 3)] for x in flat if not x[0]][:50],
        "fail_final_blk_z": [round(x[2], 3) for x in flat if not x[0]][:50],
    }


def evaluate_actor(actor, params, workers=32):
    return evaluate_weights(actor_to_numpy(actor), params, workers)


def eval_train_and_hard(actor, workers=32, hard_n=HARD_HELD_N, include_stress=True):
    tr = make_param_set(TEST_TRAIN_SEED, TEST_TRAIN_N, "train")
    hd = make_param_set(HARD_HELD_SEED, hard_n, "hard")
    r_tr = evaluate_actor(actor, tr, workers)
    r_hd = evaluate_actor(actor, hd, workers)
    out = {"train_100": {k: v for k, v in r_tr.items() if k != "fails"},
           "hard_held": {k: v for k, v in r_hd.items() if k != "fails"},
           "train_fails": r_tr["fails"], "hard_fails": r_hd["fails"]}
    if include_stress and hard_n == HARD_HELD_N:
        st = make_param_set(STRESS_HELD_SEED, STRESS_HELD_N, "stress")
        r_st = evaluate_actor(actor, st, workers)
        out["stress_held"] = {k: v for k, v in r_st.items() if k != "fails"}
    return out


# =========================== BC ===========================
def train_bc_from_arrays(obs, act, epochs=20, batch=512, lr=1e-3, seed=0, device="cuda",
                         log_prefix="[bc]", val_frac=0.05, eval_fn=None, eval_epochs=(1, 3, 5, 10, 15, 20)):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N = len(obs)
    idx = np.random.permutation(N)
    n_val = max(1, int(N * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    obs_t = torch.from_numpy(obs).to(device)
    act_t = torch.from_numpy(act).to(device)
    actor = Actor().to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    log = {"epochs": [], "n_samples": int(N), "n_train": int(len(tr_idx)), "n_val": int(n_val),
           "dataset_transitions": int(N), "eval": {}}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        actor.train()
        perm = torch.from_numpy(np.random.permutation(tr_idx)).to(device)
        tot = 0.0
        nb = 0
        for s in range(0, len(perm), batch):
            bidx = perm[s:s + batch]
            mu, _ = actor(obs_t[bidx])
            loss = ((mu[:, :5] - act_t[bidx][:, :5]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        actor.eval()
        with torch.no_grad():
            muv, _ = actor(obs_t[torch.from_numpy(val_idx).to(device)])
            vloss = float(((muv[:, :5] - act_t[torch.from_numpy(val_idx).to(device)][:, :5]) ** 2).mean().item())
        rec = {"epoch": ep, "train_mse": tot / max(1, nb), "val_mse": vloss,
               "transitions_seen": int(ep * len(tr_idx))}
        log["epochs"].append(rec)
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"{log_prefix} ep {ep:2d} train_mse {rec['train_mse']:.4f} val_mse {vloss:.4f} t={time.time()-t0:.1f}s")
        if eval_fn is not None and ep in eval_epochs:
            ev = eval_fn(actor)
            rec["eval_train"] = ev["train_100"]["success_rate"]
            rec["eval_hard"] = ev["hard_held"]["success_rate"]
            log["eval"][str(ep)] = {"transitions_seen": rec["transitions_seen"], **ev}
            print(f"{log_prefix} ep {ep:2d} EVAL train {rec['eval_train']:.3f} hard {rec['eval_hard']:.3f} t={time.time()-t0:.1f}s")
    log["wall_s"] = time.time() - t0
    # residual std -> log_std init for PPO
    actor.eval()
    with torch.no_grad():
        mu_all, _ = actor(obs_t)
        resid = (act_t[:, :5] - mu_all[:, :5]).cpu().numpy()
        std5 = resid.std(axis=0)
    return actor, log, std5


# =========================== PPO ===========================
def ppo_train(actor=None, iters=40, n_envs=16, T=128, seed=0, device="cuda",
              lr=3e-4, gamma=0.995, lam=0.95, clip=0.2, ppo_epochs=4, minibatch=256,
              ent_coef=0.005, vf_coef=0.5, log_prefix="[ppo]", eval_fn=None, eval_iters=(0, 5, 10, 15, 20, 25, 30, 35, 40),
              ckpt_best=None, ckpt_last=None, log_std_init=-0.5, lr_schedule=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 12345)
    env = PiperVecEnv(n_envs)
    if actor is None:
        actor = Actor(log_std_init=log_std_init).to(device)
    else:
        actor = actor.to(device)
        if log_std_init is not None:
            with torch.no_grad():
                actor.log_std.fill_(float(log_std_init))
    critic = Critic().to(device)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr, eps=1e-5)
    if lr_schedule:
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.2, total_iters=iters)
    else:
        sched = None
    total_steps = iters * n_envs * T
    log = {"config": {"iters": iters, "n_envs": n_envs, "T": T, "total_env_steps": total_steps,
                      "lr": lr, "gamma": gamma, "lam": lam, "clip": clip, "ppo_epochs": ppo_epochs,
                      "minibatch": minibatch, "ent_coef": ent_coef, "vf_coef": vf_coef,
                      "log_std_init": log_std_init, "seed": seed},
           "iters": [], "eval": {}, "total_env_steps": total_steps}

    def reset_i(i):
        p = sample_params(rng, "train")
        return env.reset(i, *p)

    obs = np.stack([reset_i(i) for i in range(n_envs)], axis=0)
    ep_ret = np.zeros(n_envs, dtype=np.float64)
    ep_len = np.zeros(n_envs, dtype=np.int32)
    ep_succ = 0
    ep_done = 0
    succ_hist = []
    len_hist = []
    ret_hist = []
    t_start = time.time()
    max_mem_mb = 0.0

    def run_eval(it):
        if eval_fn is None:
            return
        actor.eval()
        ev = eval_fn(actor)
        log["eval"][str(it)] = {"env_steps": it * n_envs * T, **ev}
        print(f"{log_prefix} iter {it:2d} ({it*n_envs*T} steps) EVAL train {ev['train_100']['success_rate']:.3f} "
              f"hard {ev['hard_held']['success_rate']:.3f} stress {ev.get('stress_held', {}).get('success_rate', float('nan')):.3f} t={time.time()-t_start:.1f}s")

    if eval_fn is not None and 0 in eval_iters:
        run_eval(0)
    best_eval = -1.0
    if ckpt_best is not None and 0 in eval_iters and eval_fn is not None:
        best_eval = log["eval"]["0"]["train_100"]["success_rate"]
        save_ckpt(ckpt_best, actor, critic, meta={"iter": 0, "eval_train": best_eval})

    for it in range(1, iters + 1):
        t_it = time.time()
        actor.eval()
        critic.eval()
        obs_buf = np.zeros((T, n_envs, 27), dtype=np.float32)
        act_buf = np.zeros((T, n_envs, ACT_DIM), dtype=np.float32)
        logp_buf = np.zeros((T, n_envs), dtype=np.float32)
        rew_buf = np.zeros((T, n_envs), dtype=np.float32)
        done_buf = np.zeros((T, n_envs), dtype=np.float32)
        val_buf = np.zeros((T, n_envs), dtype=np.float32)
        nextv_buf = np.zeros((T, n_envs), dtype=np.float32)
        succ_buf = np.zeros((T, n_envs), dtype=np.float32)
        n_succ_it = 0
        t_roll = time.time()
        for t in range(T):
            obs_buf[t] = obs
            with torch.no_grad():
                o_t = torch.from_numpy(norm_obs_np(obs)).to(device)
                mu, log_std = actor(o_t)
                v = critic(o_t).cpu().numpy()
                val_buf[t] = v
                std = log_std.exp()
                u = mu + std * torch.randn_like(mu)
                logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                a_np = torch.clamp(u, -1.0, 1.0).cpu().numpy()
                act_buf[t] = u.cpu().numpy()
                logp_buf[t] = logp.cpu().numpy()
            for i in range(n_envs):
                o_i, r_i, d_i, info = env.step(i, a_np[i])
                rew_buf[t, i] = r_i
                ep_ret[i] += r_i
                ep_len[i] += 1
                if d_i:
                    done_buf[t, i] = 1.0
                    timeout = bool(info["timeout"])
                    # value of state after step (before reset) for timeout bootstrapping
                    if not timeout:
                        nextv_buf[t, i] = 0.0
                    else:
                        with torch.no_grad():
                            o_pre = o_i[None, :]
                            nextv_buf[t, i] = float(critic(torch.from_numpy(norm_obs_np(o_pre)).to(device)).item())
                    ep_done += 1
                    if info["success"]:
                        ep_succ += 1
                        n_succ_it += 1
                        succ_buf[t, i] = 1.0
                    succ_hist.append(1.0 if info["success"] else 0.0)
                    len_hist.append(int(ep_len[i]))
                    ret_hist.append(float(ep_ret[i]))
                    ep_ret[i] = 0.0
                    ep_len[i] = 0
                    o_i = reset_i(i)
                obs[i] = o_i
        t_roll = time.time() - t_roll

        # GAE
        adv = np.zeros((T, n_envs), dtype=np.float32)
        last_adv = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                with torch.no_grad():
                    next_v = critic(torch.from_numpy(norm_obs_np(obs)).to(device)).cpu().numpy()
            else:
                next_v = val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            nv = np.where(done_buf[t] > 0.5, nextv_buf[t], next_v)
            delta = rew_buf[t] + gamma * nv - val_buf[t]
            last_adv = delta + gamma * lam * nonterm * last_adv
            adv[t] = last_adv
        ret = adv + val_buf
        b_obs = torch.from_numpy(norm_obs_np(obs_buf.reshape(-1, 27))).to(device)
        b_act = torch.from_numpy(act_buf.reshape(-1, ACT_DIM)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
        b_ret = torch.from_numpy(ret.reshape(-1)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        N = b_obs.shape[0]

        actor.train()
        critic.train()
        t_upd = time.time()
        pl_sum = vl_sum = kl_sum = cf_sum = 0.0
        n_u = 0
        for epoch in range(ppo_epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, minibatch):
                bidx = perm[s:s + minibatch]
                mu, log_std = actor(b_obs[bidx])
                std = log_std.exp()
                dist2 = ((b_act[bidx] - mu) / std) ** 2
                new_logp = (-0.5 * dist2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                log_ratio = new_logp - b_logp[bidx]
                ratio = log_ratio.exp()
                mb_adv = b_adv[bidx]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1 - clip, 1 + clip)
                pi_loss = torch.max(pg1, pg2).mean()
                v_pred = critic(b_obs[bidx])
                v_loss = 0.5 * ((v_pred - b_ret[bidx]) ** 2).mean()
                ent = log_std.sum() + 0.5 * ACT_DIM * (1 + math.log(2 * math.pi))
                loss = pi_loss + vf_coef * v_loss - ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()
                    cf = ((ratio - 1).abs() > clip).float().mean().item()
                pl_sum += float(pi_loss.item()); vl_sum += float(v_loss.item()); kl_sum += kl; cf_sum += cf; n_u += 1
        if sched is not None:
            sched.step()
        t_upd = time.time() - t_upd
        mem = torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device == "cuda" else 0.0
        max_mem_mb = max(max_mem_mb, mem)
        rec = {
            "iter": it, "env_steps": it * n_envs * T,
            "rollout_success_rate": float(n_succ_it / max(1, n_envs)),
            "episodes_finished": int(n_succ_it),
            "recent_ep_return_mean": float(np.mean(ret_hist[-50:])) if ret_hist else None,
            "recent_ep_len_mean": float(np.mean(len_hist[-50:])) if len_hist else None,
            "recent_success_rate_last50": float(np.mean(succ_hist[-50:])) if succ_hist else None,
            "policy_loss": pl_sum / max(1, n_u), "value_loss": vl_sum / max(1, n_u),
            "approx_kl": kl_sum / max(1, n_u), "clip_frac": cf_sum / max(1, n_u),
            "entropy": float((actor.log_std.sum() + 0.5 * ACT_DIM * (1 + math.log(2 * math.pi))).item()),
            "log_std_mean": float(actor.log_std.mean().item()),
            "rollout_wall_s": t_roll, "update_wall_s": t_upd, "iter_wall_s": time.time() - t_it,
            "peak_cuda_mem_mb": mem,
        }
        log["iters"].append(rec)
        if it % 5 == 0 or it == 1 or it == iters:
            print(f"{log_prefix} iter {it:2d}/{iters} steps {rec['env_steps']:6d} roll_succ {rec['rollout_success_rate']:.3f} "
                  f"last50_succ {rec['recent_success_rate_last50'] if rec['recent_success_rate_last50'] is not None else float('nan'):.3f} "
                  f"ret50 {rec['recent_ep_return_mean'] if rec['recent_ep_return_mean'] is not None else float('nan'):.2f} "
                  f"pi {rec['policy_loss']:.3f} v {rec['value_loss']:.3f} kl {rec['approx_kl']:.4f} "
                  f"roll {t_roll:.1f}s upd {t_upd:.2f}s mem {mem:.0f}MB")
        if eval_fn is not None and it in eval_iters:
            run_eval(it)
            sr = log["eval"][str(it)]["train_100"]["success_rate"]
            if ckpt_best is not None and sr >= best_eval:
                best_eval = sr
                save_ckpt(ckpt_best, actor, critic, meta={"iter": it, "eval_train": sr})
    actor.eval()
    critic.eval()
    log["wall_s"] = time.time() - t_start
    log["peak_cuda_mem_mb"] = max_mem_mb
    log["best_eval_train_in_loop"] = best_eval
    log["_actor"] = None
    if ckpt_last is not None:
        save_ckpt(ckpt_last, actor, critic, meta={"iter": iters})
    return actor, critic, log


# =========================== self-evolution A/B ===========================
def gen_params_uniform(rng, n, dist="hard"):
    return [sample_params(rng, dist) for _ in range(n)]


def gen_params_failure_targeted(rng, fail_params, n, sigma=0.02, dist="hard"):
    cfg = DIST_CFG[dist]
    if len(fail_params) == 0:
        return [sample_params(rng, dist) for _ in range(n)]
    out = []
    for k in range(n):
        f = fail_params[rng.integers(len(fail_params))]
        if rng.random() < 0.25:
            bx, by = f[0], f[1]
        else:
            bx = float(np.clip(f[0] + rng.normal(0, sigma), cfg["bx"][0], cfg["bx"][1]))
            by = float(np.clip(f[1] + rng.normal(0, sigma), cfg["by"][0], cfg["by"][1]))
        yaw = float(rng.uniform(*cfg["yaw"]))
        ty = float(rng.uniform(*cfg["ty"]))
        lo = max(cfg["tx"][0], bx + 0.205)
        hi = max(cfg["tx"][1], lo + 1e-6)
        tx = float(rng.uniform(lo, hi))
        out.append((bx, by, yaw, tx, ty))
    return out


def collect_n_successes(params_pool, n_need, workers=32, max_rounds=4):
    """Run expert on params_pool in order, keep successes until n_need."""
    eps_all, stats = collect_demos(params_pool, workers=workers)
    out = eps_all[:n_need]
    return out, {"attempted": stats["n_run"], "expert_succ": stats["n_succ"], "kept": len(out)}


def run_evolve(workers=32, seeds=(0, 1, 2), rounds=2, n_base_demos=800, bc_epochs=20, sigma=0.02, dist="hard"):
    cfg = DIST_CFG[dist]
    base_obs, base_act, base_lens, base_params = load_demos(f"{DATA}/demos_base.npz")
    base_episodes = []
    off = 0
    for L in base_lens:
        base_episodes.append({"obs": base_obs[off:off + L], "act": base_act[off:off + L]})
        off += L
    n_base = len(base_episodes)
    pool_params = make_param_set(STRESS_POOL_SEED if dist == "stress" else HARD_POOL_SEED, cfg["pool_n"], dist)
    held_params = make_param_set(STRESS_HELD_SEED if dist == "stress" else HARD_HELD_SEED, cfg["held_n"], dist)
    n_new1 = None

    def concat_eps(eps):
        obs = np.concatenate([e["obs"] for e in eps], axis=0).astype(np.float32)
        act = np.concatenate([e["act"] for e in eps], axis=0).astype(np.float32)
        return obs, act

    def bc_train_eval(eps, seed):
        obs, act = concat_eps(eps)
        actor, log, _ = train_bc_from_arrays(obs, act, epochs=bc_epochs, seed=seed, log_prefix=f"[bc-evo s{seed}]")
        ev_held = evaluate_actor(actor, held_params, workers)
        ev_pool = evaluate_actor(actor, pool_params, workers)
        return actor, {"n_demos": len(eps), "n_transitions": int(len(obs)), "held_sr": ev_held["success_rate"],
                       "held_fails": len(ev_held["fails"]), "pool_sr": ev_pool["success_rate"],
                       "pool_fails": ev_pool["fails"], "bc_wall_s": log["wall_s"]}

    result = {"config": {"seeds": list(seeds), "rounds": rounds, "sigma": sigma, "n_base_demos": n_base,
                         "bc_epochs": bc_epochs, "pool_n": cfg["pool_n"], "held_n": cfg["held_n"], "dist": dist}, "rounds": {}}
    t0 = time.time()
    # round 0: base BC
    base_ev = {}
    for s in seeds:
        actor, info = bc_train_eval(base_episodes, s)
        base_ev[str(s)] = {k: v for k, v in info.items() if k != "pool_fails"}
        base_ev[str(s)]["_pool_fails"] = info["pool_fails"]
        print(f"[evo] round0 base seed {s}: held {info['held_sr']:.3f} pool {info['pool_sr']:.3f} fails {len(info['pool_fails'])}")
    n_new1 = int(sum(len(base_ev[str(s)]["_pool_fails"]) for s in seeds))
    result["rounds"]["0"] = {"base": {str(s): {k: v for k, v in base_ev[str(s)].items() if k != "_pool_fails"} for s in seeds}}
    prev_pool_fails = {str(s): base_ev[str(s)]["_pool_fails"] for s in seeds}
    prev_held_sr = {str(s): base_ev[str(s)]["held_sr"] for s in seeds}

    if n_new1 <= 0 or all(len(prev_pool_fails[str(s)]) == 0 for s in seeds):
        agg0 = {}
        for key in ("held_sr", "pool_sr", "held_fails"):
            vals = [base_ev[str(s)][key] for s in seeds]
            agg0[key + "_mean"] = float(np.mean(vals)); agg0[key + "_std"] = float(np.std(vals)); agg0[key + "_per_seed"] = [float(v) for v in vals]
        result["base_agg"] = agg0
        for r in range(1, rounds + 1):
            result["rounds"][str(r)] = {"A_agg": agg0, "B_agg": agg0, "n_new": {str(s): 0 for s in seeds},
                                        "note": "zero_failures_on_pool_no_augmentation"}
            result["rounds"][str(r) + "_raw"] = {"A": {}, "B": {}}
        result["wall_s"] = time.time() - t0
        print("[evo] zero failures on pool at round 0 -> distribution saturated, skipping augmentation rounds")
        return result

    # seed-fixed augmentation params per (round, group, seed), budget = n_new1 for round1; for round2 equal to B prev failures count
    for r in range(1, rounds + 1):
        rrec = {"A": {}, "B": {}, "n_new": {}}
        for s in seeds:
            # per-seed equal budget: number of failures on the pool of the group-B policy from the previous round (round 1: base BC)
            n_new = len(prev_pool_fails[str(s)])
            rrec["n_new"][str(s)] = int(n_new)
        for grp in ("A", "B"):
            for s in seeds:
                n_new = rrec["n_new"][str(s)]
                rng = np.random.default_rng(9000 + r * 100 + (0 if grp == "A" else 50) + s)
                if n_new <= 0:
                    new_eps = []
                else:
                    if grp == "A":
                        cand = gen_params_uniform(rng, n_new * 2 + 20, dist)
                    else:
                        cand = gen_params_failure_targeted(rng, prev_pool_fails[str(s)], n_new * 2 + 20, sigma=sigma, dist=dist)
                    # run expert until n_new successes
                    done_n = 0
                    new_eps = []
                    for rep in range(4):
                        eps_try, _ = collect_demos(cand[done_n:], workers=workers, verbose=False)
                        new_eps.extend(eps_try)
                        done_n = len(new_eps)
                        if done_n >= n_new:
                            break
                        if grp == "A":
                            cand = cand + gen_params_uniform(rng, n_new * 2 + 20, dist)
                        else:
                            cand = cand + gen_params_failure_targeted(rng, prev_pool_fails[str(s)], n_new * 2 + 20, sigma=sigma, dist=dist)
                    new_eps = new_eps[:n_new]
                actor, info = bc_train_eval(base_episodes + new_eps, s)
                rrec[grp][str(s)] = {"n_new": int(len(new_eps)), **{k: v for k, v in info.items() if k != "pool_fails"}}
                prev_pool_fails[str(s)] = info["pool_fails"] if grp == "B" else prev_pool_fails[str(s)]
                print(f"[evo] round{r} {grp} seed {s}: n_new {len(new_eps)} held {info['held_sr']:.3f} "
                      f"pool {info['pool_sr']:.3f} fails {len(info['pool_fails'])} t={time.time()-t0:.0f}s")
                rrec[grp][str(s)]["_pool_fails"] = info["pool_fails"]
        for grp in ("A", "B"):
            agg = {}
            for key in ("held_sr", "pool_sr", "held_fails"):
                vals = [rrec[grp][str(s)][key] for s in seeds]
                agg[key + "_mean"] = float(np.mean(vals))
                agg[key + "_std"] = float(np.std(vals))
                agg[key + "_per_seed"] = [float(v) for v in vals]
            rrec[grp + "_agg"] = agg
            # remove bulky pool fails from final record but keep for next round
        # after computing both groups with same previous failure sets, update prev_pool_fails for next round = B's own failures
        result["rounds"][str(r)] = {k: v for k, v in rrec.items() if k in ("A_agg", "B_agg", "n_new")}
        result["rounds"][str(r) + "_raw"] = {grp: {s: {kk: vv for kk, vv in rrec[grp][s].items() if kk != "_pool_fails"} for s in [str(x) for x in seeds]} for grp in ("A", "B")}
    # round 0 aggregates
    r0 = result["rounds"]["0"]["base"]
    agg0 = {}
    for key in ("held_sr", "pool_sr", "held_fails"):
        vals = [r0[str(s)][key] for s in seeds]
        agg0[key + "_mean"] = float(np.mean(vals)); agg0[key + "_std"] = float(np.std(vals)); agg0[key + "_per_seed"] = [float(v) for v in vals]
    result["base_agg"] = agg0
    result["wall_s"] = time.time() - t0
    return result


# =========================== CLI ===========================
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--dist", default="train")
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--workers", type=int, default=32)

    p = sub.add_parser("bc")
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-hard-n", type=int, default=HARD_HELD_N)

    p = sub.add_parser("ppo")
    p.add_argument("--init", default="none")
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--T", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--vf-coef", type=float, default=0.5)

    p = sub.add_parser("evolve")
    p.add_argument("--log", default=f"{LOGS}/evolve.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--dist", default="hard")
    p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--bc-epochs", type=int, default=20)
    p.add_argument("--workers", type=int, default=32)

    p = sub.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None)

    args = ap.parse_args()
    t_all = time.time()
    if args.cmd == "demo":
        params = make_param_set(args.seed, int(args.n * 1.25), args.dist)
        eps, st = collect_demos(params, workers=args.workers)
        eps = eps[:args.n]
        n_ep = len(eps)
        n_tr = save_demos(args.out, eps)
        obs, act, lens, prm = load_demos(args.out)
        meta = {"requested": args.n, "saved_episodes": n_ep, "transitions": int(n_tr),
                "avg_len": float(np.mean(lens)), "dist": args.dist, "seed": args.seed, **st}
        save_json(args.out.replace(".npz", "_meta.json"), meta)
        print("[demo saved]", meta)

    elif args.cmd == "bc":
        obs_l, act_l = [], []
        for f in args.demos:
            o, a, l, prm = load_demos(f)
            obs_l.append(o); act_l.append(a)
        obs = np.concatenate(obs_l, 0).astype(np.float32)
        act = np.concatenate(act_l, 0).astype(np.float32)
        actor, log, std5 = train_bc_from_arrays(obs, act, epochs=args.epochs, lr=args.lr, seed=args.seed,
                                                eval_fn=lambda a: eval_train_and_hard(a, hard_n=args.eval_hard_n),
                                                eval_epochs=tuple(sorted(set([1, 3, 5, 8, 10, 15, 20, args.epochs]))))
        log["residual_std5"] = std5.tolist()
        ev = eval_train_and_hard(actor, hard_n=args.eval_hard_n)
        log["final_eval"] = ev
        log["peak_cuda_mem_mb"] = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0
        log["torch"] = torch.__version__
        log["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        save_ckpt(args.out, actor, None, meta={"method": "bc", "seed": args.seed, "epochs": args.epochs,
                                               "eval_train": ev["train_100"]["success_rate"],
                                               "eval_hard": ev["hard_held"]["success_rate"],
                                               "residual_std5": std5.tolist()})
        save_json(args.log, log)
        print("[bc] final train %.3f hard %.3f" % (ev["train_100"]["success_rate"], ev["hard_held"]["success_rate"]))

    elif args.cmd == "ppo":
        actor = None
        meta_init = {"init": args.init}
        if args.init != "none":
            actor, m, d = load_actor(args.init, map_location="cpu")
            meta_init["init_meta"] = m
        ev_train_fixed = make_param_set(TEST_TRAIN_SEED, TEST_TRAIN_N, "train")
        ev_hard_fixed = make_param_set(HARD_HELD_SEED, HARD_HELD_N, "hard")
        eval_iters = tuple(sorted(set([0] + list(range(args.eval_every, args.iters + 1, args.eval_every)) + [args.iters])))

        ev_stress_fixed = make_param_set(STRESS_HELD_SEED, STRESS_HELD_N, "stress")

        def eval_fn(a):
            r1 = evaluate_actor(a, ev_train_fixed)
            r2 = evaluate_actor(a, ev_hard_fixed)
            r3 = evaluate_actor(a, ev_stress_fixed)
            return {"train_100": {k: v for k, v in r1.items() if k != "fails"},
                    "hard_held": {k: v for k, v in r2.items() if k != "fails"},
                    "stress_held": {k: v for k, v in r3.items() if k != "fails"}}

        actor, critic, log = ppo_train(actor=actor, iters=args.iters, n_envs=args.n_envs, T=args.T, seed=args.seed,
                                       lr=args.lr, ent_coef=args.ent_coef, ppo_epochs=args.ppo_epochs, vf_coef=args.vf_coef,
                                       log_std_init=args.log_std_init, log_prefix="[ppo]",
                                       eval_fn=eval_fn, eval_iters=eval_iters,
                                       ckpt_best=args.out_prefix + "_best.pt", ckpt_last=args.out_prefix + "_last.pt")
        log["init"] = meta_init
        log["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        log["torch"] = torch.__version__
        log["peak_cuda_mem_mb"] = float(torch.cuda.max_memory_allocated() / 1024 ** 2) if torch.cuda.is_available() else 0.0
        ev = eval_train_and_hard(actor)
        log["final_eval"] = ev
        log["wall_s_total"] = time.time() - t_all
        save_json(args.log, log)
        print(f"[ppo] done wall {log['wall_s']:.1f}s peak_mem {log['peak_cuda_mem_mb']:.0f}MB "
              f"final train {ev['train_100']['success_rate']:.3f} hard {ev['hard_held']['success_rate']:.3f}")

    elif args.cmd == "evolve":
        res = run_evolve(workers=args.workers, seeds=tuple(args.seeds), rounds=args.rounds, sigma=args.sigma, bc_epochs=args.bc_epochs, dist=args.dist)
        save_json(args.log, res)
        print(f"[evolve] done wall {res['wall_s']:.1f}s")
        print("base:", {k: round(v, 3) for k, v in res["base_agg"].items() if k.endswith("_mean")})
        for r in range(1, args.rounds + 1):
            for grp in ("A", "B"):
                print(f"round{r} {grp}:", {k: round(v, 3) for k, v in res["rounds"][str(r)][grp + "_agg"].items() if k.endswith("_mean")},
                      "n_new", res["rounds"][str(r)]["n_new"])

    elif args.cmd == "eval":
        actor, meta, _ = load_actor(args.ckpt, map_location="cpu")
        ev = eval_train_and_hard(actor)
        if args.out:
            save_json(args.out, ev)
        print(f"[eval] {args.ckpt}: train {ev['train_100']['success_rate']:.3f} hard {ev['hard_held']['success_rate']:.3f}")


if __name__ == "__main__":
    main()
