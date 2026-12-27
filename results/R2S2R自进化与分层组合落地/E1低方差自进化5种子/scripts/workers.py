# -*- coding: utf-8 -*-
"""Multiprocessing workers: expert demo collection, DAgger labeling of
policy-visited states, and closed-loop evaluation."""
import os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

ENV = None


def _get_env():
    global ENV
    if ENV is None:
        from piper_env import PiperVecEnv
        ENV = PiperVecEnv(1)
    return ENV


def _run_expert_one(env, params):
    from piper_env import MAX_STEPS
    bx, by, yaw, tx, ty = params
    obs = env.reset(0, bx, by, yaw, tx, ty)
    phase = 0
    ob_list = []
    ac_list = []
    done = False
    info = None
    for t in range(MAX_STEPS + 10):
        act, phase = env.expert_action(0, phase)
        ob_list.append(obs.copy())
        ac_list.append(act.astype(np.float32))
        obs, r, done, info = env.step(0, act)
        if done:
            break
    return done and info["success"], np.stack(ob_list), np.stack(ac_list), info


def demo_worker(args):
    widx, params_list = args
    env = _get_env()
    episodes = []
    n_run = 0
    n_succ = 0
    for p in params_list:
        succ, obs, acts, info = _run_expert_one(env, p)
        n_run += 1
        if succ:
            n_succ += 1
            episodes.append({"params": np.array(p, dtype=np.float32), "obs": obs, "act": acts})
    return episodes, n_run, n_succ


def numpy_actor_det(weights, obs):
    x = np.clip((obs.astype(np.float64) - weights["obs_mean"]) / weights["obs_scale"], -10.0, 10.0)
    x = np.tanh(x @ weights["W1"].T + weights["b1"])
    x = np.tanh(x @ weights["W2"].T + weights["b2"])
    mu = x @ weights["Wmu"].T + weights["bmu"]
    return np.clip(mu, -1.0, 1.0).astype(np.float32)


def _run_policy_one(env, params, weights, max_steps):
    from piper_env import MAX_STEPS
    bx, by, yaw, tx, ty = params
    obs = env.reset(0, bx, by, yaw, tx, ty)
    info = {"success": False}
    steps = 0
    for t in range(max_steps):
        a = numpy_actor_det(weights, obs[None, :])[0]
        obs, r, done, info = env.step(0, a)
        steps += 1
        if done:
            break
    d = env.datas[0]
    blk = d.xpos[env.b_blk].copy()
    tcp = d.site_xpos[env.tcp].copy()
    return bool(info["success"]), int(steps), float(blk[2]), float(blk[0]), float(blk[1]), float(tcp[0]), float(tcp[1]), float(tcp[2])


def eval_worker(args):
    widx, params_list, weights, max_steps = args
    env = _get_env()
    out = []
    for p in params_list:
        out.append(_run_policy_one(env, p, weights, max_steps))
    return out


def dagger_worker(args):
    """Roll out the current policy from each initial condition; at every visited
    state query the robust state-feedback expert oracle for the label."""
    from piper_env import MAX_STEPS
    widx, params_list, weights, max_steps = args
    env = _get_env()
    out = []
    for p in params_list:
        bx, by, yaw, tx, ty = p
        obs = env.reset(0, bx, by, yaw, tx, ty)
        mode = 0
        hold = 0
        ob_list = []
        lab_list = []
        info = {"success": False}
        steps = 0
        for t in range(max_steps):
            lab, mode, hold = env.expert_oracle(0, mode, hold)
            ob_list.append(obs.copy())
            lab_list.append(lab.astype(np.float32))
            a = numpy_actor_det(weights, obs[None, :])[0]
            obs, r, done, info = env.step(0, a)
            steps += 1
            if done:
                break
        out.append({
            "params": np.array(p, dtype=np.float32),
            "success": bool(info["success"]),
            "steps": int(steps),
            "obs": np.stack(ob_list),
            "act": np.stack(lab_list),
        })
    return out


def oracle_eval_worker(args):
    widx, params_list = args
    from piper_env import MAX_STEPS
    env = _get_env()
    out = []
    for p in params_list:
        bx, by, yaw, tx, ty = p
        obs = env.reset(0, bx, by, yaw, tx, ty)
        mode, hold = 0, 0
        info = {"success": False}
        n = 0
        for t in range(MAX_STEPS + 10):
            act, mode, hold = env.expert_oracle(0, mode, hold)
            obs, r, done, info = env.step(0, act)
            n += 1
            if done:
                break
        out.append((bool(info["success"]), int(n)))
    return out


def expert_eval_worker(args):
    widx, params_list = args
    env = _get_env()
    out = []
    for p in params_list:
        succ, obs, acts, info = _run_expert_one(env, p)
        d = env.datas[0]
        blk = d.xpos[env.b_blk].copy()
        tcp = d.site_xpos[env.tcp].copy()
        out.append((bool(succ), len(obs), float(info["blk_z"]), float(blk[0]), float(blk[1]),
                    float(tcp[0]), float(tcp[1]), float(tcp[2])))
    return out
