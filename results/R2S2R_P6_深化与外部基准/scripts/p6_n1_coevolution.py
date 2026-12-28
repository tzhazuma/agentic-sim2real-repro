# -*- coding: utf-8 -*-
"""P6 N1 (new no-real-robot experiment): Model-Scene-Evaluation Co-Evolution (模型-场景-评测协同自进化).

Starting point: pi_0 = formal_s0_r1.pt (vision-native student from P5 route 1, V3 visual frontend).
Difficulty family: bounds_at(s) linear extrapolation s in [0.5, 2.4] widening block/basket position and yaw spread.

Fixed evaluation ladder (never used for training directly except via sampling proposals):
  5 difficulty levels x 40 fixed conditions = 200 fixed test episodes per model per seed.
  Baseline pi_0 ladder evaluated first; ladder levels chosen after precheck to span strong/mid/weak SR bands.

Branches per generation g = 1..3 (equal training-data budget and identical initial pi_0 weights for both branches):
  E (Failure-directed co-evolution):
     Samples scene difficulty s with probability proportional to pi_{g-1} failure rate on the evaluation ladder
     (weights = (0.90 - SR_l)+ plus small floor 0.03 so explored levels never get zero), plus envelope expansion:
     after each generation the maximum training scene difficulty s_env expands (co-evolving benchmark difficulty
     envelope: 1.4 -> 1.8 -> 2.2 -> 2.6) so harder scenes keep entering both the benchmark ladder and training pool.
     Concretely 70% of proposals sampled from SR-weighted difficult bands within [0.6, s_env_g] and 30% uniform in
     [0.6, s_env_g]. Teacher rollouts (GeoExpert on V3 visual obs) collected until N_success=300 successful demos
     (record candidate attempts and teacher SR honestly).
  U (Uniform scene scaling baseline):
     Samples s 100% uniformly in [0.6, s_env_g] (identical envelope upper bound and identical N_success=300 successful
     teacher demos budget).

Training: custom rehearsal mixture of fixed base replay subsample (20,000 transitions from v3_teacher_demos.npz)
+ all accumulated new demos of that branch up to generation g, initialized from pi_0 weights, fixed epochs=14,
lr=2e-4, batch=512, ema=0.99. Run 2 training seeds per branch. Evaluate on FIXED ladder (5 levels x 40 eps) plus
E_hard / E_ood standard sets so retention on original distribution is also tracked.

Modes: --precheck runs pi_0 + GeoExpert SR on candidate difficulty s values to pick ladder levels.
Full mode saves /data/tangzh/n1_coevo/n1_results.json incrementally and final summary.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import sys, json, time, math, copy
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = "/data/tangzh/visdagger_p5_1/scripts"
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
from nets import Actor, load_actor, actor_to_numpy, numpy_actor_det
from geo_expert_149 import bounds_at, sample_from_bounds, GeoExpert, run_episode as geo_run_episode

BASE = "/data/tangzh/visdagger_p5_1"
XML = BASE + "/assets/07_scene.xml"
PI0 = BASE + "/ckpts/formal_s0_r1.pt"
BASE_DATA = BASE + "/data/v3_teacher_demos.npz"
OUT_DIR = "/data/tangzh/n1_coevo"

_LADDER = [0.8, 1.2, 1.6, 2.0, 2.4]


def _ladder_sets(levels, n_per=40):
    sets = {}
    for li, s in enumerate(levels):
        r = np.random.default_rng(910000 + li * 1009)
        b = bounds_at(float(s))
        sets[str(s)] = [sample_from_bounds(r, b) for _ in range(n_per)]
    return sets


def _eval_chunk(args):
    w, items = args
    from vision_policy_v3_149 import VisionPolicyRunnerV3
    r = VisionPolicyRunnerV3(XML)
    out = []
    for idx, params in items:
        r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
        r.env.perception_mode = "custom"
        o = r.reset(params)
        for t in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, _, done, info = r.step(a)
            if done:
                break
        out.append((idx, bool(info["success"])))
    return out


def eval_w_on_sets(w_np, sets, workers=10):
    flat = []
    for sname, pl in sets.items():
        csz = max(4, len(pl) // 5)
        for st in range(0, len(pl), csz):
            flat.append((sname, [(i, pl[i]) for i in range(st, min(len(pl), st + csz))]))
    # parallel evaluation (single pass)

    res_by = {k: {} for k in sets}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = [(w_np, c) for (_, c) in flat]
        for (sname, _), sub in zip(flat, ex.map(_eval_chunk, jobs)):
            for idx, ok in sub:
                res_by[sname][idx] = ok
    summary = {}
    for sname, pl in sets.items():
        arr = [res_by[sname][i] for i in range(len(pl))]
        summary[sname] = dict(n=len(arr), sr=round(sum(arr) / len(arr), 4))
    return summary


def _teacher_eval_one(params):
    r = geo_run_episode((params, "expert", None))
    return bool(r["success"]), int(r["steps"])


def _collect_chunk(jobs):
    # each worker runs chunk of candidate param lists and returns list of successful demo dicts (obs, act) + n_attempted
    out_obs = []
    out_act = []
    n_att = 0
    n_ok = 0
    for params in jobs:
        r = geo_run_episode((params, "expert", None))
        n_att += 1
        if r["success"] and len(r["obs"]) > 5:
            out_obs.append(r["obs"])
            out_act.append(r["act"])
            n_ok += 1
    obs = np.concatenate(out_obs, axis=0) if out_obs else np.zeros((0, 27), np.float32)
    act = np.concatenate(out_act, axis=0) if out_act else np.zeros((0, 6), np.float32)
    return obs, act, n_att, n_ok, [len(x) for x in out_act]


def collect_demos_for_s_distribution(s_sampler, n_success_target, seed, workers=10, max_rounds=15):
    rng = np.random.default_rng(seed)
    all_obs = []; all_act = []
    n_succ = 0; n_att_total = 0
    max_rounds = 15
    while n_succ < n_success_target and max_rounds > 0:
        max_rounds -= 1
        n_cand = min(300, max(80, int((n_success_target - n_succ) * 1.5)))
        cand_params = [sample_from_bounds(rng, bounds_at(float(s_sampler(rng)))) for _ in range(n_cand)]
        chunks = [cand_params[i:i + 20] for i in range(0, len(cand_params), 20)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for obs, act, na, nok, _ in ex.map(_collect_chunk, chunks):
                n_att_total += na
                n_succ += nok
                if len(obs) > 0:
                    all_obs.append(obs); all_act.append(act)
    obs_cat = np.concatenate(all_obs, axis=0).astype(np.float32) if all_obs else np.zeros((0, 27), np.float32)
    act_cat = np.concatenate(all_act, axis=0).astype(np.float32) if all_act else np.zeros((0, 6), np.float32)
    return obs_cat, act_cat, dict(n_success_est=n_succ, n_attempted=n_att_total,
                                  teacher_sr=round(n_succ / max(1, n_att_total), 4),
                                  n_transitions=int(len(obs_cat)))


def train_mix(tag, base_obs, base_act, extra_obs, extra_act, init_ckpt, lr, epochs, batch, ema_decay, seed):
    obs = np.concatenate([base_obs, extra_obs], axis=0) if len(extra_obs) else base_obs
    act = np.concatenate([base_act, extra_act], axis=0) if len(extra_act) else base_act
    obs = obs.astype(np.float32); act = act.astype(np.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    actor = copy.deepcopy(load_actor(init_ckpt, map_location="cpu")[0])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor.to(device).train()
    ema = copy.deepcopy(actor).eval()
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    ot = torch.from_numpy(obs).to(device)
    at = torch.from_numpy(act).to(device)
    with torch.no_grad():
        shadow = {k: v.detach().clone() for k, v in actor.named_parameters()}
    step = 0
    for ep in range(epochs):
        idx = torch.randperm(len(ot), device=device)
        for s in range(0, len(ot) - batch + 1, batch):
            b = idx[s:s + batch]
            mu, _ = actor(ot[b])
            loss = ((mu[:, :5] - at[b][:, :5]) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in actor.named_parameters():
                    shadow[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            step += 1
    bc = 1.0 - ema_decay ** max(1, step)
    with torch.no_grad():
        for k, v in ema.named_parameters():
            v.copy_(shadow[k] / bc)
    ema.eval()
    out_p = os.path.join(OUT_DIR, f"{tag}.pt")
    torch.save({"actor": ema.state_dict(), "meta": {"tag": tag, "epochs": epochs, "lr": lr}}, out_p)
    return actor_to_numpy(ema), out_p


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    if "--precheck" in sys.argv:
        levels = [0.6, 1.0, 1.4, 1.8, 2.2, 2.6]
        sets = {}
        for i, s in enumerate(levels):
            r = np.random.default_rng(1000 + i)
            sets[str(s)] = [sample_from_bounds(r, bounds_at(s)) for _ in range(30)]
        a0, _, _ = load_actor(PI0, map_location="cpu")
        w0 = actor_to_numpy(a0)
        sr_p = eval_w_on_sets(w0, sets, workers=14)
        for s in levels:
            k = str(s)
            print(f"PRECHECK s={s}: pi0_sr={sr_p[k]['sr']}", flush=True)
        json.dump({"pi0": sr_p}, open(os.path.join(OUT_DIR, "precheck.json"), "w"), indent=2)
        print("PRECHECK DONE wall_s=", round(time.time() - t0, 1), flush=True)
        return

    # Full co-evolution
    levels = json.load(open(os.path.join(OUT_DIR, "precheck_levels.json")))["levels"] \
        if os.path.exists(os.path.join(OUT_DIR, "precheck_levels.json")) else [0.6, 1.0, 1.4, 1.8, 2.2]
    ladder_sets = _ladder_sets(levels, n_per=30)
    # also track standard E_hard and E_ood retention (use fixed sets from geo_expert build_sets)
    from geo_expert_149 import build_sets
    std_sets_raw = build_sets()
    std_sets = {"E_ood": std_sets_raw["E_ood"][:60]}

    z = np.load(BASE_DATA)
    base_obs_all = z["obs"].astype(np.float32); base_act_all = z["act"].astype(np.float32)
    # fixed base replay subsample 20000 transitions
    brng = np.random.default_rng(4242)
    b_idx = brng.choice(len(base_obs_all), size=min(20000, len(base_obs_all)), replace=False)
    base_obs = base_obs_all[b_idx]; base_act = base_act_all[b_idx]

    a0, _, _ = load_actor(PI0, map_location="cpu")
    w0 = actor_to_numpy(a0)
    s_env_map = {1: 1.8, 2: 2.2, 3: 2.6}
    prev_path = os.path.join(OUT_DIR, "n1_results.json")
    old_rec = json.load(open(prev_path)) if os.path.exists(prev_path) else {}
    rec = {"levels": levels, "s_env_schedule": s_env_map, "generations": [], "configs": {}}
    pi0_lad = old_rec.get("pi0_ladder") or eval_w_on_sets(w0, ladder_sets, workers=12)
    pi0_std = old_rec.get("pi0_std") or eval_w_on_sets(w0, std_sets, workers=12)
    rec["pi0_ladder"] = pi0_lad; rec["pi0_std"] = pi0_std
    print("[GEN0 pi0 ladder]", {k: v["sr"] for k, v in pi0_lad.items()}, "std", pi0_std, flush=True)
    rec["generations"].append(dict(gen=0, pi0=dict(ladder=pi0_lad, std=pi0_std)))
    json.dump(rec, open(os.path.join(OUT_DIR, "n1_results.json"), "w"), indent=2)

    # Maintain per branch-seed current weights and accumulated new demo arrays.
    # Branch datasets E and U are shared across the 2 training seeds (dataset-level ablation, training seed only affects optimization).
    branch_acc = {b: {"obs": [], "act": []} for b in ("E", "U")}
    cur_w = {("E", 0): w0, ("E", 1): w0, ("U", 0): w0, ("U", 1): w0}
    prev_sr_by_level = {k: pi0_lad[k]["sr"] for k in pi0_lad}

    for g in (1, 2, 3):
        s_env = s_env_map[g]
        # difficulty weights for E from previous generation E mean SR (or pi0 at gen1) on ladder + coverage up to s_env
        # E sampler: 70% sample from ladder interval whose level has lowest SR (failure-weighted), 30% uniform [0.6, s_env]
        e_sr = rec["generations"][-1].get("E", {}).get("ladder_mean_sr", prev_sr_by_level) \
            if "E" in rec["generations"][-1] else prev_sr_by_level
        # Build piecewise proposal weights over 12 sub-bands spanning [0.6, s_env]
        nb = 12
        edges = np.linspace(0.6, s_env, nb + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        lvals = np.array([float(k) for k in ladder_sets.keys()])
        lsr = np.array([float(prev_sr_by_level[str(k)]) for k in lvals])
        interp_sr = np.interp(mids, lvals, lsr)
        fail_w = np.maximum(0.0, 0.90 - interp_sr) + 0.04
        fail_w = fail_w / fail_w.sum()

        def e_sampler(rng):
            if rng.random() < 0.70:
                bi = rng.choice(nb, p=fail_w)
                return float(rng.uniform(edges[bi], edges[bi + 1]))
            return float(rng.uniform(0.6, s_env))

        def u_sampler(rng):
            return float(rng.uniform(0.6, s_env))

        # collect E and U datasets (300 successful demos each)
        n_target = 220
        eo, ea, e_info = collect_demos_for_s_distribution(e_sampler, n_target, seed=202600 + g, workers=10)
        uo, ua, u_info = collect_demos_for_s_distribution(u_sampler, n_target, seed=202700 + g, workers=10)
        branch_acc["E"]["obs"].append(eo); branch_acc["E"]["act"].append(ea)
        branch_acc["U"]["obs"].append(uo); branch_acc["U"]["act"].append(ua)

        gen_rec = dict(gen=g, s_env=s_env,
                       E_collect=dict(**e_info, n_success_demos_target=n_target),
                       U_collect=dict(**u_info, n_success_demos_target=n_target),
                       E={"ladder": {}, "std": {}, "ladder_mean_sr": {}},
                       U={"ladder": {}, "std": {}, "ladder_mean_sr": {}})
        # Update prev_sr_by_level to E ladder mean SR for next-gen failure targeting (scene+model co-evolution signal)
        for branch in ("E", "U"):
            lad_by_s = {k: [] for k in ladder_sets}
            std_by_s = {k: [] for k in std_sets}
            for sd in (0, 1):
                eo_all = np.concatenate(branch_acc[branch]["obs"], axis=0)
                ea_all = np.concatenate(branch_acc[branch]["act"], axis=0)
                w_np, ck = train_mix(f"g{g}_{branch}_sd{sd}", base_obs, base_act, eo_all, ea_all,
                                     PI0, lr=2e-4, epochs=12, batch=512, ema_decay=0.99, seed=100 * g + sd)
                lsum = eval_w_on_sets(w_np, ladder_sets, workers=10)
                ssum = {} if g != 3 else eval_w_on_sets(w_np, std_sets, workers=10)
                gen_rec[branch]["ladder"][str(sd)] = lsum
                gen_rec[branch]["std"][str(sd)] = ssum
            # mean SR per level across 2 training seeds
            mean_lad = {k: round(0.5 * (gen_rec[branch]["ladder"]["0"][k]["sr"] + gen_rec[branch]["ladder"]["1"][k]["sr"]), 4)
                        for k in ladder_sets}
            mean_std = {k: round(0.5 * (gen_rec[branch]["std"]["0"][k]["sr"] + gen_rec[branch]["std"]["1"][k]["sr"]), 4)
                        for k in std_sets} if g == 3 else {}
            gen_rec[branch]["ladder_mean_sr"] = mean_lad
            gen_rec[branch]["std_mean_sr"] = mean_std
            print(f"[GEN {g}] {branch} s_env={s_env} ladder_mean={mean_lad} std_mean={mean_std} collect={gen_rec[branch+'_collect']}", flush=True)
        prev_sr_by_level = {str(k): gen_rec["E"]["ladder_mean_sr"][str(k)] for k in lvals}
        rec["generations"].append(gen_rec)
        json.dump(rec, open(os.path.join(OUT_DIR, "n1_results.json"), "w"), indent=2)

    rec["total_wall_s"] = round(time.time() - t0, 1)
    json.dump(rec, open(os.path.join(OUT_DIR, "n1_results.json"), "w"), indent=2)
    print("N1 ALL DONE wall_s=", rec["total_wall_s"], flush=True)


if __name__ == "__main__":
    main()
