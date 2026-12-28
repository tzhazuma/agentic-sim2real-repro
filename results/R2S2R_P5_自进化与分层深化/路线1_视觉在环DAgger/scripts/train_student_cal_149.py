# -*- coding: utf-8 -*-
"""Train vision-native student policies on V3 visual expert demos; select recipe on held-out calibration tasks only."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
import sys, time, copy, json, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
from nets import Actor, load_actor, actor_to_numpy, numpy_actor_det
from geo_expert_149 import build_sets, bounds_at, sample_from_bounds, D_OOD

BASE = "/data/tangzh/visdagger_p5_1"
XML = BASE + "/assets/07_scene.xml"
BC = BASE + "/ckpts/bc.pt"
DATA = BASE + "/data/v3_teacher_demos.npz"


def build_cal_sets():
    sets = {}
    for name, seed, n, b in [("C_mid", 88811, 80, bounds_at(0.5)), ("C_hard", 88812, 120, bounds_at(1.0)), ("C_ood", 88813, 100, D_OOD)]:
        r = np.random.default_rng(seed)
        sets[name] = [sample_from_bounds(r, b) for _ in range(n)]
    return sets


def train_one(tag, init_ckpt, lr, epochs, batch, ema_decay, seed):
    z = np.load(DATA)
    obs = z["obs"].astype(np.float32); act = z["act"].astype(np.float32)
    lens = z["lens"]
    # split 92% train trajectories, 8% val trajectories
    rng = np.random.default_rng(12345)
    order = rng.permutation(len(lens))
    n_val_traj = max(10, int(len(lens) * 0.08))
    val_traj_set = set(order[:n_val_traj].tolist())
    seg = np.repeat(np.arange(len(lens)), lens)
    val_mask = np.isin(seg, list(val_traj_set))
    tr_obs, tr_act = obs[~val_mask], act[~val_mask]
    va_obs, va_act = obs[val_mask], act[val_mask]

    torch.manual_seed(seed)
    np.random.seed(seed)
    if init_ckpt:
        init_actor, _, _ = load_actor(init_ckpt, map_location="cpu")
        actor = copy.deepcopy(init_actor)
    else:
        actor = Actor()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor.to(device).train()
    ema = copy.deepcopy(actor).eval()
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    ot = torch.from_numpy(tr_obs).to(device)
    at = torch.from_numpy(tr_act).to(device)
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
    # val mse on first 5 dims
    with torch.no_grad():
        vmu, _ = ema(torch.from_numpy(va_obs).to(device))
        vmse = float(((vmu[:, :5] - torch.from_numpy(va_act).to(device)[:, :5]) ** 2).mean().item())
    out_p = os.path.join(BASE, "ckpts", f"{tag}.pt")
    torch.save({"actor": ema.state_dict(), "meta": {"tag": tag, "init": init_ckpt, "lr": lr, "epochs": epochs, "ema": ema_decay, "val_mse": vmse}}, out_p)
    w_np = actor_to_numpy(ema)
    print(f"[train {tag}] trainN={len(tr_obs)} val_mse={vmse:.5f} saved={out_p}", flush=True)
    return w_np, out_p, vmse


_EV_RUNNER = None
_EV_W = None


def _eval_chunk(args):
    global _EV_RUNNER, _EV_W
    tag, items = args
    if _EV_RUNNER is None:
        from vision_policy_v3_149 import VisionPolicyRunnerV3
        _EV_RUNNER = VisionPolicyRunnerV3(XML)
    r = _EV_RUNNER
    # get weights for tag stored in module dict loaded by parent before map
    w = _W_GLOBALS[tag]
    out = []
    for idx, params in items:
        r.global_bias = np.zeros(2); r.topcam_glare = False; r.topcam_noise = 0.0
        r.env.perception_mode = "custom"
        o = r.reset(params)
        for t in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, _, done, info = r.step(a)
            if done: break
        out.append((idx, bool(info["success"]), t + 1))
    return tag, out


_W_GLOBALS = {}


def eval_weights(w_by_tag, sets, workers=24):
    global _W_GLOBALS
    _W_GLOBALS = w_by_tag
    jobs = []
    for tag in w_by_tag:
        for sname, pl in sets.items():
            csz = max(5, len(pl) // (workers * 3))
            for st in range(0, len(pl), csz):
                jobs.append((tag, [(i, pl[i]) for i in range(st, min(len(pl), st + csz))], sname, len(pl)))
    res = {tag: {s: {} for s in sets} for tag in w_by_tag}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_chunk, (j[0], j[1])) for j in jobs]
        for f, (tag, _, sname, _) in zip(futs, jobs):
            for idx, ok, st in f.result()[1]:
                res[tag][sname][idx] = (ok, st)
    summary = {}
    for tag in w_by_tag:
        summary[tag] = {}
        for sname, pl in sets.items():
            n = len(pl)
            arr = [res[tag][sname][i] for i in range(n)]
            summary[tag][sname] = {"n": n, "ok": int(sum(a[0] for a in arr)), "sr": round(sum(a[0] for a in arr) / n, 5)}
    return summary


if __name__ == "__main__":
    t0 = time.time()
    cands = [
        ("warm_lr5e-5_ep8", BC, 5e-5, 8, 512, 0.98, 0),
        ("warm_lr1e-4_ep10", BC, 1e-4, 10, 512, 0.98, 0),
        ("warm_lr2e-4_ep12", BC, 2e-4, 12, 512, 0.98, 0),
        ("scratch_lr1e-3_ep25", None, 1e-3, 25, 512, 0.99, 0),
    ]
    w_dict = {}
    metas = {}
    # include bc_init baseline evaluated in same pool
    a0, _, _ = load_actor(BC, map_location="cpu")
    w_dict["bc_init_on_V3"] = actor_to_numpy(a0)
    metas["bc_init_on_V3"] = {"baseline": True}
    for tag, init_p, lr, ep, bs, ema, sd in cands:
        wn, p, vmse = train_one(tag, init_p, lr, ep, bs, ema, sd)
        w_dict[tag] = wn
        metas[tag] = {"init": init_p, "lr": lr, "epochs": ep, "ema": ema, "val_mse": vmse}
    sets = build_cal_sets()
    summ = eval_weights(w_dict, sets, workers=24)
    out = {"meta": metas, "cal_summary": summ, "wall_s": round(time.time() - t0, 2)}
    json.dump(out, open(os.path.join(BASE, "data", "student_calibration.json"), "w"), indent=2)
    for tag, s in summ.items():
        print(f"[CAL {tag}] " + ", ".join(f"{k}={v['sr']*100:.2f}%({v['ok']}/{v['n']})" for k, v in s.items()), flush=True)
    print("CAL WALL", round(time.time() - t0, 1), flush=True)
