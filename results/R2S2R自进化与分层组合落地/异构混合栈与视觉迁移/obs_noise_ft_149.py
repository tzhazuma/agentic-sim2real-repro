# -*- coding: utf-8 -*-
"""Observation-noise domain-randomized fine-tuning on 149 CPU (pure CPU, no GPU contention)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, json, time, math, copy
sys.path.insert(0, "/data/tangzh/r2s2r_evo_e1/scripts")
import numpy as np
import torch

from nets import load_actor, save_ckpt

OUT = "/tmp/r2s2r_obsft"
os.makedirs(os.path.join(OUT, "ckpts"), exist_ok=True)
torch.set_num_threads(8)

DATA = "/data/tangzh/r2s2r_evo_e1/data"
CK = "/data/tangzh/r2s2r_evo_e1/ckpt"
z = np.load(os.path.join(DATA, "demos_base.npz"))
base_obs = z["obs"].astype(np.float32)
base_act = z["act"].astype(np.float32)
lens = z["lens"].astype(np.int64)
base_seg = np.repeat(np.arange(len(lens)), lens)[:len(base_obs)]
print("base transitions", base_obs.shape, "n_traj", len(lens), flush=True)

eb = np.load(os.path.join(DATA, "expert_bank.npz"), allow_pickle=True)
eb_keys = list(eb.files)
print("expert_bank keys:", [(k, eb[k].shape) for k in eb_keys], flush=True)


def build_ep_offsets(seg_ids, n_eps, rng, bias_std, step_std, dims, yaw_mode=False):
    if yaw_mode:
        ep_b = rng.normal(0, bias_std, size=(n_eps,))
        noise = ep_b[seg_ids] + rng.normal(0, step_std, size=len(seg_ids))
        return noise.astype(np.float32)
    ep_b = rng.normal(0, bias_std, size=(n_eps, dims))
    step_n = rng.normal(0, step_std, size=(len(seg_ids), dims))
    return (ep_b[seg_ids] + step_n).astype(np.float32)


def noisy_obs(obs_np, seg_ids, n_eps, rng, scale=1.0):
    o = obs_np.copy()
    # block - tcp xy
    nb_xy = build_ep_offsets(seg_ids, n_eps, rng, 0.007*scale, 0.005*scale, 2)
    o[:, 16:18] += nb_xy
    o[:, 18] += build_ep_offsets(seg_ids, n_eps, rng, 0.002*scale, 0.002*scale, 1)[:, 0] * 0.0
    # basket relative and absolute get SAME offset (consistency!)
    nb_bas = build_ep_offsets(seg_ids, n_eps, rng, 0.008*scale, 0.005*scale, 2)
    o[:, 19:21] += nb_bas
    o[:, 21:23] += nb_bas
    # block yaw (rad)
    nb_yaw = build_ep_offsets(seg_ids, n_eps, rng, math.radians(3.0)*scale, math.radians(2.0)*scale, 1, yaw_mode=True)
    o[:, 24] += nb_yaw
    return o


def train_variant(tag, init_path, use_expert_bank, scale, lr=1e-4, epochs=12, batch=512, ema_decay=0.95, seed=0):
    t0 = time.time()
    init_actor, meta0, _ = load_actor(init_path, map_location="cpu")
    obs_parts = [base_obs]; act_parts = [base_act]
    seg_parts = [base_seg]; n_eps = len(lens)
    offset = n_eps
    if use_expert_bank and "obs" in eb_keys and "act" in eb_keys:
        eo = eb["obs"].astype(np.float32); ea = eb["act"].astype(np.float32)
        n_take = min(len(eo), 60000)
        idx = np.random.default_rng(seed + 99).choice(len(eo), size=n_take, replace=False)
        idx.sort()
        obs_parts.append(eo[idx]); act_parts.append(ea[idx])
        # approximate episode segments for expert bank via lens if present else chunks of 70
        if "lens" in eb_keys:
            elens = eb["lens"].astype(np.int64)
            eseg_all = np.repeat(np.arange(len(elens)), elens)[:len(eo)]
            seg_parts.append(eseg_all[idx] + offset)
            n_eps += len(elens)
        else:
            eseg_idx = np.minimum(np.arange(len(eo)) // 70, 100000)
            seg_parts.append(eseg_idx[idx] + offset)
            n_eps += int(eseg_idx.max() + 1)
    obs_all = np.concatenate(obs_parts, 0)
    act_all = np.concatenate(act_parts, 0)
    seg_all = np.concatenate(seg_parts, 0)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    actor = copy.deepcopy(init_actor)
    actor.train()
    ema = copy.deepcopy(init_actor).eval()
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    with torch.no_grad():
        shadow = {k: v.detach().clone() for k, v in actor.named_parameters()}
    step = 0
    losses = []
    N = len(obs_all)
    for ep in range(epochs):
        # regenerate fresh noise each epoch (domain randomization on the fly)
        onoise = torch.from_numpy(noisy_obs(obs_all, seg_all, n_eps, rng, scale)).float()
        an = torch.from_numpy(act_all).float()
        perm = np.random.permutation(N)
        ep_l, nb = 0.0, 0
        for s in range(0, N - batch + 1, batch):
            b = perm[s:s + batch]
            mu, _ = actor(onoise[b])
            loss = ((mu[:, :5] - an[b][:, :5]) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in actor.named_parameters():
                    shadow[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            step += 1; ep_l += float(loss.item()); nb += 1
        losses.append(round(ep_l / max(1, nb), 6))
    bc = 1.0 - ema_decay ** max(1, step)
    with torch.no_grad():
        for k, v in ema.named_parameters():
            v.copy_(shadow[k] / bc)
    ema.eval()
    path = os.path.join(OUT, "ckpts", f"{tag}.pt")
    save_ckpt(path, ema, meta={"method": "obs_noise_domain_rand_ft", "init": init_path, "use_expert_bank": use_expert_bank,
                               "noise_scale": scale, "epochs": epochs, "lr": lr, "ema_decay": ema_decay, "loss_last": losses[-1]})
    info = {"tag": tag, "path": path, "n_samples": int(N), "loss_first": losses[0], "loss_last": losses[-1],
            "wall_s": round(time.time() - t0, 2), "meta": ema.state_dict() and {"loss_curve_tail": losses[-3:]}}
    print(f"[{tag}] N={N} loss {losses[0]:.4f}->{losses[-1]:.4f} wall={info['wall_s']}s", flush=True)
    return info


if __name__ == "__main__":
    logs = []
    for tag, init_p, use_eb, sc in [
        ("pi0_noiseFT_1x", os.path.join(CK, "init_pi0.pt"), False, 1.0),
        ("pi0_noiseFT_1.5x", os.path.join(CK, "init_pi0.pt"), False, 1.5),
        ("pi0_noiseFT_expertBank_1x", os.path.join(CK, "init_pi0.pt"), True, 1.0),
        ("E1_seed0_E_r3_noiseFT_1x", os.path.join(CK, "seed0_E_r3.pt"), True, 1.0),
        ("E1_seed0_E_r3_noiseFT_1x_baseOnly", os.path.join(CK, "seed0_E_r3.pt"), False, 1.0),
    ]:
        try:
            logs.append(train_variant(tag, init_p, use_eb, sc))
        except Exception as e:
            import traceback
            traceback.print_exc()
            logs.append({"tag": tag, "error": str(e)})
        json.dump({"expert_bank_keys": eb_keys, "runs": logs}, open(os.path.join(OUT, "obsft_train_log.json"), "w"), indent=2)
    print("ALL DONE", flush=True)
