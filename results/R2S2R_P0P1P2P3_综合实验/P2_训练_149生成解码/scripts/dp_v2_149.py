# -*- coding: utf-8 -*-
"""P2 Diffusion Policy v2 (larger + longer training, clipped-x0 sampling) on 149 RTX 5090 GPU1.

The first run (4000 steps, ch=160, 6 blocks) reached eps-MSE 0.0101 but sampling without x0
clipping exploded numerically because the cosine schedule has beta_99 -> 0.999. v2 fixes
sampling (clipped x0 estimate, standard practice) and trains a larger / longer denoiser.
"""
import os, sys, json, time, copy
import numpy as np
import torch

ROOT = "/tmp/r2s2r_149_diff"
sys.path.insert(0, ROOT)
from models_def import (TrajDenoiser, make_diffusion_betas, q_sample, ddim_sample, ddpm_sample,
                        TRAJ_LEN, ACTION_DIM, count_params)

torch.manual_seed(42)
np.random.seed(42)
dev = "cuda"
QUICK = os.environ.get("P2_QUICK", "0") == "1"
GPU_NAME = torch.cuda.get_device_name(0)
print("GPU:", GPU_NAME, "| torch", torch.__version__, flush=True)

d = np.load(os.path.join(ROOT, "data", "expert_full.npz"))
seq_tr = d["seq_train"].astype(np.float32)
seq_va = d["seq_val"].astype(np.float32)
cond_tr = d["cond_train"].astype(np.float32)
cond_va = d["cond_val"].astype(np.float32)
cond_ex = d["cond_extra"].astype(np.float32)
cond_mean = d["cond_mean"].astype(np.float32)
cond_std = d["cond_std"].astype(np.float32)
act_mean = seq_tr.reshape(-1, ACTION_DIM).mean(0).astype(np.float32)
act_std = np.maximum(seq_tr.reshape(-1, ACTION_DIM).std(0), 0.02).astype(np.float32)
x_tr = ((seq_tr - act_mean) / act_std).astype(np.float32)
x_va = ((seq_va - act_mean) / act_std).astype(np.float32)
c_tr = ((cond_tr - cond_mean) / cond_std).astype(np.float32)
c_va = ((cond_va - cond_mean) / cond_std).astype(np.float32)
cond_test = np.concatenate([cond_va, cond_ex], 0)
c_te = ((cond_test - cond_mean) / cond_std).astype(np.float32)

Xtr = torch.tensor(x_tr, device=dev)
Xva = torch.tensor(x_va, device=dev)
Ctr = torch.tensor(c_tr, device=dev)
Cva = torch.tensor(c_va, device=dev)
Cte = torch.tensor(c_te, device=dev)
N_TR, N_VA = len(Xtr), len(Xva)

torch.manual_seed(43)
den = TrajDenoiser(ch=192, n_blocks=8, dilations=(1, 2, 4, 1, 2, 4, 1, 2)).to(dev)
T = 100
betas = make_diffusion_betas(T, "cosine").to(dev)
ab = torch.cumprod(1.0 - betas, dim=0)
opt = torch.optim.AdamW(den.parameters(), lr=2e-4, weight_decay=1e-5)
n_steps = 200 if QUICK else 9000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
g_mon = torch.Generator(device=dev).manual_seed(777)
val_t = (torch.arange(N_VA, device=dev) * T // N_VA).long()
val_t = val_t.clamp(max=T - 1)
val_noise = torch.randn(N_VA, TRAJ_LEN, ACTION_DIM, generator=g_mon, device=dev)
val_xt = q_sample(Xva, val_t, val_noise, ab)
best = (1e9, -1, None)
bs = 64
t0 = time.time()
loss_hist = []
print("params", count_params(den), "n_steps", n_steps, flush=True)
for step in range(n_steps):
    den.train()
    idx = torch.randint(0, N_TR, (bs,), device=dev)
    t = torch.randint(0, T, (bs,), device=dev)
    noise = torch.randn(bs, TRAJ_LEN, ACTION_DIM, device=dev)
    x_t = q_sample(Xtr[idx], t, noise, ab)
    eps = den(x_t, t, Ctr[idx])
    loss = ((eps - noise) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    loss_hist.append(float(loss.detach()))
    if (step + 1) % (100 if QUICK else 500) == 0 or step == 0:
        den.eval()
        with torch.no_grad():
            ve = float(((den(val_xt, val_t, Cva) - val_noise) ** 2).mean())
        if ve < best[0]:
            best = (ve, step, copy.deepcopy(den.state_dict()))
        print(f"  step {step+1:5d} train_eps_mse {np.mean(loss_hist[-500:]):.4f} val_eps_mse {ve:.4f} "
              f"best {best[0]:.4f}@{best[1]} elapsed {time.time()-t0:.0f}s", flush=True)
den.load_state_dict(best[2])
den.eval()
train_time = time.time() - t0
print(f"DP v2 done: params {count_params(den)} best val_eps_mse {best[0]:.5f} @ {best[1]} time {train_time:.1f}s", flush=True)
torch.save({"state_dict": den.state_dict(),
            "config": {"ch": 192, "n_blocks": 8, "dilations": [1, 2, 4, 1, 2, 4, 1, 2]},
            "betas": betas.cpu(), "alphas_cumprod": ab.cpu(),
            "act_mean": act_mean, "act_std": act_std, "cond_mean": cond_mean, "cond_std": cond_std},
           os.path.join(ROOT, "ckpts", "diffusion_v2.pt"))


def bench_ms(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def eval_ddim_multi(steps, seeds=(999, 1000, 1001), clip=3.0):
    mses = []
    for sd in seeds:
        p = ddim_sample(den, Cva, ab, steps=steps, generator=torch.Generator(device=dev).manual_seed(sd), clip_denoise=clip)
        mses.append(float(((p - Xva) ** 2).mean()))
    return float(np.mean(mses)), float(np.std(mses)), mses


samples = {}
for st in [100, 20, 10, 4, 2]:
    m, s, allm = eval_ddim_multi(st)
    lat = bench_ms(lambda: ddim_sample(den, Cva[:1], ab, steps=st, generator=torch.Generator(device=dev).manual_seed(1), clip_denoise=3.0),
                   warmup=5, iters=30)
    samples[f"ddim_{st}"] = {"sampling_steps": st, "val_mse_norm_mean3seeds": m, "val_mse_norm_std3seeds": s,
                             "val_mse_norm_seeds": allm, "latency_ms_per_traj_b1": round(lat, 3),
                             "clip_denoise": 3.0}
    print(f"  ddim_{st}: mse_mean {m:.5f} ± {s:.5f} lat {lat:.2f} ms", flush=True)
# DDPM 100 (ancestral)
ms = []
for sd in (999, 1000, 1001):
    p = ddpm_sample(den, Cva, betas, generator=torch.Generator(device=dev).manual_seed(sd), clip_denoise=3.0)
    ms.append(float(((p - Xva) ** 2).mean()))
lat = bench_ms(lambda: ddpm_sample(den, Cva[:1], betas, generator=torch.Generator(device=dev).manual_seed(1), clip_denoise=3.0), warmup=2, iters=10)
samples["ddpm_100"] = {"sampling_steps": 100, "val_mse_norm_mean3seeds": float(np.mean(ms)), "val_mse_norm_std3seeds": float(np.std(ms)),
                       "val_mse_norm_seeds": ms, "latency_ms_per_traj_b1": round(lat, 3), "clip_denoise": 3.0}
print(f"  ddpm_100: mse_mean {np.mean(ms):.5f} lat {lat:.2f} ms", flush=True)

# predictions for physical test conditions
preds = {}
for nm, st in [("dp_ddim20", 20), ("dp_ddim10", 10), ("dp_ddim4", 4)]:
    gen_t = torch.Generator(device=dev).manual_seed(2026)
    p = ddim_sample(den, Cte, ab, steps=st, generator=gen_t, clip_denoise=3.0)
    raw = p.cpu().numpy() * act_std[None, None, :] + act_mean[None, None, :]
    preds[nm] = raw.astype(np.float32)
    # also val MSE on the exact same seed=2026 for reference
    pv = ddim_sample(den, Cva, ab, steps=st, generator=torch.Generator(device=dev).manual_seed(2026), clip_denoise=3.0)
    samples[f"ddim_{st}"]["val_mse_norm_seed2026"] = float(((pv - Xva) ** 2).mean())

np.savez(os.path.join(ROOT, "out", "dp_v2_preds.npz"), cond_test=cond_test.astype(np.float32), **preds)
res = {
    "params": count_params(den), "ch": 192, "n_blocks": 8, "n_diffusion_steps": T, "schedule": "cosine",
    "train_steps": n_steps, "batch_size": bs, "lr": 2e-4, "train_time_s": round(train_time, 1),
    "best_step": best[1], "best_val_eps_mse": best[0], "samples": samples,
    "note": "v2 retrain; sampling uses clamped x0 (|x0|<=3) because cosine T=100 has beta_99=0.999",
}
with open(os.path.join(ROOT, "out", "dp_v2.json"), "w") as f:
    json.dump(res, f, indent=2)
print("saved dp_v2.json / dp_v2_preds.npz", flush=True)
