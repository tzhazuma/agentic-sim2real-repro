# -*- coding: utf-8 -*-
"""P2 training on 149 RTX 5090 GPU1: BC-MLP, Diffusion Policy, Tokenizer+AR GPT ablations.

Runs in /tmp/r2s2r_149_diff with CUDA_VISIBLE_DEVICES=1.
Saves metrics to out/results_149.json, predictions to out/pred_seqs.npz, small ckpts to ckpts/.
"""
import os, sys, json, time, math, copy, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "/tmp/r2s2r_149_diff"
sys.path.insert(0, ROOT)
from models_def import (BCMLP, TrajDenoiser, CausalGPT, UniformBinTokenizer, VQTokenizer,
                        make_diffusion_betas, q_sample, ddim_sample, ddpm_sample, kmeans_torch,
                        TRAJ_LEN, ACTION_DIM, COND_DIM, count_params)

torch.manual_seed(1234)
np.random.seed(1234)
dev = "cuda"
QUICK = os.environ.get("P2_QUICK", "0") == "1"
assert torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0)
print("=" * 70)
print("GPU:", GPU_NAME, "| torch", torch.__version__, "| cuda", torch.version.cuda)
print("=" * 70, flush=True)

# ------------------------------------------------------------------ data
d = np.load(os.path.join(ROOT, "data", "expert_full.npz"))
seq_tr = d["seq_train"].astype(np.float32)   # (357, 80, 7)
seq_va = d["seq_val"].astype(np.float32)     # (63, 80, 7)
seq_ex = d["seq_extra"].astype(np.float32)   # (200, 80, 7)
cond_tr = d["cond_train"].astype(np.float32)  # (357, 4)
cond_va = d["cond_val"].astype(np.float32)    # (63, 4)
cond_ex = d["cond_extra"].astype(np.float32)  # (200, 4)
cond_mean = d["cond_mean"].astype(np.float32)
cond_std = d["cond_std"].astype(np.float32)

cond_test = np.concatenate([cond_va, cond_ex], axis=0)   # (263, 4)
seq_test_expert = np.concatenate([seq_va, seq_ex], axis=0)  # (263, 80, 7)

act_mean = seq_tr.reshape(-1, ACTION_DIM).mean(0).astype(np.float32)
act_std = np.maximum(seq_tr.reshape(-1, ACTION_DIM).std(0), 0.02).astype(np.float32)

x_tr = ((seq_tr - act_mean) / act_std).astype(np.float32)
x_va = ((seq_va - act_mean) / act_std).astype(np.float32)
x_te = ((seq_test_expert - act_mean) / act_std).astype(np.float32)
c_tr = ((cond_tr - cond_mean) / cond_std).astype(np.float32)
c_va = ((cond_va - cond_mean) / cond_std).astype(np.float32)
c_te = ((cond_test - cond_mean) / cond_std).astype(np.float32)

Xtr = torch.tensor(x_tr, device=dev)   # (357,80,7)
Xva = torch.tensor(x_va, device=dev)
Xte = torch.tensor(x_te, device=dev)
Ctr = torch.tensor(c_tr, device=dev)
Cva = torch.tensor(c_va, device=dev)
Cte = torch.tensor(c_te, device=dev)

N_TR, N_VA, N_TE = len(Xtr), len(Xva), len(Xte)
print(f"data: train {N_TR}, val {N_VA}, test(phys) {N_TE}")
print("act_mean", np.round(act_mean, 4), "act_std", np.round(act_std, 4), flush=True)

RES = {
    "platform": {
        "gpu_name": GPU_NAME,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_GB": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    },
    "data": {
        "n_train": N_TR, "n_val": N_VA, "n_extra_test": len(cond_ex),
        "seq_len": TRAJ_LEN, "action_dim": ACTION_DIM,
        "act_mean": act_mean.tolist(), "act_std": act_std.tolist(),
        "cond_mean": cond_mean.tolist(), "cond_std": cond_std.tolist(),
        "note": "complete pick-and-place expert trajectories generated with local MuJoCo + DualPiperIK, "
                "620/620 verified physically successful under replay protocol",
    },
    "models": {},
    "tokenizers": {},
}


def bench_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def to_raw(x_norm):
    """(N,80,7) normalized -> raw action units."""
    return x_norm * act_std[None, None, :] + act_mean[None, None, :]


# ====================================================================== 1) BC-MLP
print("\n[1/3] BC-MLP training ...", flush=True)
torch.manual_seed(0)
t0 = time.time()
bc = BCMLP(hidden=256, n_layers=4).to(dev)
opt = torch.optim.AdamW(bc.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150)
EP_BC = 5 if QUICK else 150
best = (1e9, -1, None)
bs = 512
n_per = N_TR * TRAJ_LEN
for ep in range(EP_BC):
    bc.train()
    perm = torch.randperm(n_per, device=dev)
    tot = 0.0
    for s in range(0, n_per, bs):
        idx = perm[s:s + bs]
        ti = idx // TRAJ_LEN
        tt = idx % TRAJ_LEN
        pred = bc(Ctr[ti], tt[:, None])  # (B, 1, 7)
        pred = pred.reshape(-1, ACTION_DIM)
        tgt = Xtr.reshape(-1, ACTION_DIM)[idx]
        loss = ((pred - tgt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss) * len(idx)
    sched.step()
    if ep % 5 == 0 or ep == EP_BC - 1:
        bc.eval()
        with torch.no_grad():
            pv = bc(Cva)  # (63,80,7)
            vmse = float(((pv - Xva) ** 2).mean())
        if vmse < best[0]:
            best = (vmse, ep, copy.deepcopy(bc.state_dict()))
        if ep % 25 == 0:
            print(f"  ep {ep:3d} train_mse {tot/n_per:.4f} val_mse {vmse:.5f} best {best[0]:.5f}@{best[1]}", flush=True)
bc.load_state_dict(best[2])
bc.eval()
with torch.no_grad():
    pv = bc(Cva)
    bc_val_norm = float(((pv - Xva) ** 2).mean())
    bc_val_phys = float(((to_raw(pv.cpu().numpy()) - seq_va) ** 2).mean())
    pred_te = bc(Cte).cpu().numpy()  # (263,80,7) normalized
bc_lat = bench_ms(lambda: bc(Cva[:1]), warmup=20, iters=200)
bc_time = time.time() - t0
torch.save({"state_dict": bc.state_dict(), "config": {"hidden": 256, "n_layers": 4}}, os.path.join(ROOT, "ckpts", "bc_mlp.pt"))
RES["models"]["bc_mlp"] = {
    "params": count_params(bc), "train_time_s": round(bc_time, 1), "best_epoch": best[1],
    "val_mse_norm": bc_val_norm, "val_mse_phys": bc_val_phys,
    "latency_ms_per_traj_b1": round(bc_lat, 3),
    "note": "MLP(cond, sinusoidal time index) -> action per timestep; full 80x7 produced in a single forward pass",
}
print(f"  BC-MLP done: val_mse_norm {bc_val_norm:.5f} val_mse_phys {bc_val_phys:.6f} lat {bc_lat:.3f} ms ({bc_time:.1f}s)", flush=True)

# ====================================================================== 2) Diffusion Policy
print("\n[2/3] Diffusion Policy training ...", flush=True)
torch.manual_seed(1)
t0 = time.time()
den = TrajDenoiser(ch=160, n_blocks=6).to(dev)
n_diff_steps = 100
betas = make_diffusion_betas(n_diff_steps, "cosine").to(dev)
ab = torch.cumprod(1.0 - betas, dim=0)
opt = torch.optim.AdamW(den.parameters(), lr=2e-4, weight_decay=1e-5)
n_steps = 100 if QUICK else 4000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
# fixed val noise / t for eps-MSE monitoring
g_mon = torch.Generator(device=dev).manual_seed(777)
val_t = torch.randint(0, n_diff_steps, (N_VA,), generator=g_mon, device=dev)
val_noise = torch.randn(N_VA, TRAJ_LEN, ACTION_DIM, generator=g_mon, device=dev)
val_xt = q_sample(Xva, val_t, val_noise, ab)
best = (1e9, -1, None)
bs = 64
loss_hist = []
for step in range(n_steps):
    den.train()
    idx = torch.randint(0, N_TR, (bs,), device=dev)
    t = torch.randint(0, n_diff_steps, (bs,), device=dev)
    noise = torch.randn(bs, TRAJ_LEN, ACTION_DIM, device=dev)
    x_t = q_sample(Xtr[idx], t, noise, ab)
    eps = den(x_t, t, Ctr[idx])
    loss = ((eps - noise) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    loss_hist.append(float(loss.detach()))
    if (step + 1) % (50 if QUICK else 250) == 0 or step == 0:
        den.eval()
        with torch.no_grad():
            ve = float(((den(val_xt, val_t, Cva) - val_noise) ** 2).mean())
        if ve < best[0]:
            best = (ve, step, copy.deepcopy(den.state_dict()))
        print(f"  step {step+1:4d} train_eps_mse {np.mean(loss_hist[-250:]):.4f} val_eps_mse {ve:.4f} best {best[0]:.4f}@{best[1]}", flush=True)
den.load_state_dict(best[2])
den.eval()
diff_time = time.time() - t0
torch.save({"state_dict": den.state_dict(), "config": {"ch": 160, "n_blocks": 6}, "betas": betas.cpu(),
            "alphas_cumprod": ab.cpu()}, os.path.join(ROOT, "ckpts", "diffusion.pt"))


def eval_dp_sampling(kind, steps, seed=999):
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.no_grad():
        if kind == "ddpm":
            p = ddpm_sample(den, Cva, betas, generator=gen)
        else:
            p = ddim_sample(den, Cva, ab, steps=steps, generator=gen)
    return float(((p - Xva) ** 2).mean())


dp_samples = {}
for name, kind, st in [("ddpm_100", "ddpm", 100), ("ddim_20", "ddim", 20), ("ddim_10", "ddim", 10),
                       ("ddim_4", "ddim", 4), ("ddim_2", "ddim", 2)]:
    mse = eval_dp_sampling(kind, st)
    if kind == "ddpm":
        lat = bench_ms(lambda: ddpm_sample(den, Cva[:1], betas, generator=torch.Generator(device=dev).manual_seed(1)), warmup=2, iters=10)
    else:
        lat = bench_ms(lambda: ddim_sample(den, Cva[:1], ab, steps=st, generator=torch.Generator(device=dev).manual_seed(1)), warmup=5, iters=30)
    dp_samples[name] = {"val_mse_norm": mse, "latency_ms_per_traj_b1": round(lat, 3), "sampling_steps": st}
    print(f"  DP {name:9s}: val_mse_norm {mse:.5f} lat {lat:.2f} ms", flush=True)
dp_params = count_params(den)
RES["models"]["diffusion"] = {
    "params": dp_params, "train_time_s": round(diff_time, 1), "best_step": best[1],
    "val_eps_mse": best[0], "n_diffusion_steps": n_diff_steps, "schedule": "cosine",
    "samples": dp_samples,
}

# ====================================================================== 3) Tokenizers + AR GPT
print("\n[3/3] Tokenizer ablations + causal GPT training ...", flush=True)
tok_lo = x_tr.reshape(-1, ACTION_DIM).min(0)
tok_hi = x_tr.reshape(-1, ACTION_DIM).max(0)


def build_tokenizer(cfg):
    if cfg == "v1_b16":
        return UniformBinTokenizer(16, tok_lo, tok_hi), "uniform_bin", 16, None
    if cfg == "v1_b64":
        return UniformBinTokenizer(64, tok_lo, tok_hi), "uniform_bin", 64, None
    if cfg == "vq_c1_k256":
        flat = torch.tensor(x_tr.reshape(-1, ACTION_DIM), device=dev)
        cb = kmeans_torch(flat, 256, n_iters=50, seed=11, device=dev)
        return VQTokenizer(256, 1, cb), "vq", 256, 1
    if cfg == "vq_c4_k256":
        flat = torch.tensor(x_tr.reshape(N_TR, TRAJ_LEN // 4, 4 * ACTION_DIM).reshape(-1, 4 * ACTION_DIM), device=dev)
        cb = kmeans_torch(flat, 256, n_iters=50, seed=12, device=dev)
        return VQTokenizer(256, 4, cb), "vq", 256, 4
    if cfg == "vq_c4_k64":
        flat = torch.tensor(x_tr.reshape(N_TR, TRAJ_LEN // 4, 4 * ACTION_DIM).reshape(-1, 4 * ACTION_DIM), device=dev)
        cb = kmeans_torch(flat, 64, n_iters=50, seed=13, device=dev)
        return VQTokenizer(64, 4, cb), "vq", 64, 4
    raise ValueError(cfg)


TOK_CFGS = ["v1_b16", "v1_b64", "vq_c1_k256", "vq_c4_k256", "vq_c4_k64"]
tok_objects = {}
pred_seqs = {"expert": seq_test_expert.astype(np.float32)}
oracle_seqs = {}
gpt_ckpt_state = {}

for cfg in TOK_CFGS:
    print(f"\n--- tokenizer {cfg} ---", flush=True)
    tok, kind, qk, chunk = build_tokenizer(cfg)
    tok_objects[cfg] = tok
    ids_tr_np = tok.encode(x_tr)
    ids_va_np = tok.encode(x_va)
    ids_te_np = tok.encode(x_te)
    L = ids_tr_np.shape[1]
    rec_va = tok.decode(ids_va_np)
    rec_te = tok.decode(ids_te_np)
    recon_mse_norm = float(((rec_va - x_va) ** 2).mean())
    recon_mse_phys = float(((to_raw(rec_va) - seq_va) ** 2).mean())
    oracle_seqs[cfg] = to_raw(rec_te).astype(np.float32)  # tokenizer-only (oracle codes) decoded test seqs
    print(f"  vocab {tok.vocab_size} token_len {L} recon_mse_norm {recon_mse_norm:.5f} recon_mse_phys {recon_mse_phys:.6f}", flush=True)

    torch.manual_seed(2)
    g = CausalGPT(tok.vocab_size, d_model=256, n_layer=4, n_head=4, max_tokens=600, n_prefix=5).to(dev)
    g_params = count_params(g)
    ids_tr = torch.tensor(ids_tr_np, device=dev)
    ids_va = torch.tensor(ids_va_np, device=dev)
    ids_te = torch.tensor(ids_te_np, device=dev)
    opt = torch.optim.AdamW(g.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 3 if QUICK else 220
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    gbs = 32
    best = (1e9, -1, None, 0.0)
    t0 = time.time()
    for ep in range(epochs):
        g.train()
        perm = torch.randperm(N_TR, device=dev)
        tot = 0.0
        for s in range(0, N_TR, gbs):
            bi = perm[s:s + gbs]
            logits = g(Ctr[bi], ids_tr[bi])
            loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), ids_tr[bi].reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(bi)
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            g.eval()
            with torch.no_grad():
                lv = g(Cva, ids_va)
                vloss = float(F.cross_entropy(lv.reshape(-1, tok.vocab_size), ids_va.reshape(-1)))
                vacc = float((lv.argmax(-1) == ids_va).float().mean())
            if vloss < best[0]:
                best = (vloss, ep, copy.deepcopy(g.state_dict()), vacc)
    train_t = time.time() - t0
    g.load_state_dict(best[2]); g.eval()
    # teacher-forced val token accuracy / loss at best
    with torch.no_grad():
        lv = g(Cva, ids_va)
        val_nll = float(F.cross_entropy(lv.reshape(-1, tok.vocab_size), ids_va.reshape(-1)))
        val_acc = float((lv.argmax(-1) == ids_va).float().mean())
    # greedy generation on val set (batched)
    t0 = time.time()
    gen_va = g.generate(Cva, L, temperature=0.0)
    torch.cuda.synchronize()
    gen_va_time = time.time() - t0
    gen_va_np = gen_va.cpu().numpy()
    dec_va = tok.decode(gen_va_np)
    gen_va_mse_norm = float(((dec_va - x_va) ** 2).mean())
    gen_va_mse_phys = float(((to_raw(dec_va) - seq_va) ** 2).mean())
    # latency batch=1
    ttft = bench_ms(lambda: g.generate(Cva[:1], 1), warmup=5, iters=30)
    iters_full = 20 if L <= 80 else 5
    full_lat = bench_ms(lambda: g.generate(Cva[:1], L), warmup=2, iters=iters_full)
    per_tok = (full_lat - ttft) / max(1, L - 1)
    # predictions on test conds (batched greedy)
    preds_te_list = []
    with torch.no_grad():
        for s in range(0, N_TE, 64):
            gte = g.generate(Cte[s:s + 64], L, temperature=0.0)
            preds_te_list.append(gte.cpu().numpy())
    ids_gen_te = np.concatenate(preds_te_list, axis=0)
    dec_te = tok.decode(ids_gen_te)
    pred_seqs[cfg] = to_raw(dec_te).astype(np.float32)
    # token accuracy on test generated tokens vs gt (if same len)
    tok_acc_gen_va = float((gen_va_np == ids_va_np).mean())
    gpt_ckpt_state[cfg] = {"state_dict": g.state_dict(), "config": {"vocab_size": tok.vocab_size, "d_model": 256, "n_layer": 4, "n_head": 4}}
    torch.save(gpt_ckpt_state[cfg], os.path.join(ROOT, "ckpts", f"gpt_{cfg}.pt"))
    RES["tokenizers"][cfg] = {
        "type": kind, "vocab_size": tok.vocab_size, "token_len": int(L),
        "quantizer": {"B": qk} if kind == "uniform_bin" else {"K": qk, "chunk": chunk},
        "recon_mse_norm": recon_mse_norm, "recon_mse_phys": recon_mse_phys,
        "gpt_params": g_params, "gpt_train_time_s": round(train_t, 1), "best_epoch": best[1],
        "val_token_nll": val_nll, "val_token_acc_teacher_forcing": val_acc,
        "val_token_acc_greedy_gen": tok_acc_gen_va,
        "val_gen_mse_norm": gen_va_mse_norm, "val_gen_mse_phys": gen_va_mse_phys,
        "ttft_ms_b1": round(ttft, 3), "full_gen_ms_per_traj_b1": round(full_lat, 3),
        "per_token_ms_b1": round(per_tok, 3),
        "batched_val_gen_ms_per_traj": round(gen_va_time * 1000.0 / N_VA, 3),
        "generation": "greedy temperature=0, KV cache, eager PyTorch, batch=1 timing",
    }
    print(f"  GPT {cfg}: params {g_params} L {L} val_nll {val_nll:.4f} tok_acc {val_acc:.4f} "
          f"gen_val_mse_norm {gen_va_mse_norm:.5f} TTFT {ttft:.2f}ms full {full_lat:.1f}ms ({train_t:.1f}s)", flush=True)
    del g, opt
    gc.collect(); torch.cuda.empty_cache()

# save tokenizer state json
tok_json = {cfg: tok_objects[cfg].state_dict() for cfg in TOK_CFGS}
with open(os.path.join(ROOT, "out", "tokenizers.json"), "w") as f:
    json.dump(tok_json, f)

# ------------------------------------------------------------------ predictions for downstream physics
pred_seqs["bc_mlp"] = to_raw(pred_te).astype(np.float32)

# DP predictions on test conds: DDIM 20 and DDIM 4 (deterministic, fixed seed per condition set)
for nm, st in [("dp_ddim20", 20), ("dp_ddim4", 4), ("dp_ddim10", 10)]:
    gen_t = torch.Generator(device=dev).manual_seed(2026)
    with torch.no_grad():
        p_all = ddim_sample(den, Cte, ab, steps=st, generator=gen_t)
    pred_seqs[nm] = to_raw(p_all.cpu().numpy()).astype(np.float32)

for cfg in TOK_CFGS:
    pred_seqs[f"oracle_{cfg}"] = oracle_seqs[cfg]

np.savez(os.path.join(ROOT, "out", "pred_seqs.npz"),
         cond_test=cond_test, seq_test_expert=seq_test_expert, **pred_seqs)
np.savez(os.path.join(ROOT, "out", "tokenizers_arrays.npz"),
         **{f"{cfg}_codebook": (tok_objects[cfg].codebook if hasattr(tok_objects[cfg], "codebook")
                                else np.stack([tok_objects[cfg].lo, tok_objects[cfg].hi]))
            for cfg in TOK_CFGS})

RES["latency_summary_ms_per_traj_b1"] = {
    "bc_mlp_one_shot": RES["models"]["bc_mlp"]["latency_ms_per_traj_b1"],
    "dp_ddpm_100": dp_samples["ddpm_100"]["latency_ms_per_traj_b1"],
    "dp_ddim_20": dp_samples["ddim_20"]["latency_ms_per_traj_b1"],
    "dp_ddim_10": dp_samples["ddim_10"]["latency_ms_per_traj_b1"],
    "dp_ddim_4": dp_samples["ddim_4"]["latency_ms_per_traj_b1"],
    **{f"gpt_{cfg}": RES["tokenizers"][cfg]["full_gen_ms_per_traj_b1"] for cfg in TOK_CFGS},
}

with open(os.path.join(ROOT, "out", "results_149.json"), "w") as f:
    json.dump(RES, f, indent=2)

print("\nALL_DONE", flush=True)
print(json.dumps(RES["latency_summary_ms_per_traj_b1"], indent=2))
