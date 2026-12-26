# -*- coding: utf-8 -*-
"""5-step smoke tests for all model families on 149 GPU1."""
import os, sys, time
import numpy as np
import torch

ROOT = "/tmp/r2s2r_149_diff"
sys.path.insert(0, ROOT)
from models_def import (BCMLP, TrajDenoiser, CausalGPT, UniformBinTokenizer, VQTokenizer,
                        make_diffusion_betas, q_sample, ddim_sample, ddpm_sample, kmeans_torch,
                        TRAJ_LEN, ACTION_DIM, count_params)

dev = "cuda"
print("torch", torch.__version__, "cuda avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))

d = np.load(os.path.join(ROOT, "data", "expert_full.npz"))
seq_tr = d["seq_train"].astype(np.float32)
seq_va = d["seq_val"].astype(np.float32)
cond_tr = d["cond_train"].astype(np.float32)
cond_va = d["cond_val"].astype(np.float32)
mu = seq_tr.reshape(-1, 7).mean(0)
sd = np.maximum(seq_tr.reshape(-1, 7).std(0), 0.02).astype(np.float32)
x_tr = (seq_tr - mu) / sd
x_va = (seq_va - mu) / sd
cm = d["cond_mean"].astype(np.float32); cs = d["cond_std"].astype(np.float32)
c_tr = (cond_tr - cm) / cs
c_va = (cond_va - cm) / cs

# ---- 1) BC-MLP
torch.manual_seed(0)
bc = BCMLP().to(dev)
opt = torch.optim.AdamW(bc.parameters(), lr=1e-3)
xt = torch.tensor(x_tr, device=dev); ct = torch.tensor(c_tr, device=dev)
losses = []
for step in range(5):
    opt.zero_grad()
    out = bc(ct)
    loss = ((out - xt) ** 2).mean()
    loss.backward(); opt.step()
    losses.append(float(loss))
print("BCMLP params", count_params(bc), "loss", [round(v, 4) for v in losses], "out shape", tuple(out.shape))

# ---- 2) Diffusion
torch.manual_seed(0)
den = TrajDenoiser().to(dev)
betas = make_diffusion_betas(100, "cosine").to(dev)
ab = torch.cumprod(1 - betas, dim=0)
opt = torch.optim.AdamW(den.parameters(), lr=2e-4)
losses = []
for step in range(5):
    opt.zero_grad()
    idx = torch.randint(0, len(xt), (32,), device=dev)
    t = torch.randint(0, 100, (32,), device=dev)
    noise = torch.randn(32, TRAJ_LEN, ACTION_DIM, device=dev)
    x_t = q_sample(xt[idx], t, noise, ab)
    eps = den(x_t, t, ct[idx])
    loss = ((eps - noise) ** 2).mean()
    loss.backward(); opt.step()
    losses.append(float(loss))
print("Denoiser params", count_params(den), "loss", [round(v, 4) for v in losses], "eps shape", tuple(eps.shape))
torch.cuda.synchronize(); t0 = time.time()
s20 = ddim_sample(den, ct[:4], ab, steps=20)
torch.cuda.synchronize()
print("ddim20 shape", tuple(s20.shape), "time for 4 traj %.1f ms" % ((time.time() - t0) * 1000))
s4 = ddim_sample(den, ct[:4], ab, steps=4)
print("ddim4 shape", tuple(s4.shape))

# ---- 3) Tokenizers
tok = UniformBinTokenizer(16, x_tr.min(axis=(0, 1)), x_tr.max(axis=(0, 1)))
ids = tok.encode(x_tr[:8])
dec = tok.decode(ids)
print("V1-B16 vocab", tok.vocab_size, "token_len", tok.token_len, "ids", tuple(ids.shape), "recon mse", float(((dec - x_tr[:8]) ** 2).mean()))
tok64 = UniformBinTokenizer(64, x_tr.min(axis=(0, 1)), x_tr.max(axis=(0, 1)))
print("V1-B64 vocab", tok64.vocab_size, "recon mse", float(((tok64.decode(tok64.encode(x_tr)) - x_tr) ** 2).mean()))

# VQ chunk=4 K=256
chunks = x_tr.reshape(len(x_tr), 80 // 4, 4 * 7)
flat = torch.tensor(chunks.reshape(-1, 28), device=dev)
t0 = time.time()
cb = kmeans_torch(flat, 256, n_iters=30, seed=0, device=dev)
print("kmeans c4 256 wall %.1fs" % (time.time() - t0), cb.shape)
vq = VQTokenizer(256, 4, cb)
ids_vq = vq.encode(x_tr[:8])
dec_vq = vq.decode(ids_vq)
print("VQ c4 K256 vocab", vq.vocab_size, "token_len", vq.token_len, "recon mse", float(((dec_vq - x_tr[:8]) ** 2).mean()))

# ---- 4) GPT
torch.manual_seed(0)
g = CausalGPT(tok.vocab_size).to(dev)
opt = torch.optim.AdamW(g.parameters(), lr=3e-4)
ids_t = torch.tensor(ids, device=dev)
losses = []
for step in range(5):
    opt.zero_grad()
    logits = g(ct[:8], ids_t)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, tok.vocab_size), ids_t.reshape(-1))
    loss.backward(); opt.step()
    losses.append(float(loss))
print("GPT params", count_params(g), "loss", [round(v, 4) for v in losses], "logits", tuple(logits.shape))
torch.cuda.synchronize(); t0 = time.time()
gen = g.generate(ct[:1], 30)
torch.cuda.synchronize()
print("greedy gen 30 tok shape", tuple(gen.shape), "time %.1f ms" % ((time.time() - t0) * 1000))
print("SMOKE OK")
