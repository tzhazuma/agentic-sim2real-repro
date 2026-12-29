# -*- coding: utf-8 -*-
"""Route 3: VQ-VAE discrete action tokenizer (per-step 4-dim delta-EEF+grip, codebook K=256, d=64) + causal GPT
(6 layers, d=192, 6 heads) conditioned on (30-dim state = 27-dim obs + 3-dim controller ref p_ref, 84x84 topcam CNN feature)
that autoregressively predicts H=4 VQ tokens. Usage: python f2a_vqgpt.py train
"""
import os, sys, time, json, math
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from f2a_common import WORK, H_CHUNK as H

K_CODE = 256
D_CODE = 64
D_GPT = 192
NLAYER = 6
NHEAD = 6
GPT_STEPS = 2500
torch.manual_seed(0)
np.random.seed(0)
DEV = "cuda:0"


def actions_to_4d(a):
    out = np.asarray(a, dtype=np.float32)[:, :4].copy()
    out[:, 3] = np.where(out[:, 3] >= 0.0, 1.0, -1.0)
    return out


class VQVAE(nn.Module):
    def __init__(self, in_dim=4, d=D_CODE, K=K_CODE):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.codebook = nn.Parameter(torch.randn(K, d) * 0.5)
        self.dec = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, in_dim))

    def encode_idx(self, x, codebook=None):
        cb = self.codebook if codebook is None else codebook
        z = self.enc(x)
        dist = (z.unsqueeze(1) - cb.unsqueeze(0)).pow(2).sum(-1)
        idx = dist.argmin(-1)
        zq = cb[idx]
        return z, zq, idx

    def decode_idx(self, idx, codebook=None):
        cb = self.codebook if codebook is None else codebook
        return self.dec(cb[idx])


class CondGPT(nn.Module):
    def __init__(self, K=K_CODE, d=D_GPT, nlayer=NLAYER, nhead=NHEAD, state_dim=30, H=H):
        super().__init__()
        self.H = H
        self.s_proj = nn.Sequential(nn.Linear(state_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(64 * 9, d))
        self.tok_emb = nn.Embedding(K, d)
        self.pos = nn.Parameter(torch.zeros(1, 2 + H, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead, dim_feedforward=4 * d, dropout=0.05,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayer)
        self.head = nn.Linear(d, K)

    def prefix(self, s, img):
        return torch.cat([self.s_proj(s).unsqueeze(1), self.cnn(img).unsqueeze(1)], dim=1)

    def logits_from_seq(self, seq):
        T = seq.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=seq.device), diagonal=1)
        out = self.enc(seq + self.pos[:, :T], mask=mask)
        return self.head(out)

    def loss(self, s, img, codes):
        pref = self.prefix(s, img)
        emb = self.tok_emb(codes[:, :self.H - 1])
        seq = torch.cat([pref, emb], dim=1)
        logits = self.logits_from_seq(seq)[:, 1:1 + self.H, :]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), codes.reshape(-1))


class Route3Policy:
    name = "route3_vq_gpt"

    def __init__(self, ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
        self.K = ck["K"]; self.D_CODE = ck["D_CODE"]
        self.vq = VQVAE(K=self.K, d=self.D_CODE).to(DEV)
        self.vq.load_state_dict(ck["vq"])
        self.gpt = CondGPT(K=self.K, d=ck["D_GPT"], nlayer=ck["nlayer"], nhead=ck["nhead"],
                           state_dim=ck.get("state_dim", 27)).to(DEV)
        self.gpt.load_state_dict(ck["gpt"])
        self.vq.eval(); self.gpt.eval()
        self.state_mean = torch.tensor(ck["state_mean"], dtype=torch.float32, device=DEV)
        self.state_scale = torch.tensor(ck["state_scale"], dtype=torch.float32, device=DEV)
        self.H = ck["H"]
        self.use_pref = ck.get("state_dim", 27) >= 30
        self.use_cs = ck.get("state_dim", 27) >= 31
        self.cs = 0

    def reset(self):
        self.cs = 0

    def _prep_img(self, arr):
        x = torch.from_numpy(np.asarray(arr, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
        return x.to(DEV)

    def query(self, o, runner):
        img_arr = runner.render84()
        if float(o[25]) > 0.5:
            self.cs = 0
        st = [np.asarray(o, dtype=np.float32)]
        if self.use_pref:
            st.append(np.asarray(runner.r.env.p_ref, dtype=np.float32))
        if self.use_cs:
            st.append(np.array([float(self.cs)], dtype=np.float32))
        st = np.concatenate(st).astype(np.float32)
        s = (torch.tensor(st, device=DEV).unsqueeze(0) - self.state_mean) / self.state_scale
        s = s.clamp(-10, 10)
        with torch.no_grad():
            seq = self.gpt.prefix(s, self._prep_img(img_arr))
            codes = []
            for _ in range(self.H):
                logits = self.gpt.logits_from_seq(seq)[:, -1, :]
                c = logits.argmax(-1)
                codes.append(c)
                seq = torch.cat([seq, self.gpt.tok_emb(c).unsqueeze(1)], dim=1)
            codes = torch.stack(codes, dim=1)
            acts4 = self.vq.decode_idx(codes)[0].cpu().numpy()
        out = []
        for k in range(self.H):
            dx, dy, dz, g = acts4[k]
            out.append(np.array([np.clip(dx, -1, 1), np.clip(dy, -1, 1), np.clip(dz, -1, 1),
                                 1.0 if g >= 0 else -1.0, 0.0, 0.0], dtype=np.float32))
        for a in out:
            if a[3] < 0:
                self.cs += 1
            else:
                self.cs = 0
        return out


def train():
    t0 = time.time()
    d = np.load(os.path.join(WORK, "train_data.npz"))
    obs, act, img, lens = d["obs"], d["act"], d["img"], d["lens"]
    pref = d["pref"] if "pref" in d.files else np.zeros((len(obs), 3), dtype=np.float32)
    cs = d["cs"] if "cs" in d.files else np.zeros((len(obs), 1), dtype=np.float32)
    state_raw = np.concatenate([obs, pref, np.asarray(cs, dtype=np.float32).reshape(-1, 1)], axis=1).astype(np.float32)
    act4 = actions_to_4d(act)
    x_all = torch.tensor(act4, device=DEV)
    vq = VQVAE().to(DEV)
    bs = 512
    n = x_all.shape[0]
    rng = np.random.default_rng(0)
    with torch.no_grad():
        vq.codebook.copy_(vq.enc(x_all[rng.integers(0, n, size=K_CODE)]))
    opt = torch.optim.Adam(list(vq.enc.parameters()) + list(vq.dec.parameters()), lr=1e-3)
    ema_decay = 0.99
    ema_count = torch.ones(K_CODE, device=DEV)
    ema_weight = vq.codebook.detach().clone()
    for step in range(3000):
        idx = rng.integers(0, n, size=bs)
        xb = x_all[idx]
        z = vq.enc(xb)
        dist = (z.unsqueeze(1) - vq.codebook.unsqueeze(0)).pow(2).sum(-1)
        cidx = dist.argmin(-1)
        zq = vq.codebook[cidx]
        z_st = z + (zq - z).detach()
        xhat = vq.dec(z_st)
        recon = F.mse_loss(xhat, xb)
        commit = F.mse_loss(z, zq.detach())
        loss = recon + 0.25 * commit
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            onehot = torch.zeros(bs, K_CODE, device=DEV); onehot.scatter_(1, cidx[:, None], 1.0)
            cluster = onehot.sum(0)
            ema_count.mul_(ema_decay).add_(cluster, alpha=1 - ema_decay)
            ema_weight.mul_(ema_decay).add_(onehot.T @ z, alpha=1 - ema_decay)
            vq.codebook.copy_(ema_weight / ema_count.clamp_min(1e-5)[:, None])
            dead = cluster == 0
            if dead.any() and step % 100 == 0:
                rd = z[torch.randint(0, bs, (int(dead.sum()),), device=DEV)]
                vq.codebook[dead] = rd
                ema_count[dead] = 1.0
                ema_weight[dead] = rd
        if step % 500 == 0 or step == 2999:
            with torch.no_grad():
                p = torch.bincount(cidx, minlength=K_CODE).float().div(bs).clamp_min(1e-9)
                perp = float(torch.exp(-(p * p.log()).sum()))
            print(f"[vq] step {step} recon={recon.item():.5f} commit={commit.item():.5f} perplexity={perp:.1f}", flush=True)
    vq.eval()
    with torch.no_grad():
        all_codes = []
        for i in range(0, n, 4096):
            _, _, ci = vq.encode_idx(x_all[i:i + 4096])
            all_codes.append(ci)
        all_codes = torch.cat(all_codes)
        xhat = vq.decode_idx(all_codes)
        recon_full = float(F.mse_loss(xhat, x_all).item())
        print("[vq] full recon MSE", recon_full, flush=True)
    win = []
    off = 0
    for L in lens:
        L = int(L)
        for t in range(0, L - H + 1):
            win.append(off + t)
        off += L
    win = np.asarray(win)
    print(f"[gpt] n_windows={len(win)}", flush=True)
    state_mean = state_raw.mean(0).astype(np.float32)
    state_scale = np.maximum(state_raw.std(0), 1e-3).astype(np.float32)
    s_np = np.clip((state_raw - state_mean) / state_scale, -10, 10).astype(np.float32)
    img_t = torch.from_numpy(img).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    gpt = CondGPT(state_dim=state_raw.shape[1]).to(DEV)
    opt = torch.optim.AdamW(gpt.parameters(), lr=3e-4, weight_decay=1e-4)
    bs = 128
    rng = np.random.default_rng(1)
    t_g = time.time()
    for step in range(GPT_STEPS):
        wi = win[rng.integers(0, len(win), size=bs)]
        s_b = torch.from_numpy(s_np[wi]).to(DEV)
        img_b = img_t[wi].to(DEV)
        aj = np.stack([wi + j for j in range(H)], axis=1)
        a_b = x_all[torch.from_numpy(aj).reshape(-1).to(DEV)]
        with torch.no_grad():
            _, _, cidx = vq.encode_idx(a_b)
        c_b = cidx.reshape(bs, H)
        loss = gpt.loss(s_b, img_b, c_b)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == GPT_STEPS - 1:
            print(f"[gpt] step {step} loss={loss.item():.4f} elapsed={time.time()-t_g:.1f}s", flush=True)
    gpt.eval()
    with torch.no_grad():
        wi = win[:1024]
        s_b = torch.from_numpy(s_np[wi]).to(DEV)
        img_b = img_t[wi].to(DEV)
        aj = np.stack([wi + j for j in range(H)], axis=1)
        a_b = x_all[torch.from_numpy(aj).reshape(-1).to(DEV)]
        _, _, cidx = vq.encode_idx(a_b)
        c_b = cidx.reshape(len(wi), H)
        seq = gpt.prefix(s_b, img_b)
        accs = []
        for j in range(H):
            pred = gpt.logits_from_seq(seq)[:, -1, :].argmax(-1)
            accs.append(float((pred == c_b[:, j]).float().mean()))
            seq = torch.cat([seq, gpt.tok_emb(c_b[:, j]).unsqueeze(1)], dim=1)
        print("[gpt] teacher-forced token acc per step:", [round(a, 3) for a in accs], flush=True)
    ckpt = {"vq": vq.state_dict(), "gpt": gpt.state_dict(), "K": K_CODE, "D_CODE": D_CODE, "D_GPT": D_GPT,
            "nlayer": NLAYER, "nhead": NHEAD, "H": H, "state_dim": int(state_raw.shape[1]),
            "state_mean": state_mean.tolist(), "state_scale": state_scale.tolist()}
    torch.save(ckpt, os.path.join(WORK, "vqgpt_ckpt.pt"))
    meta = {"n_actions": int(n), "n_windows": int(len(win)), "K": K_CODE, "D_CODE": D_CODE,
            "vq_steps": 3000, "vq_batch": 512, "vq_lr": 1e-3, "vq_recon_mse_full": round(recon_full, 6),
            "gpt_steps": GPT_STEPS, "gpt_batch": bs, "gpt_lr": 3e-4,
            "gpt_layers": NLAYER, "gpt_d": D_GPT, "gpt_heads": NHEAD, "state_dim": int(state_raw.shape[1]),
            "state_includes_pref": True, "state_includes_close_steps": True, "teacher_forced_token_acc": [round(a, 3) for a in accs],
            "train_wall_s": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(WORK, "vqgpt_train_meta.json"), "w"), indent=2)
    print("[route3] DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
