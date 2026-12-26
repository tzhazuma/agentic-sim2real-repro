# -*- coding: utf-8 -*-
"""Model definitions for P2 action-decoding comparison (BC-MLP / Diffusion Policy / Tokenized AR GPT).

All models operate on per-dimension normalized actions:
    x_norm = (seq - act_mean) / act_std        shape (T=80, D=7)
with cond normalized by the dataset cond_mean / cond_std.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAJ_LEN = 80
ACTION_DIM = 7
COND_DIM = 4


def sinusoidal_embedding(t, dim):
    """Sinusoidal embedding. t: (N,) tensor -> (N, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(1, half - 1))
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


# --------------------------------------------------------------------------------------
# 1) BC-MLP baseline: per-timestep MLP on [cond, time index] -> action(7)
# --------------------------------------------------------------------------------------
class BCMLP(nn.Module):
    def __init__(self, cond_dim=COND_DIM, act_dim=ACTION_DIM, traj_len=TRAJ_LEN, hidden=256, n_layers=4):
        super().__init__()
        self.traj_len = traj_len
        self.cond_enc = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.time_enc = nn.Sequential(nn.Linear(64, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        layers = []
        d = 2 * hidden
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, act_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, cond, t_idx=None):
        """cond: (B, cond_dim); t_idx: (B, T) long or None (all 0..T-1). Returns (B, T, act_dim)."""
        B = cond.shape[0]
        if t_idx is None:
            t_idx = torch.arange(self.traj_len, device=cond.device)[None].expand(B, -1)
        T = t_idx.shape[1]
        c = self.cond_enc(cond)[:, None, :].expand(B, T, -1)
        te = self.time_enc(sinusoidal_embedding(t_idx.reshape(-1), 64)).view(B, T, -1)
        return self.mlp(torch.cat([c, te], dim=-1))


# --------------------------------------------------------------------------------------
# 2) Conditional Diffusion Policy: 1D temporal conv denoiser (FiLM on cond + diffusion step)
# --------------------------------------------------------------------------------------
class FiLMResBlock1d(nn.Module):
    def __init__(self, ch, cond_ch, kernel=3, dilation=1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation)
        self.film = nn.Linear(cond_ch, 2 * ch)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation)

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x)))
        g, b = self.film(c).chunk(2, dim=-1)
        h = h * (1.0 + g[..., None]) + b[..., None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class TrajDenoiser(nn.Module):
    """Noise predictor eps_theta(x_t, t, cond) for (T, 7) trajectories."""

    def __init__(self, act_dim=ACTION_DIM, cond_dim=COND_DIM, traj_len=TRAJ_LEN,
                 ch=160, n_blocks=6, dilations=(1, 2, 4, 1, 2, 4)):
        super().__init__()
        self.traj_len = traj_len
        self.inp = nn.Conv1d(act_dim, ch, 1)
        self.t_mlp = nn.Sequential(nn.Linear(64, ch), nn.SiLU(), nn.Linear(ch, ch))
        self.c_mlp = nn.Sequential(nn.Linear(cond_dim, ch), nn.SiLU(), nn.Linear(ch, ch))
        self.blocks = nn.ModuleList([FiLMResBlock1d(ch, ch, dilation=d) for d in dilations[:n_blocks]])
        self.out_norm = nn.GroupNorm(8, ch)
        self.out = nn.Conv1d(ch, act_dim, 1)

    def forward(self, x, t, cond):
        """x: (B, T, act_dim) noisy actions; t: (B,) long diffusion step; cond: (B, cond_dim)."""
        h = self.inp(x.transpose(1, 2))
        c = self.t_mlp(sinusoidal_embedding(t.float(), 64)) + self.c_mlp(cond)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(F.silu(self.out_norm(h))).transpose(1, 2)


def make_diffusion_betas(n_steps=100, kind="cosine"):
    if kind == "cosine":
        s = 0.008
        ts = torch.linspace(0.0, float(n_steps), n_steps + 1, dtype=torch.float64)
        ab = torch.cos(((ts / n_steps) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
        ab = ab / ab[0]
        betas = torch.clamp(1.0 - ab[1:] / ab[:-1], 1e-5, 0.999)
    else:
        betas = torch.linspace(1e-4, 0.02, n_steps, dtype=torch.float64)
    return betas.float()


def q_sample(x0, t, noise, alphas_cumprod):
    a = alphas_cumprod[t][:, None, None]
    return a.sqrt() * x0 + (1.0 - a).sqrt() * noise


@torch.no_grad()
def ddpm_sample(denoiser, cond, betas, generator=None, clip_denoise=3.0):
    """Ancestral DDPM sampling (all T steps) with clipped x0 estimate. Returns x0_hat (normalized)."""
    T = betas.shape[0]
    device = cond.device
    B = cond.shape[0]
    alphas = 1.0 - betas
    ab = torch.cumprod(alphas, dim=0)
    x = torch.randn((B, TRAJ_LEN, ACTION_DIM), generator=generator, device=device)
    for ti in range(T - 1, -1, -1):
        tb = torch.full((B,), ti, dtype=torch.long, device=device)
        eps = denoiser(x, tb, cond)
        ab_t = ab[ti]
        x0 = (x - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt()
        if clip_denoise is not None:
            x0 = x0.clamp(-clip_denoise, clip_denoise)
        if ti == 0:
            x = x0
        else:
            a_t = alphas[ti]
            ab_prev = ab[ti - 1]
            beta_t = betas[ti]
            mean = (ab_prev.sqrt() * beta_t / (1.0 - ab_t)) * x0 + (a_t.sqrt() * (1.0 - ab_prev) / (1.0 - ab_t)) * x
            var = beta_t * (1.0 - ab_prev) / (1.0 - ab_t)
            z = torch.randn(x.shape, generator=generator, device=device)
            x = mean + var.sqrt() * z
    return x


@torch.no_grad()
def ddim_sample(denoiser, cond, alphas_cumprod, steps=20, generator=None, clip_denoise=3.0):
    """Deterministic DDIM sampling (eta=0) with clipped x0 estimate. Returns x0_hat (normalized)."""
    T = alphas_cumprod.shape[0]
    device = cond.device
    B = cond.shape[0]
    x = torch.randn((B, TRAJ_LEN, ACTION_DIM), generator=generator, device=device)
    if steps >= T:
        grid = torch.arange(T - 1, -1, -1, device=device)
    else:
        grid = torch.linspace(T - 1, 0, steps + 1, device=device).round().long()
    for i in range(len(grid) - 1):
        t_cur, t_next = int(grid[i]), int(grid[i + 1])
        ab_t = alphas_cumprod[t_cur]
        eps = denoiser(x, torch.full((B,), t_cur, dtype=torch.long, device=device), cond)
        x0 = (x - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt()
        if clip_denoise is not None:
            x0 = x0.clamp(-clip_denoise, clip_denoise)
        if t_next == 0:
            x = x0
        else:
            ab_n = alphas_cumprod[t_next]
            eps_hat = (x - ab_t.sqrt() * x0) / (1.0 - ab_t).sqrt()
            x = ab_n.sqrt() * x0 + (1.0 - ab_n).sqrt() * eps_hat
    return x


# --------------------------------------------------------------------------------------
# 3) Tokenizers
# --------------------------------------------------------------------------------------
PAD_ID = 0
BOS_ID = 1
ACTION_TOKEN_OFFSET = 2


class UniformBinTokenizer:
    """V1: per-dimension uniform bin quantization over the train min/max range (normalized space)."""

    def __init__(self, B, lo, hi):
        self.B = int(B)
        self.lo = np.asarray(lo, dtype=np.float32)
        self.hi = np.asarray(hi, dtype=np.float32)
        self.vocab_size = ACTION_TOKEN_OFFSET + ACTION_DIM * self.B

    @property
    def token_len(self):
        return TRAJ_LEN * ACTION_DIM

    def encode(self, x_norm):
        """x_norm: (N, T, 7) -> token ids (N, T*7) int64 (ids = 2 + dim*B + bin)."""
        x = np.asarray(x_norm, dtype=np.float32)
        N, T, D = x.shape
        u = (x - self.lo[None, None]) / np.maximum(self.hi - self.lo, 1e-6)[None, None]
        bins = np.clip(np.floor(u * self.B), 0, self.B - 1).astype(np.int64)
        ids = ACTION_TOKEN_OFFSET + bins + self.B * np.arange(D)[None, None, :]
        return ids.reshape(N, T * D)

    def decode(self, ids):
        """ids: (N, T*7) -> (N, T, 7) float32 normalized actions."""
        ids = np.asarray(ids, dtype=np.int64).reshape(-1, TRAJ_LEN, ACTION_DIM)
        bins = (ids - ACTION_TOKEN_OFFSET) % self.B
        dims = (ids - ACTION_TOKEN_OFFSET) // self.B
        vals = (bins.astype(np.float32) + 0.5) / self.B
        return (self.lo[None, None] + vals * (self.hi - self.lo)[None, None]).astype(np.float32)

    def state_dict(self):
        return {"type": "uniform_bin", "B": self.B, "lo": self.lo.tolist(), "hi": self.hi.tolist(), "vocab_size": self.vocab_size}

    @classmethod
    def from_state_dict(cls, d):
        return cls(d["B"], np.array(d["lo"], dtype=np.float32), np.array(d["hi"], dtype=np.float32))


class VQTokenizer:
    """V2: vector-quantized codebook over chunks of `chunk` consecutive action vectors (normalized space)."""

    def __init__(self, K, chunk, codebook):
        self.K = int(K)
        self.chunk = int(chunk)
        self.codebook = np.asarray(codebook, dtype=np.float32)  # (K, chunk*7)
        self.vocab_size = ACTION_TOKEN_OFFSET + self.K

    @property
    def token_len(self):
        return TRAJ_LEN // self.chunk

    def _chunks(self, x):
        N, T, D = x.shape
        c = self.chunk
        return x.reshape(N, T // c, c * D)

    def encode(self, x_norm):
        ch = self._chunks(np.asarray(x_norm, dtype=np.float32))  # (N, L, c*D)
        diff = ch[:, :, None, :] - self.codebook[None, None, :, :]
        idx = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
        return (ACTION_TOKEN_OFFSET + idx).astype(np.int64)

    def decode(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        idx = ids - ACTION_TOKEN_OFFSET
        v = self.codebook[idx]  # (N, L, c*D)
        N, L, _ = v.shape
        return v.reshape(N, L * self.chunk, ACTION_DIM).astype(np.float32)

    def state_dict(self):
        return {"type": "vq", "K": self.K, "chunk": self.chunk, "vocab_size": self.vocab_size,
                "codebook": self.codebook.tolist()}

    @classmethod
    def from_state_dict(cls, d):
        return cls(d["K"], d["chunk"], np.array(d["codebook"], dtype=np.float32))


def kmeans_torch(data, K, n_iters=60, seed=0, device="cuda"):
    """Simple k-means++ init + Lloyd iterations on GPU/CPU. data: (N, D) float tensor."""
    g = torch.Generator(device=data.device).manual_seed(seed)
    N, D = data.shape
    # k-means++ init
    idx0 = torch.randint(0, N, (1,), generator=g, device=data.device)
    centers = [data[idx0[0]]]
    d2 = torch.sum((data - centers[0]) ** 2, dim=1)
    for _ in range(1, K):
        probs = d2 / torch.clamp(d2.sum(), min=1e-12)
        idx = torch.multinomial(probs, 1, generator=g)
        centers.append(data[idx[0]])
        d2 = torch.minimum(d2, torch.sum((data - centers[-1]) ** 2, dim=1))
    C = torch.stack(centers, dim=0)  # (K, D)
    for _ in range(n_iters):
        # assign in chunks to save memory
        assign = torch.empty(N, dtype=torch.long, device=data.device)
        for s in range(0, N, 4096):
            dd = torch.cdist(data[s:s + 4096], C)
            assign[s:s + 4096] = dd.argmin(dim=1)
        newC = C.clone()
        counts = torch.zeros(K, device=data.device)
        for k in range(K):
            mask = assign == k
            cnt = mask.sum()
            counts[k] = cnt
            if cnt > 0:
                newC[k] = data[mask].mean(dim=0)
        # revive empty clusters
        empty = (counts == 0).nonzero(as_tuple=False).flatten()
        for k in empty[:max(1, K // 50)]:
            ridx = torch.randint(0, N, (1,), generator=g, device=data.device)[0]
            newC[k] = data[ridx]
        if torch.allclose(newC, C, atol=1e-5):
            C = newC
            break
        C = newC
    return C.detach().cpu().numpy()


# --------------------------------------------------------------------------------------
# 4) Causal GPT (4 layers, d_model 256) for next-token prediction / generation
# --------------------------------------------------------------------------------------
class GPTBlock(nn.Module):
    def __init__(self, d_model, n_head, mlp_ratio=4):
        super().__init__()
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_ratio * d_model)
        self.fc2 = nn.Linear(mlp_ratio * d_model, d_model)

    def forward(self, x, kv_cache=None, return_kv=False):
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        if kv_cache is not None:
            pk, pv = kv_cache
            if pk is not None:
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            new_cache = (k, v)
        else:
            new_cache = (k, v) if return_kv else None
        Klen = k.shape[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if T > 1:
            # query i (0..T-1) may attend to keys 0 .. (Klen - T + i)
            key_pos = torch.arange(Klen, device=x.device)[None, :]
            q_pos = torch.arange(T, device=x.device)[:, None] + (Klen - T)
            mask = key_pos > q_pos
            att = att.masked_fill(mask[None, None], float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x, new_cache


class CausalGPT(nn.Module):
    def __init__(self, vocab_size, cond_dim=COND_DIM, d_model=256, n_layer=4, n_head=4,
                 max_tokens=600, n_prefix=5):
        super().__init__()
        self.n_prefix = n_prefix  # 4 cond tokens + 1 BOS token
        self.cond_proj = nn.Linear(cond_dim, (n_prefix - 1) * d_model)
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.max_tokens = max_tokens
        self.pos_emb = nn.Embedding(n_prefix + max_tokens, d_model)
        self.blocks = nn.ModuleList([GPTBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def _prefix(self, cond):
        B = cond.shape[0]
        c = self.cond_proj(cond).view(B, self.n_prefix - 1, -1)
        bos = self.bos.expand(B, 1, -1)
        return torch.cat([c, bos], dim=1) + self.pos_emb.weight[:self.n_prefix][None]

    def forward(self, cond, tokens):
        """Teacher-forced next-token logits. tokens: (B, L) target token ids. Returns logits (B, L, V)."""
        B, L = tokens.shape
        x = self._prefix(cond)
        emb = self.tok_emb(tokens[:, :-1]) + self.pos_emb.weight[self.n_prefix:self.n_prefix + L - 1][None]
        x = torch.cat([x, emb], dim=1)
        for blk in self.blocks:
            x, _ = blk(x, None)
        h = self.ln_f(x[:, self.n_prefix - 1:])
        return self.head(h)

    @torch.no_grad()
    def generate(self, cond, n_tokens, temperature=0.0, generator=None):
        """Autoregressive generation with KV cache. Greedy when temperature == 0. Returns (B, n_tokens)."""
        B = cond.shape[0]
        x = self._prefix(cond)
        caches = []
        for blk in self.blocks:
            x, kv = blk(x, None, return_kv=True)
            caches.append(kv)
        logits = self.head(self.ln_f(x[:, -1]))
        out = []
        pos = self.n_prefix
        for i in range(n_tokens):
            if temperature <= 0.0:
                tok = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                tok = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            out.append(tok)
            if i == n_tokens - 1:
                break
            e = self.tok_emb(tok)[:, None, :] + self.pos_emb.weight[pos][None, None, :]
            h = e
            for b, blk in enumerate(self.blocks):
                h, caches[b] = blk(h, caches[b])
            logits = self.head(self.ln_f(h[:, -1]))
            pos += 1
        return torch.stack(out, dim=1)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))
