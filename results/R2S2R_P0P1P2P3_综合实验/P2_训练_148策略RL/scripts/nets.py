# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 27
ACT_DIM = 6

OBS_MEAN = np.array([
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    -0.15, 0.0, 0.15,
    0.5,
    0.0, 0.0, 0.0,
    0.25, 0.0,
    0.065, 0.005,
    0.05,
    0.0,
    0.7,
    0.0,
], dtype=np.float32)
OBS_SCALE = np.array([
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    0.35, 0.20, 0.12,
    0.5,
    0.25, 0.20, 0.15,
    0.30, 0.20,
    0.03, 0.035,
    0.08,
    0.35,
    0.50,
    0.80,
], dtype=np.float32)


def norm_obs_np(o):
    return np.clip((o - OBS_MEAN) / OBS_SCALE, -10.0, 10.0).astype(np.float32)


class Actor(nn.Module):
    def __init__(self, hidden=256, log_std_init=-0.5):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.mu = nn.Linear(hidden, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), float(log_std_init)))
        for m in (self.fc1, self.fc2):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        nn.init.zeros_(self.mu.bias)
        self.register_buffer("obs_mean", torch.from_numpy(OBS_MEAN.copy()))
        self.register_buffer("obs_scale", torch.from_numpy(OBS_SCALE.copy()))

    def norm(self, obs):
        return ((obs - self.obs_mean) / self.obs_scale).clamp(-10.0, 10.0)

    def forward(self, obs):
        x = self.norm(obs)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.mu(x), self.log_std


class Critic(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1)
        for m in (self.fc1, self.fc2):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.v.weight, gain=1.0)
        nn.init.zeros_(self.v.bias)
        self.register_buffer("obs_mean", torch.from_numpy(OBS_MEAN.copy()))
        self.register_buffer("obs_scale", torch.from_numpy(OBS_SCALE.copy()))

    def forward(self, obs):
        x = ((obs - self.obs_mean) / self.obs_scale).clamp(-10.0, 10.0)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.v(x).squeeze(-1)


def actor_to_numpy(actor):
    """Export actor as plain float64 numpy weights for torch-free worker processes."""
    return {
        "obs_mean": OBS_MEAN.astype(np.float64),
        "obs_scale": OBS_SCALE.astype(np.float64),
        "W1": actor.fc1.weight.detach().cpu().numpy().astype(np.float64),
        "b1": actor.fc1.bias.detach().cpu().numpy().astype(np.float64),
        "W2": actor.fc2.weight.detach().cpu().numpy().astype(np.float64),
        "b2": actor.fc2.bias.detach().cpu().numpy().astype(np.float64),
        "Wmu": actor.mu.weight.detach().cpu().numpy().astype(np.float64),
        "bmu": actor.mu.bias.detach().cpu().numpy().astype(np.float64),
    }


def numpy_actor_det(weights, obs):
    """Deterministic action (clipped mu) for a batch of obs (N,27)."""
    x = np.clip((obs.astype(np.float64) - weights["obs_mean"]) / weights["obs_scale"], -10.0, 10.0)
    x = np.tanh(x @ weights["W1"].T + weights["b1"])
    x = np.tanh(x @ weights["W2"].T + weights["b2"])
    mu = x @ weights["Wmu"].T + weights["bmu"]
    return np.clip(mu, -1.0, 1.0).astype(np.float32)


def save_ckpt(path, actor, critic=None, meta=None):
    d = {"actor": actor.state_dict()}
    if critic is not None:
        d["critic"] = critic.state_dict()
    d["meta"] = meta or {}
    torch.save(d, path)


def load_actor(path, map_location="cpu"):
    d = torch.load(path, map_location=map_location, weights_only=False)
    a = Actor()
    a.load_state_dict(d["actor"])
    a.eval()
    return a, d.get("meta", {}), d
