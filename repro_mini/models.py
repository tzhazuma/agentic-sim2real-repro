"""Policies and supervised behavior-cloning loops for the lightweight benchmark.

GeomPolicy: attention-selects an anchor detection pixel, unprojects it through
the provided pinhole camera to the table plane (analytic ray-plane
intersection), then applies a learned metric residual (dx, dy, yaw) in the
world frame.  Camera geometry is thus in the action path (closed loop when the
environment executes the action and re-renders).

PixelPolicy: camera-unaware baseline; an MLP regresses the table position and
yaw directly from detections / instruction / robot-state features (camera
vector removed).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sim


class GeomPolicy(nn.Module):
    def __init__(self, in_dim=sim.OBS_DIM_GEOM, hidden=128, n_det=sim.N_DET):
        super().__init__()
        self.n_det = n_det
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.attn = nn.Linear(hidden, n_det)
        self.res = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 2))
        self.yaw = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, x, det_uv):
        h = self.trunk(x)
        logits = self.attn(h)
        probs = F.softmax(logits, dim=-1)
        hard = F.one_hot(logits.argmax(dim=-1), self.n_det).to(probs.dtype)
        w = hard + probs - probs.detach()          # straight-through hard attention
        anchor_uv = (w.unsqueeze(-1) * det_uv).sum(dim=1)
        delta = self.res(h) * 0.1
        yaw_vec = self.yaw(h)
        return anchor_uv, delta, yaw_vec, logits


class PixelPolicy(nn.Module):
    """Camera-unaware pixel baseline: same anchor attention and residual head,
    but the camera vector is removed from the input and unprojection always
    uses a fixed nominal calibration (so it cannot adapt to camera pose)."""

    def __init__(self, in_dim=sim.OBS_DIM_PIXEL, hidden=128, n_det=sim.N_DET):
        super().__init__()
        self.n_det = n_det
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.attn = nn.Linear(hidden, n_det)
        self.res = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 2))
        self.yaw = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, x, det_uv):
        h = self.trunk(x)
        logits = self.attn(h)
        probs = F.softmax(logits, dim=-1)
        hard = F.one_hot(logits.argmax(dim=-1), self.n_det).to(probs.dtype)
        w = hard + probs - probs.detach()
        anchor_uv = (w.unsqueeze(-1) * det_uv).sum(dim=1)
        delta = self.res(h) * 0.1
        yaw_vec = self.yaw(h)
        return anchor_uv, delta, yaw_vec, logits


def _to_tensors(samples, device):
    obs = np.stack([s["obs"] for s in samples]).astype(np.float32)
    det_uv = obs[:, sim.DET_START:sim.DET_START + sim.N_DET * sim.DET_DIM]
    det_uv = det_uv.reshape(-1, sim.N_DET, sim.DET_DIM)[:, :, :2].copy()
    obs_pixel = sim.pixel_obs_from_geom(obs)
    det_uv_pixel = obs_pixel[:, sim.DET_START_PIXEL:sim.DET_START_PIXEL + sim.N_DET * sim.DET_DIM]
    det_uv_pixel = det_uv_pixel.reshape(-1, sim.N_DET, sim.DET_DIM)[:, :, :2].copy()
    # pixel-baseline residual label is relative to the FIXED nominal calibration
    anchors = [s["anchor_slot"] for s in samples]
    delta_nom = []
    for i, s in enumerate(samples):
        u, v = det_uv[i, anchors[i], 0], det_uv[i, anchors[i], 1]
        p0n = sim.unproject_from_vector(sim.FIXED_NOMINAL_CAM_VEC, float(u), float(v), z_plane=0.0)
        delta_nom.append(np.asarray(s["target_xy"]) - p0n)
    return {
        "obs_geom": torch.tensor(obs, device=device),
        "obs_pixel": torch.tensor(obs_pixel, device=device),
        "det_uv": torch.tensor(det_uv, device=device),
        "det_uv_pixel": torch.tensor(det_uv_pixel, device=device),
        "anchor": torch.tensor(anchors, dtype=torch.long, device=device),
        "delta": torch.tensor(np.stack([s["delta_xy"] for s in samples]), dtype=torch.float32, device=device),
        "delta_nom": torch.tensor(np.stack(delta_nom), dtype=torch.float32, device=device),
        "xy": torch.tensor(np.stack([s["target_xy"] for s in samples]), dtype=torch.float32, device=device),
        "yaw_vec": torch.tensor(np.stack([s["yaw_vec"] for s in samples]), dtype=torch.float32, device=device),
    }


def train_policy(samples, kind, seed=0, device="cpu", epochs=450, batch_size=64,
                 lr=1.5e-3, hidden=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    tensors = _to_tensors(samples, device)
    n = len(samples)
    if kind == "geom":
        model = GeomPolicy(hidden=hidden).to(device)
    elif kind == "pixel":
        model = PixelPolicy(hidden=hidden).to(device)
    else:
        raise ValueError(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)
    bs = min(batch_size, n)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            opt.zero_grad(set_to_none=True)
            if kind == "geom":
                anchor_uv, delta, yaw_vec, logits = model(tensors["obs_geom"][idx], tensors["det_uv"][idx])
                ce = F.cross_entropy(logits, tensors["anchor"][idx])
                dl = F.mse_loss(delta / 0.1, tensors["delta"][idx] / 0.1)
                yl = F.mse_loss(yaw_vec, tensors["yaw_vec"][idx])
                loss = ce + 5.0 * dl + 0.5 * yl
            else:
                anchor_uv, delta, yaw_vec, logits = model(
                    tensors["obs_pixel"][idx], tensors["det_uv_pixel"][idx])
                ce = F.cross_entropy(logits, tensors["anchor"][idx])
                dl = F.mse_loss(delta / 0.1, tensors["delta_nom"][idx] / 0.1)
                yl = F.mse_loss(yaw_vec, tensors["yaw_vec"][idx])
                loss = ce + 5.0 * dl + 0.5 * yl
            loss.backward()
            opt.step()
        sched.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    train_time = time.perf_counter() - t0
    model.eval()
    return model, float(train_time)


@torch.no_grad()
def eval_policy(model, kind, envs, device="cpu", ood=False, eval_seed=777, batch_size=256):
    rng = np.random.default_rng(eval_seed)
    obs_list, cam_list, anchor_list = [], [], []
    for e in envs:
        if ood:
            obs, meta = sim.render_observation(
                e, rng, camera=e["eval_camera_ood"], visual=e["eval_visual_ood"], noise_scale=1.5)
        else:
            obs, meta = sim.render_observation(
                e, rng, camera=e["camera"], visual=e["visual"], noise_scale=1.0)
        obs_list.append(obs)
        cam_list.append(meta["cam_vec"])
        anchor_list.append(meta["anchor_slot"])
    obs_np = np.stack(obs_list).astype(np.float32)
    cams = np.stack(cam_list).astype(np.float32)
    model.eval()
    pred_xy, pred_yaw, pred_anchor = [], [], []
    for start in range(0, len(envs), batch_size):
        sl = slice(start, start + batch_size)
        if kind == "geom":
            ob = torch.tensor(obs_np[sl], device=device)
            det_uv = ob[:, sim.DET_START:sim.DET_START + sim.N_DET * sim.DET_DIM].reshape(
                -1, sim.N_DET, sim.DET_DIM)[:, :, :2]
            anchor_uv, delta, yaw_vec, logits = model(ob, det_uv)
            anchor_uv = anchor_uv.cpu().numpy()
            delta = delta.cpu().numpy()
            yaw_vec = yaw_vec.cpu().numpy()
            for j in range(anchor_uv.shape[0]):
                p0 = sim.unproject_from_vector(cams[start + j], float(anchor_uv[j, 0]),
                                               float(anchor_uv[j, 1]), z_plane=0.0)
                pred_xy.append(p0 + delta[j])
            pred_anchor.append(logits.argmax(dim=-1).cpu().numpy())
            pred_yaw.append(0.5 * np.arctan2(yaw_vec[:, 1], yaw_vec[:, 0]))
        else:
            pix_np = sim.pixel_obs_from_geom(obs_np[sl]).astype(np.float32)
            ob = torch.tensor(pix_np, device=device)
            det_np = pix_np[:, sim.DET_START_PIXEL:sim.DET_START_PIXEL + sim.N_DET * sim.DET_DIM]
            det_pix = torch.tensor(det_np.reshape(-1, sim.N_DET, sim.DET_DIM)[:, :, :2].copy(), device=device)
            anchor_uv, delta, yaw_vec, logits = model(ob, det_pix)
            anchor_uv = anchor_uv.cpu().numpy()
            delta = delta.cpu().numpy()
            yaw_vec = yaw_vec.cpu().numpy()
            for j in range(anchor_uv.shape[0]):
                p0 = sim.unproject_from_vector(sim.FIXED_NOMINAL_CAM_VEC, float(anchor_uv[j, 0]),
                                               float(anchor_uv[j, 1]), z_plane=0.0)
                pred_xy.append(p0 + delta[j])
            pred_anchor.append(logits.argmax(dim=-1).cpu().numpy())
            pred_yaw.append(0.5 * np.arctan2(yaw_vec[:, 1], yaw_vec[:, 0]))
    pred_xy = np.stack(pred_xy).reshape(-1, 2)
    pred_yaw = np.concatenate(pred_yaw)
    pred_anchor = np.concatenate(pred_anchor) if pred_anchor else None

    per_rel = {r: [0, 0] for r in sim.RELATIONS}
    anchor_hits = 0
    pos_errs = []
    yaw_errs = []
    for i, e in enumerate(envs):
        rel = e["relation"]
        st = sim.make_state(pred_xy[i], pred_yaw[i])
        ok = sim.true_check(st, e["scene"], rel)
        per_rel[rel][1] += 1
        per_rel[rel][0] += int(ok)
        if pred_anchor is not None:
            anchor_hits += int(pred_anchor[i] == anchor_list[i])
        tgt, yaw_ref = sim.base_target(e["scene"], rel)
        pos_errs.append(float(np.linalg.norm(pred_xy[i] - tgt)))
        if yaw_ref is not None:
            yaw_errs.append(float(sim.angle_diff_mod_pi(pred_yaw[i], yaw_ref)))
    n = len(envs)
    return {
        "success": float(sum(v[0] for v in per_rel.values()) / n),
        "n": n,
        "per_relation": {r: float(v[0] / v[1]) for r, v in per_rel.items()},
        "anchor_acc": float(anchor_hits / n) if pred_anchor is not None else None,
        "mean_pos_err_m": float(np.mean(pos_errs)),
        "mean_yaw_err_deg": float(np.degrees(np.mean(yaw_errs))) if yaw_errs else None,
    }
