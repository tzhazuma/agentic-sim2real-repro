"""Verifiers: structural scene checks + image-consistency residual (centroid + apparent size)."""
from __future__ import annotations

import numpy as np

from .perception import detect_color_blobs
from .scene_spec import SceneSpec

W_SIZE = 0.5  # weight of apparent-size (sqrt-area) error in the combined residual


def _z_vis(o) -> float:
    if o.kind == "cube":
        return o.z_rest + 0.5 * o.half
    if o.kind == "cylinder":
        return o.z_rest + 0.3 * o.h
    return o.z_rest


def projected_centroids(spec: SceneSpec) -> dict:
    """Analytic projection of every object's visible-centre point -> {color: (u,v)}."""
    if not spec.objects:
        return {}
    pts = np.array([[o.xy[0], o.xy[1], _z_vis(o)] for o in spec.objects])
    uv = spec.camera.project(pts)
    return {spec.objects[i].color: (float(uv[i, 0]), float(uv[i, 1])) for i in range(len(spec.objects))}


def residual_px(sim_feat: dict, obs_feat: dict, w_size: float = W_SIZE) -> dict:
    """Image residual between simulated and observed blob features.

    Each feature dict maps colour -> {u, v, sqrt_area} (sqrt_area optional).
    Combined residual = mean centroid error (px) + w_size * mean apparent-size error (px).
    """
    per = {}
    for c, s in sim_feat.items():
        if c not in obs_feat:
            continue
        o = obs_feat[c]
        su, sv = s["u"] if isinstance(s, dict) else s[0], s["v"] if isinstance(s, dict) else s[1]
        ou, ov = o["u"] if isinstance(o, dict) else o[0], o["v"] if isinstance(o, dict) else o[1]
        du, dv = su - ou, sv - ov
        d = {"du": float(du), "dv": float(dv), "norm": float(np.hypot(du, dv))}
        if isinstance(s, dict) and isinstance(o, dict) and "sqrt_area" in s and "sqrt_area" in o:
            d["dsize"] = float(s["sqrt_area"] - o["sqrt_area"])
        per[c] = d
    if not per:
        return {"mean_px": float("nan"), "centroid_px": float("nan"), "size_px": float("nan"), "max_px": float("nan"), "per_color": {}}
    cen = np.array([v["norm"] for v in per.values()])
    sz = np.array([abs(v.get("dsize", 0.0)) for v in per.values()])
    combined = float(cen.mean() + w_size * sz.mean())
    return {
        "mean_px": combined,
        "centroid_px": float(cen.mean()),
        "size_px": float(sz.mean()),
        "max_px": float(cen.max()),
        "per_color": per,
        "n": int(len(per)),
    }


def check_scene(spec: SceneSpec, bound: float = 0.30, clearance: float = 0.010) -> list[dict]:
    """Structural checks for a candidate scene (used as sandbox/quality filter)."""
    checks = []
    names = [o.name for o in spec.objects]
    out_of = [o.name for o in spec.objects if abs(o.xy[0]) > bound or abs(o.xy[1]) > bound]
    checks.append({"check": "in_bounds", "ok": len(out_of) == 0, "detail": f"out={out_of}"})
    bad = []
    for i in range(len(spec.objects)):
        for j in range(i + 1, len(spec.objects)):
            a, b = spec.objects[i], spec.objects[j]
            d = float(np.hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]))
            if d < a.footprint + b.footprint + clearance:
                bad.append((a.name, b.name, round(d, 4)))
    checks.append({"check": "no_overlap", "ok": len(bad) == 0, "detail": f"bad={bad}"})
    ok_task = spec.task.target in names and spec.task.goal_region in names
    checks.append({"check": "task_objects", "ok": ok_task, "detail": f"target={spec.task.target}, goal={spec.task.goal_region}"})
    cam = spec.camera
    checks.append({"check": "camera_above", "ok": cam.pos[2] > 0.2 and np.linalg.norm(np.array(cam.pos) - np.array(cam.lookat)) > 0.1, "detail": f"pos={cam.pos}"})
    return checks


def scene_ok(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks)


def render_blob_features(spec: SceneSpec) -> tuple[dict, bool]:
    """Build the sim, settle briefly, render and detect colour blobs. Returns (blob_features, stable)."""
    from .sim_world import SimEnv

    env = SimEnv(spec)
    try:
        env.step(0.05)
        env.step(0.05)
        stable = bool(np.all(np.isfinite(env.data.qpos)))
        img = env.render("ext")
        return detect_color_blobs(img), stable
    finally:
        env.close()
