"""SimEX-style diff-revise loop with sandbox validation.

loop: render sim -> detect blobs (centroid + apparent size) -> residual vs real
observation -> diagnose (camera / layout) -> propose revision (least-squares fit
of camera pose + object xy against centroids and apparent sizes) -> sandbox
validate (physics stable, structural checks pass, residual drops) -> accept.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .scene_spec import CameraSpec, SceneSpec
from .verify import W_SIZE, _z_vis, check_scene, render_blob_features, residual_px, scene_ok


def size_scale_from_render(spec: SceneSpec, sim_blobs: dict) -> dict:
    """Calibrate K_c such that sqrt_area ~= K_c / depth (px * m), using the initial render."""
    R = spec.camera.axes()
    pos = np.array(spec.camera.pos, float)
    K = {}
    for o in spec.objects:
        if o.color not in sim_blobs:
            continue
        p = np.array([o.xy[0], o.xy[1], _z_vis(o)])
        depth = max(-(R.T @ (p - pos))[2], 1e-3)
        K[o.color] = float(sim_blobs[o.color]["sqrt_area"] * depth)
    return K


def _predict(spec: SceneSpec, K: dict) -> dict:
    """Analytic (u, v, sqrt_area) per colour for a candidate SceneSpec."""
    cam = spec.camera
    R = cam.axes()
    pos = np.array(cam.pos, float)
    f = cam.focal()
    out = {}
    for o in spec.objects:
        p = np.array([o.xy[0], o.xy[1], _z_vis(o)])
        pc = R.T @ (p - pos)
        depth = max(-pc[2], 1e-3)
        u = cam.width / 2.0 + f * pc[0] / depth
        v = cam.height / 2.0 - f * pc[1] / depth
        sa = K[o.color] / depth if o.color in K else None
        out[o.color] = (float(u), float(v), sa)
    return out


def render_bias(spec: SceneSpec, sim_blobs: dict, K: dict) -> dict:
    """Systematic render-vs-analytic offset per colour (shape centroid / area factor)."""
    an = _predict(spec, K)
    bias = {}
    for c, b in sim_blobs.items():
        if c in an:
            bias[c] = (b["u"] - an[c][0], b["v"] - an[c][1], b["sqrt_area"] - an[c][2] if an[c][2] is not None else 0.0)
    return bias


def _apply_bias(pred: dict, bias: dict) -> dict:
    out = {}
    for c, (u, v, sa) in pred.items():
        if c in bias:
            bu, bv, bs = bias[c]
            out[c] = (u + bu, v + bv, None if sa is None else sa + bs)
        else:
            out[c] = (u, v, sa)
    return out


def _resid_vec(pred: dict, obs: dict, cols: list, w_size: float = W_SIZE) -> list[float]:
    r = []
    for c in cols:
        u, v, sa = pred[c]
        o = obs[c]
        r.extend([u - o["u"], v - o["v"]])
        if sa is not None and "sqrt_area" in o:
            r.append(w_size * (sa - o["sqrt_area"]))
    return r


def _cam_from_delta(nom: CameraSpec, x: np.ndarray) -> CameraSpec:
    dx, dy, dz, dlx, dly = x
    return CameraSpec(
        pos=[nom.pos[0] + dx, nom.pos[1] + dy, nom.pos[2] + dz],
        lookat=[nom.lookat[0] + dlx, nom.lookat[1] + dly, nom.lookat[2]],
        fovy=nom.fovy,
        width=nom.width,
        height=nom.height,
    )


def fit_camera(spec: SceneSpec, obs_feat: dict, K: dict, bias: dict | None = None, prior: float = 0.3, max_nfev: int = 150):
    """Fit camera pose deltas (pos xyz + lookat xy), layout fixed, against centroids + sizes."""
    nom = spec.camera
    cols = [o.color for o in spec.objects if o.color in obs_feat]

    def resid(x):
        cand = spec.copy()
        cand.camera = _cam_from_delta(nom, x)
        pred = _predict(cand, K)
        if bias:
            pred = _apply_bias(pred, bias)
        r = _resid_vec(pred, obs_feat, cols)
        r.extend(prior * x / 0.01)  # weak prior: grows in px-equivalent per cm moved
        return np.array(r, float)

    sol = least_squares(resid, np.zeros(5), method="trf", max_nfev=max_nfev)
    cand = spec.copy()
    cand.camera = _cam_from_delta(nom, sol.x)
    return cand, sol.x


def fit_layout(spec: SceneSpec, obs_feat: dict, K: dict, bias: dict | None = None, max_nfev: int = 150):
    """Fit object xy (2 per object), camera fixed, against centroids + sizes."""
    objs = [o for o in spec.objects if o.color in obs_feat]
    if not objs:
        return spec.copy(), np.zeros(0)
    x0 = np.array([v for o in objs for v in o.xy], float)

    def resid(x):
        cand = spec.copy()
        for i, o in enumerate(objs):
            cand.obj(o.name).xy = [x[2 * i], x[2 * i + 1]]
        pred = _predict(cand, K)
        if bias:
            pred = _apply_bias(pred, bias)
        r = _resid_vec(pred, obs_feat, [o.color for o in objs])
        r.extend((x - x0) * 0.02)
        return np.array(r, float)

    sol = least_squares(resid, x0, method="trf", max_nfev=max_nfev)
    cand = spec.copy()
    for i, o in enumerate(objs):
        cand.obj(o.name).xy = [float(sol.x[2 * i]), float(sol.x[2 * i + 1])]
    return cand, sol.x


def sandbox_validate(cand: SceneSpec, obs_feat: dict, cur_res: float) -> tuple[bool, float, str]:
    """Build candidate, settle physics, render, compare blobs with observation."""
    checks = check_scene(cand)
    if not scene_ok(checks):
        return False, float("nan"), "structural checks failed: " + str([c for c in checks if not c["ok"]])
    try:
        sim_feat, stable = render_blob_features(cand)
    except Exception as e:  # noqa: BLE001
        return False, float("nan"), f"sim failed: {e}"
    if not stable:
        return False, float("nan"), "physics unstable"
    res = residual_px(sim_feat, obs_feat)
    improved = res["mean_px"] < cur_res - 0.05
    return improved, res["mean_px"], (
        f"combined {cur_res:.2f} -> {res['mean_px']:.2f}px "
        f"(centroid {res['centroid_px']:.2f}, size {res['size_px']:.2f})"
    )


def revise_scene(spec_init: SceneSpec, obs_feat: dict, iters: int = 4, tol: float = 1.5,
                 true_spec: SceneSpec | None = None):
    """Alternate camera / layout fits, sandbox-accept only improvements. Returns (spec, history)."""
    spec = spec_init.copy()
    sim_feat, _ = render_blob_features(spec)
    K = size_scale_from_render(spec, sim_feat)
    bias = render_bias(spec, sim_feat, K)
    cur_res = residual_px(sim_feat, obs_feat)["mean_px"]
    history = []

    def _rec(it, stage, res, accepted, note, cam_x=None):
        rec = {"iter": it, "stage": stage, "residual_px": float(res), "accepted": accepted, "note": note}
        if cam_x is not None:
            rec["cam_delta"] = [float(v) for v in cam_x]
        if true_spec is not None:
            rec["layout_err_mm"] = layout_err_mm(spec, true_spec)
            rec["cam_err_m"] = float(np.linalg.norm(np.array(spec.camera.pos) - np.array(true_spec.camera.pos)))
        history.append(rec)

    _rec(0, "init", cur_res, None, "initial reconstruction from ingest")

    for it in range(1, iters + 1):
        cand, cam_x = fit_camera(spec, obs_feat, K, bias=bias)
        ok, new_res, note = sandbox_validate(cand, obs_feat, cur_res)
        if ok:
            spec, cur_res = cand, new_res
        _rec(it, "camera", cur_res, ok, note, cam_x if ok else None)

        cand, _ = fit_layout(spec, obs_feat, K, bias=bias)
        ok, new_res, note = sandbox_validate(cand, obs_feat, cur_res)
        if ok:
            spec, cur_res = cand, new_res
        _rec(it, "layout", cur_res, ok, note)

        if cur_res <= tol:
            break

    return spec, history


def layout_err_mm(spec: SceneSpec, true_spec: SceneSpec) -> float:
    errs = []
    for o in spec.objects:
        try:
            t = true_spec.obj(o.name)
        except KeyError:
            continue
        errs.append(np.hypot(o.xy[0] - t.xy[0], o.xy[1] - t.xy[1]))
    return float(np.mean(errs) * 1000.0) if errs else float("nan")
