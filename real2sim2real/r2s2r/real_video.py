"""Real-video path: open-vocabulary features -> dynamic-palette SceneSpec -> diff-revise.

Real robot videos have no fixed colour palette and no calibration, so this module:
  1. takes Grounding-DINO + SAM3 features ({name: {u, v, area, sqrt_area, mean_rgb}}),
  2. builds a SceneSpec with a DYNAMIC palette (one colour per detected object),
     estimating each object's footprint from its mask area and the nominal camera,
  3. runs the same SimEX-style diff-revise loop (camera fit -> layout fit -> sandbox)
     using a dynamic-palette detector on the simulated renders.

The policy/latency stack still assumes palette colours ('red'/'green'); wiring a
dynamic grounding node into policy.py is the next step.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from . import revise as _revise
from . import verify as _verify
from .scene_spec import COLOR_RGBA, CameraSpec, ObjSpec, SceneSpec, TaskSpec
from .sim_world import SimEnv

NON_OBJECT_NAMES = {"robot_arm", "robot arm", "table", "person", "human", "hand"}


# --------------------------------------------------------------------------- palette
def register_palette(features: dict, exclude=()) -> dict:
    """Register one dynamic colour per detected object; returns {name: rgb255}."""
    pal = {}
    for name, f in features.items():
        if name in exclude or name.lower() in NON_OBJECT_NAMES:
            continue
        if "u" not in f:
            continue
        rgb = f.get("mean_rgb")
        if rgb is None:
            continue
        rgb = [float(v) for v in rgb]
        key = f"obj_{name}"
        COLOR_RGBA[key] = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
        pal[key] = tuple(int(round(v)) for v in rgb)
    return pal


def detect_dynamic(img: np.ndarray, palette: dict, cos_min: float = 0.975, min_norm: float = 30.0,
                   min_area: int = 12) -> dict:
    """Colour-blob detection against a dynamic palette (chromaticity classification)."""
    names = list(palette.keys())
    P = np.array([palette[n] for n in names], dtype=np.float32)
    Pu = P / np.linalg.norm(P, axis=1, keepdims=True)
    h, w = img.shape[:2]
    px = img.reshape(-1, 3).astype(np.float32)
    norms = np.linalg.norm(px, axis=1)
    unit = px / np.maximum(norms, 1e-6)[:, None]
    cos = unit @ Pu.T
    idx = np.argmax(cos, axis=1)
    best = cos[np.arange(px.shape[0]), idx]
    mask_all = (best > cos_min) & (norms > min_norm)

    out = {}
    for k, name in enumerate(names):
        mask = (mask_all & (idx == k)).reshape(h, w)
        if mask.sum() < min_area:
            continue
        lab, n = ndimage.label(mask)
        if n == 0:
            continue
        sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
        big = int(np.argmax(sizes)) + 1
        area = float(sizes[big - 1])
        if area < min_area:
            continue
        ys, xs = np.where(lab == big)
        out[name] = dict(u=float(xs.mean()), v=float(ys.mean()), area=area,
                         sqrt_area=float(area ** 0.5),
                         bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    return out


# --------------------------------------------------------------------------- scene
def _depth(cam: CameraSpec, p) -> float:
    R = cam.axes()
    pc = R.T @ (np.asarray(p, float) - np.asarray(cam.pos, float))
    return float(max(-pc[2], 1e-3))


def scene_from_features(features: dict, cam: CameraSpec, z_table: float = 0.0, exclude=(),
                        roles: dict | None = None) -> SceneSpec:
    """Build a SceneSpec from open-vocabulary features (objects as upright cylinders)."""
    palette = register_palette(features, exclude=exclude)
    objs = []
    for name, f in features.items():
        key = f"obj_{name}"
        if key not in palette or "u" not in f:
            continue
        uv = (f["u"], f["v"])
        # first pass: plane hit at table height, then refine with estimated radius
        p0 = cam.backproject(uv, z_table)
        d0 = _depth(cam, [p0[0], p0[1], z_table])
        r = max(0.01, 0.5 * f["sqrt_area"] * d0 / cam.focal())
        p = cam.backproject(uv, z_table + r)  # visible centroid sits ~half height up
        objs.append(ObjSpec(name=name, kind="cylinder", half=float(r), color=key,
                            xy=[float(p[0]), float(p[1])], z_rest=float(r), movable=True, h=float(r)))
    roles = roles or {}
    target = roles.get("target", objs[0].name if objs else "")
    goal = roles.get("goal_region", objs[-1].name if len(objs) > 1 else target)
    return SceneSpec(objs, cam, TaskSpec(kind="pick_place", target=target, goal_region=goal),
                     meta={"source": "open_vocab", "palette": palette})


def render_features_dynamic(spec: SceneSpec, palette: dict) -> tuple[dict, bool]:
    env = SimEnv(spec)
    try:
        env.step(0.05)
        env.step(0.05)
        stable = bool(np.all(np.isfinite(env.data.qpos)))
        img = env.render("ext")
        return detect_dynamic(img, palette), stable
    finally:
        env.close()


# --------------------------------------------------------------------------- revise
def revise_real(spec_init: SceneSpec, obs_feat: dict, palette: dict, iters: int = 4, tol: float = 2.0):
    """Diff-revise with a dynamic-palette detector (same fit primitives as revise.py)."""
    spec = spec_init.copy()
    sim_feat, _ = render_features_dynamic(spec, palette)
    K = _revise.size_scale_from_render(spec, sim_feat)
    bias = _revise.render_bias(spec, sim_feat, K)
    cur = _verify.residual_px(sim_feat, obs_feat)["mean_px"]
    history = [{"iter": 0, "stage": "init", "residual_px": float(cur), "accepted": None,
                "note": f"objects={len(spec.objects)}"}]

    def sandbox(cand):
        checks = _verify.check_scene(cand, bound=0.60)
        if not _verify.scene_ok(checks):
            return False, float("nan"), "structural: " + str([c for c in checks if not c["ok"]])
        try:
            sf, stable = render_features_dynamic(cand, palette)
        except Exception as e:  # noqa: BLE001
            return False, float("nan"), f"sim failed: {e}"
        if not stable:
            return False, float("nan"), "unstable"
        res = _verify.residual_px(sf, obs_feat)
        return res["mean_px"] < cur - 0.05, res["mean_px"], (
            f"{cur:.2f} -> {res['mean_px']:.2f}px (cen {res['centroid_px']:.2f}, size {res['size_px']:.2f})")

    for it in range(1, iters + 1):
        cand, cam_x = _revise.fit_camera(spec, obs_feat, K, bias=bias)
        ok, new, note = sandbox(cand)
        if ok:
            spec, cur = cand, new
        history.append({"iter": it, "stage": "camera", "residual_px": float(cur), "accepted": bool(ok), "note": note})

        cand, _ = _revise.fit_layout(spec, obs_feat, K, bias=bias)
        ok, new, note = sandbox(cand)
        if ok:
            spec, cur = cand, new
        history.append({"iter": it, "stage": "layout", "residual_px": float(cur), "accepted": bool(ok), "note": note})
        if cur <= tol:
            break
    return spec, history


# --------------------------------------------------------------------------- CLI
def _plot(out_dir: str, image_path: str, obs_feat: dict, spec_init: SceneSpec, spec_rev: SceneSpec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = np.array(Image.open(image_path).convert("RGB"))
    p0 = _verify.projected_centroids(spec_init)
    p1 = _verify.projected_centroids(spec_rev)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    for ax, p, title in zip(axes, [p0, p1], ["before revise", "after revise"]):
        ax.imshow(img)
        for c, f in obs_feat.items():
            ax.plot(f["u"], f["v"], "o", ms=11, mfc="none", mec="white", mew=1.6)
            if c in p:
                ax.plot(p[c][0], p[c][1], "x", ms=9, mew=2, color="magenta")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("o = open-vocab mask centroid (real frame), x = simulated centroid", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    fig.savefig(os.path.join(out_dir, "plots", "real_video_overlay.png"))
    plt.close(fig)


def main(argv=None):
    import argparse

    from .open_vocab import perceive_remote

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompts-json", required=True, help='JSON list of {"name","text"}')
    ap.add_argument("--out", required=True)
    ap.add_argument("--cam-pos", default="0.0,-0.55,0.45")
    ap.add_argument("--cam-lookat", default="0.0,0.05,0.02")
    ap.add_argument("--fovy", type=float, default=45.0)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--features-json", default="", help="reuse cached open-vocab features instead of calling the server")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    prompts = json.load(open(args.prompts_json, encoding="utf-8"))

    if args.features_json and os.path.exists(args.features_json):
        feats = json.load(open(args.features_json, encoding="utf-8"))
    else:
        feats = perceive_remote(args.image, prompts=prompts)
        json.dump(feats, open(os.path.join(args.out, "openvocab_features.json"), "w"), indent=2)

    cam = CameraSpec(pos=[float(v) for v in args.cam_pos.split(",")],
                     lookat=[float(v) for v in args.cam_lookat.split(",")],
                     fovy=args.fovy, width=Image.open(args.image).size[0], height=Image.open(args.image).size[1])
    spec0 = scene_from_features(feats, cam)
    palette = spec0.meta["palette"]
    obs_feat = {f"obj_{k}": {kk: v[kk] for kk in ("u", "v", "area", "sqrt_area") if kk in v}
                for k, v in feats.items() if f"obj_{k}" in palette}

    spec_rev, history = revise_real(spec0, obs_feat, palette, iters=args.iters)
    spec0.save(os.path.join(args.out, "scene_initial.json"))
    spec_rev.save(os.path.join(args.out, "scene_revised.json"))
    json.dump(history, open(os.path.join(args.out, "revise_history.json"), "w"), indent=2)
    _plot(args.out, args.image, obs_feat, spec0, spec_rev)

    res0 = _verify.residual_px(render_features_dynamic(spec0, palette)[0], obs_feat)
    res1 = _verify.residual_px(render_features_dynamic(spec_rev, palette)[0], obs_feat)
    summary = {
        "image": args.image, "n_objects": len(spec0.objects), "palette": palette,
        "initial_residual_px": res0["mean_px"], "final_residual_px": res1["mean_px"],
        "initial_centroid_px": res0["centroid_px"], "final_centroid_px": res1["centroid_px"],
        "steps": len(history),
        "camera_pos_initial": spec0.camera.pos, "camera_pos_revised": spec_rev.camera.pos,
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
