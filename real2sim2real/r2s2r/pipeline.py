"""End-to-end Real2Sim2Real Phase-0 pipeline.

Usage: python -m r2s2r.pipeline --out <results_dir> [--skip-eval] [--episodes 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from .agentic import agentic_scene_from_frames, save_description
from .expand import expand_layout
from .ingest import ingest_reference, save_observation
from .latency_eval import evaluate
from .perception import detect_color_blobs
from .real_frames import make_nominal_calibration, make_true_world, render_real_frames, save_calibration
from .revise import layout_err_mm, revise_scene
from .rsi import run_rsi
from .scene_spec import SceneSpec
from .sim_world import SimEnv, build_mjcf
from .verify import check_scene, projected_centroids, render_blob_features, residual_px, scene_ok


def _sanitize(o):
    """Recursively replace NaN/Inf with None so the JSON is strict."""
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_sanitize(v) for v in o]
    return o


def _obs_px(obs_blobs: dict) -> dict:
    return {c: (b["u"], b["v"]) for c, b in obs_blobs.items()}


def _plot_overlay(out_dir, obs, spec_init, spec_rev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = np.array(Image.open(os.path.join(out_dir, "real_obs", "frame_000.png")).convert("RGB"))
    obs_px = _obs_px(obs["blobs"])
    p0 = projected_centroids(spec_init)
    p1 = projected_centroids(spec_rev)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=130)
    for ax, p, title in zip(axes, [p0, p1], ["before revise (initial reconstruction)", "after revise (fitted)"]):
        ax.imshow(img)
        for c, (u, v) in obs_px.items():
            ax.plot(u, v, "o", ms=10, mfc="none", mec="white", mew=1.5)
            if c in p:
                ax.plot(p[c][0], p[c][1], "x", ms=9, mew=2, color="magenta")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("o = observed centroid (real frame), x = simulated centroid", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", "overlay_before_after.png"))
    plt.close(fig)


def _plot_revise(out_dir, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = list(range(len(history)))
    ys = [h["residual_px"] for h in history]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=130)
    ax.plot(xs, ys, "-o", color="#0a7", lw=1.8, ms=5)
    for i, h in enumerate(history):
        if h["accepted"] is False:
            ax.plot(i, h["residual_px"], "x", color="red", ms=6)
    ax.set_xlabel("revision step")
    ax.set_ylabel("image residual (px)")
    ax.set_title("diff-revise convergence (x = rejected candidate)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", "revise_convergence.png"))
    plt.close(fig)


def _plot_latency(out_dir, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocols = []
    for r in rows:
        if r["protocol"] not in protocols:
            protocols.append(r["protocol"])
    colors = {"offline": "#0a7", "rt_0.25": "#f80", "rt_1.0": "#d33", "rt_0.125": "#08f"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=130)
    for p in protocols:
        rs = [r for r in rows if r["protocol"] == p]
        ts = [r["t_think"] for r in rs]
        axes[0].plot(ts, [r["success_rate"] for r in rs], "-o", label=p, color=colors.get(p))
        axes[1].plot(ts, [r["at_score"] for r in rs], "-o", label=p, color=colors.get(p))
    axes[0].set_title("success rate vs think latency")
    axes[1].set_title("AT-score vs think latency")
    for ax in axes:
        ax.set_xlabel("think latency per control cycle (s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", "latency_curve.png"))
    plt.close(fig)


def _plot_rsi(out_dir, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gens = [r["gen"] for r in rows]
    sr = [r["sr"] for r in rows]
    speed = [r["difficulty"]["goal_speed_mps"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6.6, 3.4), dpi=130)
    ax1.plot(gens, sr, "-o", color="#d33", label="SR")
    ax1.set_xlabel("RSI generation")
    ax1.set_ylabel("success rate", color="#d33")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(gens, speed, "-s", color="#08f", label="goal speed (m/s)")
    ax2.set_ylabel("difficulty: goal speed (m/s)", color="#08f")
    fig.suptitle("RSI difficulty ladder: frontier-seeking evaluation")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", "rsi_difficulty.png"))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--rsi-gens", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=4)
    args = ap.parse_args(argv)

    out = args.out
    for sub in ("real_obs", "plots"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    t0 = time.time()
    metrics = {}

    # ---------- 1. 'real' reference capture (stand-in) ----------
    print("[1] rendering stand-in real reference frames ...")
    true_spec = make_true_world(seed=0)
    cam_nom = make_nominal_calibration(true_spec.camera)
    save_calibration(cam_nom, os.path.join(out, "calibration_nominal.json"))
    true_spec.save(os.path.join(out, "true_world.json"))
    frames = render_real_frames(true_spec, os.path.join(out, "real_obs"), n_frames=3, seed=1)
    print("    frames:", [os.path.basename(p) for p in frames])

    # ---------- 2. agentic front-end: frames -> text description -> SceneSpec ----------
    print("[2] agentic front-end: frames -> scene text -> SceneSpec ...")
    spec_init, obs, desc = agentic_scene_from_frames(os.path.join(out, "real_obs"), cam_nom)
    save_description(desc, out)
    save_observation(obs, os.path.join(out, "observation.json"))
    print("    description:", desc["text"].splitlines()[0], "| keyframes:", desc["keyframes"])
    spec_init.save(os.path.join(out, "scene_initial.json"))
    checks_init = check_scene(spec_init)
    obs_px = _obs_px(obs["blobs"])
    sim_px0, _ = render_blob_features(spec_init)
    res0 = residual_px(sim_px0, obs["blobs"])
    err0 = layout_err_mm(spec_init, true_spec)
    camerr0 = float(np.linalg.norm(np.array(spec_init.camera.pos) - np.array(true_spec.camera.pos)))
    print(f"    initial resid {res0['mean_px']:.2f}px (cen {res0['centroid_px']:.2f} size {res0['size_px']:.2f})  layout_err {err0:.1f}mm  cam_err {camerr0*1000:.1f}mm")

    # ---------- 3. diff-revise loop ----------
    print("[3] diff-revise (camera/layout fit + sandbox validation) ...")
    spec_rev, history = revise_scene(spec_init, obs["blobs"], iters=args.iterations, tol=1.5, true_spec=true_spec)
    spec_rev.save(os.path.join(out, "scene_revised.json"))
    with open(os.path.join(out, "scene_revised.xml"), "w", encoding="utf-8") as f:
        f.write(build_mjcf(spec_rev))
    sim_px1, _ = render_blob_features(spec_rev)
    res1 = residual_px(sim_px1, obs["blobs"])
    err1 = layout_err_mm(spec_rev, true_spec)
    camerr1 = float(np.linalg.norm(np.array(spec_rev.camera.pos) - np.array(true_spec.camera.pos)))
    checks_rev = check_scene(spec_rev)
    with open(os.path.join(out, "revise_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"    revised resid {res1['mean_px']:.2f}px (cen {res1['centroid_px']:.2f} size {res1['size_px']:.2f})  layout_err {err1:.1f}mm  cam_err {camerr1*1000:.1f}mm")

    # ---------- 4. layout expansion + quality filter ----------
    print("[4] expanding layout (RoboExpand-style) ...")
    exp_layout, exp_stats = expand_layout(spec_rev, n=16, seed=0, sigma=0.06, camera_jitter=False)
    exp_cam, exp_cam_stats = expand_layout(spec_rev, n=16, seed=1, sigma=0.06, camera_jitter=True)
    with open(os.path.join(out, "expanded_envs.json"), "w", encoding="utf-8") as f:
        json.dump({"layout_only": {"stats": exp_stats, "envs": [s.to_dict() for s in exp_layout]},
                   "layout_camera": {"stats": exp_cam_stats, "envs": [s.to_dict() for s in exp_cam]}}, f, indent=2)
    print(f"    layout_only: {exp_stats['generated']}/{exp_stats['requested']} valid_rate={exp_stats['valid_rate']:.2f} anchor={exp_stats['anchor_mean']:.2f}")
    print(f"    layout+cam : {exp_cam_stats['generated']}/{exp_cam_stats['requested']} valid_rate={exp_cam_stats['valid_rate']:.2f} anchor={exp_cam_stats['anchor_mean']:.2f}")

    # ---------- 5. latency-aware evaluation ----------
    latency_rows = []
    if not args.skip_eval:
        print("[5] latency-aware evaluation (offline / rt_0.25 / rt_1.0 x think latencies) ...")
        env = SimEnv(spec_rev)
        latency_rows = evaluate(env, protocols=("offline", "rt_0.25", "rt_1.0"),
                                think_times=(0.05, 0.3, 0.9, 3.0), n_episodes=args.episodes, seed=0)
        env.close()
        with open(os.path.join(out, "latency_results.json"), "w", encoding="utf-8") as f:
            json.dump(_sanitize(latency_rows), f, indent=2)

    # ---------- 5b. RSI self-evolving evaluation (difficulty ladder) ----------
    rsi_rows, hard_cases = [], []
    if not args.skip_eval and args.rsi_gens > 0:
        print("[5b] RSI self-evolving difficulty ladder (rt_1.0, think=0.3s) ...")
        env = SimEnv(spec_rev)
        rsi_rows, hard_cases = run_rsi(env, gens=args.rsi_gens, protocol="rt_1.0", t_think=0.3,
                                       n=4, seed=0)
        env.close()
        with open(os.path.join(out, "rsi_results.json"), "w", encoding="utf-8") as f:
            json.dump(_sanitize({"generations": rsi_rows, "hard_cases": hard_cases}), f, indent=2, ensure_ascii=False)

    # ---------- 6. plots ----------
    _plot_overlay(out, obs, spec_init, spec_rev)
    _plot_revise(out, history)
    if latency_rows:
        _plot_latency(out, latency_rows)
    if rsi_rows:
        _plot_rsi(out, rsi_rows)

    # ---------- 7. metrics + report ----------
    metrics = {
        "task": "pick red cube -> green plate (MuJoCo, mocap EEF, delta-EEF interface)",
        "realism": "stand-in real frames rendered from hidden true world + noise/blur; nominal calibration perturbed",
        "real2sim": {
            "initial_residual_px": res0["mean_px"], "final_residual_px": res1["mean_px"],
            "initial_centroid_px": res0["centroid_px"], "final_centroid_px": res1["centroid_px"],
            "initial_size_px": res0["size_px"], "final_size_px": res1["size_px"],
            "initial_layout_err_mm": err0, "final_layout_err_mm": err1,
            "initial_cam_err_mm": camerr0 * 1000.0, "final_cam_err_mm": camerr1 * 1000.0,
            "revision_steps": len(history),
            "accepted_steps": int(sum(1 for h in history if h.get("accepted") is True)),
            "rejected_steps": int(sum(1 for h in history if h.get("accepted") is False)),
            "initial_checks_ok": bool(scene_ok(checks_init)), "revised_checks_ok": bool(scene_ok(checks_rev)),
        },
        "expansion": {"layout_only": exp_stats, "layout_camera": exp_cam_stats},
        "rsi": {
            "generations": [{k: r[k] for k in ("gen", "difficulty", "sr", "at", "failures", "reason", "action")} for r in rsi_rows],
            "hard_cases": len(hard_cases),
        },
        "latency_eval": [
            {k: r[k] for k in ("protocol", "t_think", "n", "success_rate", "at_score", "mean_time_s", "mean_final_dist_mm")}
            for r in latency_rows
        ],
        "wall_time_s": None,
    }
    metrics["wall_time_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(_sanitize(metrics), f, indent=2, ensure_ascii=False)
    print("done; wall_time", metrics["wall_time_s"], "s")
    return metrics


if __name__ == "__main__":
    main()
