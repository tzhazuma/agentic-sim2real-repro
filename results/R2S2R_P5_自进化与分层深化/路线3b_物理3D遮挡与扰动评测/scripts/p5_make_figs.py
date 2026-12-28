# -*- coding: utf-8 -*-
"""Generate figures for the P5 physics 3D occlusion benchmark."""
import os, sys, json, math, shutil
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mujoco
import p5_scene as S
import p5_bench as B
import perception_p1c as perc

OUT = os.path.join(S.OUT_DIR, "figs")
RES = os.path.join(S.OUT_DIR, "physics_occlusion_results.json")
SUM = os.path.join(S.OUT_DIR, "scripts", "p5_summary.json")
LEVEL_ORDER = list(B.LEVELS.keys())
LEVEL_SHORT = ["L0\nclean", "L1\ncam calib", "L2\noccluder", "L3\nclutter+μ/m", "L4\nsevere"]
METHODS = list(B.METHODS)
M_COLORS = {"OpenLoop_IK": "#8c8c8c", "WristServo_std": "#d95f02", "WristServo_highClear": "#1b9e77"}
M_LABEL = {"OpenLoop_IK": "OpenLoop_IK", "WristServo_std": "WristServo_std", "WristServo_highClear": "WristServo_highClear"}


def fig_bars(summary):
    x = np.arange(len(LEVEL_ORDER))
    w = 0.26
    # --- success
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, m in enumerate(METHODS):
        ys = [summary[lv]["methods"][m]["success_rate"] * 100 for lv in LEVEL_ORDER]
        lo = [(summary[lv]["methods"][m]["success_rate"] - summary[lv]["methods"][m]["success_ci"][0]) * 100 for lv in LEVEL_ORDER]
        hi = [(summary[lv]["methods"][m]["success_ci"][1] - summary[lv]["methods"][m]["success_rate"]) * 100 for lv in LEVEL_ORDER]
        bars = ax.bar(x + (i - 1) * w, ys, w, yerr=[lo, hi], capsize=3, color=M_COLORS[m], label=M_LABEL[m], alpha=0.92)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, min(99.5, y + 3.5), f"{y:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(LEVEL_SHORT)
    ax.set_ylabel("Task success rate (%)"); ax.set_ylim(0, 112)
    ax.set_title("P5 physical 3D occlusion benchmark: success rate (40 paired seeds / level, Wilson 95% CI)")
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_success_rates.png"), dpi=140); plt.close()

    # --- collision rate + collision steps
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for i, m in enumerate(METHODS):
        ys = [summary[lv]["methods"][m]["collision_rate"] * 100 for lv in LEVEL_ORDER]
        bars = ax.bar(x + (i - 1) * w, ys, w, color=M_COLORS[m], label=M_LABEL[m], alpha=0.92)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(LEVEL_SHORT)
    ax.set_ylabel("Trials with >=1 arm-obstacle contact (%)"); ax.set_ylim(0, 112)
    ax.set_title("Unexpected arm-obstacle clutter/occluder contact rate (before release)")
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right", fontsize=8)
    ax = axes[1]
    for i, m in enumerate(METHODS):
        occ = [summary[lv]["methods"][m]["occ_steps_mean"] for lv in LEVEL_ORDER]
        clut = [summary[lv]["methods"][m]["clutter_steps_mean"] for lv in LEVEL_ORDER]
        ax.bar(x + (i - 1) * w, occ, w, color=M_COLORS[m], alpha=0.92, label=M_LABEL[m])
        ax.bar(x + (i - 1) * w, clut, w, bottom=occ, color=M_COLORS[m], alpha=0.45, hatch="//")
    ax.set_xticks(x); ax.set_xticklabels(LEVEL_SHORT)
    ax.set_ylabel("Mean contact steps per trial (2 ms/step)")
    ax.set_title("Contact duration: solid = with 3D occluder, hatched = with clutter")
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_collision_rates.png"), dpi=140); plt.close()

    # --- failure modes
    cats = ["grasp_miss", "grasp_miss_blocked", "collision_knocked_block", "drop_missed", "basket_condition"]
    cat_label = {"grasp_miss": "grasp miss (no contact)", "grasp_miss_blocked": "grasp miss after collision/blocked",
                 "collision_knocked_block": "collision knocked block / lost", "drop_missed": "drop missed",
                 "basket_condition": "basket condition"}
    cat_col = {"grasp_miss": "#9ecae1", "grasp_miss_blocked": "#2171b5", "collision_knocked_block": "#e6550d",
               "drop_missed": "#fdae6b", "basket_condition": "#74c476"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for ax, m in zip(axes, METHODS):
        bottom = np.zeros(len(LEVEL_ORDER))
        for c in cats:
            vals = np.array([summary[lv]["methods"][m]["fail_types"].get(c, 0) for lv in LEVEL_ORDER], float)
            ax.bar(x, vals, 0.6, bottom=bottom, color=cat_col[c], label=cat_label[c])
            bottom += vals
        ax.set_xticks(x); ax.set_xticklabels(LEVEL_SHORT, fontsize=8)
        ax.set_title(M_LABEL[m], fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Failed trials (of 40)")
    axes[0].legend(fontsize=7, loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_failure_modes.png"), dpi=140); plt.close()

    # --- effort: retries / sim time
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for i, m in enumerate(METHODS):
        ret = [summary[lv]["methods"][m]["n_retries_mean"] for lv in LEVEL_ORDER]
        st = [summary[lv]["methods"][m]["sim_time_mean"] for lv in LEVEL_ORDER]
        axes[0].bar(x + (i - 1) * w, ret, w, color=M_COLORS[m], label=M_LABEL[m])
        axes[1].plot(x, st, "o-", color=M_COLORS[m], label=M_LABEL[m], lw=2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(LEVEL_SHORT); axes[0].set_ylabel("Mean grasp retries / trial")
    axes[0].set_title("Grasp retries"); axes[0].grid(axis="y", alpha=0.3)
    axes[1].set_xticks(x); axes[1].set_xticklabels(LEVEL_SHORT); axes[1].set_ylabel("Mean simulated time (s)")
    axes[1].set_title("Episode simulated time"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_effort.png"), dpi=140); plt.close()


# ---------------------------------------------------------------- scene / keyframes
def render_free(renderer, d, lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance = distance; cam.azimuth = azimuth; cam.elevation = elevation
    renderer.update_scene(d, camera=cam)
    return renderer.render()


def scene_montage(sm, skill, level, seed, outpath):
    cfg = B.build_cfg(level, seed, B.raw_candidate(seed))
    sm.apply_cfg(cfg); sm.reset(cfg)
    d, m = sm.d, sm.m
    r = mujoco.Renderer(m, width=640, height=480)
    top_id = m.camera("topcam").id; persp_id = m.camera("persp").id
    r.update_scene(d, camera=top_id); im_top = r.render()
    r.update_scene(d, camera=persp_id); im_persp = r.render()
    im_free = render_free(r, d, [-0.09, 0.0, 0.055], 0.78, 270, -28)
    # topcam detector diagnostics (no noise, no bias)
    td = perc.detect_topcam(im_top)
    y = td["yellow"]
    area_rel = None if y is None else y["area"] / B.AREA_REF_YELLOW
    # crop around the block in the topcam image
    u0, v0 = 100, 200
    if y is not None:
        u0, v0 = int(y["u"]), int(y["v"])
    x0 = int(np.clip(u0 - 90, 0, 640 - 180)); y0 = int(np.clip(v0 - 90, 0, 480 - 180))
    crop = im_top[y0:y0 + 180, x0:x0 + 180]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.1))
    axes[0].imshow(im_top); axes[0].set_title(f"topcam (640x480)\n{yellow_txt(y, area_rel)}", fontsize=9)
    axes[1].imshow(crop); axes[1].set_title("topcam zoom around block\n(3D pillar physically covers part of block)", fontsize=9)
    axes[2].imshow(im_persp); axes[2].set_title("persp camera (in XML)", fontsize=9)
    axes[3].imshow(im_free); axes[3].set_title("3/4 overview (free camera)", fontsize=9)
    for ax in axes:
        ax.axis("off")
    occ = cfg["occluder"]
    txt = (f"{level}  seed={seed}\nblock=({cfg['bx']:.3f},{cfg['by']:.3f})  basket=({cfg['tx']:.3f},{cfg['ty']:.3f})\n"
           f"3D occluder: box {2*occ['depth']*100:.0f}x{2*occ['width']*100:.0f}x{occ['H']*100:.0f} cm (d x w x H), gap={occ['gap']*100:.1f} cm, "
           f"target coverage f={occ['f_target']:.2f} (analytic {occ['coverage_est']:.2f})\n"
           f"clutter: {len(cfg['clutter'])} boxes (3-4 cm); mu_scale={cfg['mu_scale']:.2f}, mass_scale={cfg['mass_scale']:.2f}; "
           f"topcam bias={np.hypot(*cfg['bias'])*100:.1f} cm, noise=8")
    fig.suptitle(txt, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(outpath, dpi=130); plt.close()
    return cfg, area_rel


def yellow_txt(y, area_rel):
    if y is None:
        return "yellow block NOT detected"
    return f"yellow area ratio={area_rel:.2f} mode={y['mode']}"


def pick_seed_for_scene(results, cfgs, level):
    # choose seed with mid occlusion coverage / rich clutter for display
    seeds = sorted(int(k.split("|")[1]) for k in cfgs if k.startswith(level + "|"))
    best = None
    for s in seeds:
        cfg = cfgs[f"{level}|{s}"]
        if level == "L2_occluder":
            score = abs(cfg["occluder"]["coverage_est"] - 0.45) + abs(cfg["bx"] + 0.25) * 2
        else:
            score = abs(cfg["occluder"]["coverage_est"] - 0.58) + len(cfg["clutter"]) * 0.01 + abs(cfg["by"] - 0.14) * 0.5
        if best is None or score < best[0]:
            best = (score, s)
    return best[1]


def keyframes(sm, level, seed, outpath, ncols=8):
    cfg = B.build_cfg(level, seed, B.raw_candidate(seed))
    rows = {}
    for method in ["WristServo_std", "WristServo_highClear"]:
        skill = B.P5Skill(sm, capture_frames=True)
        r = B.run_trial(sm, skill, cfg, method, capture_frames=True)
        rows[method] = (r, skill.frame_log)
    fig, axes = plt.subplots(2, ncols, figsize=(3.0 * ncols, 7.2))
    for ri, method in enumerate(["WristServo_std", "WristServo_highClear"]):
        r, frames = rows[method]
        n = len(frames)
        idx = np.unique(np.linspace(0, max(n - 1, 0), ncols).astype(int))
        for ci in range(ncols):
            ax = axes[ri, ci]
            if ci < len(idx):
                fr = frames[idx[ci]]
                ax.imshow(fr["persp"])
                ax.set_title(f"move {idx[ci]}/{n-1}\ntcp_z={fr['tcp'][2]:.2f} blk_z={fr['blk'][2]:.2f}\ncoll_steps={fr['coll_steps']}", fontsize=8)
            ax.axis("off")
        c = r["coll"]
        rows[method + "_txt"] = (f"{method}: success={bool(r['success'])}  coll_steps={c['steps']}  events={c['events']}  "
                                 f"occ={c['occ_steps']}  clutter={c['clutter_steps']}  Fmax={c['force_max']:.0f}N  "
                                 f"retries={r.get('n_retries',0)}  (total frames={n})")
    fig.suptitle(f"{level} seed={seed}: OpenLoop excluded (see table)  |  top: WristServo_std (carry cmd z=0.22, hover 0.15)\n"
                 f"bottom: WristServo_highClear (vertical lift -> carry cmd z=0.54 -> descend)\n"
                 f"{rows['WristServo_std_txt']}\n{rows['WristServo_highClear_txt']}", fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(outpath, dpi=95); plt.close()
    return cfg, rows["WristServo_std"][0], rows["WristServo_highClear"][0]


def pick_seed_for_keyframes(results, level):
    by = {}
    for r in results:
        if r["level"] == level:
            by.setdefault(r["seed"], {})[r["method"]] = r
    best = None
    for s, d in by.items():
        if "WristServo_std" not in d or "WristServo_highClear" not in d:
            continue
        std, hc = d["WristServo_std"], d["WristServo_highClear"]
        # prefer trials where std collides heavily and highClear is clean, and std success != hc success if possible
        score = (std["coll"]["steps"] - hc["coll"]["steps"]) / 1000.0
        if std["success"] != hc["success"]:
            score += 5.0
        if best is None or score > best[0]:
            best = (score, s)
    return best[1]


def main():
    only_scenes = len(sys.argv) > 1 and sys.argv[1] == "scenes"
    D = json.load(open(RES, encoding="utf-8"))
    summary = json.load(open(SUM, encoding="utf-8"))
    if not only_scenes:
        fig_bars(summary["summary"])
        print("bar figs done", flush=True)

    sm = B.SceneManager(S.XML_DERIVED)
    skill = B.P5Skill(sm)
    # scene montages
    for level, fname in [("L2_occluder", "fig_scene_L2.png"), ("L4_severe_physics", "fig_scene_L4.png")]:
        seed = pick_seed_for_scene(D["results"], D["configs"], level)
        cfg, ar = scene_montage(sm, skill, level, seed, os.path.join(OUT, fname))
        print("scene", level, seed, "area_rel", ar, "H", cfg["occluder"]["H"], "cov", cfg["occluder"]["coverage_est"], flush=True)
    # keyframes
    for level, fname in ([] if only_scenes else [("L2_occluder", "fig_keyframes_L2.png"), ("L4_severe_physics", "fig_keyframes_L4.png")]):
        seed = pick_seed_for_keyframes(D["results"], level)
        cfg, r_std, r_hc = keyframes(sm, level, seed, os.path.join(OUT, fname))
        print("keyframes", level, seed, "std", r_std["success"], r_std["coll"]["steps"], "hc", r_hc["success"], r_hc["coll"]["steps"], flush=True)


if __name__ == "__main__":
    main()
