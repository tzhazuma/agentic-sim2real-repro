"""Run all lightweight RoMA / RoboExpand mechanism-reproduction experiments.

Usage:
    python experiments.py --out_dir ./results [--quick] [--device cuda]

Outputs: metrics.json, plots/*.png, logs/run.log (stdout is also tee'd by run.sh).
All numbers in metrics.json come from actually running training and evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sim
import models

BUG_ORDER = ["none", "loose_tol", "loose_mild", "zero_tol", "no_yaw", "shifted_ref", "wrong_ref"]
BENIGN_BUGS = {"none", "loose_mild"}   # loose_mild is below the counterexample probe distance


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def mean_std(values):
    a = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if a.size == 0:
        return None, None
    return float(a.mean()), float(a.std(ddof=0))


def aggregate(runs):
    if not runs:
        return None
    out = {"n_runs": len(runs), "seeds": [r["seed"] for r in runs],
           "n_samples": runs[0]["n_samples"], "n_envs": runs[0]["n_envs"],
           "k": runs[0]["k"], "kind": runs[0]["kind"]}
    for key in ("success", "success_ood"):
        vals = [r["eval_default"][key] if key == "success" else r["eval_ood"]["success"] for r in runs]
        out[key + "_mean"], out[key + "_std"] = mean_std(vals)
    out["anchor_acc_mean"], out["anchor_acc_std"] = mean_std(
        [r["eval_default"]["anchor_acc"] for r in runs])
    out["anchor_acc_ood_mean"], out["anchor_acc_ood_std"] = mean_std(
        [r["eval_ood"]["anchor_acc"] for r in runs])
    out["mean_pos_err_m_mean"], _ = mean_std([r["eval_default"]["mean_pos_err_m"] for r in runs])
    out["mean_pos_err_m_ood_mean"], _ = mean_std([r["eval_ood"]["mean_pos_err_m"] for r in runs])
    out["train_time_s_mean"], out["train_time_s_std"] = mean_std([r["train_time_s"] for r in runs])
    out["corrupt_rate_mean"], _ = mean_std([r["corrupt_rate"] for r in runs])
    out["n_valid_mean"], _ = mean_std([r.get("n_valid") for r in runs])
    for rel in sim.RELATIONS:
        m, s = mean_std([r["eval_default"]["per_relation"][rel] for r in runs])
        out.setdefault("per_relation_default", {})[rel] = {"mean": m, "std": s}
        m, s = mean_std([r["eval_ood"]["per_relation"][rel] for r in runs])
        out.setdefault("per_relation_ood", {})[rel] = {"mean": m, "std": s}
    return out


def get_env_pool(N, seed, bug_prob=0.4):
    """Candidate stream of N raw programs plus enough additional candidates to
    obtain N verifier-passing programs.  raw[:N] is the unfiltered pool."""
    rng = np.random.default_rng(100000 + N * 100 + seed)
    raw = []
    trials = 0
    for i in range(N):
        rel = sim.RELATIONS[i % len(sim.RELATIONS)]
        raw.append(sim.sample_raw_program(i, rng, bug_prob=bug_prob, relation=rel))
        trials += 1
    verified = [p for p in raw if p["verified"]]
    k = 0
    while len(verified) < N:
        rel = sim.RELATIONS[(N + k) % len(sim.RELATIONS)]
        p = sim.sample_raw_program(N + k, rng, bug_prob=bug_prob, relation=rel)
        trials += 1
        k += 1
        if p["verified"]:
            verified.append(p)
    for i, p in enumerate(verified):
        p["idx"] = i
    info = {
        "n_requested": N,
        "candidates_tested": trials,
        "valid_rate": float(N / trials),
        "first_N_raw_valid": int(sum(p["verified"] for p in raw)),
    }
    return raw, verified, info


def data_seed_for(N, seed):
    return 300000 + N * 100 + seed


def run_one(tag, programs, k, kind, seed, eval_envs, device, epochs, data_seed,
            cam_mode="default", vis_mode="default", extra=None, samples=None):
    if samples is None:
        rng_data = np.random.default_rng(data_seed)
        samples = sim.build_training_data(programs, rng_data, k=k,
                                          camera_mode=cam_mode, visual_mode=vis_mode)
    model, train_time = models.train_policy(samples, kind, seed=seed, device=device,
                                            epochs=epochs, batch_size=64)
    ev_def = models.eval_policy(model, kind, eval_envs, device=device, ood=False)
    ev_ood = models.eval_policy(model, kind, eval_envs, device=device, ood=True)
    rec = {
        "tag": tag, "N": len(programs), "k": k, "kind": kind, "seed": seed,
        "n_envs": len(programs), "n_valid": int(sum(p["verified"] for p in programs)),
        "n_samples": len(samples), "corrupt_rate": float(np.mean([s["corrupted"] for s in samples])),
        "train_time_s": float(train_time), "epochs": epochs, "data_seed": int(data_seed),
        "eval_default": ev_def, "eval_ood": ev_ood,
    }
    if extra:
        rec.update(extra)
    return rec


def collect_verification(seed=424242, n_pool=1000, bug_prob=0.4):
    rng = np.random.default_rng(seed)
    pool = []
    for i in range(n_pool):
        rel = sim.RELATIONS[i % len(sim.RELATIONS)]
        pool.append(sim.sample_raw_program(i, rng, bug_prob=bug_prob, relation=rel))
    by_bug = {}
    check_fail = Counter()
    corrupt_rng = np.random.default_rng(seed + 5)
    for bug in BUG_ORDER:
        sub = [p for p in pool if p["bug"] == bug]
        if not sub:
            continue
        n_ver = sum(p["verified"] for p in sub)
        for p in sub:
            for cname, ok in sim.verify_env(p)["checks"].items():
                if not ok:
                    check_fail[cname] += 1
        # how often would the scripted expert's labels violate the TRUE checker?
        corrupt = 0
        for p in sub:
            if p["verified"]:
                st = sim.expert_plan(p, corrupt_rng)
                corrupt += int(sim.is_label_corrupted(st, p))
        by_bug[bug] = {
            "n": len(sub),
            "verifier_passed": int(n_ver),
            "verifier_passed_rate": float(n_ver / len(sub)),
            "verifier_caught": int(len(sub) - n_ver),
            "verifier_caught_rate": float((len(sub) - n_ver) / len(sub)),
            "verified_label_corrupt_rate": float(corrupt / n_ver) if n_ver else None,
        }
    by_rel = {}
    for rel in sim.RELATIONS:
        sub = [p for p in pool if p["relation"] == rel]
        by_rel[rel] = {"n": len(sub), "verifier_passed": int(sum(p["verified"] for p in sub)),
                       "verifier_passed_rate": float(np.mean([p["verified"] for p in sub]))}
    clean = [p for p in pool if p["bug"] == "none"]
    buggy = [p for p in pool if p["bug"] != "none"]
    passed = sum(p["verified"] for p in pool)
    return {
        "pool_size": n_pool, "bug_prob": bug_prob,
        "verifier_passed": int(passed), "overall_pass_rate": float(passed / n_pool),
        "clean_count": len(clean), "clean_pass_rate": float(np.mean([p["verified"] for p in clean])),
        "buggy_count": len(buggy),
        "buggy_caught": int(sum(not p["verified"] for p in buggy)),
        "buggy_caught_rate": float(np.mean([not p["verified"] for p in buggy])),
        "buggy_passed_false_negative": int(sum(p["verified"] for p in buggy)),
        "check_failure_counts": dict(check_fail),
        "by_bug": by_bug, "by_relation": by_rel,
    }


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        h = b.get_height()
        if h is None or not np.isfinite(h):
            continue
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")


def plot_verification(metrics, plots_dir):
    by_bug = metrics["verification"]["by_bug"]
    bugs = [b for b in BUG_ORDER if b in by_bug and b != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    caught = [by_bug[b]["verifier_caught_rate"] for b in bugs]
    bars = axes[0].bar(range(len(bugs)), caught, color="#c0504d")
    axes[0].set_xticks(range(len(bugs)))
    axes[0].set_xticklabels(bugs, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("verifier catch rate (buggy envs rejected)")
    axes[0].set_title("Verifier catch rate by injected bug")
    _bar_labels(axes[0], bars)
    axes[0].grid(axis="y", alpha=0.25)

    gen = metrics["verification"]["generation_by_N"]
    Ns = sorted(int(k) for k in gen.keys())
    vr = [gen[str(n)]["valid_rate_mean"] for n in Ns]
    bars = axes[1].bar([str(n) for n in Ns], vr, color="#4f81bd")
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xlabel("verified environments requested (N)")
    axes[1].set_ylabel("valid (verifier-passing) rate")
    axes[1].set_title("Generated candidate -> verified rate")
    _bar_labels(axes[1], bars)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "verification.png"), dpi=150)
    plt.close(fig)


def plot_scaling(metrics, plots_dir):
    sc = metrics["scaling"]
    Ns = sorted(int(k) for k in sc.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    for key, label, color in [("success", "in-distribution", "#4f81bd"),
                              ("success_ood", "OOD camera + lighting", "#c0504d")]:
        means = [sc[str(n)][key + "_mean"] for n in Ns]
        stds = [sc[str(n)][key + "_std"] for n in Ns]
        ax.errorbar(Ns, means, yerr=stds, marker="o", capsize=4, color=color, label=label)
    for n in Ns:
        ax.annotate(f"{sc[str(n)]['n_samples']} demos", (n, sc[str(n)]["success_ood_mean"]),
                    fontsize=7, xytext=(0, -14), textcoords="offset points", ha="center")
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("training environments N (1 demo each)")
    ax.set_ylabel("held-out success rate")
    ax.set_title("Environment scaling (GeomPolicy, verifier-filtered)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    width = 0.8 / max(1, len(Ns))
    colors = ["#4f81bd", "#9bbb59", "#8064a2", "#f79646", "#c0504d"]
    for j, rel in enumerate(sim.RELATIONS):
        vals = [sc[str(n)]["per_relation_default"][rel]["mean"] for n in Ns]
        stds = [sc[str(n)]["per_relation_default"][rel]["std"] for n in Ns]
        x = np.arange(len(Ns)) + (j - 2) * width
        ax.bar(x, vals, width=width, yerr=stds, capsize=2, label=rel, color=colors[j])
    ax.set_xticks(range(len(Ns)))
    ax.set_xticklabels([f"N={n}" for n in Ns])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("held-out success rate (in-distribution)")
    ax.set_title("Per-relation success vs N")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "scaling.png"), dpi=150)
    plt.close(fig)


def plot_ablations(metrics, plots_dir):
    ab = metrics["ablations"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    tags = ["filtered_1demo_N100", "filtered_matched_N100", "unfiltered_1demo_N100",
            "geom_1demo_N400", "unfiltered_1demo_N400"]
    labels = ["filtered\nN=100", "filtered\nmatched", "unfiltered\nN=100", "filtered\nN=400",
              "unfiltered\nN=400"]
    tags = [t for t in tags if ab.get(t)]
    labels = [l for t, l in zip(["filtered_1demo_N100", "filtered_matched_N100",
                                 "unfiltered_1demo_N100", "geom_1demo_N400",
                                 "unfiltered_1demo_N400"], labels) if ab.get(t)]
    x = np.arange(len(tags))
    w = 0.36
    b1 = ax.bar(x - w / 2, [ab[t]["success_mean"] for t in tags], w,
                yerr=[ab[t]["success_std"] for t in tags], capsize=2, label="in-distribution",
                color="#4f81bd")
    b2 = ax.bar(x + w / 2, [ab[t]["success_ood_mean"] for t in tags], w,
                yerr=[ab[t]["success_ood_std"] for t in tags], capsize=2, label="OOD",
                color="#c0504d")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("held-out success rate")
    ax.set_title("Verifier filtering vs no filtering (GeomPolicy, 1 demo)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    tags2 = ["filtered_1demo_N100", "pixel_1demo_N100", "geom_1demo_N400", "pixel_1demo_N400"]
    labels2 = ["geom\nN=100", "pixel-only\nN=100", "geom\nN=400", "pixel-only\nN=400"]
    tags2 = [t for t in tags2 if ab.get(t)]
    labels2 = [labels2[i] for i, t in enumerate(["filtered_1demo_N100", "pixel_1demo_N100",
                                                 "geom_1demo_N400", "pixel_1demo_N400"]) if ab.get(t)]
    x = np.arange(len(tags2))
    b1 = ax.bar(x - w / 2, [ab[t]["success_mean"] for t in tags2], w,
                yerr=[ab[t]["success_std"] for t in tags2], capsize=2, label="in-distribution",
                color="#4f81bd")
    b2 = ax.bar(x + w / 2, [ab[t]["success_ood_mean"] for t in tags2], w,
                yerr=[ab[t]["success_ood_std"] for t in tags2], capsize=2, label="OOD",
                color="#c0504d")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels2, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("held-out success rate")
    ax.set_title("Ray-geometry action vs pixel-only baseline")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "ablations.png"), dpi=150)
    plt.close(fig)


def plot_expansion(metrics, plots_dir):
    ex = metrics["expansion"]
    all_variants = ["1demo", "repeat8", "layout_only", "layout_cam", "layout_visual", "full"]
    all_labels = ["1 demo", "repeat x8 (control)", "layout only", "layout+camera",
                  "layout+visual", "full (layout+cam+vis)"]
    variants = [v for v in all_variants if ex.get(v)]
    labels = [all_labels[i] for i, v in enumerate(all_variants) if ex.get(v)]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    x = np.arange(len(variants))
    w = 0.36
    b1 = ax.bar(x - w / 2, [ex[v]["success_mean"] for v in variants], w,
                yerr=[ex[v]["success_std"] for v in variants], capsize=3, label="in-distribution",
                color="#4f81bd")
    b2 = ax.bar(x + w / 2, [ex[v]["success_ood_mean"] for v in variants], w,
                yerr=[ex[v]["success_ood_std"] for v in variants], capsize=3, label="OOD camera+lighting",
                color="#c0504d")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("held-out success rate")
    ax.set_title("RoboExpand-style expansion from 1 demo/task (N=100, K=8 demos/task)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "expansion.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if args.quick:
        N_LIST = [20, 100]
        SEEDS = [0]
        epochs = args.epochs or 100
        exp_variants = ["layout_only", "full"]
    else:
        N_LIST = [20, 100, 400]
        SEEDS = [0, 1, 2]
        epochs = args.epochs or 250
        exp_variants = ["layout_only", "layout_cam", "layout_visual", "full"]
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    print(f"[config] device={device} N_LIST={N_LIST} seeds={SEEDS} epochs={epochs}", flush=True)
    if device.startswith("cuda"):
        print(f"[config] gpu={torch.cuda.get_device_name(0)}", flush=True)

    t_start = time.time()
    eval_envs = sim.build_eval_envs(100, seed=900000, bug_prob=0.4)
    print(f"[eval] held-out envs: {len(eval_envs)}", flush=True)

    # ---------------- verification statistics ----------------
    verification = collect_verification(seed=424242, n_pool=1000, bug_prob=0.4)
    verification["generation_by_N"] = {}
    print("[verify] pool:", {k: verification[k] for k in
                             ["pool_size", "verifier_passed", "overall_pass_rate", "clean_pass_rate",
                              "buggy_caught_rate"]}, flush=True)

    # ---------------- environment pools + scaling ----------------
    pools = {}
    scaling_runs = {N: [] for N in N_LIST}
    gen_by_N = defaultdict(list)
    for N in N_LIST:
        for seed in SEEDS:
            raw, verified, info = get_env_pool(N, seed)
            pools[(N, seed)] = (raw, verified, info)
            gen_by_N[N].append(info)
            rec = run_one("scaling_geom_1demo", verified, 1, "geom", seed, eval_envs,
                          device, epochs, data_seed_for(N, seed),
                          extra={"pool_info": info})
            rec["N_requested"] = N
            scaling_runs[N].append(rec)
            print(f"[scaling] N={N} seed={seed} samples={rec['n_samples']} "
                  f"corrupt={rec['corrupt_rate']:.3f} train={rec['train_time_s']:.1f}s "
                  f"succ={rec['eval_default']['success']:.3f} ood={rec['eval_ood']['success']:.3f} "
                  f"anchor={rec['eval_default']['anchor_acc']:.3f}", flush=True)

    for N in N_LIST:
        rates = [i["valid_rate"] for i in gen_by_N[N]]
        trials = [i["candidates_tested"] for i in gen_by_N[N]]
        raw_valid = [i["first_N_raw_valid"] / N for i in gen_by_N[N]]
        verification["generation_by_N"][str(N)] = {
            "n_requested": N,
            "candidates_tested_mean": float(np.mean(trials)),
            "valid_rate_mean": float(np.mean(rates)),
            "valid_rate_std": float(np.std(rates)),
            "first_N_raw_valid_rate_mean": float(np.mean(raw_valid)),
        }

    # ---------------- ablations ----------------
    ab_runs = defaultdict(list)
    for seed in SEEDS:
        raw, verified, info = pools[(100, seed)]
        matched = [p for p in raw if p["verified"]]
        # unfiltered N=100 (includes buggy checks)
        rec = run_one("unfiltered_1demo_N100", raw, 1, "geom", seed, eval_envs, device,
                      epochs, data_seed_for(100, seed))
        ab_runs["unfiltered_1demo_N100"].append(rec)
        print(f"[ablation] unfiltered_100 seed={seed} valid={rec['n_valid']}/100 "
              f"corrupt={rec['corrupt_rate']:.3f} succ={rec['eval_default']['success']:.3f} "
              f"ood={rec['eval_ood']['success']:.3f}", flush=True)
        # verifier-filtered, sample-size matched to the valid subset of the same stream
        rec = run_one("filtered_matched_N100", matched, 1, "geom", seed, eval_envs, device,
                      epochs, data_seed_for(100, seed))
        ab_runs["filtered_matched_N100"].append(rec)
        print(f"[ablation] filtered_matched seed={seed} n={len(matched)} "
              f"corrupt={rec['corrupt_rate']:.3f} succ={rec['eval_default']['success']:.3f}", flush=True)
        # camera-unaware pixel baseline
        rec = run_one("pixel_1demo_N100", verified, 1, "pixel", seed, eval_envs, device,
                      epochs, data_seed_for(100, seed))
        ab_runs["pixel_1demo_N100"].append(rec)
        print(f"[ablation] pixel_100 seed={seed} succ={rec['eval_default']['success']:.3f} "
              f"ood={rec['eval_ood']['success']:.3f} anchor={rec['eval_default']['anchor_acc']:.3f}", flush=True)

    if 400 in N_LIST and not args.quick:
        for seed in SEEDS:
            raw4, verified4, info4 = pools[(400, seed)]
            rec = run_one("unfiltered_1demo_N400", raw4, 1, "geom", seed, eval_envs, device,
                          epochs, data_seed_for(400, seed))
            ab_runs["unfiltered_1demo_N400"].append(rec)
            print(f"[ablation] unfiltered_400 seed={seed} valid={rec['n_valid']}/400 "
                  f"corrupt={rec['corrupt_rate']:.3f} succ={rec['eval_default']['success']:.3f} "
                  f"ood={rec['eval_ood']['success']:.3f}", flush=True)
            rec = run_one("pixel_1demo_N400", verified4, 1, "pixel", seed, eval_envs, device,
                          epochs, data_seed_for(400, seed))
            ab_runs["pixel_1demo_N400"].append(rec)
            print(f"[ablation] pixel_400 seed={seed} succ={rec['eval_default']['success']:.3f} "
                  f"ood={rec['eval_ood']['success']:.3f} anchor={rec['eval_default']['anchor_acc']:.3f}", flush=True)

    # ---------------- RoboExpand-style expansion (N=100) ----------------
    exp_runs = defaultdict(list)
    variant_cfg = {
        "layout_only": ("default", "default"),
        "layout_cam": ("perturb", "default"),
        "layout_visual": ("default", "perturb"),
        "full": ("perturb", "perturb"),
    }
    for variant in ["repeat8"] + exp_variants:
        for seed in SEEDS:
            raw, verified, info = pools[(100, seed)]
            if variant == "repeat8":
                # data/step-volume control: the 1-demo sample list repeated 8x (no new layouts/visuals)
                rng_data = np.random.default_rng(data_seed_for(100, seed))
                base_samples = sim.build_training_data(verified, rng_data, k=1)
                rec = run_one("expand_repeat8", verified, 8, "geom", seed, eval_envs, device,
                              epochs, data_seed_for(100, seed), samples=base_samples * 8,
                              extra={"camera_mode": "none", "visual_mode": "none"})
                exp_variant_key = "repeat8"
            else:
                cam_mode, vis_mode = variant_cfg[variant]
                rec = run_one("expand_" + variant, verified, 8, "geom", seed, eval_envs, device,
                              epochs, data_seed_for(100, seed), cam_mode=cam_mode, vis_mode=vis_mode,
                              extra={"camera_mode": cam_mode, "visual_mode": vis_mode})
                exp_variant_key = variant
            exp_runs[exp_variant_key].append(rec)
            print(f"[expand] {exp_variant_key} seed={seed} samples={rec['n_samples']} "
                  f"corrupt={rec['corrupt_rate']:.3f} train={rec['train_time_s']:.1f}s "
                  f"succ={rec['eval_default']['success']:.3f} ood={rec['eval_ood']['success']:.3f} "
                  f"anchor={rec['eval_default']['anchor_acc']:.3f}/{rec['eval_ood']['anchor_acc']:.3f}",
                  flush=True)

    # ---------------- assemble metrics ----------------
    all_runs = []
    for N in N_LIST:
        all_runs.extend(scaling_runs[N])
    for k, v in ab_runs.items():
        all_runs.extend(v)
    for k, v in exp_runs.items():
        all_runs.extend(v)

    metrics = {
        "meta": {
            "description": "Lightweight mechanism-level reproduction of RoMA and RoboExpand "
                           "(2.5D tabletop point-placement simulation). Not a full paper reproduction.",
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "torch": torch.__version__, "numpy": np.__version__,
            "epochs": epochs, "seeds": SEEDS, "N_LIST": N_LIST, "quick": bool(args.quick),
            "eval_envs": len(eval_envs), "wall_time_s": float(time.time() - t_start),
        },
        "verification": verification,
        "scaling": {str(N): aggregate(scaling_runs[N]) for N in N_LIST},
        "ablations": {},
        "expansion": {},
        "runs": all_runs,
    }
    metrics["ablations"]["filtered_1demo_N100"] = aggregate(scaling_runs[100])
    metrics["ablations"]["geom_1demo_N400"] = aggregate(scaling_runs[400]) if 400 in scaling_runs else None
    for tag, runs in ab_runs.items():
        metrics["ablations"][tag] = aggregate(runs)
    metrics["expansion"]["1demo"] = aggregate(scaling_runs[100])
    for variant, runs in exp_runs.items():
        metrics["expansion"][variant] = aggregate(runs)

    # plots
    plot_verification(metrics, plots_dir)
    plot_scaling(metrics, plots_dir)
    plot_ablations(metrics, plots_dir)
    plot_expansion(metrics, plots_dir)
    metrics["plots"] = ["plots/verification.png", "plots/scaling.png",
                        "plots/ablations.png", "plots/expansion.png"]

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[done] wall={time.time()-t_start:.1f}s metrics -> {os.path.join(out_dir, 'metrics.json')}",
          flush=True)


if __name__ == "__main__":
    main()
