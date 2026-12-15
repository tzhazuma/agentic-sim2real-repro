"""v2 experiments: multi-scale counterexample verifier + extended scaling points.

Compares fixed near-miss verifier vs multi-scale verifier on 1000 candidate
environments (bug capture, false negatives, label corruption) and runs
environment scaling N in {20, 100, 400, 800} with 3 seeds, recording
success (default / OOD), anchor accuracy and training time.

Usage:
    python experiments.py --out_dir ./results [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sim
import models

BUG_ORDER = ["none", "loose_tol", "loose_mild", "zero_tol", "no_yaw", "shifted_ref", "wrong_ref"]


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
           "verifier": runs[0]["verifier"]}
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
    out["corrupt_rate_mean"], out["corrupt_rate_std"] = mean_std([r["corrupt_rate"] for r in runs])
    out["valid_rate_mean"], out["valid_rate_std"] = mean_std(
        [r["pool_info"]["valid_rate"] for r in runs])
    out["candidates_tested_mean"], _ = mean_std(
        [r["pool_info"]["candidates_tested"] for r in runs])
    for rel in sim.RELATIONS:
        m, s = mean_std([r["eval_default"]["per_relation"][rel] for r in runs])
        out.setdefault("per_relation_default", {})[rel] = {"mean": m, "std": s}
        m, s = mean_std([r["eval_ood"]["per_relation"][rel] for r in runs])
        out.setdefault("per_relation_ood", {})[rel] = {"mean": m, "std": s}
    return out


def collect_verification(seed=424242, n_pool=1000, bug_prob=0.4):
    """Same candidate pool, evaluated by fixed and multi-scale verifiers."""
    rng = np.random.default_rng(seed)
    pool = []
    for i in range(n_pool):
        rel = sim.RELATIONS[i % len(sim.RELATIONS)]
        pool.append(sim.sample_raw_program(i, rng, bug_prob=bug_prob, relation=rel))
    res = {}
    for mode in ("fixed", "multiscale"):
        by_bug = {}
        check_fail = Counter()
        corrupt_rng = np.random.default_rng(seed + 5)
        passed_flags = []
        for p in pool:
            passed_flags.append(sim.verify_env(p, mode=mode)["passed"])
        for bug in BUG_ORDER:
            sub_idx = [i for i, p in enumerate(pool) if p["bug"] == bug]
            if not sub_idx:
                continue
            n_ver = sum(passed_flags[i] for i in sub_idx)
            for i in sub_idx:
                for cname, ok in sim.verify_env(pool[i], mode=mode)["checks"].items():
                    if not ok:
                        check_fail[cname] += 1
            corrupt = 0
            for i in sub_idx:
                if passed_flags[i]:
                    st = sim.expert_plan(pool[i], corrupt_rng)
                    corrupt += int(sim.is_label_corrupted(st, pool[i]))
            by_bug[bug] = {
                "n": len(sub_idx),
                "verifier_passed": int(n_ver),
                "verifier_passed_rate": float(n_ver / len(sub_idx)),
                "verifier_caught": int(len(sub_idx) - n_ver),
                "verifier_caught_rate": float((len(sub_idx) - n_ver) / len(sub_idx)),
                "verified_label_corrupt_rate": float(corrupt / n_ver) if n_ver else None,
            }
        by_rel = {}
        for rel in sim.RELATIONS:
            idx = [i for i, p in enumerate(pool) if p["relation"] == rel]
            by_rel[rel] = {"n": len(idx),
                           "verifier_passed": int(sum(passed_flags[i] for i in idx)),
                           "verifier_passed_rate": float(np.mean([passed_flags[i] for i in idx]))}
        clean = [i for i, p in enumerate(pool) if p["bug"] == "none"]
        buggy = [i for i, p in enumerate(pool) if p["bug"] != "none"]
        passed = int(sum(passed_flags))
        res[mode] = {
            "pool_size": n_pool, "bug_prob": bug_prob,
            "verifier_passed": passed, "overall_pass_rate": float(passed / n_pool),
            "clean_count": len(clean),
            "clean_pass_rate": float(np.mean([passed_flags[i] for i in clean])),
            "buggy_count": len(buggy),
            "buggy_caught": int(sum(not passed_flags[i] for i in buggy)),
            "buggy_caught_rate": float(np.mean([not passed_flags[i] for i in buggy])),
            "buggy_passed_false_negative": int(sum(passed_flags[i] for i in buggy)),
            "check_failure_counts": dict(check_fail),
            "by_bug": by_bug, "by_relation": by_rel,
        }
    return res


def get_env_pool(N, seed, verifier, bug_prob=0.4):
    """Candidate stream of N raw programs plus extra candidates until N pass."""
    rng = np.random.default_rng(100000 + N * 100 + seed)
    raw = []
    trials = 0
    for i in range(N):
        rel = sim.RELATIONS[i % len(sim.RELATIONS)]
        p = sim.sample_raw_program(i, rng, bug_prob=bug_prob, relation=rel)
        if verifier == "multiscale":
            p["verified"] = sim.verify_env(p, mode="multiscale")["passed"]
        raw.append(p)
        trials += 1
    verified = [p for p in raw if p["verified"]]
    k = 0
    while len(verified) < N:
        rel = sim.RELATIONS[(N + k) % len(sim.RELATIONS)]
        p = sim.sample_raw_program(N + k, rng, bug_prob=bug_prob, relation=rel)
        if verifier == "multiscale":
            p["verified"] = sim.verify_env(p, mode="multiscale")["passed"]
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
        "valid_count_requested": N,
        "first_N_raw_valid": int(sum(p["verified"] for p in raw)),
    }
    return raw, verified, info


def data_seed_for(N, seed):
    return 300000 + N * 100 + seed


def run_one(programs, verifier, seed, eval_envs, device, epochs, data_seed, pool_info):
    rng_data = np.random.default_rng(data_seed)
    samples = sim.build_training_data(programs, rng_data, k=1)
    model, train_time = models.train_policy(samples, "geom", seed=seed, device=device, epochs=epochs)
    ev_def = models.eval_policy(model, "geom", eval_envs, device=device, ood=False)
    ev_ood = models.eval_policy(model, "geom", eval_envs, device=device, ood=True)
    return {
        "verifier": verifier, "N": len(programs), "seed": seed,
        "n_envs": len(programs), "n_samples": len(samples),
        "corrupt_rate": float(np.mean([s["corrupted"] for s in samples])),
        "train_time_s": float(train_time), "epochs": epochs, "data_seed": int(data_seed),
        "eval_default": ev_def, "eval_ood": ev_ood, "pool_info": pool_info,
    }


def plot_verification(ver, plots_dir):
    bugs = [b for b in BUG_ORDER if b != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(bugs))
    w = 0.38
    for j, (mode, label, color) in enumerate([("fixed", "fixed 1.5x near-miss", "#9e9e9e"),
                                              ("multiscale", "multi-scale + random", "#4f81bd")]):
        vals = [ver[mode]["by_bug"][b]["verifier_caught_rate"] for b in bugs]
        bars = axes[0].bar(x + (j - 0.5) * w, vals, w, label=label, color=color)
        for b in bars:
            axes[0].annotate(f"{b.get_height():.2f}",
                             (b.get_x() + b.get_width() / 2, b.get_height()),
                             ha="center", va="bottom", fontsize=6,
                             xytext=(0, 2), textcoords="offset points")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bugs, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("buggy env catch rate")
    axes[0].set_title("Verifier catch rate by injected bug (1000 candidates)")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)

    labels = ["loose_mild\nlabel corrupt", "loose_mild\nfalse negative", "buggy overall\ncatch rate"]
    fixed_u = ver["fixed"]["by_bug"]["loose_mild"]["verified_label_corrupt_rate"] or 0.0
    multi_u = ver["multiscale"]["by_bug"]["loose_mild"]["verified_label_corrupt_rate"] or 0.0
    vals_fixed = [fixed_u, ver["fixed"]["by_bug"]["loose_mild"]["verifier_passed_rate"],
                  ver["fixed"]["buggy_caught_rate"]]
    vals_multi = [multi_u, ver["multiscale"]["by_bug"]["loose_mild"]["verifier_passed_rate"],
                  ver["multiscale"]["buggy_caught_rate"]]
    x2 = np.arange(len(labels))
    axes[1].bar(x2 - w / 2, vals_fixed, w, label="fixed", color="#9e9e9e")
    axes[1].bar(x2 + w / 2, vals_multi, w, label="multi-scale", color="#4f81bd")
    for xi, (a, b) in enumerate(zip(vals_fixed, vals_multi)):
        axes[1].annotate(f"{a:.2f}", (xi - w / 2, a), ha="center", va="bottom", fontsize=7)
        axes[1].annotate(f"{b:.2f}", (xi + w / 2, b), ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("loose_mild handling (lower is better)")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "verification_compare.png"), dpi=150)
    plt.close(fig)


def plot_scaling(metrics, plots_dir):
    sc_m = metrics["scaling_multiscale"]
    sc_f = metrics.get("scaling_fixed", {})
    Ns = sorted(int(k) for k in sc_m.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for key, label, color in [("success", "in-distribution", "#4f81bd"),
                              ("success_ood", "OOD camera+lighting", "#c0504d")]:
        means = [sc_m[str(n)][key + "_mean"] for n in Ns]
        stds = [sc_m[str(n)][key + "_std"] for n in Ns]
        ax.errorbar(Ns, means, yerr=stds, marker="o", capsize=4, color=color,
                    label=f"multi-scale: {label}")
    if sc_f:
        Nf = sorted(int(k) for k in sc_f.keys())
        for key, color in [("success", "#4f81bd"), ("success_ood", "#c0504d")]:
            means = [sc_f[str(n)][key + "_mean"] for n in Nf]
            stds = [sc_f[str(n)][key + "_std"] for n in Nf]
            ax.errorbar(Nf, means, yerr=stds, marker="s", capsize=3, linestyle="--",
                        color=color, alpha=0.55, label=f"fixed verifier: {key}")
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("training environments N (1 demo each)")
    ax.set_ylabel("held-out success rate")
    ax.set_title("Environment scaling (3 seeds)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6)

    ax = axes[1]
    cr_m = [sc_m[str(n)]["corrupt_rate_mean"] for n in Ns]
    cr_m_s = [sc_m[str(n)]["corrupt_rate_std"] for n in Ns]
    ax.bar(np.arange(len(Ns)) - 0.2, cr_m, 0.4, yerr=cr_m_s, capsize=2,
           label="multi-scale", color="#4f81bd")
    if sc_f:
        Nf = sorted(int(k) for k in sc_f.keys())
        cr_f = [sc_f[str(n)]["corrupt_rate_mean"] for n in Nf]
        cr_f_s = [sc_f[str(n)]["corrupt_rate_std"] for n in Nf]
        pos = [Ns.index(n) for n in Nf]
        ax.bar(np.array(pos) + 0.2, cr_f, 0.4, yerr=cr_f_s, capsize=2,
               label="fixed", color="#9e9e9e")
    ax.set_xticks(range(len(Ns)))
    ax.set_xticklabels([f"N={n}" for n in Ns])
    ax.set_ylabel("training-label corruption rate")
    ax.set_title("Verified-dataset label error rate")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    means = [sc_m[str(n)]["anchor_acc_mean"] for n in Ns]
    stds = [sc_m[str(n)]["anchor_acc_std"] for n in Ns]
    ax.errorbar(Ns, means, yerr=stds, marker="o", capsize=4, color="#8064a2",
                label="multi-scale in-dist")
    means = [sc_m[str(n)]["anchor_acc_ood_mean"] for n in Ns]
    stds = [sc_m[str(n)]["anchor_acc_ood_std"] for n in Ns]
    ax.errorbar(Ns, means, yerr=stds, marker="o", capsize=4, color="#f79646",
                label="multi-scale OOD")
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("N")
    ax.set_ylabel("anchor accuracy")
    ax.set_title("Anchor accuracy vs N")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "scaling_v2.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=220)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    N_LIST = [20, 100, 400, 800]
    FIXED_N_LIST = [100, 400]
    SEEDS = [0, 1, 2]
    print(f"[config] device={device} N_LIST={N_LIST} fixed_N_LIST={FIXED_N_LIST} "
          f"seeds={SEEDS} epochs={args.epochs}", flush=True)
    if device.startswith("cuda"):
        print(f"[config] gpu={torch.cuda.get_device_name(0)}", flush=True)
    t_start = time.time()

    verification = collect_verification(seed=424242, n_pool=1000, bug_prob=0.4)
    for mode in ("fixed", "multiscale"):
        v = verification[mode]
        print(f"[verify:{mode}] passed={v['verifier_passed']} overall={v['overall_pass_rate']:.3f} "
              f"clean={v['clean_pass_rate']:.3f} buggy_caught={v['buggy_caught_rate']:.3f} "
              f"loose_mild_caught={v['by_bug']['loose_mild']['verifier_caught_rate']:.3f} "
              f"loose_mild_passed_corrupt={v['by_bug']['loose_mild']['verified_label_corrupt_rate']}",
              flush=True)

    eval_envs = sim.build_eval_envs(100, seed=900000, bug_prob=0.4, verifier="fixed")
    print(f"[eval] held-out envs: {len(eval_envs)}", flush=True)

    scaling_m = {}
    scaling_f = {}
    all_runs = []
    for N in N_LIST:
        runs = []
        for seed in SEEDS:
            raw, verified, info = get_env_pool(N, seed, "multiscale")
            rec = run_one(verified, "multiscale", seed, eval_envs, device,
                          args.epochs, data_seed_for(N, seed), info)
            runs.append(rec)
            all_runs.append(rec)
            print(f"[scale:multi] N={N} seed={seed} cand={info['candidates_tested']} "
                  f"corrupt={rec['corrupt_rate']:.3f} train={rec['train_time_s']:.1f}s "
                  f"succ={rec['eval_default']['success']:.3f} ood={rec['eval_ood']['success']:.3f} "
                  f"anchor={rec['eval_default']['anchor_acc']:.3f}", flush=True)
        scaling_m[str(N)] = aggregate(runs)
    for N in FIXED_N_LIST:
        runs = []
        for seed in SEEDS:
            raw, verified, info = get_env_pool(N, seed, "fixed")
            rec = run_one(verified, "fixed", seed, eval_envs, device,
                          args.epochs, data_seed_for(N, seed), info)
            runs.append(rec)
            all_runs.append(rec)
            print(f"[scale:fixed] N={N} seed={seed} cand={info['candidates_tested']} "
                  f"corrupt={rec['corrupt_rate']:.3f} train={rec['train_time_s']:.1f}s "
                  f"succ={rec['eval_default']['success']:.3f} ood={rec['eval_ood']['success']:.3f} "
                  f"anchor={rec['eval_default']['anchor_acc']:.3f}", flush=True)
        scaling_f[str(N)] = aggregate(runs)

    metrics = {
        "meta": {
            "description": "v2: multi-scale counterexample verifier + extended scaling (N up to 800). "
                           "Lightweight 2.5D tabletop simulation mechanism reproduction.",
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "torch": torch.__version__, "numpy": np.__version__,
            "epochs": args.epochs, "seeds": SEEDS,
            "N_LIST": N_LIST, "fixed_N_LIST": FIXED_N_LIST,
            "eval_envs": len(eval_envs),
            "multiscale_pos_scales": list(sim.MULTISCALE_POS_SCALES),
            "multiscale_yaw_scales": list(sim.MULTISCALE_YAW_SCALES),
            "multiscale_n_angles": sim.MULTISCALE_N_ANGLES,
            "multiscale_n_random": sim.MULTISCALE_N_RANDOM,
            "wall_time_s": float(time.time() - t_start),
        },
        "verification": verification,
        "scaling_multiscale": scaling_m,
        "scaling_fixed": scaling_f,
        "runs": all_runs,
    }
    plot_verification(verification, plots_dir)
    plot_scaling(metrics, plots_dir)
    metrics["plots"] = ["plots/verification_compare.png", "plots/scaling_v2.png"]
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[done] wall={time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
