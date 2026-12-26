# -*- coding: utf-8 -*-
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGS = "/tmp/r2s2r_t1_148/logs"
FIGS = "/tmp/r2s2r_t1_148/figs"
os.makedirs(FIGS, exist_ok=True)


def load(name):
    p = os.path.join(LOGS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def eval_series(log, key="success_rate", field="train_100"):
    xs, ys = [], []
    for it in sorted(log["eval"].keys(), key=lambda k: int(k)):
        e = log["eval"][it]
        if field in e:
            xs.append(e.get("env_steps", int(it) * log["config"]["n_envs"] * log["config"]["T"]))
            ys.append(e[field][key])
    return np.array(xs), np.array(ys)


bc = load("bc.json")
ppo = load("ppo_pure.json")
ppo_bc = load("ppo_bc.json")
ppo_bc_g = load("ppo_bc_gentle.json")
evo_hard = load("evolve_hard.json")
evo_stress = load("evolve_stress.json")
STA = "stress_held"

# ---------------- fig1: BC curve ----------------
if bc is not None:
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=130)
    for field, lab, c in [("train_100", "train distribution (100 seeds)", "#1f77b4"),
                          ("hard_held", "hard wide range (300 seeds)", "#ff7f0e"),
                          (STA, "broader stress range (300 seeds)", "#2ca02c")]:
        xs, ys = [], []
        for ep in sorted(bc["eval"].keys(), key=lambda k: int(k)):
            e = bc["eval"][ep]
            if field in e:
                xs.append(e.get("transitions_seen", int(ep) * bc["n_samples"]))
                ys.append(e[field]["success_rate"])
        if xs:
            ax.plot(xs, ys, marker="o", label=lab, color=c)
    ax.set_xlabel("training transitions seen (epochs x dataset size)")
    ax.set_ylabel("closed-loop success rate")
    ax.set_title("BC (800 expert demos, 43.6k transitions) on RTX 5090 GPU2")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig1_bc_curve.png")
    plt.close(fig)

# ---------------- fig2: PPO curves ----------------
if ppo is not None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=130)
    panels = [(axes[0, 0], "train_100", "train distribution (100 seeds)"),
              (axes[0, 1], "hard_held", "hard wide range (300 seeds)"),
              (axes[1, 0], STA, "broader stress range (300 seeds)")]
    for ax, field, title in panels:
        if ppo_bc is not None:
            x, y = eval_series(ppo_bc, field=field)
            if len(x):
                ax.plot(x, y, marker="s", color="#2ca02c", label="BC + PPO (BC init, 40 iters)")
                ax.axhline(y[0], color="#2ca02c", ls=":", lw=1, alpha=0.7, label=f"BC init eval = {y[0]:.3f}")
        if ppo_bc_g is not None:
            x, y = eval_series(ppo_bc_g, field=field)
            if len(x):
                ax.plot(x, y, marker="^", color="#9467bd", label="BC + PPO gentle (std 0.08, lr 1e-4, 30 iters)")
        x, y = eval_series(ppo, field=field)
        if len(x):
            ax.plot(x, y, marker="o", color="#d62728", label="pure PPO from scratch (40 iters)")
        ax.set_title(title)
        ax.set_xlabel("PPO environment steps")
        ax.set_ylabel("closed-loop success rate")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    ax = axes[1, 1]
    for log, lab, c, m in [(ppo, "pure PPO", "#d62728", "o"), (ppo_bc, "BC + PPO (std 0.3)", "#2ca02c", "s"), (ppo_bc_g, "BC + PPO gentle (std 0.08)", "#9467bd", "^")]:
        if log is None:
            continue
        its = [r["iter"] for r in log["iters"]]
        steps = [r["env_steps"] for r in log["iters"]]
        ret = [r["recent_ep_return_mean"] if r["recent_ep_return_mean"] is not None else np.nan for r in log["iters"]]
        rs = [r["recent_success_rate_last50"] if r["recent_success_rate_last50"] is not None else np.nan for r in log["iters"]]
        ax.plot(steps, ret, marker=m, color=c, label=f"{lab}: recent ep return (last 50 eps)")
        ax2 = ax.twinx()
        ax2.plot(steps, rs, marker=m, ls="--", color=c, alpha=0.6, label=f"{lab}: rollout success rate")
        ax2.set_ylabel("rollout success rate (last 50 eps)")
        ax2.set_ylim(-0.02, 1.05)
    ax.set_xlabel("PPO environment steps")
    ax.set_ylabel("episode return")
    ax.set_title("PPO rollout training signals")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    try:
        h2, l2 = ax2.get_legend_handles_labels()
    except Exception:
        h2, l2 = [], []
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig2_ppo_curves.png")
    plt.close(fig)

# ---------------- fig3: final bars ----------------
methods = []
if bc is not None:
    fe = bc["final_eval"] if "final_eval" in bc else {}
    methods.append(("BC (800 demos)", fe))
if ppo is not None and "final_eval" in ppo:
    methods.append(("Pure PPO\n(from scratch)", ppo["final_eval"]))
if ppo_bc is not None and "final_eval" in ppo_bc:
    methods.append(("BC+PPO\n(std 0.3)", ppo_bc["final_eval"]))
if ppo_bc_g is not None and "final_eval" in ppo_bc_g:
    methods.append(("BC+PPO gentle\n(std 0.08)", ppo_bc_g["final_eval"]))
if methods:
    fields = [("train_100", "train (100)", "#1f77b4"), ("hard_held", "hard wide (300)", "#ff7f0e"),
              (STA, "stress wide (300)", "#2ca02c")]
    x = np.arange(len(methods))
    w = 0.8 / 3.0
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=130)
    for k, (f, lab, c) in enumerate(fields):
        vals = [m[1].get(f, {}).get("success_rate", np.nan) for m in methods]
        bars = ax.bar(x + (k - 1) * w, vals, width=w, label=lab, color=c)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("closed-loop success rate (fixed test seeds)")
    ax.set_title("Final closed-loop success: BC vs pure PPO vs BC+PPO")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig3_final_bars.png")
    plt.close(fig)

# ---------------- fig4: self-evolution ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=130)


def evo_vals(ev, r, grp, key):
    if ev is None:
        return np.nan, np.nan
    if r == 0:
        agg = ev.get("base_agg", {})
    else:
        rr = ev["rounds"].get(str(r), {})
        if "A_agg" not in rr:
            return np.nan, np.nan
        agg = rr[grp + "_agg"]
    return agg.get(key + "_mean", np.nan), agg.get(key + "_std", np.nan)


for ax, ev, title in [(axes[0], evo_hard, "Specified hard range (x[-.27,-.12], y[-.09,.11])\npool=500, held-out=300"),
                      (axes[1], evo_stress, "Broader stress range (x[-.30,-.11], y[-.14,.15])\npool=600, held-out=300")]:
    rounds = [0, 1, 2]
    for grp, lab, c, mk in [("A", "A: uniform random augmentation", "#1f77b4", "o"),
                            ("B", "B: failure-targeted augmentation", "#d62728", "s")]:
        for key, ls in [("held_sr", "-"), ("pool_sr", "--")]:
            if grp == "A" and key == "pool_sr":
                pass
            xs, ys, es = [], [], []
            for r in rounds:
                m, s = evo_vals(ev, r, grp, key)
                if not np.isnan(m):
                    xs.append(r); ys.append(m); es.append(s)
            if xs:
                lbl = f"{lab} ({'held-out 300' if key == 'held_sr' else 'mining pool'})"
                ax.errorbar(xs, ys, yerr=es, marker=mk, color=c, ls=ls, capsize=3, label=lbl, alpha=0.9)
    if ev is not None:
        n_new = ev.get("rounds", {}).get("1", {}).get("n_new", {})
        if isinstance(n_new, dict) and len(n_new) > 0:
            ax.text(0.02, 0.03, f"n_new/round/seed = {n_new}\nsigma={ev['config'].get('sigma')}, seeds={ev['config'].get('seeds')}",
                    transform=ax.transAxes, fontsize=7)
        if "zero_failures" in json.dumps(ev) or ev.get("base_agg", {}).get("pool_sr_mean", 0) >= 1.0:
            ax.text(0.5, 0.5, "Saturated: 0 failures on pool\n(no augmentation budget needed)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color="#444444",
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="#999999"))
    ax.set_xticks(rounds)
    ax.set_xticklabels(["round 0 (base BC)", "round 1", "round 2"])
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("closed-loop success rate")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="lower left")
fig.tight_layout()
fig.savefig(f"{FIGS}/fig4_self_evolution.png")
plt.close(fig)
print("figures written to", FIGS)
