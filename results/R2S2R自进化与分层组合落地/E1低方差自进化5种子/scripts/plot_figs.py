# -*- coding: utf-8 -*-
"""Local plotting for E1 low-variance DAgger self-evolution."""
import os, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "dagger_evolution_results.json")
FIGS = os.path.join(BASE, "figs")
os.makedirs(FIGS, exist_ok=True)

with open(RESULTS, encoding="utf-8") as f:
    R = json.load(f)

seeds = R["config"]["protocol"]["seeds"]
rounds = R["config"]["protocol"]["rounds"]
KEYS = ["E_mid", "E_hard", "E_ood"]
LAB = {"E_mid": "E_mid (D(0.5), n=300)", "E_hard": "E_hard (D(1.0)=P_task, n=500)", "E_ood": "E_ood (extrapolation, n=300)"}
C_U, C_E, C_PI = "#1f77b4", "#d62728", "#555555"

pi0 = {k: R["meta"]["pi0_eval"][k]["success_rate"] for k in KEYS}
expert = {k: R["meta"]["expert_ceiling"][k]["success_rate"] for k in KEYS}


def series(grp, k):
    """mean, std(ddof=0), per_seed arrays (shape [n_seeds, rounds+1]) over rounds 0..R."""
    m = [pi0[k]]
    sd = [0.0]
    per = [[pi0[k]] for _ in seeds]
    for r in range(1, rounds + 1):
        vals = [R["seeds"][str(s)][grp]["rounds"][str(r)]["eval"][k]["success_rate"] for s in seeds]
        m.append(np.mean(vals)); sd.append(np.std(vals))
        for si, v in enumerate(vals):
            per[si].append(v)
    return np.array(m), np.array(sd), [np.array(x) for x in per]


# ---------------- fig1: round curves ----------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=140)
x = np.arange(0, rounds + 1)
for ax, k in zip(axes, KEYS):
    for grp, col, mk, name in [("U", C_U, "o", "U: uniform expert data on P_task"),
                               ("E", C_E, "s", "E: failure-targeted expert data (difficulty self-evolution)")]:
        m, sd, per = series(grp, k)
        ax.plot(x, m, marker=mk, color=col, lw=2, label=name)
        ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=col, alpha=0.16, lw=0)
        for s_i, vals in enumerate(per):
            ax.plot(x, vals, color=col, alpha=0.22, lw=0.8)
    ax.axhline(pi0[k], color=C_PI, ls="--", lw=1.3, label=f"fixed initial pi0 = {pi0[k]:.3f}")
    ax.axhline(expert[k], color="#2ca02c", ls=":", lw=1.3, label=f"scripted expert ceiling = {expert[k]:.3f}")
    ax.set_title(LAB[k], fontsize=10)
    ax.set_xlabel("fine-tuning round (0 = shared fixed pi0)")
    ax.set_ylabel("closed-loop success rate (EMA policy)")
    ax.set_xticks(x)
    ax.set_ylim(min(0.55, min(pi0.values()) - 0.07), 1.02)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7.2, loc="lower right")
fig.suptitle("Fixed pi0 + incremental EMA fine-tuning: E (failure-targeted) vs U (uniform), 5 paired seeds\n"
             "(lines = mean, bands = ±1 std across seeds, faint = individual seeds)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(FIGS, "fig1_round_curves.png"))
plt.close(fig)

# ---------------- fig2: failure map + targeted sampling evolution ----------------
NX, NY = 4, 4
fig, axes = plt.subplots(2, rounds, figsize=(4.4 * rounds, 8.2), dpi=140)
for ri in range(rounds):
    r = ri + 1
    # failure map used in round r (mean fail_rate across seeds)
    mats = []
    for s in seeds:
        rec = R["seeds"][str(s)]["E"]["rounds"][str(r)]
        cells = rec["failure_map_used"]["map_info"]["cells"]
        mat = np.zeros((NX, NY))
        for c in cells:
            mat[c["i"], c["j"]] = c["fail_rate"]
        mats.append(mat)
    mm = np.mean(mats, axis=0)
    ax = axes[0, ri]
    im = ax.imshow(mm.T, origin="lower", cmap="Reds", vmin=0, vmax=max(0.5, np.nanmax(mm)), aspect="auto")
    for i in range(NX):
        for j in range(NY):
            ax.text(i, j, f"{mm[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if mm[i, j] > 0.3 else "black")
    map_pol_sr = np.mean([R["seeds"][str(s)]["E"]["rounds"][str(r)]["failure_map_used"]["policy_success_on_map_pool"] for s in seeds])
    ax.set_title(f"Round {r}: policy failure-rate map\n(policy used for targeting: mean SR on map_pool = {map_pol_sr:.3f})", fontsize=9)
    ax.set_xlabel("block x cell (left -> right: -0.34 -> -0.085)")
    ax.set_ylabel("block y cell (bottom -> top: -0.17 -> 0.17)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # targeted sampling distribution for seed 0 (and all-seed stats)
    ax2 = axes[1, ri]
    rec0 = R["seeds"][str(seeds[0])]["E"]["rounds"][str(r)]
    conds = rec0["sampling"]["conds"]
    n_uni = int(round(0.3 * (215)))
    tg = np.array(conds[n_uni:])
    ax2.scatter(tg[:, 0], tg[:, 1], c=np.abs(tg[:, 2]), cmap="viridis", s=22, alpha=0.85, vmin=0, vmax=40)
    ax2.set_xlim(-0.35, -0.075)
    ax2.set_ylim(-0.18, 0.18)
    ax2.set_title(f"Round {r}: E targeted initial conditions (seed {seeds[0]})\n"
                  f"mean |bx|={np.mean(np.abs(tg[:, 0])):.3f}, mean |yaw|={np.mean(np.abs(tg[:, 2])):.1f}°\n"
                  f"mean difficulty={np.mean([np.sqrt((((p[0]+0.2125)/0.1275)**2+(p[1]/0.17)**2+(p[2]/40.0)**2)/3) for p in tg]):.3f}",
                  fontsize=8.5)
    ax2.set_xlabel("block x (m)")
    ax2.set_ylabel("block y (m)")
    ax2.grid(alpha=0.3)
    sc = ax2.collections[0]
    cb = plt.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label("|block yaw| (deg)", fontsize=8)
fig.suptitle("Scene difficulty self-evolution: failure-rate map (top, 4x4 cells of (bx,by), mean over 5 seeds)\n"
             "and E's targeted sampling distribution (bottom, colored by |yaw|)", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(FIGS, "fig2_scene_failure_evolution.png"))
plt.close(fig)

# ---------------- fig3: final bars + robustness ----------------
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=140, gridspec_kw={"width_ratios": [1.35, 1.0]})
ax = axes[0]
x = np.arange(len(KEYS))
w = 0.26
for gi, (name, key, col) in enumerate([("fixed pi0", None, C_PI), ("U (uniform) round 3", "U", C_U), ("E (failure-targeted) round 3", "E", C_E)]):
    if key is None:
        vals = [pi0[k] for k in KEYS]
        ax.bar(x + (gi - 1) * w, vals, width=w, color=col, alpha=0.75, label=name)
    else:
        vals = [np.mean([R["seeds"][str(s)][key]["rounds"][str(rounds)]["eval"][k]["success_rate"] for s in seeds]) for k in KEYS]
        errs = [np.std([R["seeds"][str(s)][key]["rounds"][str(rounds)]["eval"][k]["success_rate"] for s in seeds]) for k in KEYS]
        ax.bar(x + (gi - 1) * w, vals, width=w, yerr=errs, capsize=3, color=col, alpha=0.85,
               label=f"{name} (mean±std, 5 seeds)")
        for si, s in enumerate(seeds):
            pv = [R["seeds"][str(s)][key]["rounds"][str(rounds)]["eval"][k]["success_rate"] for k in KEYS]
            ax.scatter(x + (gi - 1) * w + (si - 2) * 0.012, pv, color="black", s=7, alpha=0.6, zorder=5)
for i, k in enumerate(KEYS):
    ax.axhline(expert[k], xmin=(i + 0.05) / 3, xmax=(i + 0.95) / 3, color="#2ca02c", ls=":", lw=1.2)
ax.set_xticks(x)
ax.set_xticklabels(["E_mid\n(D(0.5), n=300)", "E_hard\n(D(1.0), n=500)", "E_ood\n(extrapolation, n=300)"])
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("closed-loop success rate")
ax.set_title("Final policies (round 3): E_mid / E_hard / E_ood (green dotted = expert ceiling)")
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8, loc="lower left")

ax = axes[1]
rob = R.get("robustness", {})
Ls = [0, 1, 2, 3]
for scen, xl, title in [("rob_pos", "initial position bias L0..L3 (cm: 0,1,2,3)", "Perturbation: scene position bias"),
                        ("rob_yaw", "initial yaw bias L0..L3 (deg: 0,10,20,30)", "Perturbation: block yaw bias")]:
    pass
labels = ["L0", "L1", "L2", "L3"]
for key, col, mk, lab in [("pi0", C_PI, "^", "pi0"), ("U", C_U, "o", "U round 3"), ("E", C_E, "s", "E round 3")]:
    for scen, ls2 in [("rob_pos", "-"), ("rob_yaw", "--")]:
        ms, ss = [], []
        for li in range(4):
            k = f"{scen}_L{li}"
            if key == "pi0":
                vals = [rob["pi0"][k]["success_rate"]]
            else:
                vals = [rob[f"s{s}_{key}"][k]["success_rate"] for s in seeds if f"s{s}_{key}" in rob]
            ms.append(np.mean(vals)); ss.append(np.std(vals))
        ax.errorbar(np.arange(4), ms, yerr=ss, color=col, ls=ls2, marker=mk, capsize=3,
                    label=f"{lab} {'position' if scen == 'rob_pos' else 'yaw'}")
ax.set_xticks(range(4))
ax.set_xticklabels(labels)
ax.set_xlabel("perturbation level")
ax.set_ylabel("success rate")
ax.set_title("Robustness under initial perturbation (120 fixed base conditions)")
ax.set_ylim(0.55, 1.03)
ax.grid(alpha=0.3)
ax.legend(fontsize=7.2, loc="lower left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig3_final_bars_robustness.png"))
plt.close(fig)

# ---------------- fig4: difficulty curve D(s) ----------------
DL = R["config"]["test_sets"]["diff_curve"]["levels"]
dkeys = ["diff_%.2f" % s for s in DL]
fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=140)
xs = np.array(DL)
if "pi0_diff_curve" in R["meta"]:
    ms = [R["meta"]["pi0_diff_curve"][dk]["success_rate"] for dk in dkeys]
    ax.plot(xs, ms, color=C_PI, ls="--", marker="^", label="fixed pi0")
if "expert_diff_curve" in R["meta"]:
    ms = [R["meta"]["expert_diff_curve"][dk]["success_rate"] for dk in dkeys]
    ax.plot(xs, ms, color="#2ca02c", ls=":", marker="D", label="scripted expert ceiling")
e_cols = {1: "#ff9896", 2: "#e34a33", 3: "#8b0000"}
for grp in ("E", "U"):
    rlist = list(range(1, rounds + 1)) if grp == "E" else [rounds]
    for r in rlist:
        ms, ss = [], []
        for dk in dkeys:
            vals = [R["seeds"][str(s)][grp]["rounds"][str(r)].get("eval_diff_curve", {}).get(dk, {}).get("success_rate", np.nan) for s in seeds]
            vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
            ms.append(np.mean(vals) if vals else np.nan)
            ss.append(np.std(vals) if vals else 0.0)
        if grp == "E":
            ax.errorbar(xs, ms, yerr=ss, color=e_cols[r], ls="-", marker="s", capsize=3,
                        label=f"E failure-targeted, round {r}")
        else:
            ax.errorbar(xs, ms, yerr=ss, color=C_U, ls="--", marker="o", capsize=3,
                        label=f"U uniform, round {r}")
ax.set_xlabel("scene difficulty level s in D(s)  (0 = nominal D0 .. 1 = hard P_task D1)")
ax.set_ylabel("closed-loop success rate")
ax.set_title("Success rate on the fixed difficulty ladder D(0), D(0.25), D(0.5), D(0.75), D(1.0)\n(100 fixed conditions per level, mean ± std over 5 seeds)")
ax.grid(alpha=0.3)
ax.set_ylim(0.55, 1.02)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig4_difficulty_ladder.png"))
plt.close(fig)

print("figures saved to", FIGS)
