# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 170
NAVY = "#1B2A4A"; BLUE = "#2E6FC9"; TEAL = "#1E9E8A"; ORANGE = "#D35400"; GRAY = "#8A94A6"; RED = "#C0392B"

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准"
FIGS = os.path.join(ROOT, "figs")


def main(n1_json_path):
    d = json.load(open(n1_json_path, encoding="utf-8"))
    levels = d["levels"]
    lkeys = [str(float(l)) for l in levels]
    x = np.arange(len(levels))
    xlabels = [f"s={l}\n(基线 {d['pi0_ladder'][k]['sr']*100:.1f}%)" for l, k in zip(levels, lkeys)]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    # Left: fixed difficulty ladder SR curves across generations for E vs U
    pi0_vals = [d["pi0_ladder"][k]["sr"] * 100 for k in lkeys]
    axes[0].plot(x, pi0_vals, "--o", color=GRAY, lw=2, markersize=6, label="初始模型 π_0 (第0代)")
    for g_idx, g in enumerate(d["generations"][1:], start=1):
        for br, c, mk in (("E", TEAL, "o"), ("U", ORANGE, "s")):
            lad = g[br]["ladder"]
            means = [100.0 * 0.5 * (lad["0"][k]["sr"] + lad["1"][k]["sr"]) for k in lkeys]
            alpha = 0.45 + 0.2 * g_idx
            axes[0].plot(x, means, "-", marker=mk, color=c, lw=1.6 + 0.4 * g_idx, alpha=min(1.0, alpha),
                         label=f"{'失败定向 E' if br=='E' else '均匀扩充 U'} 第{g_idx}代 (s_env={g['s_env']})")
    axes[0].set_xticks(x); axes[0].set_xticklabels(xlabels, fontsize=8.8)
    axes[0].set_ylim(0, 105); axes[0].set_ylabel("固定测试阶梯成功率 (%)")
    axes[0].set_title("固定难度评测阶梯上的逐代演进 (每档 n=30 固定条件，2 训练种子均值)", fontsize=10.8, color=NAVY, fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.3); axes[0].legend(loc="lower left", fontsize=7.8, frameon=True)
    axes[0].set_axisbelow(True)

    # Right: hard-band mean SR (s >= 1.8 levels, i.e., weaker half of ladder) across generations
    hard_idx = [i for i, l in enumerate(levels) if l >= 1.8]
    if len(hard_idx) < 2:
        hard_idx = [2, 3, 4]
    gens = [0, 1, 2, 3][: len(d["generations"])]
    e_means = [float(np.mean(pi0_vals[i] for i in []) ) if False else float(np.mean([pi0_vals[i] for i in hard_idx]))]
    u_means = [e_means[0]]
    e_sd = [0.0]; u_sd = [0.0]
    for g in d["generations"][1:]:
        for br, arr_m, arr_s in (("E", e_means, e_sd), ("U", u_means, u_sd)):
            lad = g[br]["ladder"]
            per_seed_hard = []
            for sd in ("0", "1"):
                vals_sd = [lad[sd][lkeys[i]]["sr"] * 100 for i in hard_idx]
                per_seed_hard.append(float(np.mean(vals_sd)))
            arr_m.append(float(np.mean(per_seed_hard)))
            arr_s.append(float(np.std(per_seed_hard, ddof=0)))

    ax = axes[1]
    ax.errorbar(gens, e_means, yerr=e_sd, fmt="-o", color=TEAL, lw=2.4, markersize=8, capsize=4, label="E：失败定向场景扩充")
    ax.errorbar(gens, u_means, yerr=u_sd, fmt="-s", color=ORANGE, lw=2.4, markersize=8, capsize=4, label="U：均匀场景扩充 (同预算)")
    for gi, (xx, ye, yu) in enumerate(zip(gens, e_means, u_means)):
        ax.annotate(f"{ye:.1f}", (xx, ye), textcoords="offset points", xytext=(-20, 11), ha="center", fontsize=9.5, color=TEAL, fontweight="bold")
        ax.annotate(f"{yu:.1f}", (xx, yu), textcoords="offset points", xytext=(22, -16), ha="center", fontsize=9.5, color=ORANGE, fontweight="bold")
    summary_box = "\n".join(f"第{gi}代: E {ye:.2f}% / U {yu:.2f}%" for gi, ye, yu in zip(gens, e_means, u_means))
    ax.text(0.03, 0.05, summary_box, transform=ax.transAxes, fontsize=8.8, color=NAVY, va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D8DFEA", alpha=0.95))
    ax.set_xticks(gens); ax.set_xticklabels([f"第{g}代" for g in gens]); ax.set_xlim(-0.32, 3.35)
    ax.set_ylabel("困难难度档平均成功率 (%)")
    ax.set_title("困难档平均通过率随代际变化 (误差棒 = 2 个训练种子标准差)", fontsize=10.8, color=NAVY, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.35); ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    ax.set_axisbelow(True)
    lo = max(0, min(min(e_means), min(u_means)) - 12)
    hi = min(108, max(max(e_means), max(u_means)) + 14)
    ax.set_ylim(min(lo, 55), hi)
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_n1_coevo.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out, "E_hard means:", e_means, "U_hard means:", u_means)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "N1_协同自进化闭环", "n1_results.json"))
