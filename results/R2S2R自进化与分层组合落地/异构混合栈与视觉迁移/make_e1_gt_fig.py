# -*- coding: utf-8 -*-
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

s = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\e1_gt_5seed_summary.json", encoding="utf-8"))
raw = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\dagger_evo_results_remote.json", encoding="utf-8"))
ceil = raw["meta"]["expert_ceiling"]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=150)
titles = {"E_mid": "E_mid（中等难度分布 D(0.5)）", "E_hard": "E_hard（宽任务分布 D(1.0)）", "E_ood": "E_ood（分布外 OOD 扩展）"}
xs = [0, 1, 2, 3]
for ax, k in zip(axes, ("E_mid", "E_hard", "E_ood")):
    pi0 = s["pi0"][k] * 100
    u_m = [pi0] + [s["rounds"][r]["U"][k]["mean"] * 100 for r in ("1", "2", "3")]
    u_s = [0] + [s["rounds"][r]["U"][k]["std"] * 100 for r in ("1", "2", "3")]
    e_m = [pi0] + [s["rounds"][r]["E"][k]["mean"] * 100 for r in ("1", "2", "3")]
    e_s = [0] + [s["rounds"][r]["E"][k]["std"] * 100 for r in ("1", "2", "3")]
    c = ceil.get(k, {}).get("success_rate")
    ax.axhline(pi0, color="#888", ls="--", lw=1.2, label=f"初始 π0 = {pi0:.1f}%")
    if c:
        ax.axhline(c*100, color="#27ae60", ls=":", lw=1.4, label=f"专家上限 ≈ {c*100:.1f}%")
    ax.plot(xs, u_m, "o-", color="#3a7bd5", lw=2.2, ms=6, label="均匀采样 U（5种子均值）")
    ax.fill_between(xs, np.array(u_m)-np.array(u_s), np.array(u_m)+np.array(u_s), color="#3a7bd5", alpha=0.14)
    ax.plot(xs, e_m, "s-", color="#d35400", lw=2.4, ms=6, label="失败定向 E（5种子均值）")
    ax.fill_between(xs, np.array(e_m)-np.array(e_s), np.array(e_m)+np.array(e_s), color="#d35400", alpha=0.14)
    # mark E-U p at r1
    p1 = s["paired_tests"]["1"][k]["E_vs_U"]["p_t"]
    ax.annotate(f"r1 E-U: +{(e_m[1]-u_m[1]):.2f}pp\np={p1:.2g}" if p1 >= 1e-4 else f"r1 p={p1:.1e}",
                xy=(1, e_m[1]), xytext=(1.12, e_m[1] + (3.0 if k != "E_mid" else 0.55)),
                arrowprops=dict(arrowstyle="->", color="#d35400", lw=1), fontsize=9.2, color="#b34700", fontweight="bold")
    ax.set_title(titles[k], fontsize=11.5, fontweight="bold")
    ax.set_xticks(xs, ["π0\n初始", "第1轮", "第2轮", "第3轮"])
    ax.set_ylim(min(u_m) - 8, 101.5)
    ax.grid(alpha=0.25)
    ax.set_ylabel("成功率 (%)" if k == "E_mid" else "")
    for x, y in zip(xs, e_m):
        ax.text(x, y + (0.9 if k != "E_mid" else 0.16), f"{y:.1f}", ha="center", fontsize=8.2, color="#d35400")
axes[0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)
fig.suptitle("固定初始策略增量 DAgger + EMA 的自进化效果（5 种子配对，每轮同预算）", fontsize=14.5, fontweight="bold")
plt.tight_layout()
out = r"C:\Users\tzh03\piper_hier_bridge\figs\fig_e1_gt_curves.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
