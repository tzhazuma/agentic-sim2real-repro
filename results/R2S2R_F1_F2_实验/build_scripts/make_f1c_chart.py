# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
OUT = os.path.join(M, "figs")
soup = json.load(open(os.path.join(M, "f1c", "f1c_soup_results.json"), encoding="utf-8"))
s2 = json.load(open(os.path.join(M, "f1c", "f1c_sft2_results.json"), encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=150)

# Left: clean-reload grouped bars across models
models = [
    ("初始基线\npure_init_B", soup["pure_init_B"]),
    ("RL best\npure_brl_B", soup["pure_brl_B"]),
    ("模型汤 α=0.8\nsoup_a80", soup["soup_a80"]),
    ("SFT2\n(干净重载B)", dict(orig200=s2["reload_methodB"]["orig200"], new200=s2["reload_methodB"]["new200"])),
]
x = np.arange(len(models)); w = 0.35
ov = [100*m["orig200"]["semantic"] for _, m in models]
nv = [100*m["new200"]["semantic"] for _, m in models]
b1 = axes[0].bar(x - w/2, ov, w, color="#5b8ff9", label="原留出集 orig200")
b2 = axes[0].bar(x + w/2, nv, w, color="#2aa876", label="新零重叠句式 new200")
axes[0].axhline(99.5, color="#d03050", ls="--", lw=1.3, label="语义验收线 ≥99.5%")
for bs in (b1, b2):
    for b in bs:
        h = b.get_height()
        axes[0].text(b.get_x()+b.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels([k for k, _ in models], fontsize=8.8)
axes[0].set_ylim(30, 113); axes[0].set_ylabel("语义正确率 (%)")
axes[0].set_title("F1-C 干净重载（无 hook 权重加载法）各模型语义正确率\n基线精确复现 99.5% / 50.5%；SFT 与模型汤提升新集但原集略回落", fontsize=10.2)
axes[0].legend(fontsize=8, loc="lower left"); axes[0].grid(axis="y", alpha=0.25)

# Right: soup alpha tradeoff curve + token mean inset info
alphas = [0.0, 0.3, 0.5, 0.65, 0.8, 1.0]
o_curve = [100*soup["pure_init_B"]["orig200"]["semantic"]] + [100*soup[k]["orig200"]["semantic"] for k in ("soup_a30","soup_a50","soup_a65","soup_a80")] + [100*soup["pure_brl_B"]["orig200"]["semantic"]]
n_curve = [100*soup["pure_init_B"]["new200"]["semantic"]] + [100*soup[k]["new200"]["semantic"] for k in ("soup_a30","soup_a50","soup_a65","soup_a80")] + [100*soup["pure_brl_B"]["new200"]["semantic"]]
t_curve = [soup["pure_init_B"]["new200"]["tok_mean"]] + [soup[k]["new200"]["tok_mean"] for k in ("soup_a30","soup_a50","soup_a65","soup_a80")] + [soup["pure_brl_B"]["new200"]["tok_mean"]]

axes[1].plot(alphas, o_curve, "-o", color="#5b8ff9", lw=2, label="orig200 语义")
axes[1].plot(alphas, n_curve, "-s", color="#2aa876", lw=2, label="new200 语义")
axes[1].axhline(99.5, color="#d03050", ls=":", lw=1)
for a, yv in zip(alphas, n_curve):
    axes[1].text(a, yv + 1.2, f"{yv:.1f}", ha="center", fontsize=8, color="#1d7a52")
for a, yv in zip(alphas, o_curve):
    axes[1].text(a, yv - 2.6, f"{yv:.1f}", ha="center", fontsize=8, color="#3b73d6")
axes[1].set_xlabel("模型汤插值权重 α（0=初始基线，1=RL best_rl）")
axes[1].set_ylabel("干净重载语义正确率 (%)")
axes[1].set_ylim(40, 108)
axes[1].set_title("LoRA+符号增量权重插值（模型汤）的原集–新集权衡曲线\nnew200 平均 token 13.27→13.67（小数符号开销超 ≤13 目标）", fontsize=10.2)
axes[1].legend(fontsize=8.5, loc="center left"); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f1c_dsl.png"))
plt.close()
print("fig_f1c_dsl.png updated with clean-reload + soup results")
