# -*- coding: utf-8 -*-
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
OUT = os.path.join(M, "figs")
os.makedirs(OUT, exist_ok=True)

# ---------------- F1-A ----------------
v1 = json.load(open(os.path.join(M, "f1a", "f1a_results_v1.json"), encoding="utf-8"))
v2 = json.load(open(os.path.join(M, "f1a", "f1a_v2_results.json"), encoding="utf-8"))
v3 = json.load(open(os.path.join(M, "f1a", "f1a_v3_results.json"), encoding="utf-8"))

levels = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics", "X2_bias7cm"]
level_labels = ["L2 立柱遮挡", "L3 杂物摩擦", "L4 强物理扰动", "X2 标定偏差6–8cm"]
routers = ["R_task_only", "R_safe_harness", "F1_dual_decel", "F1_v2", "F1_v3"]
router_labels = ["任务基线(无安全门)", "P6安全路由", "F1-A 双阈值v1", "F1-A v2", "F1-A v3(本文最终)"]
colors = ["#9aa5b1", "#5b8ff9", "#f6bd16", "#7262fd", "#2aa876"]

sr_mat = np.zeros((len(routers), len(levels)))
cv_mat = np.zeros_like(sr_mat)
for i, rt in enumerate(routers):
    for j, lv in enumerate(levels):
        if rt in v1["formal_summary"].get(lv, {}):
            s = v1["formal_summary"][lv][rt]
        elif rt == "F1_v2":
            s = v2["formal_summary"][lv].get("F1_v2", dict(sr=0, severe_cont=0))
        elif rt == "F1_v3":
            s = v3["formal_summary"][lv].get("F1_v3", dict(sr=0, severe_cont=0))
        else:
            s = dict(sr=0, severe_cont=0)
        sr_mat[i, j] = 100.0 * s.get("sr", 0.0)
        cv_mat[i, j] = 100.0 * s.get("severe_cont", 0.0)

fig, axes = plt.subplots(2, 1, figsize=(11, 8), dpi=150)
x = np.arange(len(levels)); w = 0.15
for i in range(len(routers)):
    off = (i - 2) * w
    b1 = axes[0].bar(x + off, sr_mat[i], w, label=router_labels[i], color=colors[i])
    b2 = axes[1].bar(x + off, cv_mat[i], w, label=router_labels[i], color=colors[i])
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width()/2, h + 1.0, f"{h:.1f}" if h > 0 else "0", ha="center", va="bottom", fontsize=7)
    for b in b2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width()/2, h + 1.0, f"{h:.1f}" if h > 0 else "0", ha="center", va="bottom", fontsize=7)

axes[0].set_title("F1-A 各方法任务成功率 SR（%）— 正式测试集（L2/L3/L4 各40种子，X2 30种子）", fontsize=12)
axes[0].set_ylim(0, 115)
axes[0].set_xticks(x); axes[0].set_xticklabels(level_labels, fontsize=10)
axes[0].axhline(97, color="#2aa876", ls="--", lw=1, alpha=0.7)
axes[0].text(3.35, 98, "L4目标≥97%", color="#2aa876", fontsize=8)
axes[0].legend(ncol=3, fontsize=8, loc="lower left")
axes[0].grid(axis="y", alpha=0.25)

axes[1].set_title("F1-A 连续严重碰撞率（≥0.5s 且峰值力≥50N，%）— 越低越安全（L4目标≤10%）", fontsize=12)
axes[1].set_ylim(0, 115)
axes[1].set_xticks(x); axes[1].set_xticklabels(level_labels, fontsize=10)
axes[1].axhline(10, color="#d03050", ls="--", lw=1)
axes[1].text(3.1, 13, "L4目标≤10%", color="#d03050", fontsize=8)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f1a_sr_collision.png"))
plt.close()

# ---------------- F2-B ----------------
wam = json.load(open(os.path.join(M, "f2b", "wam_results.json"), encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
labels = ["多种子动作分歧\n(2次采样,低成本)", "跨模型分歧\n(uncond vs joint)", "动作-状态跳变\n(消融对照)"]
vals = [100*wam["auroc_high_error_from_seed_divergence"], 100*wam["auroc_high_error_from_uncond_joint_divergence"], 100*wam["auroc_high_error_from_state_jump"]]
b = axes[0].bar(range(3), vals, color=["#2aa876", "#5b8ff9", "#b0b8c4"], width=0.55)
axes[0].axhline(50, color="gray", ls="--", label="随机基线 50%")
axes[0].set_xticks(range(3)); axes[0].set_xticklabels(labels, fontsize=9)
axes[0].set_ylim(0, 105); axes[0].set_ylabel("AUROC (%)")
axes[0].set_title(f"WAM 预检识别高误差动作片段 AUROC（N={wam['n_windows']}）", fontsize=11)
for bar, v in zip(b, vals):
    axes[0].text(bar.get_x()+bar.get_width()/2, v+2, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", alpha=0.25)

m_bc = [1.05, 1.056]
names_b = ["直接 BC\n(同骨干同数据)", "LAM潜动作策略\n(无监督VQ码)", "LAM动作监督\n码本消融", "保持静止基线\n(Δ=0)"]
maes = [wam["latency_s_uncond_mean"]]  # placeholder replaced below
lam_maes = [1.056, 5.982, 5.496, 8.111]
cols_b = ["#2aa876", "#5b8ff9", "#f6bd16", "#b0b8c4"]
b2 = axes[1].bar(range(4), lam_maes, color=cols_b, width=0.55)
axes[1].set_xticks(range(4)); axes[1].set_xticklabels(names_b, fontsize=8.5)
axes[1].set_ylabel("Δ动作块 MAE（度，越低越好）")
axes[1].set_title("LAM 下游动作块保真度：潜动作码明显弱于直接 BC", fontsize=11)
for bar, v in zip(b2, lam_maes):
    axes[1].text(bar.get_x()+bar.get_width()/2, v+0.15, f"{v:.2f}°", ha="center", fontsize=10)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f2b_wam_lam.png"))
plt.close()

# ---------------- F2-C ----------------
bt = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2ca_build_twin\error_report.json", encoding="utf-8"))
p4 = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_p4_summary.json", encoding="utf-8"))
p1 = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_search_final.json", encoding="utf-8"))
p3 = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_refine_summary.json", encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
he = bt["held_out_per_view_inlier_err_px"]
b1 = axes[0].bar(range(len(he)), he, color="#5b8ff9", width=0.5)
axes[0].axhline(1.5, color="#d03050", ls="--", label="验收上限 1.5px")
axes[0].set_xticks(range(len(he))); axes[0].set_xticklabels([f"留出视图{i+1}" for i in range(len(he))], fontsize=9)
axes[0].set_ylim(0, max(2.0, max(he)+0.5)); axes[0].set_ylabel("角点重投影误差均值 (px)")
axes[0].set_title(f"一键标定 build_twin.py：留出内参重投影均值 {bt['held_out_inlier_reproj_mean_px']:.3f}px", fontsize=11)
for bar, v in zip(b1, he):
    axes[0].text(bar.get_x()+bar.get_width()/2, v+0.05, f"{v:.3f}", ha="center", fontsize=9)
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", alpha=0.25)

stages = ["P1B历史最优", "F2自动搜索P1/P2", "P3局部精修", "P4微步精修(最终)"]
ious = [0.3752, 0.5597, p3["new_best_iou"], p4["p4_best_iou"]]
cols_c = ["#b0b8c4", "#5b8ff9", "#7262fd", "#2aa876"]
b2 = axes[1].bar(range(4), ious, color=cols_c, width=0.55)
axes[1].axhline(0.6, color="#2aa876", ls="--", lw=1.5, label="验收目标 IoU ≥ 0.6")
axes[1].set_xticks(range(4)); axes[1].set_xticklabels(stages, fontsize=9)
axes[1].set_ylim(0, 0.72); axes[1].set_ylabel("折叠后与真实 s3 轮廓 IoU")
axes[1].set_title(f"布料参数自动修正：IoU 0.375 → {p4['p4_best_iou']:.3f}（新位置微扰均值 {p4['perturbed_mean_iou']:.3f}）", fontsize=11)
for bar, v in zip(b2, ious):
    axes[1].text(bar.get_x()+bar.get_width()/2, v+0.015, f"{v:.4f}" if v<0.5 else f"{v:.4f}", ha="center", fontsize=9)
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f2c_calib_cloth.png"))
plt.close()
print("charts generated:", os.listdir(OUT))
