# -*- coding: utf-8 -*-
import os, json, shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"C:\Users\tzh03\piper_hier_bridge"
M = os.path.join(ROOT, "f12_master_results")
OUT = os.path.join(M, "figs")
os.makedirs(OUT, exist_ok=True)
shutil.copy2(os.path.join(ROOT, "lam_supervised_ablation.json"), os.path.join(M, "f2b", "lam_supervised_ablation.json"))

# ---------------- F1-A ----------------
v1 = json.load(open(os.path.join(M, "f1a", "f1a_results_v1.json"), encoding="utf-8"))
v2 = json.load(open(os.path.join(M, "f1a", "f1a_v2_results.json"), encoding="utf-8"))
v3 = json.load(open(os.path.join(M, "f1a", "f1a_v3_results.json"), encoding="utf-8"))

levels = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics", "X2_bias7cm"]
level_labels = ["L2 立柱遮挡", "L3 杂物摩擦", "L4 强物理扰动", "X2 标定偏差6–8cm"]
routers = ["R_task_only", "R_safe_harness", "F1_dual_decel", "F1_v2", "F1_v3"]
router_labels = ["任务基线(无安全门)", "P6安全路由", "F1-A 双阈值v1", "F1-A v2", "F1-A v3(最终)"]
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

fig, axes = plt.subplots(2, 1, figsize=(11, 8.8), dpi=150)
x = np.arange(len(levels)); w = 0.155
for i in range(len(routers)):
    off = (i - 2) * w
    b1 = axes[0].bar(x + off, sr_mat[i], w, label=router_labels[i], color=colors[i])
    b2 = axes[1].bar(x + off, cv_mat[i], w, label=router_labels[i], color=colors[i])
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
    for b in b2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)

axes[0].set_title("F1-A 任务成功率 SR（%，正式测试集 L2/L3/L4 各40种子，X2 30种子）", fontsize=12, pad=8)
axes[0].set_ylim(0, 122)
axes[0].set_xlim(-0.5, 4.15)
axes[0].set_xticks(x); axes[0].set_xticklabels(level_labels, fontsize=10)
axes[0].plot([-0.45, 2.45], [97, 97], color="#2aa876", ls="--", lw=1.3)
axes[0].text(3.48, 97, "L2–L4\n目标≥97%", color="#1d8a5b", fontsize=8, va="center")
axes[0].plot([2.55, 3.45], [95, 95], color="#5b8ff9", ls="--", lw=1.3)
axes[0].text(3.48, 88.5, "X2\n目标≥95%", color="#3b73d6", fontsize=8, va="center")
axes[0].legend(ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
axes[0].grid(axis="y", alpha=0.25)

axes[1].set_title("F1-A 连续严重碰撞率（≥0.5s 且峰值力≥50N，%）— 越低越安全", fontsize=12, pad=8)
axes[1].set_ylim(0, 115)
axes[1].set_xticks(x); axes[1].set_xticklabels(level_labels, fontsize=10)
axes[1].set_xlim(-0.5, 4.15)
axes[1].plot([-0.45, 2.45], [10, 10], color="#d03050", ls="--", lw=1.3)
axes[1].text(3.48, 10, "L2–L4\n碰撞≤10%", color="#d03050", fontsize=8, va="center")
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f1a_sr_collision.png"))
plt.close()

# ---------------- F1-B ----------------
fb = json.load(open(os.path.join(M, "f1b", "f1b_results_formal_final.json"), encoding="utf-8"))
s = fb["summary"]
pols = ["OpenLoop", "StockClosedLoop", "FT_LocalOnly", "FT_CrossArm"]
faults = ["no_fault", "topcam_blackout", "wrist_blackout", "basket_push_out", "block_slip_out"]
fault_labels = ["无故障", "顶视相机黑屏", "腕部相机黑屏", "料篮被推出", "块滑脱"]
pcolors = ["#b0b8c4", "#5b8ff9", "#f6bd16", "#2aa876"]
fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=150)
x = np.arange(len(faults)); w = 0.19
for i, p in enumerate(pols):
    vals = [100.0 * s[p][f]["sr"] for f in faults]
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=["OpenLoop 开环", "StockClosedLoop 普通闭环", "FT_LocalOnly 本地容错重试", "FT_CrossArm 跨臂接管(本文)"][i], color=pcolors[i])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=9,
                fontweight="bold" if i == 3 else "normal", color="#1d7a52" if i == 3 else "#333")
ax.axhline(95, color="#2aa876", ls="--", lw=1.2)
ax.text(4.48, 95, "目标\n≥95%", color="#1d7a52", fontsize=8.5, va="center")
ax.set_ylim(0, 116)
ax.set_xlim(-0.5, 4.88)
ax.set_xticks(x); ax.set_xticklabels(fault_labels, fontsize=11)
ax.set_ylabel("任务成功率 SR (%)")
ax.set_title("F1-B 跨臂接管自愈：4 策略 × 5 条件对比（全新留出种子 20001–20030，每格 30 回合）", fontsize=12, pad=44)
ax.legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
ax.grid(axis="y", alpha=0.25)
mc = fb["mcnemar"]
ax.text(0.015, 0.62, f"跨臂 vs 本地重试 McNemar 精确检验：\n料篮推出 a_only={mc['Cross_vs_Local_basket_push_out']['a_only']}, p={mc['Cross_vs_Local_basket_push_out']['p']:.2e}\n块滑脱 a_only={mc['Cross_vs_Local_block_slip_out']['a_only']}, p={mc['Cross_vs_Local_block_slip_out']['p']:.2e}",
        transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#f4fbf7", ec="#2aa876", alpha=0.95))
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f1b_crossarm.png"))
plt.close()

# ---------------- F2-B ----------------
wam = json.load(open(os.path.join(M, "f2b", "wam_results.json"), encoding="utf-8"))
lam = json.load(open(os.path.join(M, "f2b", "lam_v2_results.json"), encoding="utf-8"))
lam2b = json.load(open(os.path.join(M, "f2b", "lam_v2b_eval.json"), encoding="utf-8"))
sup = json.load(open(os.path.join(M, "f2b", "lam_supervised_ablation.json"), encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
labels = ["多种子动作分歧\n(2次采样,低成本)", "跨模型分歧\n(uncond vs joint)", "本体状态漂移OOD\n(跨模型分歧)", "动作-状态跳变\n(消融对照)"]
vals = [100*wam["auroc_high_error_from_seed_divergence"], 100*wam["auroc_high_error_from_uncond_joint_divergence"],
        100*wam["auroc_state_drift_ood_from_cross_model_div"], 100*wam["auroc_high_error_from_state_jump"]]
b = axes[0].bar(range(4), vals, color=["#2aa876", "#5b8ff9", "#f6bd16", "#b0b8c4"], width=0.58)
axes[0].axhline(50, color="gray", ls="--", label="随机基线 50%")
axes[0].set_xticks(range(4)); axes[0].set_xticklabels(labels, fontsize=8.5)
axes[0].set_ylim(0, 108); axes[0].set_ylabel("AUROC (%)")
axes[0].set_title(f"FastWAM 执行前风险预检 AUROC（N={wam['n_windows']} 窗口）\n单次推理延迟 uncond={wam['latency_s_uncond_mean']*1000:.0f}ms / joint={wam['latency_s_joint_mean']*1000:.0f}ms", fontsize=10.5)
for bar, v in zip(b, vals):
    axes[0].text(bar.get_x()+bar.get_width()/2, v+2, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
axes[0].legend(fontsize=8, loc="lower left")
axes[0].grid(axis="y", alpha=0.25)

names_b = ["直接 BC\n(同骨干同数据)", "LAM策略(K=256\n无坍缩ppl=222)", "LAM策略(K=256\n码均值表解码)", "动作监督消融\n(K=128,码本坍缩)", "保持静止基线\n(Δ=0)"]
lam_maes = [lam["bc_delta_mae_deg"], lam["lam_policy_delta_mae_deg"], lam2b["lam_policy_delta_mae_deg"],
            sup["variants"]["action_sup_LAM_K128"]["lam_policy_delta_mae_deg"], lam["hold_still_delta0_baseline_mae_deg"]]
cols_b = ["#2aa876", "#5b8ff9", "#7262fd", "#f6bd16", "#b0b8c4"]
b2 = axes[1].bar(range(5), lam_maes, color=cols_b, width=0.6)
axes[1].set_xticks(range(5)); axes[1].set_xticklabels(names_b, fontsize=8)
axes[1].set_ylabel("未来 6 步关节增量 MAE（度，越低越好）")
axes[1].set_title(f"LAM 下游动作块保真度：K=256 码本未坍缩（困惑度 {lam['codebook_perplexity']:.0f}/256）\n但潜动作解码精度显著弱于直接 BC（目标比值≥0.9，实测约0.18）", fontsize=10.5)
for bar, v in zip(b2, lam_maes):
    axes[1].text(bar.get_x()+bar.get_width()/2, v+0.15, f"{v:.2f}°", ha="center", fontsize=9.5)
axes[1].set_ylim(0, 9.6)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f2b_wam_lam.png"))
plt.close()

# ---------------- F2-C ----------------
bt = json.load(open(os.path.join(M, "f2ca", "build_twin_outputs", "error_report.json"), encoding="utf-8"))
p4 = json.load(open(os.path.join(ROOT, "f2cb_cloth", "cloth_p4_summary.json"), encoding="utf-8"))
p3 = json.load(open(os.path.join(ROOT, "f2cb_cloth", "cloth_refine_summary.json"), encoding="utf-8"))
shutil.copy2(os.path.join(ROOT, "f2cb_cloth", "cloth_p4_summary.json"), os.path.join(M, "f2cb_cloth_p4_summary.json"))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
he = bt["held_out_per_view_inlier_err_px"]
b1 = axes[0].bar(range(len(he)), he, color="#5b8ff9", width=0.5, label="各留出视图内点误差")
axes[0].axhline(1.5, color="#d03050", ls="--", label="验收上限 1.5px")
axes[0].axhline(bt["held_out_all_point_reproj_mean_px"], color="#f6bd16", ls=":", lw=1.6, label=f"全点(含外点)均值 {bt['held_out_all_point_reproj_mean_px']:.2f}px")
axes[0].set_xticks(range(len(he))); axes[0].set_xticklabels([f"留出视图{i+1}" for i in range(len(he))], fontsize=9)
axes[0].set_ylim(0, 2.8); axes[0].set_ylabel("角点重投影误差均值 (px)")
axes[0].set_title(f"一键标定 build_twin.py（共享 f={bt['shared_f_px']:.0f}px, f/W≈1.545）\n留出内点均值 {bt['held_out_inlier_reproj_mean_px']:.3f}px < 1.5px（达标）", fontsize=10.5)
for bar, v in zip(b1, he):
    axes[0].text(bar.get_x()+bar.get_width()/2, v+0.05, f"{v:.3f}", ha="center", fontsize=9)
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(axis="y", alpha=0.25)

stages = ["P1B历史最优", "自动搜索P1/P2", "P3局部精修", "P4微步精修(最终)"]
ious = [0.3752, 0.5597, p3["new_best_iou"], p4["p4_best_iou"]]
cols_c = ["#b0b8c4", "#5b8ff9", "#7262fd", "#2aa876"]
b2 = axes[1].bar(range(4), ious, color=cols_c, width=0.52)
axes[1].axhline(0.6, color="#2aa876", ls="--", lw=1.5, label="验收目标 IoU ≥ 0.6")
axes[1].errorbar([3.0], [np.mean(p4["perturbed_ious"])], yerr=[[np.mean(p4["perturbed_ious"])-min(p4["perturbed_ious"])], [max(p4["perturbed_ious"])-np.mean(p4["perturbed_ious"])]],
                 fmt="D", color="#d03050", capsize=6, markersize=7, label=f"6组新初态泛化均值 {p4['perturbed_mean_iou']:.3f}")
axes[1].set_xticks(range(4)); axes[1].set_xticklabels(stages, fontsize=9)
axes[1].set_ylim(0, 0.72); axes[1].set_ylabel("折叠后与真实 s3 轮廓 IoU")
axes[1].set_title(f"布料参数自动修正：IoU 0.375 → {p4['p4_best_iou']:.3f}（达标）\n高度比 {p4['p4_h_ratio']:.4f}（真实 0.4388），质心误差 {p4['p4_cent_err']}px", fontsize=10.5)
for bar, v in zip(b2, ious):
    axes[1].text(bar.get_x()+bar.get_width()/2, v+0.012, f"{v:.4f}", ha="center", fontsize=9)
axes[1].legend(fontsize=8, loc="lower right")
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f2c_calib_cloth.png"))
plt.close()

# F2-Ca 2x2 heldout overlays
ov_dir = os.path.join(M, "f2ca", "build_twin_outputs")
ov_files = sorted([f for f in os.listdir(ov_dir) if f.startswith("heldout_overlay_") and f.endswith(".jpg")])
if len(ov_files) >= 4:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), dpi=140)
    recs = bt["held_out_iou_records"]
    for i, ax in enumerate(axes.flat):
        im = Image.open(os.path.join(ov_dir, ov_files[i]))
        ax.imshow(im)
        tag = ov_files[i].split("__")[1].replace(".jpg", "")
        vrecs = [r for r in recs if tag in r["view"]]
        txt = "  ".join([f"{r['obj']}: IoU={r['iou']:.2f}" for r in vrecs]) if vrecs else ""
        ax.set_title(f"留出机位 {i+1}  3D 物体投影框叠加\n{txt}", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_f2ca_heldout_grid.png"))
    plt.close()

# F2-Cb cloth overlay re-render
try:
    import sys
    P1B = r"C:\Users\tzh03\Downloads\复现结果\P1B_布料柔性仿真"
    sys.path.insert(0, os.path.join(P1B, "scripts"))
    sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
    import towel_fold_sim as T
    import mujoco
    WORK = os.path.join(ROOT, "f2cb_cloth", "overlay")
    for sub in ("scenes", "runs", "images"):
        os.makedirs(os.path.join(WORK, sub), exist_ok=True)
    T.SCENE_DIR = os.path.join(WORK, "scenes")
    T.RUN_DIR = os.path.join(WORK, "runs")
    T.IMAGE_DIR = os.path.join(WORK, "images")
    orig_sx = T.scene_xml
    mesh_abs = os.path.join(P1B, "meshes").replace("\\", "/")
    T.scene_xml = lambda cfg: orig_sx(cfg).replace("../meshes", mesh_abs)
    cfg = dict(p4["best_cfg"], name="p4_best_overlay_v2")
    metrics, frames, traj = T.run_episode(cfg, verbose=False, save_frames=False, render=False)
    m = mujoco.MjModel.from_xml_path(os.path.join(T.SCENE_DIR, "p4_best_overlay_v2.xml"))
    elem = m.flex_elem.reshape(-1, 3).copy()
    v3 = frames["folded"]["verts"]
    sim_mask3 = T.cloth_mask_from_verts(v3, elem)
    real_s3 = np.asarray(Image.open(os.path.join(T.REF_DIR, "top_s3.jpg")).convert("RGB"))
    real_mask = T.extract_blue_mask(real_s3)
    ov = (real_s3.astype(np.float32) * 0.45).astype(np.uint8)
    both = real_mask & sim_mask3
    real_only = real_mask & (~sim_mask3)
    sim_only = sim_mask3 & (~real_mask)
    ov[both] = [46, 204, 113]
    ov[real_only] = [41, 128, 235]
    ov[sim_only] = [243, 156, 18]
    ys, xs = np.where(real_mask | sim_mask3)
    pad = 50
    y0, y1 = max(0, ys.min()-pad), min(real_s3.shape[0], ys.max()+pad)
    x0, x1 = max(0, xs.min()-pad), min(real_s3.shape[1], xs.max()+pad)
    mask_rgb = np.zeros_like(real_s3) + 245
    mask_rgb[sim_mask3] = [91, 143, 249]
    mask_rgb[real_mask] = [46, 204, 113]
    mask_rgb[both] = [30, 120, 90]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=150)
    axes[0].imshow(real_s3); axes[0].set_title("真实折叠后图像 (top_s3)", fontsize=11)
    axes[1].imshow(mask_rgb); axes[1].set_title(f"仿真投影轮廓(蓝) vs 真实掩码(绿)\n重叠处深绿，IoU={metrics['iou']['sim_folded_vs_real_s3']:.3f}", fontsize=10.5)
    axes[2].imshow(ov); axes[2].set_title("像素级叠加：绿=重合 / 蓝=仅真实 / 橙=仅仿真", fontsize=10.5)
    for ax in axes:
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_f2cb_cloth_overlay.png"))
    plt.close()
    print("cloth overlay regenerated, IoU =", metrics["iou"]["sim_folded_vs_real_s3"])
except Exception as e:
    print("cloth overlay skip:", e)

print("charts v2 done:", sorted(os.listdir(OUT)))
