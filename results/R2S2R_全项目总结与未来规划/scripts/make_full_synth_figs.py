# -*- coding: utf-8 -*-
"""Copy verified stage figures & draw full-project synthesis figures (timeline, progression, full arch, roadmap)."""
import os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.dpi"] = 170

NAVY = "#1B2A4A"; BLUE = "#2E6FC9"; TEAL = "#1E9E8A"; ORANGE = "#D35400"
RED = "#C0392B"; GRAY = "#8A94A6"; GREEN = "#2E8B57"; PURPLE = "#7D3C98"; LGRAY = "#E8EDF5"

RDIR = r"C:\Users\tzh03\Downloads\复现结果"
OUT = os.path.join(RDIR, "全项目总结_图表")
os.makedirs(OUT, exist_ok=True)

# Copy existing verified stage figures
COPIES = {
    "s0_rt_latency.png": r"Real2Sim2Real_framework\ablations_policy\plots\time_protocol.png",
    "s0_rt_framework_curve.png": r"Real2Sim2Real_framework\plots\latency_curve.png",
    "s1_skydive_latency.png": r"Skydive_RUABench_like\plots\vlm_offline_realtime.png",
    "s2_twin_compare.png": r"实验室场景建模\mujoco_twin\compare_p110.png",
    "s2_multimodel_bench.png": r"Real2Sim2Real_framework\model_bench\plots\bench_errors.png",
    "s3_bread_geometry.png": r"P1A_物体几何物理标定\renders\fig1_bread_geometry.png",
    "s3_p1c_success.png": r"P1C_图像感知在环\figs\fig_success_rates.png",
    "s3_tokenizer_ablation.png": r"P2_训练_149生成解码\figs\fig1_tokenizer_ablation.png",
    "s3_bc_ppo_bars.png": r"P2_训练_148策略RL\figs\fig3_final_bars.png",
    "s3_evo_rounds.png": r"P2_自进化_DAgger低方差\figs\fig1_round_curves.png",
    "s3_e3_offset.png": r"免实验室相对视觉伺服_E3\figs\fig_success_vs_offset.png",
    "s3_stack_success.png": r"分层组合落地_HierarchicalStack\figs\fig_success_overall.png",
    "s4_vis_student.png": r"P5_视觉在环DAgger\figs\fig_r1_decomposition_and_disturbance.png",
    "s4_stack_fix.png": r"P5_双臂栈残余失败修复\figs\fig_3conds_success_and_retry.png",
    "s4_stream_gantt.png": r"P5_DSL紧凑Token与流式预对齐\figs\fig_stream_gantt.png",
    "s4_occlusion_keyframes.png": r"P5_物理3D遮挡与扰动评测\figs\fig_keyframes_L2.png",
}
# locate folders flexibly by prefix in case names differ slightly
dirs = os.listdir(RDIR)
def find_dir(prefix):
    for d in dirs:
        if d.startswith(prefix):
            return os.path.join(RDIR, d)
    return os.path.join(RDIR, prefix)

for dst_name, rel in COPIES.items():
    first, rest = rel.split("\\", 1)
    src = os.path.join(find_dir(first), rest)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(OUT, dst_name))
        print("copied", dst_name)
    else:
        print("MISSING src:", src)

# P6 figures from existing figs folder
p6_figs = os.path.join(RDIR, "P6_深化与外部基准", "figs")
for fn in os.listdir(p6_figs):
    if fn.endswith(".png"):
        shutil.copy2(os.path.join(p6_figs, fn), os.path.join(OUT, "p6_" + fn))



# 1) Timeline figure (2 rows of 4 stage cards)
fig, ax = plt.subplots(figsize=(14.0, 5.4))
ax.set_xlim(0, 14); ax.set_ylim(0, 5.4); ax.axis("off")
ax.text(7, 5.2, "Real2Sim2Real 项目演进时间线（2026.12.15 – 12.29，共 7 个阶段）", ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)
stages_top = [
    (0.15, "阶段 I  12.15–12.19\n文献精读与基线复现", ["Baseline RoMA 环境 Scaling；", "SPAR 官方 50/50 LIBERO；", "GaP+SAM3 reward=1.0；", "RoboSimStudio CUDA12.8 修复"], BLUE),
    (3.62, "阶段 II  12.19–12.23\n实时评测与 R2S2R 最小闭环", ["延迟下 VLM 90%→0%；", "异步双系统拉回 20%→90%；", "Phase-0 最小 R2S2R 闭环；", "12-23 组会提出三维自进化蓝图"], TEAL),
    (7.09, "阶段 III  12.24–12.26\nReal2Sim 建模与标定深化", ["PiPER 8 任务场景+交叉验证；", "实验室 101 帧 100% 识别；", "ChArUco 亚像素标定~1px；", "20 个三维场景导出；面包 100%"], ORANGE),
    (10.56, "阶段 IV  12.26\nP1–P3 分层策略与训练", ["紧凑 DSL 成功率 85.7% vs JSON 78.6%；", "VQ chunk=4 20 token 98.9%/31.8ms；", "LoRA 规划蒸馏语义 19%→100%；", "腕部视觉伺服抗 1.5–1.86cm 偏差"], PURPLE),
]
stages_bot = [
    (1.85, "阶段 V  12.28（P4）\n免标定·自进化·全栈", ["E3 全局偏差 5cm 下 275/275；", "E1 5 种子低方差自进化显著；", "双臂全栈干扰 66%→96%；", "确定“误差在哪层在哪层修”"], BLUE),
    (5.32, "阶段 VI  12.28（P5）\n三条深化路线落地", ["视觉原生学生 E_hard 92.2%；", "双臂强扰动 76%→98%；", "38 符号紧凑 token 压缩 2.47×；", "发现 97% 成功仍在撞柱隐患"], ORANGE),
    (8.79, "阶段 VII  12.29（P6）\n安全/语言/外部与自进化检验", ["力门控+路由：连续重碰大降；", "约束解码语法 100% 语义 99.5%；", "双臂三档全 100%；N1/N2 新实验；", "LIBERO-plus 状态评测盲区验证"], TEAL),
]
for (x, title, lines, c) in stages_top:
    ax.add_patch(FancyBboxPatch((x, 3.05), 3.3, 1.85, boxstyle="round,pad=0.06", facecolor="#F7FAFF", edgecolor=c, lw=1.8, zorder=2))
    ax.add_patch(FancyBboxPatch((x, 4.32), 3.3, 0.58, boxstyle="round,pad=0.06", facecolor=c, edgecolor=c, lw=1, zorder=3))
    ax.text(x + 1.65, 4.61, title, ha="center", va="center", fontsize=9.8, color="white", fontweight="bold", zorder=4)
    ax.text(x + 1.65, 3.67, "\n".join(lines), ha="center", va="center", fontsize=8.8, color=NAVY, linespacing=1.4, zorder=4)
for (x, title, lines, c) in stages_bot:
    ax.add_patch(FancyBboxPatch((x, 0.45), 3.3, 1.85, boxstyle="round,pad=0.06", facecolor="#F7FAFF", edgecolor=c, lw=1.8, zorder=2))
    ax.add_patch(FancyBboxPatch((x, 1.72), 3.3, 0.58, boxstyle="round,pad=0.06", facecolor=c, edgecolor=c, lw=1, zorder=3))
    ax.text(x + 1.65, 2.01, title, ha="center", va="center", fontsize=9.8, color="white", fontweight="bold", zorder=4)
    ax.text(x + 1.65, 1.07, "\n".join(lines), ha="center", va="center", fontsize=8.8, color=NAVY, linespacing=1.4, zorder=4)
for i in range(3):
    x0 = stages_top[i][0] + 3.32; x1 = stages_top[i + 1][0] - 0.02
    ax.add_patch(FancyArrowPatch((x0, 3.97), (x1, 3.97), arrowstyle="-|>", mutation_scale=14, color=NAVY, lw=1.8, zorder=5))
for i in range(2):
    x0 = stages_bot[i][0] + 3.32; x1 = stages_bot[i + 1][0] - 0.02
    ax.add_patch(FancyArrowPatch((x0, 1.37), (x1, 1.37), arrowstyle="-|>", mutation_scale=14, color=NAVY, lw=1.8, zorder=5))
# clean wrap-around connector from stage IV down through gap y=2.68 to stage V
xs_path = [12.21, 12.21, 3.50, 3.50]; ys_path = [3.02, 2.67, 2.67, 2.33]
ax.plot(xs_path[:3], ys_path[:3], color=TEAL, lw=1.8, linestyle="--", zorder=5)
ax.add_patch(FancyArrowPatch((3.50, 2.67), (3.50, 2.33), arrowstyle="-|>", mutation_scale=14, color=TEAL, lw=1.8, linestyle="--", zorder=5))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "syn_timeline.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)


# 2) Three-panel capability progression with verified numbers
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
conds = ["干净", "常规干扰", "强干扰 severe"]
versions = [
    ("E2 VLM+开环 (B1)", [80, 66, np.nan], GRAY),
    ("E2 闭环 (H_prev)", [100, 96, 76], "#8FB3E8"),
    ("P5 五开关修复 (H_fix)", [100, 100, 98], BLUE),
    ("P6 全局恢复 (H_global)", [100, 100, 100], TEAL),
]
x = np.arange(3); w = 0.19
for i, (nm, vals, c) in enumerate(versions):
    for j, v in enumerate(vals):
        if not np.isnan(v):
            ax = axes[0]
            ax.bar(x[j] + (i - 1.5) * w, v, w, color=c, label=nm if j == 0 else None)
            ax.text(x[j] + (i - 1.5) * w, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=NAVY)
axes[0].text(2 - 1.5 * w, 4, "未测", ha="center", va="bottom", fontsize=8, color=GRAY)
axes[0].set_xticks(x); axes[0].set_xticklabels(conds, fontsize=10.5)
axes[0].set_ylim(0, 118); axes[0].set_title("双臂分层栈端到端成功率演进 (%)", fontsize=11.5, color=NAVY, fontweight="bold")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8, frameon=False)
axes[0].grid(axis="y", linestyle="--", alpha=0.3); axes[0].set_axisbelow(True)

names = ["bc.pt 喂 GT 坐标\n(非视觉基线)", "纯视觉 V1 前端\n(未适配 bc.pt)", "纯视觉 V3 前端\n(未适配 bc.pt)", "P5 视觉原生学生\n(5 种子均值)"]
eh = [87.80, 65.40, 70.80, 92.24]; eo = [75.67, 44.00, 51.00, 89.87]
xx = np.arange(4); w2 = 0.34
b1 = axes[1].bar(xx - w2 / 2, eh, w2, color=BLUE, label="E_hard (n=500)")
b2 = axes[1].bar(xx + w2 / 2, eo, w2, color=ORANGE, label="E_ood (n=300)")
for bars in (b1, b2):
    for b in bars:
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8, color=NAVY)
axes[1].set_xticks(xx); axes[1].set_xticklabels(names, fontsize=8.2)
axes[1].set_ylim(0, 106); axes[1].set_title("纯视觉策略成功率演进 (%)", fontsize=11.5, color=NAVY, fontweight="bold")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5, frameon=False)
axes[1].grid(axis="y", linestyle="--", alpha=0.3); axes[1].set_axisbelow(True)

forms = ["长 JSON\n(VLM 心算几何)", "直接关节角\n(14 维浮点串)", "BPE 紧凑 DSL\n(字符串 LoRA)", "专用紧凑 token\n(38 词表+约束)"]
toks = [436.2, 269.5, 30.34, 12.36]
cols = [GRAY, RED, "#6C8EBF", TEAL]
bars = axes[2].bar(np.arange(4), toks, 0.56, color=cols)
for b, v in zip(bars, toks):
    axes[2].text(b.get_x() + b.get_width() / 2, v * 1.06, f"{v:.2f}" if v < 50 else f"{v:.1f}", ha="center", fontsize=9, color=NAVY, fontweight="bold")
axes[2].set_yscale("log"); axes[2].set_ylim(5, 1200)
axes[2].set_xticks(np.arange(4)); axes[2].set_xticklabels(forms, fontsize=8.5)
axes[2].set_ylabel("平均输出 token 数（对数轴）")
axes[2].set_title("语言规划 token 压缩演进（越低越好）", fontsize=11.5, color=NAVY, fontweight="bold")
axes[2].grid(axis="y", linestyle="--", alpha=0.3); axes[2].set_axisbelow(True)
axes[2].text(0.5, -0.25, "TTFE / 首次运动：长 JSON 145.05s → L3 token 触发 0.22s", transform=axes[2].transAxes, fontsize=9, color=NAVY, ha="center", fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(OUT, "syn_progression.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)


# 3) Full-chain target architecture with clean orthogonal routing outside boxes
fig, ax = plt.subplots(figsize=(14.2, 6.8))
ax.set_xlim(-0.4, 13.6); ax.set_ylim(0, 6.8); ax.axis("off")

def bx(x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", facecolor=fc, edgecolor=ec, lw=1.6, zorder=2))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=10.2, fontweight="bold", color=NAVY, zorder=4)
    ax.text(x + w / 2, y + h - 0.45, "\n".join(lines), ha="center", va="top", fontsize=8.6, color="#222B38", linespacing=1.32, zorder=4)

ax.text(6.6, 6.58, "全项目收敛后的 R2S2R 全链路自进化目标架构（各核心模块均已在仿真中实测验证）", ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)

bx(0.4, 4.55, 3.0, 1.62, "① 视频/照片 → Agentic 场景前端", ["大模型给清单与语义 + SAM3 分割", "ChArUco 标定 / 多视角三角化", "SceneSpec → MuJoCo XML (已出 20+场景)"], "#F4F7FB", BLUE)
bx(3.85, 4.55, 3.0, 1.62, "② Real2Sim 修订与场景扩充", ["残差(质心+尺寸) + 沙盒验证接受", "布局重采样为主 + 参数随机化", "腕部相对伺服抗 5cm 全局偏差 (275/275)"], "#F4F7FB", BLUE)
bx(7.3, 4.55, 3.0, 1.62, "③ 场景/任务自进化池", ["失败地图 & 云端模型失败归因", "LIBERO-plus / 自建家庭安全场景", "临界学习区定向扩充 + 验证器过滤"], "#FDF6EC", ORANGE)
bx(10.75, 4.55, 2.75, 1.62, "④ 云端教师与蒸馏", ["云端大模型规划/纠错教师", "教师演示 → SFT → RL 后训练", "轻量本地模型承接执行"], "#FDF6EC", ORANGE)

bx(0.4, 2.05, 3.0, 1.65, "⑤ 语言规划层 (替代 VLA 语义头)", ["微调 VLM → 紧凑 DSL (38 词表)", "文法约束：语法 100% 语义 99.5%", "按语义槽位排序输出 token"], "#E8F6F2", TEAL)
bx(3.85, 2.05, 3.0, 1.65, "⑥ 中层接口与路由", ["规则引擎精确几何 / IK 解码", "token 触发流式执行 (槽位触发)", "预研 LAM/VQ 潜动作精细接口"], "#E8F6F2", TEAL)
bx(7.3, 2.05, 3.0, 1.65, "⑦ 异构底层技能与安全壳", ["视觉原生学生 / 伺服 / VQ 策略", "力硬门控：连续重碰降一个量级", "四级恢复：局部→升级→跨臂→自愈"], "#E8F6F2", TEAL)
bx(10.75, 2.05, 2.75, 1.65, "⑧ 评测与自进化基准", ["延迟协议 offline/rt + AT-Score", "物理扰动与传感器故障注入", "安全碰撞率 + 视觉端到端 SR"], "#FDF6EC", ORANGE)

for (x0, x1) in [(3.42, 3.83), (6.87, 7.28), (10.32, 10.73)]:
    ax.add_patch(FancyArrowPatch((x0, 5.35), (x1, 5.35), arrowstyle="-|>", mutation_scale=13, color=NAVY, lw=1.6, zorder=5))
    ax.add_patch(FancyArrowPatch((x0, 2.87), (x1, 2.87), arrowstyle="-|>", mutation_scale=13, color=NAVY, lw=1.6, zorder=5))

# orthogonal teacher distillation link in the clear middle band y=3.95
ax.plot([11.8, 11.8, 1.9], [4.53, 3.95, 3.95], color=TEAL, lw=1.7, zorder=1)
ax.add_patch(FancyArrowPatch((1.9, 3.95), (1.9, 3.72), arrowstyle="-|>", mutation_scale=13, color=TEAL, lw=1.7, zorder=5))
ax.text(6.8, 4.06, "蒸馏教师规划 / 轨迹 / 纠错标签 → 微调语言规划层与视觉学生", fontsize=8.8, color=TEAL, fontweight="bold", ha="center", zorder=6)

# real machine feedback box and outer left loop (outside all boxes, x=-0.15)
bx(2.1, 0.2, 10.4, 1.1, "⑨ 真机执行与反馈回流（家庭安全场景：桌面/厨房收纳、物品归位、避障）", [
    "真机失败轨迹与新增遥操演示 (20–30 条起步) → 回灌 Real2Sim 修正场景与失败地图 → 回到 ① / ③ / ④ 迭代"
], "#FDEDEC", RED)
ax.add_patch(FancyArrowPatch((12.1, 2.02), (10.5, 1.33), arrowstyle="-|>", mutation_scale=13, color=RED, lw=1.7, zorder=5))
ax.plot([2.08, -0.12, -0.12], [0.75, 0.75, 5.35], color=RED, lw=1.7, linestyle="--", zorder=1)
ax.add_patch(FancyArrowPatch((-0.12, 5.35), (0.37, 5.35), arrowstyle="-|>", mutation_scale=13, color=RED, lw=1.7, linestyle="--", zorder=5))
ax.text(-0.25, 2.8, "真机反馈修正场景", fontsize=8.5, color=RED, rotation=90, ha="center", va="center", fontweight="bold")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "syn_full_arch.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)


# 4) Future 12-week roadmap Gantt with wrapped text strictly inside bars
fig, ax = plt.subplots(figsize=(13.6, 6.4))
ax.set_xlim(0, 13.6); ax.set_ylim(0, 6.4); ax.axis("off")
ax.text(6.8, 6.2, "未来 12 周（三阶段）实施路线图：四条工作泳道并行推进、按里程碑验收", ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)

x_start = 2.75; col_w = (13.4 - 2.75) / 12.0
phases = [(1, 2, "阶段 F1（W1–W2）\n无真机收口与地基补齐", "#E8F0FE"),
          (3, 6, "阶段 F2（W3–W6）\n模型自增强与新表征/基准", "#E8F6F2"),
          (7, 12, "阶段 F3（W7–W12）\n真机 R2S2R 闭环验证与迭代", "#FDF2E9")]
for w0, w1, title, fc in phases:
    xs = x_start + (w0 - 1) * col_w
    xe = x_start + w1 * col_w
    ax.add_patch(FancyBboxPatch((xs, 5.15), xe - xs - 0.04, 0.65, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=BLUE, lw=1.2, zorder=2))
    ax.text((xs + xe) / 2, 5.47, title, ha="center", va="center", fontsize=9.3, fontweight="bold", color=NAVY, zorder=4)
for w in range(1, 13):
    xc = x_start + (w - 0.5) * col_w
    ax.text(xc, 4.98, f"W{w}", ha="center", va="center", fontsize=8.5, color=GRAY)
    ax.plot([x_start + (w - 1) * col_w] * 2, [0.3, 4.88], color="#EDF1F7", lw=1, zorder=0)

lanes = [
    (3.7, "A. Real2Sim 场景\n与物理标定", BLUE, [
        (1, 2, "门控按对象分级\nN1 扩遮挡/摩擦维", "#DCE9FC"),
        (3, 6, "多视角三角化标定流程\n布料/软袋物理改进\n目标折叠 IoU ≥0.6", "#C7DBFA"),
        (7, 12, "真机扫描重建 → 20–30 遥操演示 → 仿真扩充回流", "#B2CDF8"),
    ]),
    (2.55, "B. 模型自增强\n与分层策略", TEAL, [
        (1, 2, "DSL 数值 RL 消残余误差\n跨臂接管合并进故障自愈", "#D5F2EC"),
        (3, 6, "云端教师蒸馏 SFT+RL\nLAM/VQ 潜动作接口与\nVLA/WAM 分层对比", "#A9E6DA"),
        (7, 12, "真机小样本后训练（视觉学生 + 力门控安全壳）", "#7AD9C7"),
    ]),
    (1.4, "C. 评测与自进化\nBenchmark", ORANGE, [
        (1, 2, "RUABench 65 任务 AT 协议\n自愈栈冲击成功率 ≥95%", "#FCE6D4"),
        (3, 6, "自建家庭安全基准：\n视觉端到端 + 延迟 +\n力安全 + 难度阶梯", "#FAD3B0"),
        (7, 12, "Sim2Real 域差距测量与真机评测基准冻结", "#F6BE85"),
    ]),
    (0.25, "D. 真机闭环\n(回实验室)", RED, [
        (1, 2, "真机标定 SOP 与脚本\n(量 1 格板距+底座坐标)", "#FBE3E3"),
        (3, 6, "条件具备时提前做：\n真机手眼标定 + 安全壳\n单臂空跑验证不误杀", "#F6C7C7"),
        (7, 12, "真机三接口对比 → 交接/避障 → R2S2R 闭环验证", "#F0A6A6"),
    ]),
]
for y, label, ec, bars in lanes:
    ax.add_patch(FancyBboxPatch((0.12, y), 2.45, 0.98, boxstyle="round,pad=0.02", facecolor="#F7F9FC", edgecolor=ec, lw=1.4, zorder=2))
    ax.text(1.35, y + 0.49, label, ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY, zorder=4)
    for w0, w1, txt, fc in bars:
        xs = x_start + (w0 - 1) * col_w
        xe = x_start + w1 * col_w
        ax.add_patch(FancyBboxPatch((xs + 0.03, y + 0.05), xe - xs - 0.08, 0.92, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, lw=1.2, zorder=2))
        ax.text((xs + xe) / 2, y + 0.51, txt, ha="center", va="center", fontsize=8.3, color=NAVY, linespacing=1.32, zorder=4)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "syn_roadmap.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("SYNTHESIS FIGS REDONE")
