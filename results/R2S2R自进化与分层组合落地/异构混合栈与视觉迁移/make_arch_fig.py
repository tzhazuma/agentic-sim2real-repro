# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(14, 8.2), dpi=150)
ax.set_xlim(0, 14); ax.set_ylim(0, 8.2); ax.axis("off")

def box(x, y, w, h, title, body, fc, ec="#2b3a4a", fs_t=12.5, fs_b=10):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                       linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 0.30, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color="#1a2433", zorder=3)
    ax.text(x + w/2, y + (h - 0.48)/2, body, ha="center", va="center", fontsize=fs_b, color="#233044", linespacing=1.38, zorder=3)

def arrow(x1, y1, x2, y2, label="", color="#34495e", style="-|>", ls="-", rad=0.0, ly=0.16):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
                        linewidth=1.8, color=color, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=4)
    ax.add_patch(a)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my + ly, label, ha="center", va="center", fontsize=9.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88), zorder=5)

ax.text(7.0, 7.85, "R2S2R 自进化与分层组合全栈架构（本轮落地实现）", ha="center", va="center", fontsize=18, fontweight="bold", color="#162536")

# Layer labels on left
for y, t in [(5.95, "顶层：语义规划"), (4.15, "中层：规则与路由"), (2.05, "底层：异构执行"), (0.45, "闭环：评测与自进化")]:
    ax.text(0.25, y + 0.55, t, rotation=90, ha="center", va="center", fontsize=11, fontweight="bold", color="#5a6b7c")

box(0.85, 5.35, 3.7, 2.0, "1. 顶层规划器（多模型可换）", "自然语言任务 + 场景描述\n• LoRA Llama-3.1-8B（蒸馏紧凑 DSL）\n• 零样本 qwen3-vl-4b 端点 / 基座对照\n输出紧凑 DSL（平均 ~23 token）", "#e8f1fc", "#3a7bd5")
box(5.05, 5.35, 3.7, 2.0, "2. DSL 语法与规则引擎", "• 严格语法 + 结构校验（解析器）\n• 几何解码 ABS / AREA / OFFSET\n• 感知位置绑定符号容器\n• 规划错误拦截，非法指令不下发", "#eaf7ef", "#2e8b57")
box(9.25, 5.35, 3.9, 2.0, "3. 技能路由器（Harness）", "• PLACE_IN → 神经策略优先\n• PLACE_AT / 区域 → 规则视觉伺服\n• 视觉监控器实时判定阶段成败\n• 失败触发跨技能兜底重试", "#fff5e6", "#d68910")

box(0.85, 1.95, 3.85, 2.05, "底层 A：神经策略技能", "27 维纯视觉观测（顶视+腕部）\nMLP 反应式策略输出 6 维动作\n• 单次推理 ~0.15 ms\n• 训练内分布速度快、平滑\n• 对视觉噪声/朝向敏感", "#f0ecfc", "#7d5fc0")
box(5.15, 1.95, 3.85, 2.05, "底层 B：腕部视觉伺服 IK", "顶视初定位 → 腕部复观测\n• 局部环绕搜索找回丢失目标\n• 局部 DLS IK 防分支跳变\n• 夹爪宽度确认抓取 + 重试\n• 相对测量免疫全局标定偏差", "#e8f6f8", "#1f8a9b")
box(9.35, 1.95, 3.8, 2.05, "免实验室标定支撑（E3）", "眼在手上相对测量模型\n只用机械固定外参 + 编码器 FK\n无需去现场量 ChArUco 边长\n全局偏差 0–5cm / 比例 1.15\n275/275 全部成功", "#fdeef2", "#c2496d")

box(0.85, 0.12, 5.95, 1.25, "4. 失败定向自进化（149 训练）", "固定初始策略 π0 + reset-DAgger 增量微调 + EMA\n失败地图定向采样 E  vs  均匀采样 U（同预算、5 种子配对）", "#eef6ff", "#3a7bd5", fs_b=9.8)
box(7.15, 0.12, 6.0, 1.25, "5. 分级评测与反馈闭环", "新场景/难度扩展 → 失败案例回流困难样本池 → 再训练\n评测同时记录物理成功率、首次完成时间、监控器准确率与兜底率", "#f3f4f6", "#566573", fs_b=9.8)

arrow(4.55, 6.35, 5.05, 6.35, "DSL 文本")
arrow(8.75, 6.35, 9.25, 6.35, "结构化步骤")
arrow(10.2, 5.35, 2.8, 4.0, "", rad=0.18)
arrow(10.9, 5.35, 7.1, 4.0, "", rad=0.08)
ax.text(4.15, 4.72, "分配神经技能", fontsize=9.5, color="#7d5fc0", fontweight="bold", ha="center")
ax.text(9.35, 4.72, "分配伺服 / 兜底", fontsize=9.5, color="#1f8a9b", fontweight="bold", ha="center")
arrow(4.7, 2.95, 5.15, 2.95, "失败兜底", color="#c0392b", ls="--", ly=0.2)
arrow(5.15, 2.4, 4.7, 2.4, "位置先验", color="#566573", ls=":", ly=-0.28)
arrow(11.2, 5.35, 11.2, 4.02, "视觉判定", color="#d68910")
arrow(9.35, 1.35, 4.0, 1.38, "失败案例 / 难例回流", color="#3a7bd5", ls="--", rad=-0.12, ly=-0.05)

plt.tight_layout(pad=0.3)
out = r"C:\Users\tzh03\piper_hier_bridge\figs\arch_hybrid_evo.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", out)
