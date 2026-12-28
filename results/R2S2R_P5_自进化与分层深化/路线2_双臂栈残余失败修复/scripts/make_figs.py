# -*- coding: utf-8 -*-
"""Figures for the hierarchical stack experiment."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "figs")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CFGS = ["B1_vlm_open", "Oracle_open", "B2_oracle_closed", "H_full"]
LABELS = {"B1_vlm_open": "B1 VLM+开环", "Oracle_open": "Oracle DSL+开环",
          "B2_oracle_closed": "B2 Oracle DSL+闭环", "H_full": "H_full 完整分层"}
COLORS = {"B1_vlm_open": "#4e79a7", "Oracle_open": "#9c755f",
          "B2_oracle_closed": "#f28e2b", "H_full": "#59a14f"}
CATS = [("inside_single", "放进容器"), ("relative_single", "相对偏移"),
        ("area_single", "左右区域"), ("two_step", "两步顺序"), ("handoff", "跨臂交接")]


def overall_fig(R):
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=140)
    x = np.arange(len(CFGS))
    w = 0.36
    for j, cond in enumerate(("clean", "disturbed")):
        vals, lo, hi = [], [], []
        for cfg in CFGS:
            s = R["experiment_summary"][cond][cfg]
            vals.append(100 * s["success_rate"])
            ci = s["success_wilson95"]
            lo.append(100 * (s["success_rate"] - ci[0]))
            hi.append(100 * (ci[1] - s["success_rate"]))
        bars = ax.bar(x + (j - 0.5) * w, vals, w, yerr=[lo, hi], capsize=4,
                      color=["#8fbcd4" if cond == "clean" else "#e15759"][0] if j == 0 else "#e15759",
                      label="干净条件" if j == 0 else "干扰条件", edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.5, "%.0f%%" % v, ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in CFGS], fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("端到端任务成功率 (%)")
    ax.set_title("分层组合系统 vs 基线：端到端成功率（50 条测试任务，Wilson 95% CI）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = os.path.join(FIG, "fig_success_overall.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def category_fig(R):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140, sharey=True)
    x = np.arange(len(CATS))
    w = 0.2
    for ax, cond, title in ((axes[0], "clean", "干净条件"), (axes[1], "disturbed", "干扰条件")):
        for i, cfg in enumerate(CFGS):
            vals = [100 * R["experiment_summary"][cond][cfg]["by_category"][c]["success_rate"] for c, _ in CATS]
            bars = ax.bar(x + (i - 1.5) * w, vals, w, label=LABELS[cfg], color=COLORS[cfg], edgecolor="black", linewidth=0.4)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 2, "%d" % v, ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in CATS], fontsize=10)
        ax.set_title(title)
        ax.set_ylim(0, 118)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("分类成功率 (%)")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("五类任务成功率细分（每类 10 条）", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG, "fig_success_by_category.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def arch_fig(R):
    fig, ax = plt.subplots(figsize=(13.5, 6.8), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#333333", fs=10, tfs=11.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                           linewidth=1.4, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=tfs, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 3.0, body, ha="center", va="center", fontsize=fs, linespacing=1.45)

    def arrow(x1, y1, x2, y2, text=None, color="#333333", rad=0.0, style="-|>", lw=1.6, fs=8.5, tx=0, ty=0):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                            linewidth=lw, color=color, connectionstyle="arc3,rad=%s" % rad)
        ax.add_patch(a)
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=fs, color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    # top row: planner
    box(3, 38, 21, 14, "顶层：VLM 规划器", "Llama-3.1-8B + LoRA (r=16)\n148 GPU0 短时批推理\n语法 100% / 语义 100%\n峰值显存 17.9 GB < 20 GB", "#dbe9f6")
    box(29, 40.5, 16, 9, "紧凑规划 DSL", "PICK / PLACE_IN\nPLACE_AT(OFFSET/ABS/AREA)\nHANDOFF_TO_R", "#fff2cc")
    # middle: rule engine
    box(50, 38, 22, 14, "中层：规则引擎几何解码", "场景/容器/偏移 → 三维抓放点\nOFFSET_FROM 按外壁尺寸算边距\nAREA 映射安全区\nHANDOFF 固定交接腔位", "#e6f2e0")
    # bottom left: perception / servo
    box(3, 6, 24, 24, "底层：30Hz 局部视觉伺服", "• 初始 topcam 单次感知（唯一全局坐标源）\n• 抓取前悬停 z=0.14 m：腕相机\n  局部 ROI 复观测 → 亚毫米 XY 修正\n• 失败检测：抓后腕相机看桌面是否\n  还有目标色块（图像夹持检测）\n• 投放后侧偏位腕相机复检目标\n• 每 PICK 最多重试 2 次", "#fde2d2", fs=9)
    # bottom right: robot + sim
    box(52, 6, 24, 24, "执行：双臂 PiPER + MuJoCo", "• DualPiperIK（双 6 自由度臂）\n• 顶视感知：颜色分割+连通域+针孔反投影\n• 干扰：眩光斑块 50-84px + 噪声 σ=8\n  + 1.0-1.8 cm 标定偏移\n• 真值仅用于最终判分", "#eeeeee", fs=9)
    # bottom center: handoff/retry details
    box(31, 12, 17, 15, "闭环增量", "腕相机复观测\n抓后图像夹持检测\n投放后复检\n交接接触探测 (d.ncon)\n局部重试", "#f6e1f0", fs=9, tfs=10.5)

    arrow(24.5, 45, 27.6, 45, "prompt", tx=0, ty=2.2, fs=8)
    arrow(46.9, 45, 49.6, 45, "DSL", tx=0, ty=2.2, fs=8)
    arrow(61, 37.6, 61, 30.6, "目标几何 (cm)", tx=10.5, ty=0)
    arrow(39.5, 19.5, 51.6, 19.5, "抓/放指令", tx=0, ty=2.0)
    arrow(52, 14, 27.5, 14, "关节指令", tx=0, ty=-2.0)
    arrow(27.5, 24, 51.6, 24, "腕相机图像", rad=-0.25, tx=0, ty=4.0, fs=8.5)
    arrow(64, 30.4, 18, 37.6, "渲染图像 (topcam/腕相机)", rad=0.18, tx=-10, ty=2.5, color="#7a4fa0")
    arrow(15, 30.4, 15, 37.6, "初始世界坐标", tx=-7, ty=0, color="#7a4fa0")
    ax.text(50, 53.5, "分层组合系统架构：VLM(LoRA) → DSL → 规则引擎几何解码 → 30Hz 腕部视觉伺服/失败检测/重试 → 双臂执行",
            ha="center", va="center", fontsize=14, fontweight="bold")
    out = os.path.join(FIG, "fig_architecture.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    R = json.load(open(os.path.join(ROOT, "hierarchical_stack_results.json"), encoding="utf-8"))
    a = overall_fig(R)
    b = category_fig(R)
    c = arch_fig(R)
    print("saved", a, b, c, sep="\n")


if __name__ == "__main__":
    main()
