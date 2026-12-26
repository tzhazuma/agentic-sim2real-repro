# -*- coding: utf-8 -*-
"""由 p3_benchmark_results.json 生成 2 张 matplotlib 图（分离坐标轴）:
    fig1_levels_robustness.png  — L0–L3 双块成功率柱状对比 + 鲁棒性曲线/AUC
    fig2_bias_latency.png       — 系统标定偏差曲线 + 动态移动目标延迟敏感性曲线
运行: python plot_results.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(HERE, "p3_benchmark_results.json")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10

C_OPEN = "#d95f02"     # 开环 / 慢规划单次感知
C_HOVER = "#1b9e77"    # 悬停复观测 / 快底层伺服
C_PURE = "#7570b3"     # 辅助曲线
C_AXIS = "#e7298a"
C_GRID = "#cccccc"


def _style(ax):
    ax.grid(True, color=C_GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_levels(res, out=os.path.join(HERE, "fig1_levels_robustness.png")):
    lv = res["levels"]
    levels = ["L0", "L1", "L2", "L3"]
    x = np.arange(len(levels))
    pol_keys = [("expert_openloop", "开环单次感知专家 (expert_openloop)", C_OPEN),
                ("expert_hover_reobserve", "悬停二次观测修正 (expert_hover_reobserve)", C_HOVER)]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)

    ax = axes[0]
    w = 0.36
    for i, (pk, label, c) in enumerate(pol_keys):
        y = [lv["by_level"][L][pk]["dual_success_rate"] for L in levels]
        auc = lv["derived"][pk]["normalized_auc_trapezoid"]
        bars = ax.bar(x + (i - 0.5) * w, y, width=w, color=c, alpha=0.88,
                      label=f"{label}\nAUC={auc:.3f}", edgecolor="white")
        for b, v in zip(bars, y):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v*100:.0f}%",
                    ha="center", va="bottom", fontsize=9, color="#222222")
    ax.set_xticks(x); ax.set_xticklabels([f"{L}\n(n={lv['by_level'][L]['expert_openloop']['n']})" for L in levels])
    ax.set_ylim(0, 1.15); ax.set_ylabel("双块入篮成功率 (dual success rate)")
    ax.set_title("(a) L0–L3 双块顺序任务成功率（每档 30 次随机种子）", fontsize=11)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
    _style(ax)

    ax = axes[1]
    for pk, label, c in pol_keys:
        yd = [lv["by_level"][L][pk]["dual_success_rate"] for L in levels]
        ys = [lv["by_level"][L][pk]["single_block_in_basket_rate"] for L in levels]
        ax.plot(x, yd, "-o", color=c, lw=2.0, ms=6, label=f"{'开环' if pk.endswith('openloop') else '悬停复观测'} 双块成功率")
        ax.plot(x, ys, "--s", color=c, lw=1.2, ms=4.5, alpha=0.75, label=f"{'开环' if pk.endswith('openloop') else '悬停复观测'} 单块平均入篮率")
    ax.axhline(0.5, color="#888888", lw=0.9, ls=":")
    ax.text(2.98, 0.515, "50%", fontsize=8, color="#666666", ha="right")
    # 标注两策略 gap
    for i, L in enumerate(levels):
        d = lv["delta_hover_minus_openloop"][L]
        if abs(d) >= 0.005:
            ax.annotate(f"{d*100:+.0f}pp", xy=(i, max(lv["by_level"][L]["expert_hover_reobserve"]["dual_success_rate"],
                                                      lv["by_level"][L]["expert_openloop"]["dual_success_rate"])),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(levels)
    ax.set_ylim(0, 1.08); ax.set_ylabel("成功率")
    ax.set_xlabel("难度档位")
    ax.set_title("(b) 鲁棒性曲线：双块成功率与单块平均入篮率", fontsize=11)
    ax.legend(fontsize=7.2, loc="lower left", ncol=1, framealpha=0.92)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bias_latency(res, out=os.path.join(HERE, "fig2_bias_latency.png")):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # ---- (a) 系统标定偏差 ----
    ax = axes[0]
    bs = res.get("bias_sweep")
    if bs:
        mags = [e["bias_cm"] for e in bs["curves"]["expert_openloop"]]
        for pk, label, c, mk in [("expert_openloop", "开环单次感知", C_OPEN, "o"),
                                 ("expert_hover_reobserve", "悬停二次观测", C_HOVER, "s")]:
            y = [e["dual_success_rate"] for e in bs["curves"][pk]]
            crit = bs["critical_bias_vs_50pct"][pk]["critical_cm"]
            lab = label + (f"（50% 临界≈{crit:.2f} cm）" if crit is not None else "")
            ax.plot(mags, y, f"-{mk}", color=c, lw=2.0, ms=5.5, label=lab)
            ax.fill_between(mags, y, np.clip(y, 0, 1), color=c, alpha=0.06)
        aux = bs.get("aux_pure_systematic", {})
        if aux.get("curve"):
            ax.plot([e["bias_cm"] for e in aux["curve"]], [e["dual_success_rate"] for e in aux["curve"]],
                    "--^", color=C_PURE, lw=1.5, ms=5, alpha=0.9, label="纯系统偏差 σ=0（开环，悬停不可改善）")
        aux2 = bs.get("aux_closing_axis", {})
        if aux2.get("curve"):
            ax.plot([e["bias_cm"] for e in aux2["curve"]], [e["dual_success_rate"] for e in aux2["curve"]],
                    ":D", color=C_AXIS, lw=1.5, ms=4.5, alpha=0.9, label="偏差固定沿夹爪开合轴 x（最坏方向）")
        ax.axhline(0.5, color="#666666", lw=0.9, ls=":")
        ax.text(4.95, 0.52, "50%", fontsize=8, color="#555555", ha="right")
        crit = bs["critical_bias_vs_50pct"]["expert_openloop"]["critical_cm"]
        if crit is not None:
            ax.axvline(crit, color=C_OPEN, lw=1.0, ls="--", alpha=0.6)
            ax.annotate(f"临界≈{crit:.2f} cm", xy=(crit, 0.5), xytext=(crit + 0.25, 0.34),
                        fontsize=8.5, color=C_OPEN,
                        arrowprops=dict(arrowstyle="->", color=C_OPEN, lw=0.9))
        ax.set_xlabel("系统标定/几何偏差幅值 |bias| (cm)，方向每 trial 随机")
        ax.set_ylabel("双块入篮成功率")
        ax.set_title("(a) 系统几何偏差（手眼标定误差）分级曲线（n=20/点）", fontsize=11)
        ax.set_ylim(0, 1.06)
        ax.legend(fontsize=7.2, loc="lower left", framealpha=0.93)
        _style(ax)

    # ---- (b) 动态移动目标延迟敏感性 ----
    ax = axes[1]
    lat = res.get("latency_dynamic")
    if lat:
        for arch, label, c, mk in [("openloop_slow", "架构a：纯开环慢规划", C_OPEN, "o"),
                                   ("slowplan_fastservo", "架构b：慢上层区域 + 33Hz 底层视觉伺服", C_HOVER, "s")]:
            rows = lat["architectures"][arch]
            T = [e["T_plan_s"] for e in rows]
            y = [e["success_rate"] for e in rows]
            g = [e["grasp_rate"] for e in rows]
            crit = lat["critical_T_vs_50pct"][arch]["critical_m"]
            lab = label + (f"（50% 临界≈{crit:.2f} s）" if crit is not None else "（全程无退化）")
            ax.plot(T, y, f"-{mk}", color=c, lw=2.0, ms=5.5, label=lab)
            ax.plot(T, g, "--", color=c, lw=1.0, alpha=0.55)
            ax.fill_between(T, y, np.clip(y, 0, 1), color=c, alpha=0.06)
        ax.axhline(0.5, color="#666666", lw=0.9, ls=":")
        ax.text(1.95, 0.52, "50%", fontsize=8, color="#555555", ha="right")
        T0 = lat["architectures"]["openloop_slow"][0]["T_plan_s"]
        ax.set_xscale("log")
        ticks = [e["T_plan_s"] for e in lat["architectures"]["openloop_slow"]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("上层规划更新间隔 / 观测延迟 T_plan (s)（对数轴）")
        ax.set_ylabel("抓中并投入篮中成功率（虚线：抓取成功率）")
        ax.set_title(f"(b) 动态滑动目标（0.06 m/s 沿-x，n=20/点）延迟敏感性", fontsize=11)
        ax.set_ylim(-0.02, 1.06)
        ax.legend(fontsize=7.4, loc="lower left", framealpha=0.93)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    outs = []
    if "levels" in res:
        outs.append(plot_levels(res))
    if "bias_sweep" in res or "latency_dynamic" in res:
        outs.append(plot_bias_latency(res))
    for o in outs:
        print("wrote", o)
    return outs


if __name__ == "__main__":
    main()
