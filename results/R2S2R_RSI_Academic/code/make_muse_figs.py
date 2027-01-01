# -*- coding: utf-8 -*-
"""Publication figures for Muse 30B (desktop & server) and Nano (server) benchmarks."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"


def _j(name):
    p = os.path.join(RDIR, name)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def effort_fig():
    dd = _j("muse_desktop_results.json") or {}
    l298 = {k: v for k, v in dd.items() if k.startswith("D_Muse_llama_FullGPU_KVq8__eff-") and v.get("done") and v.get("suite")}
    order = ["low", "medium", "high", "xhigh"]
    keys = sorted(l298.keys(), key=lambda k: order.index(k.split("eff-")[-1]) if k.split("eff-")[-1] in order else 99)
    if not keys:
        return None
    labels = [k.split("eff-")[-1] for k in keys]
    tiers = [("easy", "简单放置", "#2563EB"), ("medium", "中等坐标/区域", "#0D9488"), ("hard", "跨臂交接", "#D97706"), ("repair", "故障归因修复", "#DC2626")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=170)
    fig.patch.set_facecolor("white")
    x = np.arange(len(keys))
    w = 0.19
    for j, (tk, lbl, col) in enumerate(tiers):
        if tk == "repair":
            walls = [l298[k]["suite"]["repair"]["mean_wall_s"] for k in keys]
            accs = [100 * l298[k]["suite"]["repair"]["norm_sem_rate"] for k in keys]
        else:
            walls = [l298[k]["suite"][tk]["mean_wall_s"] for k in keys]
            accs = [100 * l298[k]["suite"][tk]["sem_acc"] for k in keys]
        b1 = ax1.bar(x + (j - 1.5) * w, walls, width=w * 0.92, color=col, label=lbl, alpha=0.9, zorder=3)
        for b, v in zip(b1, walls):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        b2 = ax2.bar(x + (j - 1.5) * w, accs, width=w * 0.92, color=col, label=lbl, alpha=0.9, zorder=3)
        for b, v in zip(b2, accs):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylabel("平均单题耗时 (s，越低越好)", fontsize=10.5)
    ax1.set_ylim(0, max(ax1.get_ylim()[1], 12))
    ax1.grid(axis="y", color="#E5E7EB", zorder=0); ax1.set_axisbelow(True)
    ax1.set_title("思考强度档位 vs 单题延迟（桌面 llama.cpp Q4_K_XL）", fontsize=11.5, fontweight="bold", color="#1B2A4A")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=11)
    ax2.set_ylabel("语义正确率 (%)", fontsize=10.5)
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y", color="#E5E7EB", zorder=0); ax2.set_axisbelow(True)
    ax2.set_title("思考强度档位 vs 各难度任务正确率", fontsize=11.5, fontweight="bold", color="#1B2A4A")
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Muse-Glimmer-1.5-30B 思考强度消融：过度思考更慢且损害交接规划", fontsize=14, fontweight="bold", color="#1B2A4A", y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = os.path.join(RDIR, "fig_muse_effort_speed_acc.png")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


def throughput_compare():
    dd = _j("muse_desktop_results.json") or {}
    ds = _j("muse_149_results.json") or {}
    groups = []
    # Desktop llama low
    v = dd.get("D_Muse_llama_FullGPU_KVq8__eff-low")
    if v and v.get("suite"):
        groups.append(("桌面 llama\nQ4_K_XL", v["suite"]["speed"]["short_decode_tok_s"], v["suite"]["speed"]["conc4_agg_tok_s"], 15.6, "#2563EB"))
    # Server llama low
    for k, v in ds.items():
        if k.startswith("S_Muse_llama_FullGPU_KVq8__eff-low") and v.get("suite"):
            groups.append(("149 llama\n共享卡", v["suite"]["speed"]["short_decode_tok_s"], v["suite"]["speed"]["conc4_agg_tok_s"], 18.3, "#3B82F6"))
            break
    for k, v in dd.items():
        if k.startswith("D_Muse_basalt_kvInt8__eff-low") and v.get("suite"):
            groups.append(("桌面 Basalt\nKV int8", v["suite"]["speed"]["short_decode_tok_s"], v["suite"]["speed"]["conc4_agg_tok_s"], 21.0, "#0D9488"))
            break
    for k, v in ds.items():
        if k.startswith("S_Muse_basalt_kvInt8__eff-low") and v.get("suite"):
            groups.append(("149 Basalt\nKV int8", v["suite"]["speed"]["short_decode_tok_s"], v["suite"]["speed"]["conc4_agg_tok_s"], 21.0, "#14B8A6"))
            break
    for k, v in ds.items():
        if k.startswith("S_Nano_basalt") and "__eff-none" in k and v.get("suite"):
            lbl = "Nano Basalt\n" + ("双卡peer" if "dual" in k else "单卡 none")
            groups.append((lbl, v["suite"]["speed"]["short_decode_tok_s"], v["suite"]["speed"]["conc4_agg_tok_s"], 0, "#F59E0B"))
    for k, v in ds.items():
        if k.startswith("S_Nano_llama_") and v.get("suite"):
            lbl = "Nano GGUF\n" + ("专家全CPU" if "CMoE" in k else "ncmoe32")
            groups.append((lbl, v["suite"]["speed"]["short_decode_tok_s"], v["suite"]["speed"]["conc4_agg_tok_s"], 0, "#F97316"))

    if not groups:
        return
    n = len(groups)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10, n * 1.6), 4.6), dpi=170)
    fig.patch.set_facecolor("white")
    x = np.arange(n)
    for ax, idx, title, col_off in [
        (ax1, 1, "单请求流式解码吞吐 (tok/s)", 0),
        (ax2, 2, "4 路并发聚合吞吐 (tok/s)", 1),
    ]:
        vals = [g[idx] for g in groups]
        cols = [g[4] for g in groups]
        bars = ax.bar(x, vals, color=cols, width=0.62, alpha=0.9, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02 + max(vals) * 0.01, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=8.6)
        ax.set_ylim(0, max(vals) * 1.2 + 5)
        ax.grid(axis="y", color="#E5E7EB", zorder=0); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1B2A4A")
        ax.set_ylabel("tok/s", fontsize=10)
    fig.suptitle("Muse 30B 与 Nano 跨引擎/跨节点吞吐对比（含 Nano 服务器方案）", fontsize=13.5, fontweight="bold", color="#1B2A4A")
    fig.tight_layout()
    out = os.path.join(RDIR, "fig_muse_engine_throughput.png")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    effort_fig()
    throughput_compare()
