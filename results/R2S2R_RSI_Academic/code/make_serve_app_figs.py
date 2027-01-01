# -*- coding: utf-8 -*-
"""Generate high-DPI Chinese report/PPT figures for the inference-serving and
R2S2R Studio sections.  All numbers are read dynamically from JSON files in
``rsi_results``; missing JSON files simply skip the corresponding figure.
"""

import json
import math
import os
import re
import textwrap
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ROOT = r"C:\Users\tzh03\piper_hier_bridge"
RES = os.path.join(ROOT, "rsi_results")
SHOTS = r"C:\Users\tzh03\Downloads\r2s2r-studio\docs\screenshots"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#94A3B8"
plt.rcParams["axes.labelcolor"] = "#1E293B"
plt.rcParams["text.color"] = "#1E293B"
plt.rcParams["xtick.color"] = "#334155"
plt.rcParams["ytick.color"] = "#334155"

DPI = 180

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def load_json(name):
    path = os.path.join(RES, name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to read {name}: {exc}")
        return None


def dig(obj, *keys, default=None):
    cur = obj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    else:
        try:
            f = float(v)
        except Exception:  # noqa: BLE001
            return None
    return f if math.isfinite(f) else None


def fmt2(v):
    """Two decimals below 1000, one decimal above."""
    if v is None:
        return "—"
    return f"{v:.1f}" if abs(v) >= 1000 else f"{v:.2f}"


def fmt_short(v):
    """One decimal for >= 10, two decimals below (keeps grouped bar labels tight)."""
    if v is None:
        return "—"
    return f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"


def style_ax(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)


def save_fig(fig, name, tight=True):
    path = os.path.join(RES, name)
    if tight:
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    else:
        fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"[ok] saved {path}")


# ---------------------------------------------------------------------------
# Figure 1: llama.cpp -ncmoe scan curve
# ---------------------------------------------------------------------------


def ncmoe_from_flags(flags):
    if not isinstance(flags, (list, tuple)):
        return None
    fl = [str(x) for x in flags]
    if "-cmoe" in fl:
        return 40
    for i, tok in enumerate(fl):
        if tok == "-ncmoe" and i + 1 < len(fl):
            try:
                return int(fl[i + 1])
            except ValueError:
                return None
    return None


def fig_llama_ncmoe_curve():
    bench = load_json("moe_qwen4_bench.json")
    part2 = load_json("moe_qwen4_bench_part2.json")
    opt = load_json("moe_qwen4_ncmoe_opt.json")
    resc = load_json("moe_qwen4_norm_rescore.json")

    pts = []

    def add_from_modes(modes, key, acc_override=None):
        v = dig(modes, key)
        if not isinstance(v, dict):
            return
        dec = num(dig(v, "speed", "long_prompt", "decode_tok_s"))
        vram_mib = num(v.get("gpu_vram_delta_MiB"))
        x = ncmoe_from_flags(v.get("flags"))
        if dec is None or vram_mib is None or x is None:
            return
        acc = num(acc_override)
        if acc is None:
            acc = num(dig(v, "attribution_repair", "norm_repaired_semantic_acc"))
        pts.append(dict(x=x, dec=dec, vram=vram_mib / 1024.0, acc=acc))

    if bench:
        add_from_modes(
            bench.get("modes"),
            "cmoe_expertsCPU_KVgpu",
            acc_override=dig(resc, "cmoe_expertsCPU_KVgpu", "norm_sem_acc"),
        )
    if part2:
        add_from_modes(part2.get("modes"), "partMoE36of40layersCPU_KVgpu")
    if opt:
        for key in ("ncmoe20_20of40expCPU", "ncmoe12_28of40expGPU", "ncmoe4_36of40expGPU", "ncmoe0_allExpGPU"):
            add_from_modes(opt.get("modes"), key)

    dedup = {}
    for p in pts:
        dedup.setdefault(p["x"], p)
    pts = [dedup[k] for k in sorted(dedup)]
    if len(pts) < 2:
        print("[skip] fig_llama_ncmoe_curve: not enough data")
        return

    xs = [p["x"] for p in pts]
    dec = [p["dec"] for p in pts]
    vram = [p["vram"] for p in pts]
    acc_pct = [p["acc"] * 100.0 if p["acc"] is not None else None for p in pts]
    has_acc = any(a is not None for a in acc_pct)

    C_LINE = "#1D4ED8"
    C_BAR = "#FDBA74"
    C_BAR_EDGE = "#F97316"
    C_ACC = "#0F766E"

    fig = plt.figure(figsize=(13.6, 7.9))
    if has_acc:
        gs = fig.add_gridspec(
            2, 1, height_ratios=[1.0, 4.4], hspace=0.10,
            left=0.085, right=0.905, top=0.875, bottom=0.125,
        )
        ax_acc = fig.add_subplot(gs[0])
        ax = fig.add_subplot(gs[1], sharex=ax_acc)
    else:
        gs = fig.add_gridspec(1, 1, left=0.085, right=0.905, top=0.875, bottom=0.125)
        ax_acc = None
        ax = fig.add_subplot(gs[0])

    pad = max(2.6, (max(xs) - min(xs)) * 0.06)
    xmin = min(xs) - pad * 1.15
    xmax = max(xs) + pad * 1.15

    # ---- top strip: normalized repair semantic accuracy ----
    if ax_acc is not None:
        pairs = [(x, a) for x, a in zip(xs, acc_pct) if a is not None]
        ax_acc.plot([p[0] for p in pairs], [p[1] for p in pairs], color=C_ACC, lw=2.0,
                    marker="o", ms=6.5, zorder=5)
        for x, a in pairs:
            ax_acc.annotate(f"{a:.1f}%", (x, a), textcoords="offset points", xytext=(0, 8),
                            ha="center", va="bottom", fontsize=9.8, color=C_ACC, fontweight="bold")
        lo = min(p[1] for p in pairs)
        hi = max(p[1] for p in pairs)
        span = max(hi - lo, 4.0)
        ax_acc.set_ylim(lo - span * 0.45, hi + span * 0.45)
        ax_acc.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax_acc.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        style_ax(ax_acc)
        ax_acc.tick_params(axis="x", labelbottom=False)
        ax_acc.set_ylabel("修复语义\n正确率", fontsize=9.5, color=C_ACC, labelpad=6)
        ax_acc.set_title("规范化后修复语义正确率（同一 11 例修复评测集）", loc="left",
                         fontsize=10.2, color="#334155", pad=6)

    # ---- main dual-axis panel ----
    ax2 = ax.twinx()
    rmax = max(vram) * 1.60
    lmax = max(dec) * 1.42
    bar_w = 2.1
    ax2.bar(xs, vram, width=bar_w, color=C_BAR, edgecolor=C_BAR_EDGE, linewidth=1.2,
            alpha=0.55, zorder=1, label="GPU 显存增量（右轴，GB）")
    ax2.set_ylim(0, rmax)
    ax2.set_ylabel("GPU 显存增量（右轴，GB）", fontsize=11.5, color="#9A3412", labelpad=8)
    ax2.tick_params(axis="y", colors="#9A3412", labelsize=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#F97316")
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")

    for x, h in zip(xs, vram):
        txt = f"{h:.1f} GB" if h >= 10 else f"{h:.2f} GB"
        if h / rmax < 0.165:
            ax2.annotate(txt, (x, h), textcoords="offset points", xytext=(0, 5),
                         ha="center", va="bottom", fontsize=9.0, color="#9A3412", fontweight="bold")
        else:
            ax2.annotate(txt, (x, 0.026 * rmax), textcoords="offset points", xytext=(0, 0),
                         ha="center", va="bottom", fontsize=8.8, color="#9A3412", fontweight="bold", zorder=4)

    ax.plot(xs, dec, color=C_LINE, lw=2.6, marker="o", ms=9.5, markerfacecolor="white",
            markeredgewidth=2.4, zorder=5, label="单请求解码吞吐（左轴，tok/s）")
    ax.set_ylim(0, lmax)
    ax.set_xlim(xmin, xmax)
    mid_x = (min(xs) + max(xs)) / 2.0
    for i, (x, y) in enumerate(zip(xs, dec)):
        # points that sit below the VRAM bar top (left half) get a right-above label so the bars stay clean
        if (vram[i] / rmax) > (y / lmax) and x <= mid_x:
            xytext, ha = (20, 5), "left"
        else:
            xytext, ha = (0, 10), "center"
        ax.annotate(fmt2(y), (x, y), textcoords="offset points", xytext=xytext,
                    ha=ha, va="bottom", fontsize=11.5, fontweight="bold", color=C_LINE,
                    zorder=6, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))
    ax.set_ylabel("单请求解码吞吐（左轴，tok/s）", fontsize=11.5, color=C_LINE, labelpad=6)
    ax.tick_params(axis="y", colors=C_LINE, labelsize=10)
    ax.set_xlabel("`-ncmoe` 参数（保留在 CPU 的 MoE 专家层数；0 = 全专家上 GPU，40 = `-cmoe` 全部 40 层专家在 CPU）"
                  .replace("`", ""), fontsize=11.2, labelpad=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs], fontsize=11)
    style_ax(ax)
    if ax_acc is not None:
        ax.tick_params(axis="x", labelbottom=True)
    ax.spines["left"].set_color(C_LINE)
    plt.setp(ax.get_yticklabels(), color=C_LINE)

    handles = [
        Line2D([0], [0], color=C_LINE, lw=2.6, marker="o", ms=8, markerfacecolor="white",
               markeredgewidth=2.2, label="单请求解码吞吐（左轴，tok/s）"),
        Patch(facecolor=C_BAR, edgecolor=C_BAR_EDGE, alpha=0.55, label="GPU 显存增量（右轴，GB）"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9.8, frameon=True,
              framealpha=0.95, edgecolor="#CBD5E1", borderaxespad=0.6)

    d0 = next((p["dec"] for p in pts if p["x"] == 0), None)
    d40 = next((p["dec"] for p in pts if p["x"] == 40), None)
    if d0 and d40:
        ratio = d0 / d40
        ax.text(0.985, 0.80,
                f"全专家上 GPU（-ncmoe 0）对比 -cmoe：\n解码吞吐提升约 {ratio:.1f} 倍（{fmt2(d40)} → {fmt2(d0)} tok/s）",
                transform=ax.transAxes, ha="right", va="top", fontsize=10.2, color="#7C2D12",
                linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.5", fc="#FFF7ED", ec="#FDBA74", lw=1.1, alpha=0.96))

    fig.suptitle("Qwen4-35B-A3B（Q4_K_M · llama.cpp）MoE 专家层 CPU 驻留数量扫描", fontsize=15.5,
                 fontweight="bold", y=0.987)
    fig.text(0.5, 0.930,
             "5090desktop 单卡 RTX 5090 32GB · 单请求长提示 128 tokens 解码 · 横轴为 `-ncmoe` 保留在 CPU 的专家层数".replace("`", ""),
             ha="center", fontsize=10.5, color="#475569")
    save_fig(fig, "fig_llama_ncmoe_curve.png")


# ---------------------------------------------------------------------------
# Figure 2: Qwen4 engines bar chart (llama.cpp vs Basalt)
# ---------------------------------------------------------------------------


def fig_qwen4_engines_bar():
    bench = load_json("moe_qwen4_bench.json")
    opt = load_json("moe_qwen4_ncmoe_opt.json")
    app = load_json("app_preset_job_verify2.json")
    bas = load_json("basalt_qwen4_bench.json")

    C_LLAMA1 = "#1E40AF"
    C_LLAMA2 = "#3B82F6"
    C_BAS1 = "#0D9488"
    C_BAS2 = "#F59E0B"
    C_BAS3 = "#EA580C"

    rows = []

    v = dig(bench, "modes", "cmoe_expertsCPU_KVgpu")
    if isinstance(v, dict):
        single = num(dig(v, "speed", "long_prompt", "decode_tok_s"))
        vm = num(v.get("gpu_vram_delta_MiB"))
        if single is not None:
            rows.append(dict(label="llama.cpp\n-cmoe", color=C_LLAMA1, single=single, conc=None,
                             vram=(vm / 1024.0 if vm is not None else None), engine="llama"))

    v = dig(opt, "modes", "ncmoe0_allExpGPU")
    if isinstance(v, dict):
        single = num(dig(v, "speed", "long_prompt", "decode_tok_s"))
        vm = num(v.get("gpu_vram_delta_MiB"))
        if single is not None:
            conc = num(dig(app, "llama_job", "result", "concurrency", "agg_tok_s"))
            rows.append(dict(label="llama.cpp\n-ncmoe 0", color=C_LLAMA2, single=single, conc=conc,
                             vram=(vm / 1024.0 if vm is not None else None), engine="llama"))

    app_single = num(dig(app, "llama_job", "result", "single", "decode_tok_s"))
    app_ttft = num(dig(app, "llama_job", "result", "single", "ttft_s"))

    bas_specs = [
        ("B1_pleDirect_kvInt8", "Basalt\nPLE直读·KV int8", C_BAS1),
        ("B2_pleRam_kvInt8", "Basalt\nPLE驻RAM·KV int8", C_BAS2),
        ("B3_pleRam_kvNVFP4", "Basalt\nPLE驻RAM·KV FP4", C_BAS3),
    ]
    bas_modes = dig(bas, "modes") or {}
    for key, label, color in bas_specs:
        v = bas_modes.get(key)
        if not isinstance(v, dict):
            continue
        single = num(dig(v, "bench", "single", "decode_tok_s"))
        if single is None:
            continue
        rows.append(dict(label=label, color=color, single=single,
                         conc=num(dig(v, "bench", "concurrency", "agg_tok_s")),
                         vram=num(v.get("gpu_vram_delta_gb")), engine="basalt"))

    rows = [r for r in rows if r["single"] is not None]
    if len(rows) < 2:
        print("[skip] fig_qwen4_engines_bar: not enough data")
        return

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.8, 7.2))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.82, bottom=0.245, wspace=0.14)

    def draw_panel(ax, key, title, ymax):
        xs = np.arange(len(rows))
        vals = [r[key] for r in rows]
        present = [v for v in vals if v is not None]
        for x, r, val in zip(xs, rows, vals):
            if val is None:
                continue
            ax.bar(x, val, width=0.62, color=r["color"], edgecolor="white", linewidth=0.9, zorder=3)
            ax.annotate(fmt2(val), (x, val), textcoords="offset points", xytext=(0, 22),
                        ha="center", va="bottom", fontsize=12.5, fontweight="bold", color="#0F172A")
            if r["vram"] is not None:
                ax.annotate(f"显存 {r['vram']:.1f} GB", (x, val), textcoords="offset points",
                            xytext=(0, 5), ha="center", va="bottom", fontsize=8.6, color="#64748B")
        labels = []
        for r in rows:
            lab = r["label"]
            if r[key] is None:
                lab = lab + "\n（未测并发）"
            labels.append(lab)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9.8, linespacing=1.35)
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#0F172A")
        style_ax(ax)
        return present

    pL = draw_panel(axL, "single", "① 单请求解码吞吐（tok/s，越高越好）", max(r["single"] for r in rows) * 1.32)
    axL.set_ylabel("单请求解码吞吐（tok/s）", fontsize=11.5, labelpad=6)

    right_vals = [r["conc"] for r in rows if r["conc"] is not None]
    if right_vals:
        draw_panel(axR, "conc", "② 4 路并发聚合吞吐（tok/s，越高越好）", max(right_vals) * 1.32)
        axR.set_ylabel("4 路并发聚合吞吐（tok/s）", fontsize=11.5, labelpad=6)
    else:
        axR.axis("off")
        axR.text(0.5, 0.5, "并发数据缺失", ha="center", va="center", fontsize=14, color="#64748B")

    # top-left ratio notes
    llama_gpu_single = next((r["single"] for r in rows if r["label"] == "llama.cpp\n-ncmoe 0"), None)
    bas_singles = [r["single"] for r in rows if r["engine"] == "basalt"]
    if llama_gpu_single and bas_singles:
        best = max(bas_singles)
        axL.text(0.015, 0.97,
                 f"Basalt 最高单请求 {fmt2(best)} tok/s\n≈ llama.cpp 全 GPU 的 {best / llama_gpu_single:.1f} 倍",
                 transform=axL.transAxes, ha="left", va="top", fontsize=9.6, color="#0F766E", linespacing=1.5,
                 bbox=dict(boxstyle="round,pad=0.42", fc="#F0FDFA", ec="#99F6E4", lw=1.0))
    llama_gpu_conc = next((r["conc"] for r in rows if r["label"] == "llama.cpp\n-ncmoe 0"), None)
    bas_concs = [r["conc"] for r in rows if r["engine"] == "basalt" and r["conc"] is not None]
    if llama_gpu_conc and bas_concs and right_vals:
        bestc = max(bas_concs)
        axR.text(0.015, 0.97,
                 f"Basalt 最高 4 路并发 {fmt2(bestc)} tok/s\n≈ llama.cpp 4 路并发的 {bestc / llama_gpu_conc:.1f} 倍",
                 transform=axR.transAxes, ha="left", va="top", fontsize=9.6, color="#0F766E", linespacing=1.5,
                 bbox=dict(boxstyle="round,pad=0.42", fc="#F0FDFA", ec="#99F6E4", lw=1.0))

    app_note = ""
    if app_single is not None:
        app_note = f"App 预置实测单请求（128 tokens）= {fmt2(app_single)} tok/s"
        if app_ttft is not None:
            app_note += f"、TTFT {app_ttft:.3f} s"
        app_note += "；"
    foot1 = ("口径：单请求 = 单流解码 tok/s（llama.cpp 长提示 128 tokens；" + app_note +
             "Basalt 单请求 160 tokens）；4 路并发 = 聚合 tok/s。")
    foot2 = "柱顶为吞吐数值，其下小字为显存增量 GB；llama.cpp -cmoe 未测并发，故右图不画柱。"
    fig.text(0.5, 0.085, foot1, ha="center", fontsize=9.2, color="#475569")
    fig.text(0.5, 0.045, foot2, ha="center", fontsize=9.2, color="#475569")

    fig.suptitle("Qwen4-35B-A3B 引擎吞吐对比：llama.cpp（GGUF Q4_K_M）vs Basalt（NVFP4）", fontsize=15,
                 fontweight="bold", y=0.988)
    fig.text(0.5, 0.925, "5090desktop 单卡 RTX 5090 32GB · 双子图分别对比单请求解码与 4 路并发聚合两个口径",
             ha="center", fontsize=10.3, color="#475569")
    save_fig(fig, "fig_qwen4_engines_bar.png")


# ---------------------------------------------------------------------------
# Figure 3: Qwen3.8-27B placement / split / TTFT
# ---------------------------------------------------------------------------


def fig_27b_placement():
    r149 = load_json("llama_149_results.json")
    r148 = load_json("bench_148_inference.json")
    rows = []

    def add149(key, label):
        v = dig(r149, "modes", key)
        if not isinstance(v, dict):
            return
        b = v.get("bench") or {}
        single = num(dig(b, "single", "decode_tok_s"))
        if single is None:
            return
        rows.append(dict(key=key, group="149", label=label,
                         single=single,
                         conc=num(dig(b, "concurrency", "agg_tok_s")),
                         conc_n=dig(b, "concurrency", "n"),
                         ttft=num(dig(b, "single", "ttft_s")),
                         vram=num(v.get("gpu_vram_delta_gb"))))

    def add148(key, label):
        v = dig(r148, "llama", key)
        if not isinstance(v, dict):
            return
        b = v.get("bench") or {}
        single = num(dig(b, "single_speed_stream", "decode_tok_s"))
        if single is None:
            return
        gd = v.get("gpu_used_delta_mib") or {}
        vals = [float(x) for x in gd.values() if isinstance(x, (int, float))] if isinstance(gd, dict) else []
        vram = sum(vals) / 1024.0 if vals else None
        rows.append(dict(key=key, group="148", label=label,
                         single=single,
                         conc=num(dig(b, "concurrency", "agg_tok_s")),
                         conc_n=dig(b, "concurrency", "n"),
                         ttft=num(dig(b, "single_speed_stream", "ttft_s")),
                         vram=vram))

    add149("L149_FullGPU_KVgpu", "149单卡\n全GPU\n+KV在GPU")
    add149("L149_FullGPU_KVcpu", "149单卡\n全GPU\n+KV在CPU")
    add149("L149_Partial_L32_KVgpu", "149单卡\n32/64层GPU")
    add148("L1_1GPU_L16of64_KVgpu", "148共享单卡\n16/64层GPU")
    add148("L2_2GPU_AllLayer_KVgpu", "148双卡\n层切分全GPU\n+KV在GPU")
    add148("L3_2GPU_AllLayer_KVcpu", "148双卡\n全GPU\n+KV在CPU")

    if not rows:
        print("[skip] fig_27b_placement: no data")
        return

    n149 = sum(1 for r in rows if r["group"] == "149")
    n148 = len(rows) - n149

    C_SINGLE = "#2563EB"
    C_CONC = "#0E9F6E"
    C_TTFT = "#EA580C"
    C_VRAM = "#0D9488"

    fig = plt.figure(figsize=(15.6, 10.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.46, wspace=0.14,
                          left=0.06, right=0.985, top=0.84, bottom=0.16)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    xs = np.arange(len(rows))
    row_by_key = {r["key"]: r for r in rows}

    def group_shade(ax):
        if n149:
            ax.axvspan(-0.5, n149 - 0.5, color="#EFF6FF", zorder=0)
        if n148:
            ax.axvspan(n149 - 0.5, len(rows) - 0.5, color="#FFF7ED", zorder=0)

    def add_group_headers(ax, y=1.02):
        if n149:
            ax.text((n149 - 1) / 2.0, y, "149 独占单卡 · 空闲 GPU · 4 路并发", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1E3A8A")
        if n148:
            ax.text(n149 + (n148 - 1) / 2.0, y, "148 共享拥挤双卡 · 2 路并发 · 高 CPU 负载", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=11, fontweight="bold", color="#9A3412")

    def set_labels(ax):
        ax.set_xticks(xs)
        ax.set_xticklabels([r["label"] for r in rows], fontsize=9.6, linespacing=1.35)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        style_ax(ax)

    def panel_title(ax, s, y=1.135):
        ax.text(0.0, y, s, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=12.2, fontweight="bold", color="#0F172A")

    # ---------------- Panel 1: single + concurrency ----------------
    group_shade(ax1)
    w = 0.37
    vals1 = []
    for i, r in enumerate(rows):
        ax1.bar(i - w / 2, r["single"], width=w, color=C_SINGLE, edgecolor="white", linewidth=0.8, zorder=3)
        ax1.annotate(fmt2(r["single"]), (i - w / 2, r["single"]), textcoords="offset points",
                     xytext=(0, 5), ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#1E3A8A")
        vals1.append(r["single"])
        if r["conc"] is not None:
            ax1.bar(i + w / 2, r["conc"], width=w, color=C_CONC, edgecolor="white", linewidth=0.8, zorder=3)
            ax1.annotate(fmt2(r["conc"]), (i + w / 2, r["conc"]), textcoords="offset points",
                         xytext=(0, 5), ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#065F46")
            vals1.append(r["conc"])
    ax1.set_ylim(0, max(vals1) * 1.24)
    ax1.set_ylabel("吞吐（tok/s）", fontsize=11.5, labelpad=6)
    set_labels(ax1)
    add_group_headers(ax1, y=1.015)
    panel_title(ax1, "① 单请求解码 vs 并发聚合吞吐（线性刻度，tok/s）", y=1.075)
    handles = [
        Patch(facecolor=C_SINGLE, label="单请求解码（tok/s）"),
        Patch(facecolor=C_CONC, label="并发聚合吞吐（tok/s；149 为 4 路，148 为 2 路）"),
    ]
    ax1.legend(handles=handles, loc="upper right", fontsize=9.6, framealpha=0.95, edgecolor="#CBD5E1")

    # ---------------- Panel 2: TTFT ----------------
    group_shade(ax2)
    ttft_vals = [r["ttft"] for r in rows if r["ttft"] is not None]
    for i, r in enumerate(rows):
        if r["ttft"] is None:
            continue
        ax2.bar(i, r["ttft"], width=0.56, color=C_TTFT, edgecolor="white", linewidth=0.8, zorder=3)
        ax2.annotate(f"{r['ttft']:.3f}", (i, r["ttft"]), textcoords="offset points", xytext=(0, 5),
                     ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#9A3412")
    if ttft_vals:
        ax2.set_ylim(0, max(ttft_vals) * 1.28)
    else:
        ax2.set_ylim(0, 1)
    ax2.set_ylabel("首 token 延迟 TTFT（s）", fontsize=11.5, labelpad=6)
    set_labels(ax2)
    add_group_headers(ax2, y=1.015)
    panel_title(ax2, "② 首 token 延迟 TTFT（线性刻度，s，越小越好）", y=1.11)

    # ---------------- Panel 3: VRAM ----------------
    group_shade(ax3)
    vram_vals = [r["vram"] for r in rows if r["vram"] is not None]
    for i, r in enumerate(rows):
        if r["vram"] is None:
            continue
        ax3.bar(i, r["vram"], width=0.56, color=C_VRAM, edgecolor="white", linewidth=0.8, zorder=3)
        ax3.annotate(f"{r['vram']:.2f}", (i, r["vram"]), textcoords="offset points", xytext=(0, 5),
                     ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#115E59")
    if vram_vals:
        ax3.set_ylim(0, max(vram_vals) * 1.28)
    else:
        ax3.set_ylim(0, 1)
    ax3.set_ylabel("GPU 显存增量（GB）", fontsize=11.5, labelpad=6)
    set_labels(ax3)
    add_group_headers(ax3, y=1.015)
    panel_title(ax3, "③ GPU 显存增量（GB，148 为两卡合计）", y=1.11)

    # ---------------- core rule summary box ----------------
    def single_of(key):
        r = row_by_key.get(key)
        return r["single"] if r else None

    s149_gpu, s149_cpu = single_of("L149_FullGPU_KVgpu"), single_of("L149_FullGPU_KVcpu")
    s148_gpu, s148_cpu = single_of("L2_2GPU_AllLayer_KVgpu"), single_of("L3_2GPU_AllLayer_KVcpu")
    ratios, details = [], []
    if s149_gpu and s149_cpu:
        ratios.append(s149_gpu / s149_cpu)
        details.append(f"149 独占单卡 {fmt2(s149_gpu)} → {fmt2(s149_cpu)} tok/s（约 {s149_gpu / s149_cpu:.1f} 倍）")
    if s148_gpu and s148_cpu:
        ratios.append(s148_gpu / s148_cpu)
        details.append(f"148 双卡 {fmt2(s148_gpu)} → {fmt2(s148_cpu)} tok/s（约 {s148_gpu / s148_cpu:.1f} 倍）")
    if ratios:
        rng = f"{min(ratios):.1f}–{max(ratios):.1f} 倍" if len(ratios) > 1 else f"{ratios[0]:.1f} 倍"
        rule = f"核心规律：权重全上 GPU 且 KV 留在 GPU 是关键；KV 卸载到 CPU 导致单请求解码下降约 {rng}，跨机一致"
        if details:
            rule += "\n（" + "；".join(details) + "）"
    else:
        rule = "核心规律：权重全上 GPU 且 KV 留在 GPU 是关键；KV 卸载到 CPU 导致解码大幅下降"
    fig.text(0.5, 0.045, rule, ha="center", va="center", fontsize=11.2, color="#0F172A", linespacing=1.55,
             bbox=dict(boxstyle="round,pad=0.55", fc="#F1F5F9", ec="#94A3B8", lw=1.0))

    fig.suptitle("Qwen3.8-27B（Q4_K_XL · llama.cpp）VRAM / RAM 放置与多卡切分实测", fontsize=15.5,
                 fontweight="bold", y=0.982)
    fig.text(0.5, 0.932,
             "149 独占单卡（GPU0 干净空闲）vs 148 共享拥挤卡（多卡切分，CPU 负载高）：单请求解码、TTFT 与显存增量",
             ha="center", fontsize=10.5, color="#475569")
    save_fig(fig, "fig_27b_placement.png")


# ---------------------------------------------------------------------------
# Figure 4: R2S2R Studio layered architecture diagram
# ---------------------------------------------------------------------------


def fig_app_architecture():
    fig = plt.figure(figsize=(12, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    XW = 1.6

    def X(f):
        return f * XW

    def rbox(xf, y, wf, h, fc, ec, lw=1.4, r=0.010, z=2):
        p = FancyBboxPatch((X(xf), y), X(wf), h, boxstyle=f"round,pad=0,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, mutation_aspect=1)
        ax.add_patch(p)
        return p

    def text(xf, y, s, size=9.5, weight="normal", color="#1E293B", ha="center", va="center", z=6, ls=1.35):
        ax.text(X(xf), y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, zorder=z,
                linespacing=ls)

    BLUE, BLUE_BG = "#1D4ED8", "#EFF6FF"
    TEAL, TEAL_BG = "#0F766E", "#F0FDFA"
    AMBER, AMBER_BG = "#B45309", "#FFFBEB"
    SLATE, SLATE_BG = "#334155", "#F8FAFC"

    def layer_box(xf, y, wf, h, col, bg, title):
        rbox(xf, y, wf, h, bg, col, lw=1.6, r=0.012, z=1)
        text(xf + 0.016, y + h - 0.019, title, size=11.3, weight="bold", color=col, ha="left", z=6)

    def down_arrow(xf, y_top, y_bot, label=None):
        ax.add_patch(FancyArrowPatch((X(xf), y_top), (X(xf), y_bot), arrowstyle="-|>",
                                     mutation_scale=16, linewidth=2.0, color="#475569",
                                     zorder=5, shrinkA=0, shrinkB=0))
        if label:
            text(xf + 0.012, (y_top + y_bot) / 2.0, label, size=9.0, color="#475569", ha="left")

    # ---- overall title ----
    text(0.5, 0.978, "R2S2R Studio 工程化多平台远程工作台分层架构", size=16.5, weight="bold", color="#0F172A")
    text(0.5, 0.947,
         "Web / PWA / Docker Compose / Capacitor 多端接入 · FastAPI 服务层 · SSH 远程执行 · 多机多卡算力引擎",
         size=9.5, color="#64748B")

    gap = 0.012
    cw = (0.920 - gap * 3) / 4.0

    # ---- Layer 1 ----
    layer_box(0.025, 0.725, 0.95, 0.200, BLUE, BLUE_BG, "第 1 层 · 前端接入层（多端同一代码库）")
    l1_cards = [
        "Web 浏览器\n（桌面 / 平板 / 手机）",
        "PWA\n（可安装 / 离线静态缓存）",
        "Docker Compose\n（后端 + 前端一体镜像）",
        "Capacitor 原生壳\n（Android / iOS）",
    ]
    for i, c in enumerate(l1_cards):
        x0 = 0.040 + i * (cw + gap)
        rbox(x0, 0.814, cw, 0.072, "#FFFFFF", BLUE, lw=1.2, r=0.008, z=3)
        text(x0 + cw / 2.0, 0.850, c, size=9.6, color="#1E293B")
    rbox(0.040, 0.734, 0.920, 0.064, "#DBEAFE", "#60A5FA", lw=1.2, r=0.008, z=3)
    text(0.5, 0.766,
         "React 18 + TypeScript 响应式 UI（三档断点：≤960px 图标栏 / ≤720px 底部 Tab 导航）\n"
         "+ WebSocket 实时日志（断线自动降级轮询）",
         size=9.2, color="#1E3A8A", ls=1.45)

    down_arrow(0.5, 0.722, 0.703, "HTTP REST / WebSocket")

    # ---- Layer 2 ----
    layer_box(0.025, 0.475, 0.95, 0.225, TEAL, TEAL_BG, "第 2 层 · FastAPI 服务层")
    l2_cards = [
        ("任务与作业管理", "线程池队列 / 精确 PID 取消"),
        ("规划契约工作台", "原子整数 DSL 解析\n+ 规则引擎 + 语义容差判分"),
        ("推理与延迟基准库", "SQLite 持久化 / CSV 导出\n参数白名单护栏"),
        ("主机与故障回退 API", "连接测试 / 会话密码保险箱\n（密码零落盘）"),
    ]
    for i, (t, d) in enumerate(l2_cards):
        x0 = 0.040 + i * (cw + gap)
        rbox(x0, 0.486, cw, 0.172, "#FFFFFF", TEAL, lw=1.2, r=0.008, z=3)
        text(x0 + cw / 2.0, 0.629, t, size=10.4, weight="bold", color="#134E4A")
        text(x0 + cw / 2.0, 0.544, d, size=8.9, color="#1E293B", ls=1.45)

    down_arrow(0.5, 0.472, 0.443, "调用 / 状态查询（REST API）")

    # ---- Layer 3 ----
    layer_box(0.025, 0.270, 0.95, 0.170, AMBER, AMBER_BG, "第 3 层 · SSH 远程执行层")
    rbox(0.040, 0.281, 0.920, 0.118, "#FFFFFF", AMBER, lw=1.2, r=0.008, z=3)
    l3_lines = [
        "① paramiko 专用 SSH 会话 + SFTP 上传自包含 Python 基准脚本；",
        "② bash -lc 独立进程组执行 → stdout 流式回传 + 按精确脚本路径 / PID 清理自身进程树；",
        "③ 支持 fallback_ids 自动路由回退（例如 srv149 不可达时自动切换 srv148）。",
    ]
    text(0.056, 0.340, "\n".join(l3_lines), size=9.2, color="#1E293B", ha="left", va="center", ls=1.65)

    down_arrow(0.5, 0.267, 0.238, "SSH over TCP（paramiko）")

    # ---- Layer 4 ----
    layer_box(0.025, 0.025, 0.95, 0.210, SLATE, SLATE_BG, "第 4 层 · 底层远程算力与推理引擎")
    g3 = 0.016
    bw = (0.920 - 2 * g3) / 3.0
    nodes = [
        ("srv148（四卡 RTX 5090）", "驱动 570 / CUDA 12.8\n共享节点（空闲显存保护阈值）"),
        ("srv149（四卡 RTX 5090）", "驱动 580 / CUDA 13.0\n故障回退备用计算节点"),
        ("desk5090（单卡 5090 32GB）", "驱动 595 / CUDA 13.2\n本地工作站（密码会话认证）"),
    ]
    for i, (t, d) in enumerate(nodes):
        x0 = 0.040 + i * (bw + g3)
        rbox(x0, 0.082, bw, 0.110, "#FFFFFF", SLATE, lw=1.2, r=0.008, z=3)
        text(x0 + bw / 2.0, 0.166, t, size=10.4, weight="bold", color="#0F172A")
        text(x0 + bw / 2.0, 0.118, d, size=9.0, color="#334155", ls=1.45)
    rbox(0.040, 0.034, 0.920, 0.036, "#E2E8F0", "#94A3B8", lw=1.1, r=0.008, z=3)
    text(0.5, 0.052, "支持远程下发：llama.cpp · Basalt · vLLM · 任意远程命令 · 云端规划契约评测（全程不动真机）",
         size=9.0, color="#0F172A")

    save_fig(fig, "fig_app_architecture.png", tight=False)


# ---------------------------------------------------------------------------
# Figure 5: multi-device screenshot collage (PIL)
# ---------------------------------------------------------------------------


def fig_app_multidevice():
    from PIL import Image, ImageDraw, ImageFont

    def load_font(size, bold=False):
        cands = (["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]
                 if bold else
                 ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf"])
        for c in cands:
            if os.path.isfile(c):
                try:
                    return ImageFont.truetype(c, size)
                except Exception:  # noqa: BLE001
                    continue
        print("[warn] no Chinese TTF found, falling back to PIL default font")
        return ImageFont.load_default()

    specs = [
        ("01_overview_desktop.png", "① 桌面端 · 总览看板", "desktop"),
        ("07_tablet_overview.png", "② 平板端 · 总览看板", "tablet"),
        ("08_mobile_overview.png", "③ 手机端 · 总览看板", "mobile"),
    ]
    imgs = {}
    for fn, label, _ in specs:
        p = os.path.join(SHOTS, fn)
        if not os.path.isfile(p):
            print(f"[skip] fig_app_multidevice: missing screenshot {fn}")
            return
        imgs[fn] = Image.open(p).convert("RGB")

    BG = (245, 247, 250)
    W, H = 2600, 1290
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(46, True)
    f_sub = load_font(24, False)
    f_cap = load_font(28, True)
    f_cap_side = load_font(23, True)
    f_cap_sub = load_font(20, False)
    f_cap_sub_side = load_font(18, False)
    f_card_t = load_font(27, True)
    f_card = load_font(23, False)
    # measure fonts (Pillow >= 9)
    _ = f_cap, f_cap_side, f_cap_sub, f_cap_sub_side, f_card_t, f_card

    def draw_caption(x, y, main, sub, side=False):
        if side:
            draw.text((x, y), main, font=f_cap_side, fill=(15, 23, 42))
            draw.text((x, y + 34), sub, font=f_cap_sub_side, fill=(100, 116, 139))
        else:
            draw.text((x, y), main, font=f_cap, fill=(15, 23, 42))
            draw.text((x, y + 40), sub, font=f_cap_sub, fill=(100, 116, 139))

    def paste_shot(img, x, y, w, h, radius=14):
        im = img.resize((w, h), Image.LANCZOS)
        # soft drop shadow
        sh = Image.new("RGBA", (w + 12, h + 12), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle([4, 4, w + 3, h + 3], radius=radius, fill=(203, 213, 225, 160))
        canvas.paste(sh, (x - 2, y - 2), sh)
        mask = Image.new("L", (w, h), 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
        canvas.paste(im, (x, y), mask)
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([x, y, x + w - 1, y + h - 1], radius=radius, outline=(176, 190, 207), width=2)

    # header
    draw.text((56, 34), "R2S2R Studio 多平台自适应界面实测（桌面 / 平板 / 手机同一代码库）", font=f_title, fill=(15, 23, 42))
    draw.text((58, 102),
              "同一套 React 18 + TypeScript 代码库，三档响应式断点：≤960px 图标侧栏 / ≤720px 底部 Tab 导航；PWA 可安装 · WebSocket 实时日志",
              font=f_sub, fill=(71, 85, 105))

    content_top = 240
    cap_y = 158

    # ---- desktop (left, large) ----
    d_name, d_label, _ = specs[0]
    d_img = imgs[d_name]
    dh = 1000
    dw = round(dh * d_img.width / d_img.height)
    dx, dy = 56, content_top
    draw_caption(dx, cap_y, d_label, f"原始像素 {d_img.width} × {d_img.height} px")
    paste_shot(d_img, dx, dy, dw, dh)

    # ---- right column ----
    rx0 = dx + dw + 36
    rw = W - 56 - rx0

    t_name, t_label, _ = specs[1]
    m_name, m_label, _ = specs[2]
    t_img, m_img = imgs[t_name], imgs[m_name]
    side_h = 520
    tw = round(side_h * t_img.width / t_img.height)
    mw = round(side_h * m_img.width / m_img.height)
    gap = 30
    total_w = tw + gap + mw
    sx = rx0 + max(0, (rw - total_w) // 2)
    draw_caption(sx, cap_y, t_label, f"原始像素 {t_img.width} × {t_img.height} px", side=True)
    paste_shot(t_img, sx, content_top, tw, side_h)
    mx = sx + tw + gap
    draw_caption(mx, cap_y, m_label, f"原始像素 {m_img.width} × {m_img.height} px", side=True)
    paste_shot(m_img, mx, content_top, mw, side_h)
    # small note under the two side screenshots
    draw.text((sx, content_top + side_h + 16),
              "平板 834px 宽（图标栏 + 两列卡片）　　手机 390px 宽（底部 Tab + 单列卡片）",
              font=f_cap_sub, fill=(100, 116, 139))

    # ---- info card under tablet/phone ----
    card_x0, card_y0, card_x1, card_y1 = rx0, 806, W - 56, H - 48
    draw.rounded_rectangle([card_x0 + 3, card_y0 + 4, card_x1 + 3, card_y1 + 4], radius=18, fill=(222, 228, 236))
    draw.rounded_rectangle([card_x0, card_y0, card_x1, card_y1], radius=18, fill=(255, 255, 255),
                           outline=(203, 213, 225), width=2)
    draw.text((card_x0 + 30, card_y0 + 24), "同一代码库 · 三档响应式断点适配", font=f_card_t, fill=(15, 23, 42))
    bullets = [
        "· 桌面端（> 960px）：完整文字导航侧栏 + 多列卡片网格",
        "· 平板端（≤ 960px）：侧栏收窄为图标栏，卡片两列",
        "· 手机端（≤ 720px）：底部 6 项 Tab 导航，卡片单列",
        "· 三端共享同一 React 18 + TypeScript 组件与状态管理",
        "· PWA 可安装离线缓存 · WebSocket 日志断线降级轮询",
    ]
    by = card_y0 + 88
    for b in bullets:
        draw.text((card_x0 + 30, by), b, font=f_card, fill=(51, 65, 85))
        by += 62

    out = os.path.join(RES, "fig_app_multidevice.png")
    canvas.save(out, "PNG")
    print(f"[ok] saved {out}")


# ---------------------------------------------------------------------------
# Figure 6: vLLM (desktop) / SGLang (149) framework benchmarks (conditional)
# ---------------------------------------------------------------------------


def _collect_fw_modes(data):
    out = []
    modes = dig(data, "modes")
    if not isinstance(modes, dict):
        return out
    for name, v in modes.items():
        if not isinstance(v, dict):
            continue
        if v.get("ready") is not True:
            continue
        b = v.get("bench")
        if not isinstance(b, dict):
            continue
        single = num(dig(b, "single", "decode_tok_s"))
        if single is None:
            continue
        vram = num(v.get("gpu_vram_delta_gb"))
        if vram is None:
            vram = num(v.get("gpu_total_used_gb"))
        if vram is None:
            dm = num(v.get("gpu_delta_mib"))
            if dm is not None:
                vram = dm / 1024.0
        label = v.get("label") if isinstance(v.get("label"), str) and v.get("label") else name
        out.append(dict(
            name=str(name),
            label=str(label),
            single=single,
            ttft=num(dig(b, "single", "ttft_s")),
            conc=num(dig(b, "concurrency", "agg_tok_s")),
            conc_n=dig(b, "concurrency", "n"),
            conc8=num(dig(b, "concurrency8", "agg_tok_s")),
            conc8_n=dig(b, "concurrency8", "n"),
            repair=num(dig(b, "repair", "norm_sem_rate")),
            vram=vram,
        ))
    return out


def _wrap_name(name, width=15):
    parts = str(name).replace("_", " ").split()
    return "\n".join(textwrap.wrap(" ".join(parts), width=width)) or str(name)


def _extract_model(data, fallback):
    m = data.get("model") if isinstance(data, dict) else None
    if isinstance(m, str) and m:
        base = os.path.basename(m.replace("\\", "/"))
        if base:
            return base
    exp = data.get("experiment") if isinstance(data, dict) else None
    if isinstance(exp, str):
        hit = re.search(r"Qwen[\w.\-]+", exp)
        if hit:
            return hit.group(0)
    return fallback


def _draw_framework_rows(rows, out_name, suptitle, subtitle):
    """rows: list of dict(title=..., modes=[...]).  Each row = 3 panels."""
    nrows = len(rows)
    fig_h = 6.9 if nrows == 1 else 12.2
    fig = plt.figure(figsize=(16.5, fig_h))
    top = 0.80 if nrows == 1 else 0.845
    bottom = 0.19
    hspace = 0.0 if nrows == 1 else 0.62
    gs = fig.add_gridspec(nrows, 3, left=0.055, right=0.99, top=top, bottom=bottom,
                          hspace=hspace, wspace=0.25)

    C_SINGLE, C_CONC4, C_CONC8 = "#2563EB", "#0E9F6E", "#F59E0B"
    C_TTFT, C_VRAM, C_REP = "#EA580C", "#0D9488", "#7C3AED"

    for r_i, row in enumerate(rows):
        modes = row["modes"]
        axes = [fig.add_subplot(gs[r_i, c]) for c in range(3)]
        ax_t, ax_ttft, ax_vr = axes
        xs = np.arange(len(modes))
        names = [_wrap_name(m["name"]) for m in modes]
        has_conc = any(m["conc"] is not None for m in modes)
        has_conc8 = any(m["conc8"] is not None for m in modes)
        has_ttft = any(m["ttft"] is not None for m in modes)
        has_vram = any(m["vram"] is not None for m in modes)

        def set_x(ax, labels=None):
            ax.set_xticks(xs)
            ax.set_xticklabels(labels if labels is not None else names, fontsize=8.8, linespacing=1.3)
            ax.set_xlim(-0.55, len(modes) - 0.45)

        # ----- panel A: throughput grouped bars -----
        series = [("single", "单请求解码", "单请求解码", C_SINGLE)]
        if has_conc:
            series.append(("conc", "4 路并发聚合", "4 路并发", C_CONC4))
        if has_conc8:
            series.append(("conc8", "8 路并发聚合", "8 路并发", C_CONC8))
        bw = 0.78 / len(series)
        top_vals = []
        for s_i, (key, lab, short_lab, col) in enumerate(series):
            off = (s_i - (len(series) - 1) / 2.0) * bw
            for i, m in enumerate(modes):
                val = m[key]
                if val is None:
                    continue
                ax_t.bar(i + off, val, width=bw * 0.9, color=col, edgecolor="white", linewidth=0.7, zorder=3,
                         label=lab if i == 0 else None)
                ax_t.annotate(fmt2(val), (i + off, val), textcoords="offset points", xytext=(0, 4),
                              ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")
                top_vals.append(val)
        if top_vals:
            ax_t.set_ylim(0, max(top_vals) * 1.26)
        set_x(ax_t)
        style_ax(ax_t)
        ax_t.set_ylabel("吞吐（tok/s）", fontsize=10.5, labelpad=5)
        color_cn = {"single": "蓝", "conc": "绿", "conc8": "橙"}
        key_str = " / ".join(f"{short_lab}（{color_cn[key]}）" for key, _, short_lab, _ in series)
        ax_t.set_title(f"① 吞吐（tok/s）：{key_str}", fontsize=11.2, fontweight="bold", pad=9,
                       color="#0F172A", loc="left")

        # ----- panel B: TTFT -----
        tvals = []
        for i, m in enumerate(modes):
            if m["ttft"] is None:
                continue
            ax_ttft.bar(i, m["ttft"], width=0.55, color=C_TTFT, edgecolor="white", linewidth=0.7, zorder=3)
            ax_ttft.annotate(f"{m['ttft']:.3f}", (i, m["ttft"]), textcoords="offset points", xytext=(0, 4),
                             ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#9A3412")
            tvals.append(m["ttft"])
        if tvals:
            ax_ttft.set_ylim(0, max(tvals) * 1.28)
        else:
            ax_ttft.set_ylim(0, 1)
            ax_ttft.text(0.5, 0.5, "无 TTFT 数据", ha="center", va="center", transform=ax_ttft.transAxes,
                         fontsize=11, color="#64748B")
        set_x(ax_ttft)
        style_ax(ax_ttft)
        ax_ttft.set_ylabel("首 token 延迟 TTFT（s）", fontsize=10.5, labelpad=5)
        ax_ttft.set_title("② 首 token 延迟 TTFT（s，越小越好）", fontsize=11.6, fontweight="bold", pad=9,
                          color="#0F172A", loc="left")

        # ----- panel C: VRAM + repair semantic rate -----
        vvals = []
        for i, m in enumerate(modes):
            if m["vram"] is None:
                continue
            ax_vr.bar(i, m["vram"], width=0.55, color=C_VRAM, edgecolor="white", linewidth=0.7, zorder=3)
            ax_vr.annotate(f"{m['vram']:.2f} GB", (i, m["vram"]), textcoords="offset points", xytext=(0, 4),
                           ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#115E59")
            if m["repair"] is not None:
                ax_vr.annotate(f"修复语义 {m['repair'] * 100:.1f}%", (i, m["vram"]), textcoords="offset points",
                               xytext=(0, 19), ha="center", va="bottom", fontsize=8.6, color=C_REP,
                               fontweight="bold")
            vvals.append(m["vram"])
        if vvals:
            ax_vr.set_ylim(0, max(vvals) * 1.32)
        else:
            ax_vr.set_ylim(0, 1)
            ax_vr.text(0.5, 0.5, "无显存数据", ha="center", va="center", transform=ax_vr.transAxes,
                       fontsize=11, color="#64748B")
        set_x(ax_vr)
        style_ax(ax_vr)
        ax_vr.set_ylabel("GPU 显存增量（GB）", fontsize=10.5, labelpad=5)
        ax_vr.set_title("③ 显存增量（GB）与修复语义正确率", fontsize=11.6, fontweight="bold", pad=9,
                        color="#0F172A", loc="left")

        # row heading
        if nrows > 1:
            try:
                row_top = gs.get_grid_positions(fig)[1][r_i]
                y_head = row_top + 0.042
            except Exception:  # noqa: BLE001
                y_head = top + 0.04 - r_i * 0.42
            fig.text(0.055, y_head, row["title"], ha="left", va="bottom",
                     fontsize=13.2, fontweight="bold", color="#0F172A")

    if nrows > 1:
        fig.suptitle(suptitle, fontsize=15.5, fontweight="bold", y=0.988)
        fig.text(0.5, 0.950, subtitle, ha="center", fontsize=10.3, color="#475569")
    else:
        fig.suptitle(suptitle, fontsize=15.5, fontweight="bold", y=0.985)
        fig.text(0.5, 0.922, subtitle, ha="center", fontsize=10.3, color="#475569")
    save_fig(fig, out_name)


def _fw_row_spec(vllm_data, sglang_data):
    rows = []
    if vllm_data:
        modes = _collect_fw_modes(vllm_data)
        if modes:
            model = _extract_model(vllm_data, "Qwen3.8-27B-FP8")
            rows.append(dict(kind="vllm", modes=modes,
                             title=f"vLLM · {model} · 5090desktop（单卡 RTX 5090 32GB）"))
    if sglang_data:
        modes = _collect_fw_modes(sglang_data)
        if modes:
            model = _extract_model(sglang_data, "Qwen3.6-27B-FP8")
            host = sglang_data.get("host") if isinstance(sglang_data.get("host"), str) else "5090-149"
            rows.append(dict(kind="sglang", modes=modes,
                             title=f"SGLang · {model} · {host}（单卡 RTX 5090 32GB）"))
    return rows


def fig_vllm_desk_bench():
    data = load_json("vllm_desk_bench.json")
    if not data:
        print("[skip] fig_vllm_desk_bench: vllm_desk_bench.json missing")
        return False
    modes = _collect_fw_modes(data)
    if not modes:
        print("[skip] fig_vllm_desk_bench: no ready mode with bench data")
        return False
    model = _extract_model(data, "Qwen3.8-27B-FP8")
    _draw_framework_rows(
        [dict(kind="vllm", modes=modes, title=f"vLLM · {model} · 5090desktop")],
        "fig_vllm_desk_bench.png",
        f"vLLM 实测：{model} · 5090desktop（单卡 RTX 5090 32GB）",
        "仅绘制 ready=True 且含 bench 的模式；单请求解码 / TTFT / 4 路与 8 路并发聚合 / 显存增量 + 修复语义正确率",
    )
    return True


def fig_sglang_149_bench():
    data = load_json("sglang_149_results.json")
    if not data:
        print("[skip] fig_sglang_149_bench: sglang_149_results.json missing")
        return False
    modes = _collect_fw_modes(data)
    if not modes:
        print("[skip] fig_sglang_149_bench: no ready mode with bench data")
        return False
    model = _extract_model(data, "Qwen3.6-27B-FP8")
    host = data.get("host") if isinstance(data.get("host"), str) else "5090-149"
    _draw_framework_rows(
        [dict(kind="sglang", modes=modes, title=f"SGLang · {model} · {host}")],
        "fig_sglang_149_bench.png",
        f"SGLang 实测：{model}（FP8 权重）· {host}（单卡 RTX 5090 32GB）",
        "仅绘制 ready=True 且含 bench 的模式；单请求解码 / TTFT / 4 路并发聚合 / 显存增量 + 修复语义正确率",
    )
    return True


def fig_27b_frameworks_extra():
    vllm_data = load_json("vllm_desk_bench.json")
    sglang_data = load_json("sglang_149_results.json")
    rows = _fw_row_spec(vllm_data, sglang_data)
    if len(rows) < 2:
        print("[skip] fig_27b_frameworks_extra: need successful modes from both vllm_desk_bench and sglang_149_results")
        return
    _draw_framework_rows(
        rows,
        "fig_27b_frameworks_extra.png",
        "27B FP8 推理框架补充实测：vLLM（5090desktop）vs SGLang（5090-149）",
        "分面板标注机器与模型：vLLM 在 5090desktop（单卡 5090 32GB），SGLang 在 5090-149（单卡 5090 32GB 节点），两者不是同一张卡，请勿直接跨机对比",
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------



def fig_vllm_full_vs_uva():
    js = load_json("vllm_small_bench.json") or {}
    ju = load_json("vllm_uva_u1_bench.json") or {}
    small = []
    for k, v in (js.get("modes") or {}).items():
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            small.append({
                "label": v.get("model_label", k),
                "dec": (bn.get("single") or {}).get("decode_tok_s"),
                "c4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                "c8": (bn.get("concurrency8") or {}).get("agg_tok_s"),
                "sem": (bn.get("repair") or {}).get("norm_sem_rate"),
                "vram": v.get("gpu_vram_delta_gb"),
            })
    uva = []
    for k, v in (ju.get("modes") or {}).items():
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            uva.append({
                "label": "Qwen3.8-27B-FP8\nUVA 卸载 8GB 到 CPU",
                "dec": (bn.get("single") or {}).get("decode_tok_s"),
                "c4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                "c8": (bn.get("concurrency8") or {}).get("agg_tok_s"),
                "sem": (bn.get("repair") or {}).get("norm_sem_rate"),
                "vram": v.get("gpu_vram_delta_gb"),
            })
    if not small and not uva:
        print("[skip] fig_vllm_full_vs_uva: no ready data")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=170)
    fig.patch.set_facecolor("white")
    groups = []
    if small: groups.append(("左：小模型纯 GPU 全驻留（BF16，CUDA Graph）", small))
    if uva: groups.append(("右：27B FP8 用 UVA 卸载 8GB 权重到 CPU", uva))
    # Always render two panels; if one side missing show placeholder text
    for ax, item in zip(axes, [small, uva]):
        ax.grid(axis="y", color="#E5E7EB", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        if not item:
            ax.axis("off")
            ax.text(0.5, 0.5, "（基准数据生成中）", ha="center", va="center", fontsize=14, color="#6B7280")
            continue
        n = len(item)
        x = np.arange(n)
        w = 0.25
        for j, (key, lbl, col) in enumerate([("dec", "单请求解码", "#2563EB"), ("c4", "4 路并发聚合", "#0D9488"), ("c8", "8 路并发聚合", "#F59E0B")]):
            vals = [it.get(key) or 0 for it in item]
            bars = ax.bar(x + (j - 1) * w, vals, width=w * 0.92, color=col, label=lbl, zorder=3, alpha=0.92)
            for b, vv in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02, f"{vv:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827")
        lbls = []
        for it in item:
            s1 = it["label"]
            s2 = f"显存 {it['vram']:.1f}GB" if it.get("vram") else ""
            s3 = f"修复语义 {100*it['sem']:.0f}%" if it.get("sem") is not None else ""
            lbls.append(f"{s1}\n{s2}\n{s3}")
        ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=9.2)
        ax.set_ylim(0, max([it.get(k) or 0 for it in item for k in ("dec", "c4", "c8")] + [1]) * 1.28)
    axes[0].set_title("vLLM 纯 GPU 驻留（Qwen3.5 小模型，桌面 32GB）", fontsize=11.5, fontweight="bold", color="#1B2A4A", pad=12)
    axes[1].set_title("vLLM UVA 卸载（Qwen3.8-27B-FP8，桌面 32GB）", fontsize=11.5, fontweight="bold", color="#9A3412", pad=12)
    axes[0].set_ylabel("吞吐 (tok/s)", fontsize=11)
    from matplotlib.patches import Patch as _Patch
    _handles = [_Patch(color="#2563EB", label="单请求解码"), _Patch(color="#0D9488", label="4 路并发聚合"), _Patch(color="#F59E0B", label="8 路并发聚合")]
    fig.legend(handles=_handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("vLLM 0.36 吞吐对照：权重全驻 GPU vs UVA 跨 PCIe 读 CPU 权重", fontsize=15, fontweight="bold", color="#1B2A4A", y=1.02)
    fig.text(0.5, -0.06, "注：4B/9B 为未做任务微调的裸基座零样本修复率。结论：UVA 将权重映射为 CPU 固定内存，每步前向跨 PCIe 读权重，聚合吞吐约 10 tok/s 封顶；模型整卡可容时 vLLM 连续批处理吞吐充分释放。", ha="center", fontsize=10, color="#374151")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    path = os.path.join(RES, "fig_vllm_full_vs_uva.png")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    os.makedirs(RES, exist_ok=True)
    tasks = [
        ("fig_llama_ncmoe_curve", fig_llama_ncmoe_curve),
        ("fig_qwen4_engines_bar", fig_qwen4_engines_bar),
        ("fig_27b_placement", fig_27b_placement),
        ("fig_app_architecture", fig_app_architecture),
        ("fig_app_multidevice", fig_app_multidevice),
        ("fig_vllm_desk_bench", fig_vllm_desk_bench),
        ("fig_sglang_149_bench", fig_sglang_149_bench),
        ("fig_27b_frameworks_extra", fig_27b_frameworks_extra),
        ("fig_vllm_full_vs_uva", fig_vllm_full_vs_uva),
    ]
    for name, fn in tasks:
        try:
            fn()
        except Exception:  # noqa: BLE001
            print(f"[error] {name} failed:")
            traceback.print_exc()
        plt.close("all")

    print("\n===== output PNGs in rsi_results =====")
    try:
        from PIL import Image
        for fn in sorted(os.listdir(RES)):
            if fn.startswith("fig_") and fn.endswith(".png"):
                p = os.path.join(RES, fn)
                try:
                    with Image.open(p) as im:
                        print(f"{fn}  {im.width}x{im.height}")
                except Exception:  # noqa: BLE001
                    print(f"{fn}  (unreadable)")
    except Exception:  # noqa: BLE001
        traceback.print_exc()


if __name__ == "__main__":
    main()
