# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.dpi"] = 170

NAVY = "#1B2A4A"; BLUE = "#2E6FC9"; TEAL = "#1E9E8A"; ORANGE = "#D35400"
RED = "#C0392B"; GRAY = "#8A94A6"; LGRAY = "#D8DFEA"; GREEN = "#2E8B57"; PURPLE = "#7D3C98"

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准"
P5ROOT = r"C:\Users\tzh03\Downloads\复现结果"
FIGS = os.path.join(ROOT, "figs")
os.makedirs(FIGS, exist_ok=True)


def save(fig, name):
    p = os.path.join(FIGS, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", p)


def fig_t2():
    d = json.load(open(os.path.join(ROOT, "T2_安全门控路由", "t2_v3_results.json"), encoding="utf-8"))
    fs = d["formal_summary"]
    levels = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"]
    lv_labels = ["L2 立柱遮挡", "L3 遮挡+杂物+摩擦", "L4 强物理扰动"]
    rts = ["R_task_only", "R_highClear_nogate", "R_gate_reactive", "R_safe_harness"]
    names = ["纯任务路由", "仅高净空(无门控)", "力门控+盲重试", "安全门控分层路由"]
    colors = [GRAY, BLUE, RED, TEAL]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    metrics = [("sr", "任务成功率 (%)", 100.0), ("severe_rate", "连续严重碰撞率 (%)", 100.0),
               ("force_max_median", "峰值接触力中位数 (N)", 1.0)]
    x = np.arange(3); w = 0.2
    for ax, (key, title, mult) in zip(axes, metrics):
        for i, (rt, nm, c) in enumerate(zip(rts, names, colors)):
            vals = [fs[lv][rt][key] * mult for lv in levels]
            bars = ax.bar(x + (i - 1.5) * w, vals, w, label=nm, color=c, edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, vals):
                fmt = f"{v:.0f}" if key == "force_max_median" else (f"{v:.1f}" if abs(v - round(v)) > 0.05 else f"{v:.0f}")
                ax.text(b.get_x() + b.get_width() / 2, v + (1.5 if key != "force_max_median" else 3),
                        fmt, ha="center", va="bottom", fontsize=7.5, color=NAVY, rotation=90 if key != "force_max_median" else 0)
        ax.set_xticks(x); ax.set_xticklabels(lv_labels, fontsize=10)
        ax.set_title(title, fontsize=12, color=NAVY, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        if key != "force_max_median":
            ax.set_ylim(0, 118)
        else:
            ax.set_ylim(0, 195)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("碰撞安全门控对比（每组 n=40 配对种子，共 480 条正式试验；连续严重碰撞 = 单次持续 ≥0.5s 且峰值 ≥50N）",
                 fontsize=11.5, color=NAVY, y=1.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_t2_main.png")

    # calibration tradeoff figure
    cs = d["cal_summary"]
    pnames = list(cs.keys())
    sr_c = [cs[p]["sr"] * 100 for p in pnames]
    sev_c = [cs[p]["severe_rate"] * 100 for p in pnames]
    fig, ax1 = plt.subplots(figsize=(7.6, 4.0))
    xx = np.arange(len(pnames))
    ax1.plot(xx, sr_c, "-o", color=BLUE, lw=2.2, markersize=7, label="校准集成功率")
    ax1.plot(xx, sev_c, "-s", color=RED, lw=2.2, markersize=7, label="校准集连续严重碰撞率")
    for i, p in enumerate(pnames):
        ax1.annotate(f"{sr_c[i]:.1f}%", (xx[i], sr_c[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color=BLUE)
        ax1.annotate(f"{sev_c[i]:.1f}%", (xx[i], sev_c[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=9, color=RED)
    ax1.axvline(pnames.index(d["selected_param"]), color=TEAL, linestyle="--", lw=1.8)
    ax1.text(pnames.index(d["selected_param"]) + 0.08, 96, "校准自动选中\n(阈值最严格档)", color=TEAL, fontsize=9.5, fontweight="bold")
    ax1.set_xticks(xx); ax1.set_xticklabels([p.replace("(", "\n(") for p in pnames], fontsize=9)
    ax1.set_ylim(20, 102); ax1.set_ylabel("百分比 (%)")
    ax1.set_title("门控参数独立校准曲线（20 个独立校准种子 × 3 档扰动）", fontsize=11.5, color=NAVY, fontweight="bold")
    ax1.grid(linestyle="--", alpha=0.35); ax1.legend(loc="center right", frameon=True, fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig_t2_cal.png")


def fig_t3a():
    s = json.load(open(os.path.join(os.path.dirname(ROOT), "P5_DSL紧凑Token与流式预对齐", "route3a_summary.json"), encoding="utf-8"))
    cd = json.load(open(os.path.join(ROOT, "T3a_文法约束解码", "p6_constrained_results.json"), encoding="utf-8"))
    summ = cd["summary"]
    u = summ["unconstrained"]; c = summ["constrained"]
    bpe = s["bpe"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    groups = ["标准 BPE\n(无约束)", "紧凑 token\n(无约束)", "紧凑 token\n+ 文法约束解码"]
    syn = [bpe["syntax_ok"] * 100, u["syntax_ok"] * 100, c["syntax_ok"] * 100]
    sem = [bpe["semantic_ok"] * 100, u["semantic_ok"] * 100, c["semantic_ok"] * 100]
    x = np.arange(3); w = 0.34
    b1 = axes[0].bar(x - w / 2, syn, w, color=BLUE, label="语法正确率")
    b2 = axes[0].bar(x + w / 2, sem, w, color=TEAL, label="语义正确率")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=9.5, color=NAVY)
    axes[0].set_ylim(90, 103); axes[0].set_xticks(x); axes[0].set_xticklabels(groups, fontsize=10)
    axes[0].set_title("语法 / 语义正确率 (n=200 测试集)", fontsize=11.5, color=NAVY, fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.5); axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_axisbelow(True)

    tok = [bpe["token_mean"], u["tok_mean"], c["tok_mean"]]
    bars = axes[1].bar(groups, tok, 0.5, color=[GRAY, BLUE, TEAL])
    for b, v in zip(bars, tok):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", fontsize=10, color=NAVY, fontweight="bold")
    axes[1].set_ylim(0, 35); axes[1].set_ylabel("平均输出 token 数")
    axes[1].set_title("序列长度（紧凑化压缩 2.46×，约束仅 +0.05 token）", fontsize=11.5, color=NAVY, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35); axes[1].set_axisbelow(True)
    axes[1].text(0.26, 0.80, f"文法掩码开销仅 {c['mask_ms_per_item_mean']:.2f} ms/条\n同一自定义解码循环总耗时：\n无约束 {u['t_full_mean_s']:.3f}s vs 约束 {c['t_full_mean_s']:.3f}s (+1.1%)\n约束版显存峰值 {cd.get('peak_alloc_gb', 16.56):.2f} GB",
                 transform=axes[1].transAxes, fontsize=8.8, ha="left", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F7FB", edgecolor=BLUE, alpha=0.95))
    fig.tight_layout()
    save(fig, "fig_t3a_constrained.png")


def fig_t3b():
    d = json.load(open(os.path.join(ROOT, "T3b_流式预对齐扩展", "t3b_streaming_results.json"), encoding="utf-8"))
    sm = d["summary"]
    main = sm["main"]
    modes = ["bpe_nonstream", "comp_nonstream", "L1_prealign", "L2_prefix_skill", "L3_token_commit"]
    labels = ["BPE 非流式", "紧凑非流式", "L1 预对齐流式", "L2 前缀技能预执行", "L3 token 触发执行"]
    cols = [GRAY, BLUE, "#6C8EBF", TEAL, NAVY]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3))

    x = np.arange(len(modes)); w = 0.26
    for j, (key, lab, c) in enumerate([("first_motion_mean_s", "首次运动时刻", "#8FB3E8"),
                                        ("grasp_done_mean_s", "完成抓取时刻", "#F39C12"),
                                        ("t_total_mean_s", "任务总完成时间", NAVY)]):
        vals = [main[m][key] for m in modes]
        bars = axes[0].bar(x + (j - 1) * w, vals, w, label=lab, color=c)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.8, rotation=90, color=NAVY)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, 6.4); axes[0].set_ylabel("秒 (s)")
    axes[0].set_title("真实时间戳物理仿真：关键时间指标 (n=40，成功率均 97.5%)", fontsize=11, color=NAVY, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True); axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_axisbelow(True)

    scales = ["0.5", "1.0", "2.0", "4.0", "8.0"]
    sc_x = np.arange(len(scales))
    for m, nm, c, mk in [("L1_prealign", "L1 预对齐流式", BLUE, "o"),
                         ("L2_prefix_skill", "L2 前缀技能预执行", TEAL, "s"),
                         ("L3_token_commit", "L3 token 触发执行", NAVY, "^")]:
        vals = [sm["scale"][s][m]["t_total_mean_s"] for s in scales]
        axes[1].plot(sc_x, vals, f"-{mk}", color=c, lw=2.2, markersize=7, label=nm)
        for xi, v in zip(sc_x, vals):
            dy = 9 if m == "L1_prealign" else (-18 if m == "L3_token_commit" else 18)
            dx = 0
            if m == "L2_prefix_skill" and xi in (0, 1):
                dx = 0; dy = -18 if abs(v - sm["scale"][scales[xi]]["L3_token_commit"]["t_total_mean_s"]) < 0.01 else 9
                if m == "L2_prefix_skill" and xi == 1:
                    dy = 20
            axes[1].annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8.5, color=c, fontweight="bold")
    axes[1].set_xticks(sc_x); axes[1].set_xticklabels(["0.5×", "1×", "2×", "4×", "8×"])
    axes[1].set_xlabel("模型后段解码耗时放大倍数（模拟慢解码 / 云端大模型推理延迟）")
    axes[1].set_ylabel("任务总完成时间 (s)"); axes[1].set_ylim(4.3, 6.7)
    axes[1].set_title("解码延迟缩放：L1 很快饱和，L3 跟踪目标 token 到达时刻", fontsize=11, color=NAVY, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=9, frameon=True); axes[1].grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    save(fig, "fig_t3b_stream.png")


def fig_t3c():
    d = json.load(open(os.path.join(ROOT, "T3c_交接全局恢复", "data", "t3c_results.json"), encoding="utf-8"))
    p5 = json.load(open(os.path.join(P5ROOT, "P5_双臂栈残余失败修复", "data", "stack_fix_results.json"), encoding="utf-8"))
    recs = p5["raw_records"]
    conds = ["clean", "disturbed", "severe"]
    clab = ["干净条件", "常规干扰", "强干扰 severe"]
    cfg_srs = {}
    for cfg in ("H_prev", "H_fix"):
        cfg_srs[cfg] = [100.0 * np.mean([r["success"] for r in recs if r["config"] == cfg and r["condition"] == c]) for c in conds]
    cfg_srs["H_global"] = [d["summary"][c]["sr"] * 100 for c in conds]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(3); w = 0.25
    for i, (cfg, nm, c) in enumerate([("H_prev", "H_prev 原版闭环", GRAY), ("H_fix", "H_fix P5五项修复", BLUE), ("H_global", "H_global 全局恢复", TEAL)]):
        vals = cfg_srs[cfg]
        bars = axes[0].bar(x + (i - 1) * w, vals, w, color=c, label=nm)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=9, color=NAVY, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(clab, fontsize=11); axes[0].set_ylim(60, 112)
    axes[0].set_ylabel("任务成功率 (%)")
    axes[0].set_title("双臂多任务栈三档成功率（每档 50 任务，配对）", fontsize=11.5, color=NAVY, fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.8); axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_axisbelow(True)

    bars = axes[1].bar(["原版/修复前\n(handoff 掉落重抓失败)", "全局恢复后\n(跨臂接管+位置优先)"], [25.91, 0.44], 0.5, color=[RED, TEAL])
    for b, v in zip(bars, [25.91, 0.44]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f} cm", ha="center", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_ylim(0, 30); axes[1].set_ylabel("ht_47 落点误差 (cm)")
    axes[1].set_title("唯一残余失败任务 ht_47：目标误差 25.91cm → 0.44cm", fontsize=11.5, color=NAVY, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35); axes[1].set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_t3c_recovery.png")

    # recovery flow diagram
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 3.6); ax.axis("off")
    boxes = [
        (0.15, 2.0, 2.1, 1.25, "L 臂起抓成功\nL→R 交接失败", "#FDF2E9", ORANGE, False),
        (2.75, 2.0, 2.5, 1.25, "局部恢复预算内：\n标准交接重试 /\n重定位后重抓", "#F4F7FB", BLUE, False),
        (5.75, 2.0, 2.5, 1.25, "局部预算耗尽仍失败\n→ 触发图级全局恢复", "#FDEDEC", RED, True),
        (8.75, 2.0, 2.55, 1.25, "R 臂腕部双点夹逼定位\n(消除视差偏置\n定位精度 ~1mm)", "#F4F7FB", BLUE, False),
        (5.75, 0.2, 5.55, 1.25, "重写剩余执行子图为 R 直接抓放：\n位置优先 IK (w_rot=0.01) 下探篮内 4cm →\n夹爪校验 → 正常闭环放置（落点误差 0.44cm）", "#E8F6F2", TEAL, True),
        (0.15, 0.2, 5.1, 1.25, "不重置物理世界 / 不读物体真值\n仅用相机图像 + 本体感知\n未触发分支与 H_fix 路径完全一致", "#F4F7FB", GRAY, False),
    ]
    for (x, y, w, h, txt, fc, ec, bd) in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.8, color=NAVY,
                fontweight="bold" if bd else "normal", linespacing=1.35)
    arrows = [(2.27, 2.62, 2.73, 2.62), (5.27, 2.62, 5.73, 2.62), (8.27, 2.62, 8.73, 2.62),
              (10.0, 1.97, 9.3, 1.48)]
    for x0, y0, x1, y1 in arrows:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=NAVY, lw=1.6))
    save(fig, "fig_t3c_flow.png")


def fig_libero_and_t4b():
    d = json.load(open(os.path.join(ROOT, "T4_外部基准与多扰动", "p6_libero_plus_results.json"), encoding="utf-8"))
    sm = d["summary"]
    order = ["Base", "Background Textures", "Light Conditions", "Language Instructions",
             "Objects Layout", "CameraView_Controlled", "RobotInit_Controlled", "RandomBaseline"]
    labs = ["Base\n基准", "背景纹理\n(官方)", "光照条件\n(官方)", "语言指令\n(官方)", "物体布局\n(官方)",
            "相机视角\n(受控注入)", "初始关节\n(受控注入)", "随机动作\n(下限对照)"]
    srs = [sm[g]["sr"] * 100 for g in order]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3))
    colors = [NAVY, BLUE, BLUE, BLUE, BLUE, ORANGE, ORANGE, GRAY]
    bars = axes[0].bar(np.arange(len(order)), srs, 0.62, color=colors)
    for b, v in zip(bars, srs):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color=NAVY)
    axes[0].axhline(sm["Base"]["sr"] * 100, color=NAVY, linestyle="--", lw=1.2, alpha=0.6)
    axes[0].set_xticks(np.arange(len(order))); axes[0].set_xticklabels(labs, fontsize=8.8)
    axes[0].set_ylim(0, 98); axes[0].set_ylabel("状态 Oracle 任务成功率 (%)")
    axes[0].set_title("LIBERO-plus libero_object 官方/受控扰动 (每组 n=30，随机 n=20)", fontsize=10.8, color=NAVY, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35); axes[0].set_axisbelow(True)

    cv = sm["CameraView_Controlled"]
    vals = [cv["proj_err_nom_mm_mean"], cv["proj_err_cur_mm_mean"]]
    b2 = axes[1].bar(["沿用基准旧标定外参\n(视觉模型常见失效原因)", "使用当前真实相机外参\n(在线手眼重标定)"], vals, 0.48, color=[RED, TEAL])
    for b, v in zip(b2, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f} mm", ha="center", fontsize=12, fontweight="bold", color=NAVY)
    axes[1].set_ylim(0, 155); axes[1].set_ylabel("目标反投影定位误差均值 (mm)")
    axes[1].set_title(f"相机视角扰动（实测平移 {cv['cam_dev_mm_mean']:.1f}mm / 旋转 {cv['cam_rot_deg_mean']:.2f}°）的定位误差", fontsize=10.8, color=NAVY, fontweight="bold")
    axes[1].text(0.74, 0.46, f"同一批扰动场景下：\n• 状态 Oracle SR 仍为 {cv['sr']*100:.1f}%（不看图像）\n• 若视觉模型仍用旧外参，定位平均偏 {cv['proj_err_nom_mm_mean']:.0f}mm\n→ 状态评测掩盖视觉脆弱性", transform=axes[1].transAxes,
                 ha="center", fontsize=9.5, color=NAVY, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F7FB", edgecolor=BLUE))
    axes[1].grid(axis="y", linestyle="--", alpha=0.35); axes[1].set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_libero_plus.png")

    t4b = json.load(open(os.path.join(ROOT, "T4_外部基准与多扰动", "t4b_extreme_results.json"), encoding="utf-8"))
    s4 = t4b["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(2); w = 0.25
    rts = ["R_task_only", "R_highClear_nogate", "R_safe_harness"]
    rnames = ["纯任务路由", "仅高净空(无门控)", "安全门控分层路由"]
    for i, (rt, nm, c) in enumerate(zip(rts, rnames, [GRAY, BLUE, TEAL])):
        vs = [s4[lv][rt]["sr"] * 100 for lv in ("X1_lowmu_heavy", "X2_bias7cm")]
        bs = axes[0].bar(x + (i - 1) * w, vs, w, color=c, label=nm)
        for b, v in zip(bs, vs):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.5, color=NAVY)
        vs2 = [s4[lv][rt]["sev_cont"] * 100 for lv in ("X1_lowmu_heavy", "X2_bias7cm")]
        bs2 = axes[1].bar(x + (i - 1) * w, vs2, w, color=c, label=nm)
        for b, v in zip(bs2, vs2):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.5, color=NAVY)
    for ax, ttl in zip(axes, ["极限物理扰动任务成功率 (%)", "极限物理扰动连续严重碰撞率 (%)"]):
        ax.set_xticks(x); ax.set_xticklabels(["X1 低摩擦+高负载\n(μ 0.3–0.5, 质量 1.4–2×)", "X2 6–8cm 大相机标定偏差\n(叠加杂物与遮挡)"], fontsize=10)
        ax.set_ylim(0, 115); ax.set_title(ttl, fontsize=11.5, color=NAVY, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35); ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig_t4b_extreme.png")


def fig_n2():
    d = json.load(open(os.path.join(ROOT, "N2_故障注入与分层自愈", "n2_fault_results.json"), encoding="utf-8"))
    sm = d["summary"]; mcn = d["mcnemar"]
    faults = ["no_fault", "topcam_blackout", "wrist_blackout", "basket_shift", "block_slip"]
    flabs = ["无故障\n对照", "顶视相机\n断流 1.3s", "腕部相机\n断流 1.55s", "篮子中途\n被推移~20cm", "块夹持\n滑脱落地"]
    sts = ["OpenLoop", "StockClosedLoop", "FaultTolerantStack"]
    cols = [GRAY, ORANGE, TEAL]

    fig, ax = plt.subplots(figsize=(11.0, 4.5))
    x = np.arange(len(faults)); w = 0.25
    for i, (st, nm, c) in enumerate(zip(sts, ["开环单次感知 (OpenLoop)", "普通视觉伺服无故障处理 (Stock)", "分层故障自愈栈 (FaultTolerant)"], cols)):
        vals = [sm[f][st]["sr"] * 100 for f in faults]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=c, label=nm)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8.5, color=NAVY)
    for i, f in enumerate(faults):
        p = mcn[f"{f}|FT_vs_Stock"]["p"]
        star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
        ax.text(i + w, sm[f]["FaultTolerantStack"]["sr"] * 100 + 8, star, ha="center", fontsize=10, color=RED if star != "n.s." else GRAY, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(flabs, fontsize=10.5)
    ax.set_ylim(0, 118); ax.set_ylabel("任务成功率 (%)")
    ax.set_title("运行时传感器/执行故障注入下的任务恢复表现（每组 n=30 配对种子；星号为容错栈 vs Stock 的 McNemar 显著性）", fontsize=11.5, color=NAVY, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3, frameon=False, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_n2_fault.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.0, 5.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=11, fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + h - 0.52, "\n".join(lines), ha="center", va="top", fontsize=9.2, color="#222B38", linespacing=1.35)

    ax.text(6.5, 5.05, "本轮验证后收敛的 R2S2R 分层自进化闭环架构（全部组件均已在仿真中实测）", ha="center", va="center",
            fontsize=13, fontweight="bold", color=NAVY)

    # top row: perception -> language planner -> grammar decode -> router -> execution
    box(0.2, 3.35, 2.3, 1.45, "场景与感知层", ["视频/图像 → V3 视觉表征", "顶视遮挡可信度门控", "腕部双点夹逼定位"], "#F4F7FB", BLUE)
    box(2.85, 3.35, 2.5, 1.45, "语言规划层 (紧凑 DSL)", ["38 符号词表 (压缩 2.46×)", "文法约束: 语法 100%", "语义 99.5% (余数值误差)"] , "#F4F7FB", BLUE)
    box(5.7, 3.35, 2.6, 1.45, "token 触发分层路由", ["对象 token 到即发 A+B", "目标 token 到即发搬运 C", "力门控硬刹车阈值"], "#E8F6F2", TEAL)
    box(8.65, 3.35, 4.1, 1.45, "技能执行与分层恢复", ["局部重试 → 跨臂接管全局恢复 (三档 100%)", "传感器健康门控 → 安全悬停等待 → 重定位", "传感器/滑脱故障下成功率 73%–100%"], "#E8F6F2", TEAL)

    # bottom row: real2sim, eval, co-evolution
    box(0.2, 0.6, 3.6, 1.6, "Real2Sim 场景构建与扩充", ["用户扫描家居环境 → 仿真重建", "高净空搬运 + 失败定向场景采样 (N1 E 组)"], "#FDF6EC", ORANGE)
    box(4.3, 0.6, 4.1, 1.6, "持续评测与基准自进化", ["LIBERO-plus 官方+受控扰动", "物理扰动 L0–L4 + 极限 μ/m", "标定偏差与传感器故障注入"], "#FDF6EC", ORANGE)
    box(8.9, 0.6, 3.85, 1.6, "模型后训练与云端大模型蒸馏", ["失败轨迹分析 → 定向教师演示/RL", "VLA/VLM/WAM 分层结合 (下一轮)"] , "#FDF6EC", ORANGE)

    arr = [(2.52, 4.05, 2.82, 4.05), (5.37, 4.05, 5.67, 4.05), (8.32, 4.05, 8.62, 4.05),
           (6.5, 3.32, 6.5, 2.25), (2.0, 2.23, 3.6, 3.3), (9.0, 2.23, 8.0, 3.3)]
    for x0, y0, x1, y1 in arr:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15, color=NAVY, lw=1.7))
    ax.add_patch(FancyArrowPatch((11.5, 3.32), (11.5, 2.25), arrowstyle="-|>", mutation_scale=15, color=ORANGE, lw=1.6, linestyle="--"))
    ax.text(11.62, 2.8, "真机/仿真反馈", fontsize=8.5, color=ORANGE)
    save(fig, "fig_architecture_p6.png")


if __name__ == "__main__":
    fig_t2(); fig_t3a(); fig_t3b(); fig_t3c(); fig_libero_and_t4b(); fig_n2(); fig_architecture()
    print("ALL NON-N1 FIGS DONE")
