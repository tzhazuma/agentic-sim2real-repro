# -*- coding: utf-8 -*-
"""Generate publication-quality Chinese figures for the RSI & latency/Pareto section."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
EXAMS = ["ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl"]
EXAM_LBL = ["Exam A\n新组合指令", "Exam B\n未见同义句式", "Exam C\n新技能新句式"]


def loadj(name):
    p = os.path.join(RDIR, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def fig_r1_overview():
    s0 = loadj("rsi_sft0_results.json")
    r1 = loadj("rsi_round1_results.json")
    r2 = loadj("rsi_round2_sp_results.json")
    if not s0 or not r1:
        return None
    series = [("SFT0 初始基线", [s0["results"][s]["semantic"] * 100 for s in EXAMS], "#7f7f7f")]
    for an, col in [("CorrSFT", "#d62728"), ("CPD-DPO", "#9467bd"), ("CPD-DPO+NLL", "#ff7f0e")]:
        if an in r1["arms"]:
            series.append((f"R1 {an}", [r1["arms"][an]["eval"][s]["semantic"] * 100 for s in EXAMS], col))
    if r2 and "arms" in r2:
        for an, col in [("CorrSFT-ReplayBal", "#1f77b4"), ("Anchor-CPD", "#17becf"), ("GRPO-Hybrid", "#2ca02c")]:
            if an in r2["arms"]:
                series.append((f"R2 {an}", [r2["arms"][an]["eval"][s]["semantic"] * 100 for s in EXAMS], col))
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    x = np.arange(len(EXAMS))
    w = 0.8 / len(series)
    for i, (lbl, vals, col) in enumerate(series):
        pos = x - 0.4 + w * (i + 0.5)
        bars = ax.bar(pos, vals, width=w * 0.94, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90 if len(series) > 5 else 0)
    ax.set_xticks(x); ax.set_xticklabels(EXAM_LBL, fontsize=11)
    ax.set_ylabel("纯模型语义正确率 (%)  (干净重载, 文法约束解码)")
    ax.set_ylim(0, max(105, max(max(s[1]) for s in series) + 8))
    ax.set_title("原子整数规划 DSL 上的权重级自进化：新技能获得与旧技能遗忘的张力", fontsize=12.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    fig.tight_layout()
    p = os.path.join(RDIR, "fig_rsi_weight_evolution.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_latency_and_pareto():
    r = loadj("latency_pi0_128_results.json")
    if not r:
        return None
    d = r["summary"]["pi0"]
    xs = ["L0.00", "L0.24", "L0.48", "L0.80", "L1.20"]
    xl = ["0s", "0.24s", "0.48s", "0.80s", "1.20s"]
    arms = [("F_freeze", "实时冻结等待", "#d62728", "--"), ("F_continue", "纯速度延续", "#ff7f0e", "--"),
            ("C_stale_chunk", "异步动作块-旧观测", "#1f77b4", "-."), ("C_foresight_chunk", "动作块+数字孪生前推", "#2ca02c", "-")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    for key, lbl, col, ls in arms:
        sr = [d[x][key]["sr"] * 100 for x in xs]
        tr = [d[x][key]["trigger_rate"] * 100 for x in xs]
        at = [d[x][key]["mean_at"] for x in xs]
        lw = 2.6 if "foresight" in key else 1.8
        axes[0].plot(xl, sr, marker="o", color=col, ls=ls, lw=lw, label=lbl, markersize=5)
        axes[1].plot(xl, tr, marker="s", color=col, ls=ls, lw=lw, label=lbl, markersize=5)
        axes[2].plot(xl, at, marker="^", color=col, ls=ls, lw=lw, label=lbl, markersize=5)
    axes[0].set_title("(a) 成功率 SR vs 推理延迟"); axes[0].set_ylabel("成功率 SR (%)"); axes[0].set_ylim(-3, 75)
    axes[1].set_title("(b) 力安全壳触发率 (阈值 19N)"); axes[1].set_ylabel("发生碰撞退避的回合 (%)"); axes[1].set_ylim(-3, 60)
    axes[2].set_title("(c) AT 时效得分 (完成越快越高)"); axes[2].set_ylabel("平均 AT"); axes[2].set_ylim(-0.02, 0.42)
    for a in axes:
        a.grid(alpha=0.3); a.set_xlabel("策略推理延迟")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("PI0 策略在 LAGEN 式不暂停实时评测下的延迟响应 (n=128 独立配对场景)", fontsize=12.5, y=1.03)
    fig.tight_layout()
    p = os.path.join(RDIR, "fig_latency_128_clean.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_stress_fric():
    r = loadj("stress_pareto_results.json")
    if not r:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    lat = ["L0.24", "L0.48", "L0.80"]
    lbl = ["0.24s", "0.48s", "0.80s"]
    for ax, fn, title in [(axes[0], "Fric1.0", "(a) 摩擦参数与孪生一致 (无失配)"),
                          (axes[1], "Fric0.55", "(b) 真实摩擦失配 (环境摩擦降至 0.55×)")]:
        arms = [("C_stale_chunk", "异步旧观测(无前推)", "#1f77b4"),
                ("C_foresight_twin", "孪生前推-摩擦未标定", "#ff7f0e"),
                ("C_foresight_oracle", "孪生前推-摩擦已标定", "#2ca02c")]
        x = np.arange(len(lat))
        w = 0.25
        for i, (k, l, c) in enumerate(arms):
            vals = [r["summary"][fn][ln][k]["sr"] * 100 for ln in lat]
            ax.bar(x + (i - 1) * w, vals, width=w, color=c, label=l)
            for xi, v in zip(x, vals):
                ax.text(xi + (i - 1) * w, v + 1.2, f"{v:.0f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(lbl); ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=11); ax.set_ylabel("成功率 SR (%)"); ax.set_xlabel("推理延迟")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right" if fn == "Fric0.55" else "upper left")
    fig.suptitle("R2S2R 物理参数标定对孪生前推抗延迟的影响 (n=64 配对场景/格)", fontsize=12)
    fig.tight_layout()
    p = os.path.join(RDIR, "fig_stress_fric_clean.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_moe_norm():
    m1 = loadj("moe_qwen4_bench.json")
    norm = loadj("moe_qwen4_norm_rescore.json")
    if not m1 or not norm:
        return None
    # combine modes with speed data
    modes_all = {}
    for src in (m1, loadj("moe_qwen4_bench_part2.json")):
        if src and src.get("modes"):
            for k, v in src["modes"].items():
                if v.get("ready") and v.get("speed"):
                    modes_all[k] = v
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    if modes_all:
        names = list(modes_all.keys())
        lbl_map = {"cmoe_expertsCPU_KVgpu": "全部专家在CPU\nKV在GPU",
                   "partMoE36of40layersCPU_KVgpu": "36/40层专家在CPU\nKV在GPU",
                   "cmoe_expertsCPU_KVcpu": "全部专家+KV在CPU\n(权重与KV双卸载)"}
        xl = [lbl_map.get(n, n) for n in names]
        tg = [modes_all[n]["speed"]["long_prompt"]["decode_tok_s"] for n in names]
        vm = [modes_all[n].get("gpu_vram_delta_MiB", 0) / 1024.0 for n in names]
        x = np.arange(len(names))
        b1 = axes[0].bar(x, tg, width=0.5, color="#2E6FC9", alpha=0.88)
        for b, v in zip(b1, tg):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
        axes[0].set_xticks(x); axes[0].set_xticklabels(xl, fontsize=8.5)
        axes[0].set_ylabel("解码吞吐 (tok/s)"); axes[0].set_title("(a) Qwen4-35B-A3B 卸载推理速度")
        axes[0].set_ylim(0, max(tg) * 1.28)
        ax2 = axes[0].twinx()
        ax2.plot(x, vm, color="#d62728", marker="o", lw=2, label="GPU 显存增量", zorder=6)
        for xi, v in zip(x, vm):
            ax2.text(xi, v + 0.2, f"{v:.1f}GB", color="#d62728", fontsize=8.5, ha="center",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=7)
        ax2.set_zorder(axes[0].get_zorder() + 1)
        axes[0].patch.set_visible(False)
        ax2.set_ylabel("显存增量 (GB)", color="#d62728"); ax2.set_ylim(0, max(vm) + 3)
    # right: normalization ablation on mode 1
    k0 = "cmoe_expertsCPU_KVgpu"
    if k0 in norm:
        s = norm[k0]
        ax = axes[1]
        vals = [s["raw_sem_acc"] * 100, s["norm_sem_acc"] * 100]
        bars = ax.bar(["未经格式规范化\n直接交严格解析器", "经 3 行规则规范化引擎\n(切分语句/统一逗号)"], vals,
                      width=0.5, color=["#d62728", "#2ca02c"], alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold")
        ax.set_ylim(0, 110); ax.set_ylabel("纠错后计划语义正确率 (%)")
        ax.set_title("(b) 规则引擎解码规范化对云端纠错的作用\n(模型全程未见标准答案 GT)", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = os.path.join(RDIR, "fig_moe_offload_norm.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    for fn in (fig_r1_overview, fig_latency_and_pareto, fig_stress_fric, fig_moe_norm):
        try:
            out = fn()
            print(fn.__name__, "->", out)
        except Exception as e:
            import traceback; traceback.print_exc()
