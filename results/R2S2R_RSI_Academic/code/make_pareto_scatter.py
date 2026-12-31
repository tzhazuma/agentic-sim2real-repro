import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
EX = ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")


def loadj(fn):
    p = os.path.join(RDIR, fn)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def make_scatter():
    pts_base = []
    # from bf16 main line: use bf16 for main line points and label 4bit clearly, OR plot bf16 weight-only series (Exam A/B/C) and 4bit cross series separately
    s0 = loadj("rsi_sft0_results.json")
    r1 = loadj("rsi_round1_results.json")
    r2 = loadj("rsi_round2_sp_results.json")
    r3 = loadj("rsi_round3_results.json")
    mp = loadj("minimal_pair_sft_results.json")

    # Panel A: pure weight-only checkpoints across R1/R2/R3/MP (use consistent precision group: note 4bit ones with *)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=160)
    ax = axes[0]
    w_only = []
    if s0:
        e = s0["results"]; w_only.append(("SFT0 初始", (e[EX[0]]["semantic"] + e[EX[1]]["semantic"])/2*100, e[EX[2]]["semantic"]*100, "#444444", "o"))
    for src, pfx in [(r1, "R1 "), (r2, "R2 "), (r3, "R3 ")]:
        if src:
            for an, ad in src.get("arms", {}).items():
                ev = ad.get("eval", {})
                if all(s in ev for s in EX):
                    col = "#d62728" if "CorrSFT" in an or "Mix" in an else ("#1f77b4" if "CPD" in an else "#9467bd")
                    w_only.append((f"{pfx}{an}", (ev[EX[0]]["semantic"] + ev[EX[1]]["semantic"])/2*100, ev[EX[2]]["semantic"]*100, col, "o"))

    for lbl, x, y, col, mk in w_only:
        ax.scatter(x, y, c=col, s=85, marker=mk, alpha=0.9, edgecolors="k", linewidths=0.5, zorder=4)
        short = lbl.replace("CorrSFT-ReplayBal", "回放SFT").replace("Iter-AnchorCPD", "ItAnchor").replace("Iter-CorrSFT-Mix", "ItMix").replace("Weakness-GRPO", "弱项GRPO").replace("CPD-DPO+NLL", "DPO+NLL").replace("CPD-DPO", "纯DPO").replace("CorrSFT", "纠错SFT").replace("Anchor-CPD", "锚定CPD").replace("GRPO-Hybrid", "GRPO混合").replace("Distill-", "")
        dy_off = 8 if lbl != "R2 GRPO-Hybrid" else -14
        if lbl == "SFT0 初始": dy_off = 8
        ax.annotate(short, (x, y), xytext=(5, dy_off), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 70); ax.set_ylim(-10, 88)
    ax.set_xlabel("核心能力与句式泛化均分 (A+B)/2 (%)  → 越右越稳")
    ax.set_ylabel("新技能语义通过率 Exam C (%)  ↑ 越上学新越强")
    ax.set_title("(a) 纯权重检查点演化轨迹（全部 bf16 口径）", fontsize=11.5)
    ax.grid(alpha=0.3)

    # Panel B: 4bit weight vs +H_rule arrows
    ax = axes[1]
    combos = {}
    for fn in ("cross_wxh_results.json", "cross_wxh_r2_results.json", "cross_wxh_r3_results.json"):
        j = loadj(fn)
        if j:
            combos.update(j.get("combos") or {})
    pairs = [
        ("W_sft0", "SFT0 初始", "#7f7f7f"),
        ("W_r1_corrSFT", "R1 纠错SFT", "#d62728"),
        ("W_r2_anchor_cpd", "R2 锚定CPD", "#1f77b4"),
        ("W_r2_replaybal", "R2 回放SFT", "#ff7f0e"),
        ("W_r1_dpo_nll", "R1 DPO+NLL", "#9467bd"),
    ]
    if pmp := loadj("mp_plus_rule_eval.json"):
        # MP pair from minimal_pair JSON (alone is 4bit pure) and mp_plus_rule
        mpr_alone = mp["eval"] if mp else None
        d0 = mpr_alone
        x0 = (d0[EX[0]]["semantic"] + d0[EX[1]]["semantic"]) / 2 * 100
        y0 = d0[EX[2]]["semantic"] * 100
        d1 = pmp["with_rule"]
        x1 = (d1[EX[0]]["semantic"] + d1[EX[1]]["semantic"]) / 2 * 100
        y1 = d1[EX[2]]["semantic"] * 100
        ax.scatter(x0, y0, c="#2ca02c", s=85, marker="o", edgecolors="k", zorder=5)
        ax.scatter(x1, y1, c="#2ca02c", s=200, marker="*", edgecolors="k", zorder=6)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2ca02c"))
        ax.annotate("最小对比对+契约", (x1, y1), xytext=(-8, 6), textcoords="offset points", fontsize=8, color="#2ca02c", fontweight="bold", ha="right")

    for wk, wn, col in pairs:
        kb, kr = f"{wk}__H_base", f"{wk}__H_rule_only"
        if kb in combos and kr in combos:
            b = combos[kb]; r = combos[kr]
            x0 = (b[EX[0]]["semantic"] + b[EX[1]]["semantic"]) / 2 * 100
            y0 = b[EX[2]]["semantic"] * 100
            x1 = (r[EX[0]]["semantic"] + r[EX[1]]["semantic"]) / 2 * 100
            y1 = r[EX[2]]["semantic"] * 100
            ax.scatter(x0, y0, c=col, s=80, marker="o", alpha=0.85, zorder=4)
            ax.scatter(x1, y1, c=col, s=190, marker="*", edgecolors="k", zorder=5)
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.8, color=col, alpha=0.8))
            if x1 >= 82 or "dpo_nll" in wk:
                ax.annotate(wn + "+契约", (x1, y1), xytext=(-8, -17 if "dpo_nll" in wk else (7 if "corrSFT" not in wk else 10)), textcoords="offset points", fontsize=8, color=col, fontweight="bold", ha="right")
            else:
                ax.annotate(wn + "+契约", (x1, y1), xytext=(6, 8), textcoords="offset points", fontsize=8, color=col, fontweight="bold")
            ax.text(x0, y0 - 5.5, wn, fontsize=7.5, color=col, ha="center")
    ax.set_xlim(22, 100); ax.set_ylim(-8, 95)
    ax.set_xlabel("核心能力与句式泛化均分 (A+B)/2 (%)  → 越右越稳")
    ax.set_ylabel("新技能语义通过率 Exam C (%)  ↑ 越上学新越强")
    ax.set_title("(b) 同一规则契约加持各权重后的位移（圆→星为规则契约提升）", fontsize=11.5)
    ax.grid(alpha=0.3)

    fig.suptitle("权重级进化与 Harness 契约进化的分工：纯权重在新旧维度间拉锯，规则契约普遍外推性能", fontsize=12.5, y=1.02)
    fig.tight_layout()
    p = os.path.join(RDIR, "fig_rsi_pareto_tradeoff.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    print(make_scatter())
