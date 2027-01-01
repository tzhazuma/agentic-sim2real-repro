import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
EX = ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")


def loadj(fn):
    p = os.path.join(RDIR, fn)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def make_backbone_fig():
    bb = [
        ("Llama-8B", "rsi_sft0_results.json", "rsi_round1_results.json"),
        ("Qwen-4B", "qwen35_4b_sft0_results.json", "qwen35_4b_round1_results.json"),
        ("Qwen-9B", "qwen35_9b_sft0_results.json", "qwen35_9b_round1_results.json"),
        ("G4-E4B", "gemma4_e4b_sft0_results.json", "gemma4_e4b_round1_results.json"),
        ("G4-12B", "gemma4_12b_sft0_results.json", "gemma4_12b_round1_results.json"),
    ]
    rows = []
    for name, fs0, fr1 in bb:
        s0 = loadj(fs0)
        r1 = loadj(fr1)
        entry = dict(name=name)
        if s0 and s0.get("results") and all(s in s0["results"] for s in EX):
            entry["SFT0"] = [s0["results"][s]["semantic"] * 100 for s in EX]
        if r1 and r1.get("arms"):
            for an, ad in r1["arms"].items():
                ev = ad.get("eval", {})
                if all(s in ev for s in EX):
                    entry[an] = [ev[s]["semantic"] * 100 for s in EX]
        if len(entry) > 1:
            rows.append(entry)
    if not rows:
        return None
    # plot SFT0 and CorrSFT and CPD-DPO+NLL for each backbone grouped cleanly
    stages = [("SFT0", "SFT0 基线", "#666666"), ("CorrSFT", "R1 纠错 SFT", "#d62728"), ("CPD-DPO", "R1 纯 DPO", "#9467bd"), ("CPD-DPO+NLL", "R1 DPO+NLL", "#ff7f0e")]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=160, sharey=True)
    x = np.arange(len(rows))
    w = 0.8 / len(stages)
    for ei in range(3):
        ax = axes[ei]
        for si, (sk, sl, col) in enumerate(stages):
            pos, vals = [], []
            for ri, r in enumerate(rows):
                if sk in r:
                    pos.append(ri - 0.4 + w * (si + 0.5))
                    vals.append(r[sk][ei])
            bars = ax.bar(pos, vals, width=w * 0.92, color=col, label=sl if ei == 0 else None, alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([r["name"] for r in rows], fontsize=9)
        ax.set_title(["Exam A 新组合", "Exam B 未见句式", "Exam C 新技能新句式"][ei], fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    global_ymax = max([v for r in rows for sk, arr in r.items() if isinstance(arr, list) for v in arr] + [80]) * 1.15
    axes[0].set_ylim(0, global_ymax)
    axes[0].set_ylabel("干净重载语义正确率 (%)")
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("多模型基座横向对比：同一套原子整数规划与第 1 轮进化协议", fontsize=12.5, y=1.03)
    fig.tight_layout()
    p = os.path.join(RDIR, "fig_multibackbone_rsi.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    print(make_backbone_fig())
