import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
j = json.load(open(os.path.join(R, "backbone_rule_transfer.json"), encoding="utf-8"))
M = j["models"]

combos = [("SFT0", "alone", "SFT0 纯模型", "#CBD5E1"),
          ("SFT0", "with_rule", "SFT0 + 同一规则契约", "#64748B"),
          ("CorrSFT", "alone", "CorrSFT 纯模型", "#93C5FD"),
          ("CorrSFT", "with_rule", "CorrSFT + 同一规则契约", "#1D4ED8")]
mkeys = [k for k in ("Llama-3.1-8B", "Qwen3.5-4B", "Qwen3.5-9B", "Gemma-4-E4B", "Gemma-4-12B") if k in M]
exams = [("ExamA_CompNew", "Exam A：新组合（n=300）"), ("ExamB_NewTpl", "Exam B：未见同义句式（n=300）"), ("ExamC_NewSkillTpl", "Exam C：新技能（n=200）")]

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.35), dpi=180)
x = np.arange(len(mkeys))
w = 0.2
for ei, (ek, etitle) in enumerate(exams):
    ax = axes[ei]
    for ci, (st, kind, lbl, col) in enumerate(combos):
        vals = []
        for mk in mkeys:
            d = M[mk].get(st, {}).get(ek)
            vals.append(d[kind] * 100 if d else np.nan)
        pos = x + (ci - 1.5) * w
        ax.bar(pos, vals, width=w * 0.94, color=col, edgecolor="white", linewidth=0.6, label=lbl)
        if ci in (1, 3):
            for p, v in zip(pos, vals):
                if not np.isnan(v):
                    ax.text(p, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A")
    ax.set_title(etitle, fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    short_map = {"Llama-3.1-8B": "Llama-8B", "Qwen3.5-4B": "Qwen-4B", "Qwen3.5-9B": "Qwen-9B", "Gemma-4-E4B": "G-E4B", "Gemma-4-12B": "G-12B"}
    ax.set_xticklabels([short_map.get(m, m) for m in mkeys], fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", alpha=0.25)
    if ei == 0:
        ax.set_ylabel("语义通过率 (%)")
handles_r, labels_r = axes[1].get_legend_handles_labels()
fig.legend(handles_r, labels_r, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("跨模型家族零重搜契约迁移：同一 Llama 进化规则契约直接后处理各基座保存预测", fontsize=13, fontweight="bold", y=1.10)
plt.tight_layout(rect=[0, 0, 1, 0.97])
outp = os.path.join(R, "fig_backbone_rule_transfer.png")
plt.savefig(outp, bbox_inches="tight")
plt.close()
print("saved", outp)
