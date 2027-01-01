import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
j = json.load(open(os.path.join(R, "adapter_soup_results.json"), encoding="utf-8"))
if len(j.get("soups", {})) < 6:
    raise SystemExit("incomplete soups")

short = [
    ("REF", "SFT0"),
    ("SFT0-CorrSFT 50/50", "汤1"),
    ("SFT0-CorrSFT 70/30", "汤2"),
    ("MP-CorrSFT 50/50", "汤3"),
    ("SFT0-MP-CorrSFT 40/30/30", "汤4"),
    ("MP-AnchorCPD 50/50", "汤5"),
    ("SFT0-R3Mix 50/50", "汤6"),
]
exams = [("ExamA_CompNew", "Exam A 核心组合"), ("ExamB_NewTpl", "Exam B 未见句式"), ("ExamC_NewSkillTpl", "Exam C 新技能")]

fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.45), dpi=180)
x = np.arange(len(short))
w = 0.36
for ei, (ek, title) in enumerate(exams):
    ax = axes[ei]
    alone = []
    rule = []
    for key, _ in short:
        if key == "REF":
            r0 = j["reference_sft0"][ek]["semantic"] * 100
            alone.append(r0); rule.append(np.nan)
        else:
            sd = j["soups"][key]
            alone.append(sd["eval"][ek]["semantic"] * 100)
            rule.append(sd["with_rule"][ek]["semantic"] * 100)
    b1 = ax.bar(x - w / 2, alone, width=w, color="#64748B", label="模型汤/基线 纯模型")
    b2 = ax.bar(x + w / 2, rule, width=w, color="#2563EB", label="模型汤 + 同一规则契约")
    for b in list(b1) + list(b2):
        v = b.get_height()
        if not np.isnan(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    if ei == 2:
        for yv, lbl in [(81.0, "单权重 CorrSFT+契约 C=81%"), (39.0, "MP+契约 C=39%")]:
            ax.axhline(yv, color="#059669", linestyle="--", linewidth=1.4)
            ax.text(len(short) - 0.45, yv + 1.8, lbl, ha="right", fontsize=8.5, color="#065F46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in short], fontsize=8.3)
    ax.set_ylim(0, 116)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    if ei == 0:
        ax.set_ylabel("语义通过率 (%)")
fig.suptitle("参数空间模型汤（精确 ΔW 合并）全部坍缩新技能，单权重+契约组合全面占优", fontsize=12.5, fontweight="bold", y=1.10)
handles, labels_leg = axes[1].get_legend_handles_labels()
fig.legend(handles, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=10)
fig.text(0.5, -0.02, "汤1: SFT0+CorrSFT(50/50)   汤2: SFT0+CorrSFT(70/30)   汤3: MP+CorrSFT(50/50)   汤4: SFT0+MP+CorrSFT(40/30/30)   汤5: MP+AnchorCPD(50/50)   汤6: SFT0+R3Mix(50/50)", ha="center", fontsize=8.8)
plt.tight_layout(rect=[0, 0.02, 1, 0.96])
out = os.path.join(R, "fig_adapter_soup.png")
plt.savefig(out, bbox_inches="tight")
plt.close()
print("saved", out)
