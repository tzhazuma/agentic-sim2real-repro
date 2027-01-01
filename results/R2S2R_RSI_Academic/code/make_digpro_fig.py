import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
p = os.path.join(R, "digpro_results.json")
if not os.path.exists(p):
    raise SystemExit("no digpro_results.json yet")
j = json.load(open(p, encoding="utf-8"))
A = j.get("arms", {})
keys = [k for k in ("Seq-LoRA-FT", "Seq-DiGPro", "Seq-Replay25") if k in A and all(s in A[k]["eval"] for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl"))]
if len(keys) < 3:
    raise SystemExit(f"incomplete arms: {keys}")

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=180)
colors = ["#64748B", "#2563EB", "#10B981"]
x = np.arange(len(keys))
exs = [("ExamA_CompNew", "Exam A 核心组合"), ("ExamB_NewTpl", "Exam B 核心未见句式"), ("ExamC_NewSkillTpl", "Exam C 新技能保留")]
for ei, (ek, title) in enumerate(exs):
    ax = axes[ei]
    alone = [A[k]["eval"][ek]["semantic"] * 100 for k in keys]
    rule = []
    for k in keys:
        rp = j.get("rule_posthoc", {}).get(k, {}).get(ek, {})
        rule.append(rp.get("semantic", np.nan) * 100)
    w = 0.32
    b1 = ax.bar(x - w / 2, alone, width=w, color=colors, alpha=0.55, label="纯模型输出")
    b2 = ax.bar(x + w / 2, rule, width=w, color=colors, alpha=0.98, label="叠加同一规则契约")
    for b in list(b1) + list(b2):
        v = b.get_height()
        if not np.isnan(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["LoRA-FT\n(无回放无投影)", "DiGPro\n(纯梯度投影)", "Replay25\n(25%新技能回放)"], fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(title, fontsize=12, fontweight="bold")
    if ei == 0:
        ax.set_ylabel("语义通过率 (%)")
        ax.legend(loc="upper left", fontsize=9)
fig.suptitle("顺序持续学习（新技能→核心复习）下梯度空间去集中化与规则契约的对照（同一 4bit SFT0 起点）", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(R, "fig_digpro_results.png")
plt.savefig(out, bbox_inches="tight")
plt.close()
print("saved", out)
