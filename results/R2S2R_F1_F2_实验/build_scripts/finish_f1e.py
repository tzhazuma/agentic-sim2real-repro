# -*- coding: utf-8 -*-
import json, os
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
p = os.path.join(M, "f1e", "f1e_results.json")
rec = json.load(open(p, encoding="utf-8"))
g3 = rec["generations"][-1]
mcn = {}
for setname in ["1.0", "1.4", "1.8", "2.2", "2.6", "PhysHard"]:
    n = len(g3["E"]["raw_bool"]["0"][setname])
    b = sum(1 for sd in ("0", "1") for i in range(n) if g3["E"]["raw_bool"][sd][setname][i] and not g3["U"]["raw_bool"][sd][setname][i])
    c = sum(1 for sd in ("0", "1") for i in range(n) if (not g3["E"]["raw_bool"][sd][setname][i]) and g3["U"]["raw_bool"][sd][setname][i])
    mcn[setname] = dict(a_only_E_win=int(b), b_only_U_win=int(c), p=float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c > 0 else 1.0, n_pairs_pooled=2 * n)
rec["mcnemar_gen3_E_vs_U"] = mcn
rec["mcnemar_note"] = "原脚本落盘后因 raw_bool 整数种子键被按字符串读取在末尾抛 KeyError；本字段由本地从已保存 raw_bool 按相同 scipy 双侧精确二项检验补算，所有训练与评测数据未做任何改动。"
json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("mcnemar gen3 E vs U:")
for k, v in mcn.items():
    print(" ", k, v)
print("total collect E:", [g["E_collect"] for g in rec["generations"]])
print("total collect U:", [g["U_collect"] for g in rec["generations"]])

# chart
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
gens = [0, 1, 2, 3]
glabels = ["PI0\n(扩充前)", "第1代\n(s≤1.6)", "第2代\n(s≤2.1)", "第3代\n(s≤2.6)"]
pi0_lad = np.mean([rec["pi0_summary"][str(k)] for k in rec["levels"]]) if False else float(np.mean([rec["pi0_summary"][str(k)] for k in rec["levels"]]))
pi0_hard = rec["pi0_summary"]["PhysHard"]
e_lad = [100 * pi0_lad] + [100 * g["E"]["ladder_mean"] for g in rec["generations"]]
u_lad = [100 * pi0_lad] + [100 * g["U"]["ladder_mean"] for g in rec["generations"]]
e_h = [100 * pi0_hard] + [100 * g["E"]["phys_hard_sr"] for g in rec["generations"]]
u_h = [100 * pi0_hard] + [100 * g["U"]["phys_hard_sr"] for g in rec["generations"]]

axes[0].plot(gens, e_lad, "-o", color="#2aa876", lw=2.2, label="E 临界学习区采样")
axes[0].plot(gens, u_lad, "--s", color="#5b8ff9", lw=2.2, label="U 均匀采样(同预算)")
axes[0].set_xticks(gens); axes[0].set_xticklabels(glabels, fontsize=8.5)
axes[0].set_ylim(25, 39); axes[0].set_ylabel("梯级 1.0–2.6 平均成功率 (%)")
axes[0].set_title("梯级测试平均 SR（2 训练种子均值）", fontsize=11)
for x_, y_ in zip(gens, e_lad):
    axes[0].text(x_, y_ + 0.45, f"{y_:.2f}", ha="center", fontsize=8, color="#1d7a52")
for x_, y_ in zip(gens, u_lad):
    axes[0].text(x_, y_ - 1.05, f"{y_:.2f}", ha="center", fontsize=8, color="#3b73d6")
axes[0].legend(fontsize=8.5, loc="lower right"); axes[0].grid(alpha=0.25)

axes[1].plot(gens, e_h, "-o", color="#2aa876", lw=2.2, label="E 临界学习区")
axes[1].plot(gens, u_h, "--s", color="#5b8ff9", lw=2.2, label="U 均匀")
axes[1].set_xticks(gens); axes[1].set_xticklabels(glabels, fontsize=8.5)
axes[1].set_ylim(15, 30); axes[1].set_ylabel("PhysHard 成功率 (%)")
axes[1].set_title("新物理扰动难档 PhysHard SR", fontsize=11)
axes[1].legend(fontsize=8.5, loc="upper left"); axes[1].grid(alpha=0.25)

x = np.arange(6); w = 0.35
lvals = ["1.0", "1.4", "1.8", "2.2", "2.6", "PhysHard"]
pi0_v = [100 * rec["pi0_summary"][k] for k in lvals]
u3_v = [100 * g3["U"]["runs"][0]["per_level"].get(k, g3["U"]["runs"][0]["phys_hard_sr"] if k=="PhysHard" else 0) for k in lvals]
# use mean over 2 seeds of gen3 U
u3_v = [100 * float(np.mean([r["per_level"][k] for r in g3["U"]["runs"]])) if k != "PhysHard" else 100 * g3["U"]["phys_hard_sr"] for k in lvals]
axes[2].bar(x - w/2, pi0_v, w, label="PI0 初始", color="#b0b8c4")
axes[2].bar(x + w/2, u3_v, w, label="第3代 U（均匀扩充）", color="#5b8ff9")
axes[2].set_xticks(x); axes[2].set_xticklabels(["s=1.0", "s=1.4", "s=1.8", "s=2.2", "s=2.6", "PhysHard"], fontsize=8.5)
axes[2].set_ylim(0, 50); axes[2].set_ylabel("成功率 (%)")
axes[2].set_title("扩充前后各固定测试档对比", fontsize=11)
axes[2].legend(fontsize=8.5); axes[2].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(M, "figs", "fig_f1e_coevo.png"))
plt.close()
print("fig_f1e_coevo.png saved")
