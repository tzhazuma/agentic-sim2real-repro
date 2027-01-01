import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
j = json.load(open(os.path.join(R, "direction_sensitivity_results.json"), encoding="utf-8"))
A = j["arms"]
keys = [k for k in ("SFT0", "CorrSFT", "MP_MinPair", "AnchorCPD", "R3Mix_SFT") if k in A]
if len(keys) < 5:
    raise SystemExit("incomplete cf arms")

lbl_map = {"SFT0": "SFT0 初始", "CorrSFT": "CorrSFT\n(纠错SFT)", "MP_MinPair": "MP 最小对比对\n(双向最小对)", "AnchorCPD": "Anchor-CPD\n(NLL+锚定负样本)", "R3Mix_SFT": "R3Mix\n(混合SFT)"}
colors = ["#94A3B8", "#EF4444", "#2563EB", "#F59E0B", "#8B5CF6"]
x = np.arange(len(keys))
w = 0.55

fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.5), dpi=180)
# Panel 1: handoff direction word flip sensitivity
v1 = [A[k]["summary"]["handoff_direction_flip_sensitivity"] * 100 for k in keys]
axes[0].bar(x, v1, width=w, color=colors, alpha=0.9)
for i, v in enumerate(v1):
    axes[0].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=11, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels([lbl_map[k] for k in keys], fontsize=9)
axes[0].set_ylim(0, 118); axes[0].grid(axis="y", alpha=0.25)
axes[0].set_ylabel("输出方向随指令方向词翻转的比例 (%)")
axes[0].set_title("通路 A：语言方向词 → 交接方向\n（因果敏感度，无需 GT 判定）", fontsize=12, fontweight="bold")

# Panel 2: object position flip sensitivity
v2 = [A[k]["summary"]["objpos_arm_flip_sensitivity"] * 100 for k in keys]
axes[1].bar(x, v2, width=w, color=colors, alpha=0.9)
for i, v in enumerate(v2):
    axes[1].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=11, fontweight="bold")
# Add rule contract reference line at 100%
axes[1].axhline(100, color="#059669", linestyle="--", linewidth=1.6)
axes[1].text(len(keys) - 0.5, 102, "确定性场景契约（x<0→L）= 100%", ha="right", color="#065F46", fontsize=9.5, fontweight="bold")
axes[1].set_xticks(x); axes[1].set_xticklabels([lbl_map[k] for k in keys], fontsize=9)
axes[1].set_ylim(0, 118); axes[1].grid(axis="y", alpha=0.25)
axes[1].set_ylabel("物体左右位置翻转时取臂随之翻转的比例 (%)")
axes[1].set_title("通路 B：场景 x 符号 → 默认取臂\n（所有纯权重均失灵，契约 100% 接管）", fontsize=12, fontweight="bold")

fig.suptitle("反事实最小对因果敏感度揭示两条可分离的绑定通路（5 个 4-bit 权重干净重载实测）", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(R, "fig_cf_sensitivity.png")
plt.savefig(out, bbox_inches="tight")
plt.close()
print("saved", out)
