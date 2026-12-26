# -*- coding: utf-8 -*-
"""Create comparison figures for P2 action-decoding experiment (local matplotlib)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "p2_149_results.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = json.load(open(SRC, encoding="utf-8"))
tk = R["tokenizers"]
phys = R["physical_success"]["results"]
lat = R["latency_summary_ms_per_traj_b1"]
bc = R["models"]["bc_mlp"]
dp = R["models"]["diffusion"]

CFGS = ["v1_b16", "v1_b64", "vq_c1_k256", "vq_c4_k256", "vq_c4_k64"]
LABEL = {
    "v1_b16": "V1 逐维分箱\nB=16 (vocab 114)",
    "v1_b64": "V1 逐维分箱\nB=64 (vocab 450)",
    "vq_c1_k256": "V2 VQ chunk=1\nK=256 (vocab 258)",
    "vq_c4_k256": "V2 VQ chunk=4\nK=256 (vocab 258)",
    "vq_c4_k64": "V2 VQ chunk=4\nK=64 (vocab 66)",
}
SHORT = {
    "v1_b16": "V1-B16\nL=560", "v1_b64": "V1-B64\nL=560", "vq_c1_k256": "VQ c1-K256\nL=80",
    "vq_c4_k256": "VQ c4-K256\nL=20", "vq_c4_k64": "VQ c4-K64\nL=20",
}

# ------------------------------------------------------------------ Fig 1: tokenizer ablation
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
colors = ["#4C72B0", "#4C72B0", "#55A868", "#55A868", "#55A868"]

ax = axes[0]
lens = [tk[c]["token_len"] for c in CFGS]
bars = ax.bar(range(5), lens, color=colors)
ax.set_xticks(range(5)); ax.set_xticklabels([SHORT[c] for c in CFGS], fontsize=9)
ax.set_ylabel("token 序列长度 (80 步轨迹)")
ax.set_title("(a) 各 tokenizer 的 token 长度\n（BC-MLP 为一次性 80×7 向量）", fontsize=11)
for b, v, c in zip(bars, lens, CFGS):
    ax.text(b.get_x() + b.get_width() / 2, v + 12, str(v), ha="center", fontsize=9)
ax.set_ylim(0, 640)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
recon = [tk[c]["recon_mse_norm"] for c in CFGS]
gen = [tk[c]["val_gen_mse_norm"] for c in CFGS]
x = np.arange(5); w = 0.38
b1 = ax.bar(x - w / 2, recon, w, label="tokenizer 自身重建 MSE (真值 token→解码)", color="#b0b0b0", edgecolor="k", linewidth=0.5)
b2 = ax.bar(x + w / 2, gen, w, label="AR GPT 贪心生成 MSE (条件→生成→解码)", color="#dd8452")
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in CFGS], fontsize=9)
ax.set_ylabel("验证集归一化 MSE (log 刻度)")
ax.set_title("(b) 量化误差 vs 自回归生成误差\n（参考：BC-MLP = 0.00945）", fontsize=11)
ax.axhline(bc["val_mse_norm"], color="r", ls="--", lw=1.2, label=f"BC-MLP MSE {bc['val_mse_norm']:.4f}")
ax.set_ylim(1.2e-4, 0.25)
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="y", alpha=0.3, which="both")
for b, v in zip(b1, recon):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.4f}", ha="center", fontsize=7)
for b, v in zip(b2, gen):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.3f}", ha="center", fontsize=7)

ax = axes[2]
ar = [phys[c]["success_rate"] * 100 for c in CFGS]
orac = [phys["oracle_" + c]["success_rate"] * 100 for c in CFGS]
ax.bar(x - w / 2, ar, w, label="AR GPT 生成轨迹", color="#55A868")
ax.bar(x + w / 2, orac, w, label="仅 tokenizer 重建 (oracle)", color="#c8e6c9", edgecolor="#2e7d32", hatch="//")
ax.axhline(phys["expert"]["success_rate"] * 100, color="k", ls=":", lw=1.2, label="专家轨迹 100%")
ax.axhline(phys["bc_mlp"]["success_rate"] * 100, color="r", ls="--", lw=1.0, label="BC-MLP 100%")
ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in CFGS], fontsize=9)
ax.set_ylabel("物理仿真黄块入篮成功率 (%)")
ax.set_ylim(40, 104)
ax.set_title("(c) 物理成功率：AR 模型 vs 量化上界\n(263 条测试条件)", fontsize=11)
for i, (a, o) in enumerate(zip(ar, orac)):
    ax.text(i - w / 2, a + 0.5, f"{a:.0f}%", ha="center", fontsize=7)
    ax.text(i + w / 2, o + 0.5, f"{o:.0f}%", ha="center", fontsize=7)
ax.legend(fontsize=7.5, loc="lower left")
ax.grid(axis="y", alpha=0.3)

fig.suptitle("P2 Tokenizer 压缩消融（149 RTX 5090 GPU1 训练；本地 MuJoCo 物理评测 263 条）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, "fig1_tokenizer_ablation.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------------------ Fig 2: latency & success
fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.2))

ax = axes[0]
items = [
    ("BC-MLP 一次性 80×7", lat["bc_mlp_one_shot"], "#4C72B0"),
    ("DP DDIM 4 步", dp["samples"]["ddim_4"]["latency_ms_per_traj_b1"], "#dd8452"),
    ("DP DDIM 10 步", dp["samples"]["ddim_10"]["latency_ms_per_traj_b1"], "#dd8452"),
    ("DP DDIM 20 步", dp["samples"]["ddim_20"]["latency_ms_per_traj_b1"], "#dd8452"),
    ("DP DDPM 100 步", dp["samples"]["ddpm_100"]["latency_ms_per_traj_b1"], "#dd8452"),
    ("AR VQ c4-K256 (20 tok)", lat["gpt_vq_c4_k256"], "#55A868"),
    ("AR VQ c4-K64 (20 tok)", lat["gpt_vq_c4_k64"], "#55A868"),
    ("AR VQ c1-K256 (80 tok)", lat["gpt_vq_c1_k256"], "#55A868"),
    ("AR V1-B16 (560 tok)", lat["gpt_v1_b16"], "#55A868"),
    ("AR V1-B64 (560 tok)", lat["gpt_v1_b64"], "#55A868"),
]
names = [it[0] for it in items][::-1]
vals = [it[1] for it in items][::-1]
cols = [it[2] for it in items][::-1]
bars = ax.barh(range(len(items)), vals, color=cols)
ax.set_xscale("log")
ax.set_yticks(range(len(items))); ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("单条轨迹解码延迟 (ms, batch=1, GPU1, eager PyTorch, log 刻度)")
ax.set_title("(a) 解码延迟对比：一次性 / 去噪迭代 / 逐 token 自回归", fontsize=11)
for b, v in zip(bars, vals):
    ax.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=8)
ax.axvline(2.04, color="purple", ls=":", lw=1.2)
ax.text(2.2, 9.55, "AR TTFT ≈ 2.0-2.5 ms", color="purple", fontsize=8)
ax.set_xlim(0.5, 4000)
ax.grid(axis="x", alpha=0.3, which="both")

ax = axes[1]
groups = [
    ("专家轨迹", phys["expert"]["success_rate"] * 100, "#444444", ""),
    ("BC-MLP", phys["bc_mlp"]["success_rate"] * 100, "#4C72B0", ""),
    ("DP DDIM 20", phys["dp_ddim20"]["success_rate"] * 100, "#dd8452", ""),
    ("DP DDIM 10", phys["dp_ddim10"]["success_rate"] * 100, "#dd8452", ""),
    ("DP DDIM 4", phys["dp_ddim4"]["success_rate"] * 100, "#dd8452", ""),
    ("V1-B16 (560)", phys["v1_b16"]["success_rate"] * 100, "#55A868", ""),
    ("V1-B64 (560)", phys["v1_b64"]["success_rate"] * 100, "#55A868", ""),
    ("VQ c1-K256 (80)", phys["vq_c1_k256"]["success_rate"] * 100, "#55A868", ""),
    ("VQ c4-K256 (20)", phys["vq_c4_k256"]["success_rate"] * 100, "#55A868", ""),
    ("VQ c4-K64 (20)", phys["vq_c4_k64"]["success_rate"] * 100, "#55A868", ""),
]
oracle = [phys["oracle_" + c]["success_rate"] * 100 for c in CFGS]
x = np.arange(len(groups))
bars = ax.bar(x, [g[1] for g in groups], color=[g[2] for g in groups], width=0.72)
for i, g in enumerate(groups):
    ax.text(i, g[1] + 0.6, f"{g[1]:.1f}%", ha="center", fontsize=7.5)
ticklabs = [g[0] for g in groups]
for _i, _c in enumerate(CFGS):
    ticklabs[5 + _i] = "%s" % ticklabs[5 + _i] + chr(10) + "oracle %.1f%%" % (phys["oracle_" + _c]["success_rate"] * 100)
ax.set_xticks(x); ax.set_xticklabels(ticklabs, rotation=28, ha="right", fontsize=8)
ax.set_ylim(0, 110)
ax.set_ylabel("物理仿真黄块入篮成功率 (%)")
ax.set_title("(b) 本地 MuJoCo 物理成功率（263 条测试条件）", fontsize=11)
ax.grid(axis="y", alpha=0.3)
# annotate tokenizer-only oracle values above AR bars
for i, c in enumerate(CFGS):
    ax.plot([5 + i - 0.32, 5 + i + 0.32], [oracle[i], oracle[i]], color="k", lw=1.4, label="tokenizer 重建上界 (oracle)" if i == 0 else None)
ax.legend(fontsize=7.5, loc="upper left")
fig.suptitle("P2 解码延迟 vs 物理成功率（RTX 5090 GPU1 训练 + 本地 MuJoCo 实测）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, "fig2_latency_success.png"), dpi=160)
plt.close(fig)
print("figures saved to", OUT)
