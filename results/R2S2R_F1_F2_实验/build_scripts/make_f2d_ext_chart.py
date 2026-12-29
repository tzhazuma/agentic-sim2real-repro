# -*- coding: utf-8 -*-
import os, json
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
lib = json.load(open(os.path.join(M, "f2d", "p6_libero_plus_ext_results.json"), encoding="utf-8"))
print("lib summary:", json.dumps(lib["summary"], ensure_ascii=False)[:800])

fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), dpi=150)
# left panel: LIBERO-plus SR bars
gs = axes[0].get_gridspec()
for ax in axes[0:]:
    ax.remove()
ax0 = fig.add_subplot(gs[0, 0:1])
labels = ["P6 libero_object\nBase(参考)", "LIBERO-plus\ntb_floor_textures", "LIBERO-plus\nlevel45_hard"]
srs = [80.0]
summary = lib["summary"]
# robustly read summary
if isinstance(summary, dict):
    if "tb_floor_textures" in summary:
        t0 = summary["tb_floor_textures"]; t1 = summary["level45_hard"]
        sr_tb = 100 * (t0.get("SR", t0.get("sr"))); sr_l4 = 100 * (t1.get("SR", t1.get("sr")))
        n_tb = t0.get("n", 12); n_l4 = t1.get("n", 12)
    else:
        raise RuntimeError("unexpected summary keys: " + str(list(summary.keys())))
else:
    raise RuntimeError("unexpected summary type")
srs += [sr_tb, sr_l4]
bars = ax0.bar(range(3), srs, color=["#b0b8c4", "#5b8ff9", "#2aa876"], width=0.58)
for b, s in zip(bars, srs):
    ax0.text(b.get_x()+b.get_width()/2, s+2, f"{s:.1f}%", ha="center", fontsize=10, fontweight="bold")
ax0.set_xticks(range(3)); ax0.set_xticklabels(labels, fontsize=7.5)
ax0.set_ylim(0, 112); ax0.set_ylabel("成功率 SR (%)")
ax0.set_title("LIBERO-plus 官方配置扩展\n(各 12 回合, StateOracle)", fontsize=10)
ax0.grid(axis="y", alpha=0.25)

rt_dir = os.path.join(M, "f2d", "robotwin")
rt_imgs = [
    ("beat_block_hammer_seed0_step30.png", "RoboTwin: beat_block_hammer\n第30步 head 相机"),
    ("blocks_ranking_rgb_seed0_step30.png", "RoboTwin: blocks_ranking_rgb\n第30步 head 相机"),
    ("place_empty_cup_seed0_step30.png", "RoboTwin: place_empty_cup\n第30步 head 相机"),
]
for i, (fn, title) in enumerate(rt_imgs, start=1):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(Image.open(os.path.join(rt_dir, fn)))
    ax.set_title(title + "\n(30步仿真通过)", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(M, "figs", "fig_f2d_external.png"))
plt.close()
print("fig_f2d_external.png saved")
