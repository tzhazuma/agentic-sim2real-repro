#!/usr/bin/env python3
"""Server-side result plots from *_server.json (run on 148 with matplotlib)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "plots_server"
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
os.makedirs(OUT, exist_ok=True)

mj = json.load(open("mujoco_grounding_server.json"))
lib = json.load(open("libero_grounding_server.json"))
t4 = json.load(open("text_qwen3vl4b_server.json"))
tq4 = json.load(open("text_qwen4_35b_server.json"))
cl_obj = json.load(open("libero_object_closed_loop_server.json"))
cl_sp = json.load(open("libero_closed_loop_server.json"))

# 1) grounding hit rates
labels = ["MuJoCo\nQwen3-VL-4B", "MuJoCo\ncolor baseline", "LIBERO\nQwen3-VL-4B",
          "LIBERO\nimage-center", "MuJoCo text\nQwen3-VL-4B", "MuJoCo text\nQwen4-35B"]
vals = [mj["vlm"]["hit_rate"], mj["color_baseline"]["hit_rate"],
        lib["vlm"]["hit_rate"], lib["center_baseline"]["hit_rate"],
        t4["projection"]["accuracy"], tq4["projection"]["accuracy"]]
fig, ax = plt.subplots(figsize=(9, 4.5))
colors = ["#4472C4", "#A5A5A5", "#4472C4", "#A5A5A5", "#70AD47", "#ED7D31"]
bars = ax.bar(labels, [v * 100 for v in vals], color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v*100:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("Hit / accuracy (%)")
ax.set_ylim(0, 112)
ax.set_title("Grounding accuracy: server 148 runs (isolation=18-24 px)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "server_grounding_compare.png"), dpi=140)
plt.close(fig)

# 2) text policy compare 4B vs Qwen4-35B
cats = ["3D->2D projection\naccuracy", "Spatial selection\naccuracy", "Action plan JSON\naccuracy"]
a4 = [t4["projection"]["accuracy"] * 100, t4["selection"]["accuracy"] * 100, t4["planning"]["accuracy"] * 100]
aq = [tq4["projection"]["accuracy"] * 100, tq4["selection"]["accuracy"] * 100, tq4["planning"]["accuracy"] * 100]
x = np.arange(len(cats))
w = 0.36
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - w / 2, a4, w, label="Qwen3-VL-4B (text-only input @8000)", color="#70AD47")
b2 = ax.bar(x + w / 2, aq, w, label="Qwen4-35B-A3B @18000", color="#ED7D31")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 112)
ax.set_title("Text-state policy tasks (30-40 queries per model)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "server_text_policy_compare.png"), dpi=140)
plt.close(fig)

# 3) latency compare
def lat(block):
    return block.get("latency_mean_s", block.get("mean_latency_s"))

items = [
    ("MuJoCo VLM\nimage", mj["vlm_latency_s"]["mean"]),
    ("LIBERO VLM\nimage", lib["vlm_latency_s"]["mean"]),
    ("4B text\nproj", lat(t4["projection"])),
    ("4B text\nselect", lat(t4["selection"])),
    ("4B text\nplan", lat(t4["planning"])),
    ("Qwen4 text\nproj", lat(tq4["projection"])),
    ("Qwen4 text\nselect", lat(tq4["selection"])),
    ("Qwen4 text\nplan", lat(tq4["planning"])),
]
fig, ax = plt.subplots(figsize=(10, 4.5))
bars = ax.bar([i[0] for i in items], [i[1] for i in items],
              color=["#4472C4", "#4472C4", "#70AD47", "#70AD47", "#70AD47", "#ED7D31", "#ED7D31", "#ED7D31"])
for b, v in zip(bars, [i[1] for i in items]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{v:.2f}s", ha="center", fontsize=8)
ax.set_ylabel("Mean latency per query (s)")
ax.set_title("Latency on server 148 endpoints (Qwen4 latency includes reasoning tokens)")
ax.grid(axis="y", alpha=0.3)
plt.setp(ax.get_xticklabels(), fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "server_latency_compare.png"), dpi=140)
plt.close(fig)

# 4) closed-loop results
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, cl, title in ((axes[0], cl_obj, "libero_object task0\n(alphabet soup -> basket)"),
                      (axes[1], cl_sp, "libero_spatial task0\n(black bowl -> plate)")):
    orc = cl["by_mode"].get("oracle", {})
    vlm = cl["by_mode"].get("vlm", {})
    vals = [orc.get("success_rate", 0) * 100, vlm.get("success_rate", 0) * 100]
    bars = ax.bar(["oracle 2D", "Qwen3-VL-4B 2D"], vals, color=["#4472C4", "#ED7D31"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{v:.0f}% (n=3)", ha="center", fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Closed-loop success (%)")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Scripted pick-place closed loop (3 init states each)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "server_closed_loop_compare.png"), dpi=140)
plt.close(fig)
print("plots written to", OUT)
