# -*- coding: utf-8 -*-
import os, sys, json
import numpy as np
import mujoco
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

P1B = r"C:\Users\tzh03\Downloads\复现结果\P1B_布料柔性仿真"
sys.path.insert(0, os.path.join(P1B, "scripts"))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import towel_fold_sim as T

WORK = r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\overlay"
for sub in ("scenes", "runs", "images"):
    os.makedirs(os.path.join(WORK, sub), exist_ok=True)
T.SCENE_DIR = os.path.join(WORK, "scenes")
T.RUN_DIR = os.path.join(WORK, "runs")
T.IMAGE_DIR = os.path.join(WORK, "images")
orig_sx = T.scene_xml
mesh_abs = os.path.join(P1B, "meshes").replace("\\", "/")
T.scene_xml = lambda cfg: orig_sx(cfg).replace("../meshes", mesh_abs)

p4 = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_p4_summary.json", encoding="utf-8"))
cfg = dict(p4["best_cfg"], name="p4_best_overlay")
metrics, frames, traj = T.run_episode(cfg, verbose=False, save_frames=False, render=False)
print("re-run metrics IoU:", metrics["iou"]["sim_folded_vs_real_s3"], "summary IoU:", p4["p4_best_iou"], flush=True)
m = mujoco.MjModel.from_xml_path(os.path.join(T.SCENE_DIR, "p4_best_overlay.xml"))
elem = m.flex_elem.reshape(-1, 3).copy()
v3 = frames["folded"]["verts"]
sim_mask3 = T.cloth_mask_from_verts(v3, elem)

real_s3 = np.asarray(Image.open(os.path.join(T.REF_DIR, "top_s3.jpg")).convert("RGB"))
real_mask = T.extract_blue_mask(real_s3)

ov = np.zeros_like(real_s3)
ov[..., :] = real_s3 // 2
# green = both overlap, blue = real only, orange = sim only
both = real_mask & sim_mask3
real_only = real_mask & (~sim_mask3)
sim_only = sim_mask3 & (~real_mask)
ov[both] = [46, 204, 113]
ov[real_only] = [41, 128, 235]
ov[sim_only] = [243, 156, 18]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=150)
axes[0].imshow(real_s3); axes[0].set_title("真实折叠后图像 (top_s3)", fontsize=11)
axes[1].imshow(~(sim_mask3), cmap="gray"); axes[1].set_title(f"P4 最优参数仿真折叠轮廓\nIoU={metrics['iou']['sim_folded_vs_real_s3']:.3f}", fontsize=11)
axes[2].imshow(ov); axes[2].set_title("叠加对比：绿=重合 / 蓝=仅真实 / 橙=仅仿真", fontsize=11)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
out_png = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results\figs\fig_f2cb_cloth_overlay.png"
plt.savefig(out_png)
print("saved overlay fig", out_png, flush=True)
