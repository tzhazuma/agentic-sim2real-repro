# -*- coding: utf-8 -*-
"""生成 P1A 报告用渲染对比图:
 fig1_bread_geometry.png       原长方体 vs 椭球链真实轮廓面包 + 2D轮廓拟合
 fig1b_blue_block.png          蓝积木实测轮廓/多盒分解/3D渲染
 fig2_trajectories_topcam.png  典型成功/失败轨迹四阶段顶视对比
 fig3_final_compare_persp.png  终态顶视+透视对比
 fig4_friction_calibration.png 摩擦标定结果图
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import geom_lib as gl
import importlib

ab = importlib.import_module("03_bread_ablation")  # 已用 main guard, import 不会重跑实验
OUT = gl.OUT
RND = os.path.join(OUT, "renders")
os.makedirs(RND, exist_ok=True)
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def render_frame(m, d, camera="topcam", free=None, w=640, h=480):
    r = mujoco.Renderer(m, height=h, width=w)
    if free is not None:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = free["lookat"]
        cam.distance = free["distance"]
        cam.azimuth = free.get("azimuth", 130)
        cam.elevation = free.get("elevation", -35)
        r.update_scene(d, camera=cam)
    else:
        r.update_scene(d, camera=camera)
    im = r.render().copy()
    r.close()
    return im


# ---------- fig1: bread geometry ----------
def make_fig1():
    fit = gl.fit_bread_ellipsoids(N=7)
    info = gl.CONTOURS["bread"]["info"]
    loc, long_ax, short_ax = gl.bread_local_polygon()
    # renders: original box vs improved rounded, close-up
    m_orig = mujoco.MjModel.from_xml_path(os.path.join(gl.EXPORT, "08_put_bread_in_basket.xml"))
    d_orig = mujoco.MjData(m_orig); mujoco.mj_forward(m_orig, d_orig)
    for _ in range(100):
        mujoco.mj_step(m_orig, d_orig)
    m_new = mujoco.MjModel.from_xml_path(os.path.join(OUT, "08_put_bread_in_basket_improved.xml"))
    d_new = mujoco.MjData(m_new); mujoco.mj_forward(m_new, d_new)
    for _ in range(100):
        mujoco.mj_step(m_new, d_new)
    free = {"lookat": [info["centroid_m"][0], info["centroid_m"][1], 0.024], "distance": 0.30,
            "azimuth": 125, "elevation": -38}
    im_orig = render_frame(m_orig, d_orig, free=free, w=480, h=360)
    im_new = render_frame(m_new, d_new, free=free, w=480, h=360)
    im_top = render_frame(m_new, d_new, camera="topcam", w=480, h=360)
    # 2D fit plot
    fig = plt.figure(figsize=(15, 4.2), dpi=130)
    ax0 = fig.add_subplot(1, 4, 1); ax0.imshow(im_orig); ax0.axis("off"); ax0.set_title("原导出场景: 长方体近似\n(0.1006×0.0614×0.048 m)", fontsize=11)
    ax1 = fig.add_subplot(1, 4, 2); ax1.imshow(im_new); ax1.axis("off"); ax1.set_title("改进场景: 实测轮廓椭球链\n(7 椭球, 0.1039×0.0579×0.048 m)", fontsize=11)
    ax2 = fig.add_subplot(1, 4, 3); ax2.imshow(im_top); ax2.axis("off"); ax2.set_title("改进场景顶视 (MuJoCo)", fontsize=11)
    ax = fig.add_subplot(1, 4, 4)
    ax.fill(loc[:, 0] * 1000, loc[:, 1] * 1000, color="#f2b56b", alpha=0.55, label="实测真实轮廓(透视还原)")
    ex = np.linspace(-0.07, 0.07, 600)
    ehi = np.full_like(ex, -1.0); elo = np.full_like(ex, 1.0)
    for cx, cy, rx, ry, rz in fit["ellipsoids"]:
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot((cx + rx * np.cos(th)) * 1000, (cy + ry * np.sin(th)) * 1000, color="#4b79d1", lw=0.8, alpha=0.75)
        u = (ex - cx) / rx; ins = np.abs(u) <= 1; f = np.sqrt(np.clip(1 - u * u, 0, None))
        ehi = np.where(ins, np.maximum(ehi, cy + ry * f), ehi)
        elo = np.where(ins, np.minimum(elo, cy - ry * f), elo)
    ok = (ehi > -0.5) | (elo < 0.5)
    ax.plot(ex[ok] * 1000, ehi[ok] * 1000, color="#1f3f8f", lw=2.0, label="椭球链外包络")
    ax.plot(ex[ok] * 1000, elo[ok] * 1000, color="#1f3f8f", lw=2.0)
    err = fit["fit_err"]
    ax.set_aspect("equal"); ax.set_xlabel("长轴 x (mm)"); ax.set_ylabel("短轴 y (mm)")
    ax.set_title(f"2D 轮廓拟合 (RMS={err['rms_mm']:.2f} mm,\n最大外扩={err['max_over_mm']:.1f} mm)", fontsize=10)
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RND, "fig1_bread_geometry.png"), bbox_inches="tight")
    plt.close(fig)


# ---------- fig1b: blue block ----------
def make_fig1b():
    b = gl.CONTOURS["blue_block"]["info"]
    photo = Image.open(os.path.join(gl.OUT, "data", "blue_crop_rotated.png")).convert("RGB")
    ov = Image.open(os.path.join(gl.OUT, "data", "blue_topface_overlay_zoom.png")).convert("RGB")
    m = mujoco.MjModel.from_xml_path(os.path.join(OUT, "05_put_block_in_bag_improved.xml"))
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)
    free = {"lookat": [b["centroid_m"][0], b["centroid_m"][1], 0.0175], "distance": 0.20, "azimuth": 35, "elevation": -38}
    im = render_frame(m, d, free=free, w=480, h=360)
    # 2D boxes plot in local frame (mm)
    fig = plt.figure(figsize=(15, 4.4), dpi=130)
    ax0 = fig.add_subplot(1, 3, 1); ax0.imshow(photo); ax0.axis("off"); ax0.set_title("原始顶视局部放大 (旋转对齐)", fontsize=11)
    ax1 = fig.add_subplot(1, 3, 2); ax1.imshow(ov); ax1.axis("off"); ax1.set_title("颜色分割顶面轮廓(红) 与 3盒拟合(橙)", fontsize=11)
    ax2 = fig.add_subplot(1, 3, 3); ax2.imshow(im); ax2.axis("off"); ax2.set_title("改进场景 MuJoCo 渲染: 3盒凹/T形组合刚体", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(RND, "fig1b_blue_block.png"), bbox_inches="tight")
    plt.close(fig)


# ---------- trajectory figure ----------
def grid_canvas(rows, cols, labels_row, labels_col, cell_w=320, cell_h=240, pad_top=26, row_head=24):
    W = cols * cell_w
    H = pad_top + rows * (row_head + cell_h)
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    dr = ImageDraw.Draw(canvas)
    f_small = font(14); f_head = font(15)
    for c, txt in enumerate(labels_col):
        dr.text((c * cell_w + 6, 4), txt, fill=(0, 0, 0), font=f_head)
    return canvas, dr, f_small, row_head, pad_top


def paste_row(canvas, dr, f, row_idx, images, label, cols, cell_w=320, cell_h=240, row_head=24, pad_top=26):
    y = pad_top + row_idx * (row_head + cell_h)
    dr.text((6, y + 3), label, fill=(10, 10, 10), font=f)
    y0 = y + row_head
    for c, im in enumerate(images):
        if im is None:
            continue
        pi = Image.fromarray(im).resize((cell_w, cell_h), Image.LANCZOS)
        canvas.paste(pi, (c * cell_w, y0))


def make_trajectory_figs():
    trials_cfg = [
        ("G1_baseline", 0.0, 0, "G1 基线(长方体, σ=0, seed0) 失败"),
        ("G3_round_calib_grasp", 0.0, 0, "G3 椭球链+mu2.0+gz0.032 (σ=0, seed0) 成功"),
        ("G3_round_calib_grasp", 9.7, 0, "G3 (σ=9.7, seed0) 成功"),
        ("G4_G3_plus_L_rim", 0.0, 0, "G4 G3+左臂扶篮沿 (σ=0, seed0) 失败"),
    ]
    cols = ["start", "grasp", "lift", "final"]
    col_names = ["初始", "下降合爪", "提起", "终态(回位后)"]
    snaps_all = []
    for group, sigma, seed, label in trials_cfg:
        snaps = []
        r = ab.run_trial(group, sigma, seed, snapshots=snaps)
        snaps_all.append((label, snaps, r))

    canvas, dr, f, row_head, pad_top = grid_canvas(len(trials_cfg), len(cols), [c[3] for c in trials_cfg], col_names)
    for ri, (label, snaps, r) in enumerate(snaps_all):
        d = {s["tag"]: s for s in snaps}
        ims = [d.get(t, {}).get("top") for t in cols]
        paste_row(canvas, dr, f, ri, ims, label + f"  [success={r['success']}]", cols)
    canvas.save(os.path.join(RND, "fig2_trajectories_topcam.png"))

    # final compare topcam + persp + above_basket top
    cols2 = ["above_basket", "final"]
    col2 = ["投放前(篮上方)", "终态(回位后)"]
    cfg2 = trials_cfg[:3] + [trials_cfg[3]]
    canvas, dr, f, row_head, pad_top = grid_canvas(len(cfg2), 3, [c[3] for c in cfg2], ["投放前顶视", "终态顶视", "终态透视"], cell_w=360, cell_h=270)
    for ri, (label, snaps, r) in enumerate(snaps_all):
        d = {s["tag"]: s for s in snaps}
        ims = [d.get("above_basket", {}).get("top"), d.get("final", {}).get("top"), d.get("final", {}).get("persp")]
        paste_row(canvas, dr, f, ri, ims, label + f"  [success={r['success']}]", 3, cell_w=360, cell_h=270)
    canvas.save(os.path.join(RND, "fig3_final_compare_persp.png"))
    return [(label, r) for label, _, r in snaps_all]


# ---------- fig4 friction calibration ----------
def make_fig4():
    cal = json.load(open(os.path.join(OUT, "data", "friction_calibration.json"), encoding="utf-8"))
    mus = ["0.8", "1.2", "2.0", "2.5"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)
    # slide
    ax = axes[0]
    slide = cal["slide_calibration"]
    xs = [r["mu"] for r in slide["same_mu"]]
    meff = [r["mu_eff_slide"] for r in slide["same_mu"]]
    ax.plot([0.7, 2.6], [0.7, 2.6], "k--", lw=1, label="理论 μ_eff = μ")
    ax.plot(xs, meff, "o-", color="#1f77b4", label="实测滑移 μ_eff=v0²/(2gd)")
    ax.set_xlabel("设定摩擦系数 μ (桌面与滑块同为 μ)"); ax.set_ylabel("有效摩擦系数")
    ax.set_title("A. 桌面滑移标定 (v0=0.5 m/s)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    for x, y in zip(xs, meff):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    # hold rate
    ax = axes[1]
    hr = [cal["grasp_slip_calibration"]["by_mu"][m][-1]["hold_rate_all"] * 100 for m in mus]
    bars = ax.bar([f"μ={m}" for m in mus], hr, color=["#c44e52", "#c44e52", "#55a868", "#4c72b0"])
    ax.set_ylim(0, 110); ax.set_ylabel("夹持保持率 (%)")
    ax.set_title("B. 椭球链面包夹持保持率 (32 次/μ: 横向8档+垂直8档×2)")
    for b, v in zip(bars, hr):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    # slip vs acceleration at mu=2.0
    ax = axes[2]
    rows = [r for r in cal["grasp_slip_calibration"]["by_mu"]["2.0"] if not r.get("summary") and r["rep"] == 0]
    for direction, col, lab in [("lateral_x", "#1f77b4", "横向 +x 0.11m"), ("vertical_z", "#d62728", "垂直 +z 0.068m")]:
        rs = sorted([r for r in rows if r["direction"] == direction], key=lambda r: r["peak_accel_mps2"])
        ax.plot([r["peak_accel_mps2"] for r in rs], [r["max_slip_m"] * 1000 for r in rs], "o-", color=col, label=lab)
    ax.axhline(5, color="gray", ls="--", lw=1, label="滑移 5mm 阈值(判稳)")
    ax.set_xlabel("TCP 峰值加速度 (m/s²)"); ax.set_ylabel("最大相对滑移 (mm)")
    ax.set_title("C. μ=2.0 滑移量 vs 加速度 (全部保持)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RND, "fig4_friction_calibration.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1(); print("fig1 done")
    make_fig1b(); print("fig1b done")
    info = make_trajectory_figs(); print("fig2/fig3 done", info)
    make_fig4(); print("fig4 done")
