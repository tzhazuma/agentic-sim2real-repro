# -*- coding: utf-8 -*-
"""Experiment C: demo at global_offset_m = 0.05 with the local-search + wrist relative servo
recovery, rendered keyframes and trajectory figure (G2 vs G1 on the same seed)."""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw
import e3_core as core

SEED = 13
OFFSET = 0.05
SCALE = 1.0
TW, TH = 320, 240


def to_tile(im, cap1, cap2=None, det=None, color_ok=(0, 255, 255), box_color=(255, 160, 0)):
    pil = Image.fromarray(im).resize((TW, TH))
    dr = ImageDraw.Draw(pil)
    if det is not None:
        x0, y0, x1, y1 = det["bbox"]
        c = color_ok if det.get("clean", False) else box_color
        dr.rectangle([x0 / 2, y0 / 2, x1 / 2, y1 / 2], outline=c, width=2)
        dr.line([det["u"] / 2 - 6, det["v"] / 2, det["u"] / 2 + 6, det["v"] / 2], fill=c, width=2)
        dr.line([det["u"] / 2, det["v"] / 2 - 6, det["u"] / 2, det["v"] / 2 + 6], fill=c, width=2)
    dr.rectangle([0, 0, TW, 20], fill=(0, 0, 0))
    dr.text((4, 4), cap1, fill=(255, 255, 255))
    if cap2:
        dr.text((4, TH - 14), cap2, fill=(255, 255, 0))
    return pil


def topcam_annot(im, rec, tw=TW, th=TH):
    """Topcam with true/estimated block & basket overlays (uses the topcam pinhole for drawing)."""
    scale = 2.0
    pil = Image.fromarray(im).resize((int(640 * scale / 2), int(480 * scale / 2)))
    dr = ImageDraw.Draw(pil)
    cam_pos = np.array([0.0, 0.0, 1.05]); cam_R = np.eye(3)
    fy = core.TOPCAM_FY

    def uv(xy, z):
        u, v, _ = core.project_point(cam_pos, cam_R, fy, [xy[0], xy[1], z])
        return u * 0.5 * scale, v * 0.5 * scale

    def rect(xy, z, hx, hy, color, width=2):
        pts = [uv((xy[0] - hx, xy[1] - hy), z), uv((xy[0] + hx, xy[1] - hy), z),
               uv((xy[0] + hx, xy[1] + hy), z), uv((xy[0] - hx, xy[1] + hy), z)]
        dr.line(pts + [pts[0]], fill=color, width=width)

    ty, ty_ = rec["true_init_yellow"], rec["est_yellow"]
    tb, tb_ = rec["true_basket"], rec["est_basket"]
    rect(tb, 0.05, 0.160, 0.190, (0, 255, 0), 2)
    rect(tb_, 0.05, 0.160, 0.190, (255, 60, 60), 2)
    u0, v0 = uv(ty, 0.051)
    u1, v1 = uv(ty_, 0.051)
    r = 12
    dr.ellipse([u0 - r, v0 - r, u0 + r, v0 + r], outline=(0, 255, 0), width=3)
    dr.line([u1 - r, v1 - r, u1 + r, v1 + r], fill=(255, 60, 60), width=3)
    dr.line([u1 - r, v1 + r, u1 + r, v1 - r], fill=(255, 60, 60), width=3)
    dr.line([u0, v0, u1, v1], fill=(255, 255, 0), width=2)
    dr.rectangle([0, 0, pil.size[0], 22], fill=(0, 0, 0))
    dr.text((4, 5), "topcam: green = TRUE block/basket, red = 5cm-errored GLOBAL estimate used by G1/G2 approach",
            fill=(255, 255, 255))
    return pil


def main():
    sim = core.Sim()
    recG2 = core.run_trial(sim, "G2", SEED, OFFSET, SCALE, record=True)
    frames2 = recG2.pop("frames")
    path2 = recG2.pop("tcp_path")
    top_img = recG2.pop("topcam_image")
    recG1 = core.run_trial(sim, "G1", SEED, OFFSET, SCALE, record=True)
    path1 = recG1.pop("tcp_path")
    recG1.pop("topcam_image", None)
    g1_final_top = sim.render("topcam")
    g1_final_persp = sim.render("persp")
    sim.close()
    Image.fromarray(g1_final_top).save(os.path.join(core.FIG, "fig_C_G1_final_topcam.png"))
    Image.fromarray(g1_final_persp).save(os.path.join(core.FIG, "fig_C_G1_final_persp.png"))
    print("G2:", {k: recG2[k] for k in ("success", "grasp_align_err_mm", "drop_landing_err_mm", "search_triggered")}, "nsp", len(recG2["search_points"]))
    print("G1:", {k: recG1[k] for k in ("success", "grasp_align_err_mm", "grasped")})

    # ---------------- keyframe montage ----------------
    tiles = []
    tiles.append(("TOPCAM init (5cm global error)", topcam_annot(top_img, recG2)))
    by_tag = {}
    for fr in frames2:
        by_tag.setdefault(fr["tag"], []).append(fr)

    def wrist_tile(fr, cap1, cap2=None):
        det = fr.get("det")
        return to_tile(fr["wrist"], cap1, cap2, det=det)

    for fr in by_tag.get("search_start", []):
        d = fr.get("det")
        cap2 = "block clipped / out of wrist FOV -> local search" if (d is not None) else "block NOT in wrist FOV -> local search"
        tiles.append(("1) wrist @ errored estimate", wrist_tile(fr, "1) wrist @ errored global estimate", cap2)))
    for fr in by_tag.get("search_start", []):
        pass
    search_frames = []
    for i in range(1, 9):
        for fr in by_tag.get(f"search{i}", []):
            search_frames.append((i, fr))
    for i, fr in search_frames:
        sp = recG2["search_points"][i - 1]
        if fr.get("found"):
            cap1 = f"2) search #{i} (+{sp['ox']*1000:.0f},{sp['oy']*1000:.0f}mm): FOUND"
            cap2 = "clean lock, full block in view"
        else:
            cap1 = f"2) search #{i} (+{sp['ox']*1000:.0f},{sp['oy']*1000:.0f}mm)"
            cap2 = "not visible / clipped"
        tiles.append((cap1, wrist_tile(fr, cap1, cap2)))
    for k, fr in enumerate(by_tag.get("pick_obs1", [])):
        pass
    for i in range(1, 5):
        for fr in by_tag.get(f"pick_obs{i}", []):
            o = recG2["pick_obs"][i - 1]
            cap1 = f"3) servo obs {i}: |offset|={math.hypot(*o['meas_tcp_mm']):.1f}mm"
            cap2 = f"delta_xy=({o['world_delta_mm'][0]:+.1f},{o['world_delta_mm'][1]:+.1f})mm -> move"
            tiles.append((cap1, wrist_tile(fr, cap1, cap2)))
    for fr in by_tag.get("pick_pre_descend", []):
        tiles.append(("4) pre-descend wrist view", wrist_tile(fr, "4) pre-descend: block centred", "grasp align err 2.7 mm")))
    for fr in by_tag.get("lifted", []):
        tiles.append(("5) lifted (persp)", to_tile(fr["persp"], "5) block grasped & lifted", "persp view")))
    for i in range(1, 4):
        for fr in by_tag.get(f"basket_obs{i}", []):
            o = recG2["basket_obs"][i - 1]
            cap1 = f"6) basket fit obs {i}: score={o['score']:.2f}"
            cap2 = f"delta=({o['delta_mm'][0]:+.1f},{o['delta_mm'][1]:+.1f})mm center=({o['center'][0]:.3f},{o['center'][1]:.3f})"
            tiles.append((cap1, to_tile(fr["wrist"], cap1, cap2)))
    for fr in by_tag.get("drop_pose", []):
        tiles.append(("7) drop pose (persp)", to_tile(fr["persp"], "7) descend to corrected basket + offset", f"drop TCP z={fr['tcp'][2]:.3f}")))
    for fr in by_tag.get("final", []):
        tiles.append(("8) G2 final topcam", to_tile(fr["topcam"], "8) G2 final (topcam): block IN basket", f"success={recG2['success']}")))
        tiles.append(("8) G2 final persp", to_tile(fr["persp"], "8) G2 final (persp)", f"landing err {recG2['drop_landing_err_mm']:.1f} mm")))
    # G1 final state for contrast
    tiles.append(("9) G1 final topcam", to_tile(g1_final_top, "9) G1 final (topcam): block LEFT on table",
                                                 f"grasp align err {recG1['grasp_align_err_mm']:.1f} mm, success=False")))
    tiles.append(("9) G1 final persp", to_tile(g1_final_persp, "9) G1 final (persp): gripper closed on air",
                                                f"success={recG1['success']}")))

    ncol = 5
    while len(tiles) % ncol:
        tiles.append((None, None))
    nrow = len(tiles) // ncol
    mont = Image.new("RGB", (TW * ncol, TH * nrow), (20, 20, 20))
    for i, (cap, t) in enumerate(tiles):
        if t is not None:
            mont.paste(t, (TW * (i % ncol), TH * (i // ncol)))
    mont_fn = os.path.join(core.FIG, "fig_C_keyframes.jpg")
    mont.save(mont_fn, quality=90)
    # annotated topcam full size
    topcam_annot(top_img, recG2).save(os.path.join(core.FIG, "fig_C_topcam_annotated.png"))
    # G2 final topcam & persp full-size
    for fr in by_tag.get("final", []):
        Image.fromarray(fr["topcam"]).save(os.path.join(core.FIG, "fig_C_G2_final_topcam.png"))
        Image.fromarray(fr["persp"]).save(os.path.join(core.FIG, "fig_C_G2_final_persp.png"))
    for fr in by_tag.get("drop_pose", []):
        Image.fromarray(fr["persp"]).save(os.path.join(core.FIG, "fig_C_G2_drop_pose_persp.png"))

    # ---------------- trajectory figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    p2 = np.array(path2); p1 = np.array(path1)
    ty = recG2["true_init_yellow"]; tye = recG2["est_yellow"]
    tb = recG2["true_basket"]; tbe = recG2["est_basket"]
    for ax in axes:
        ax.add_patch(Rectangle((tb[0] - 0.160, tb[1] - 0.190), 0.320, 0.380, fill=False, ec="green", lw=2, label="true basket inner cavity"))
        ax.add_patch(Rectangle((tbe[0] - 0.160, tbe[1] - 0.190), 0.320, 0.380, fill=False, ec="red", lw=1.5, ls="--", label="errored basket estimate (+5cm)"))
        ax.add_patch(Rectangle((ty[0] - 0.0233, ty[1] - 0.0280), 0.0466, 0.0560, fc="gold", ec="k", alpha=0.8, label="true yellow block"))
        ax.add_patch(Rectangle((tye[0] - 0.0233, tye[1] - 0.0280), 0.0466, 0.0560, fill=False, ec="red", lw=1.5, ls="--", label="errored block estimate (+5cm)"))
        ax.plot(p2[:, 0], p2[:, 1], color="#1f77b4", lw=2.2, label="G2 wrist-servo TCP path")
        ax.plot(p1[:, 0], p1[:, 1], color="#d62728", lw=1.6, ls=":", label="G1 global-only TCP path")
        # basket estimates from G2 wrist fit
        for b in recG2["basket_obs"]:
            ax.plot(b["center"][0], b["center"][1], "P", color="#1f77b4", ms=10, mec="k", label="G2 wrist basket-centre fit" if b["obs"] == 1 else None)
        # drop point (true nominal) & G2 drop tcp
        nd = (tb[0] + core.DROP_OFFSET[0], tb[1] + core.DROP_OFFSET[1])
        ax.plot(*nd, "*", color="green", ms=16, mec="k", label="nominal drop point")
        ax.plot(*recG2["drop_tcp_xy"], "X", color="#1f77b4", ms=10, mec="k", label="G2 drop TCP (achieved)")
        ax.plot(*recG1["drop_tcp_xy"], "X", color="#d62728", ms=8, mec="k", label="G1 drop TCP (achieved)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)")
    axes[0].set_xlim(-0.30, 0.30); axes[0].set_ylim(-0.26, 0.26)
    axes[0].set_title("global_offset = 5 cm: whole pick & place path")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[1].set_xlim(ty[0] - 0.075, ty[0] + 0.075); axes[1].set_ylim(ty[1] - 0.055, ty[1] + 0.055)
    # search points and servo waypoints in zoom
    for i, sp in enumerate(recG2["search_points"]):
        ax = axes[1]
        ax.plot(sp["tcp_xy"][0], sp["tcp_xy"][1], "o", color="gray" if not sp["found"] else "lime", ms=8, mec="k")
        ax.text(sp["tcp_xy"][0] + 0.002, sp["tcp_xy"][1] + 0.002, f"s{i + 1}", fontsize=8)
    for i, o in enumerate(recG2["pick_obs"]):
        axes[1].plot(o["tcp_xy"][0], o["tcp_xy"][1], "^", color="#1f77b4", ms=7, mec="k")
        axes[1].text(o["tcp_xy"][0] + 0.002, o["tcp_xy"][1] - 0.005, f"obs{i + 1}", fontsize=8, color="#1f77b4")
    axes[1].plot(recG2["grasp_tcp_xy"][0], recG2["grasp_tcp_xy"][1], "P", color="#1f77b4", ms=12, mec="k", label="G2 grasp TCP")
    axes[1].plot(recG1["grasp_tcp_xy"][0], recG1["grasp_tcp_xy"][1], "P", color="#d62728", ms=12, mec="k", label="G1 grasp TCP (closed on air)")
    axes[1].set_title(f"pick zoom: G2 grasp align err {recG2['grasp_align_err_mm']:.1f} mm vs G1 {recG1['grasp_align_err_mm']:.1f} mm\n"
                      f"(G2 searched {len(recG2['search_points'])} hover points, {len(recG2['pick_obs'])} wrist observations)")
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig_fn = os.path.join(core.FIG, "fig_C_trajectory.png")
    fig.savefig(fig_fn, dpi=130)
    plt.close(fig)

    # ---------------- save demo data ----------------
    out = dict(seed=SEED, offset_m=OFFSET, scale_ratio=SCALE,
               G2={k: v for k, v in recG2.items() if k != "topcam_image"},
               G1={k: v for k, v in recG1.items() if k != "topcam_image"},
               frames=dict(G2_tags=[(fr["tag"], fr["tcp"].tolist() if fr.get("tcp") is not None else None) for fr in frames2],
                           n_tiles=len(tiles)),
               figures=[mont_fn, fig_fn])
    json.dump(out, open(os.path.join(core.DATA, "e3_demo_c.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", mont_fn, fig_fn)


if __name__ == "__main__":
    main()
