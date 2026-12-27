# -*- coding: utf-8 -*-
"""Self-check 1: wrist eye-in-hand relative measurement.

(a) Analytic: 10 random reachable end-effector poses; project the known block top-centre
    3D point into the wrist camera, then invert pixel -> "block position relative to the
    TCP" using ONLY joint-angle FK + the fixed mounting extrinsic (R_REL, P_REL) and the
    known block-top plane height.  Error must be < 2 mm.
(b) Rendered: 10 random hover poses; render the wrist camera, detect the yellow block
    from pixels, reconstruct the relative position, compare with simulation ground truth.
Writes data/selfcheck_relative.json and figs/selfcheck_relative_montage.png.
"""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image, ImageDraw
import e3_core as core

OUT_JSON = os.path.join(core.DATA, "selfcheck_relative.json")
OUT_FIG = os.path.join(core.FIG, "selfcheck_relative_montage.png")


def main():
    sim = core.Sim()
    m, d, ik = sim.m, sim.d, sim.ik
    mujoco.mj_resetData(m, d)
    sim.park()
    # ---------- (0) mounting extrinsic fixed? ----------
    ext = []
    for k in range(5):
        # random joint perturbation of the L arm (realistic reachable poses)
        rng = np.random.default_rng(100 + k)
        q = np.array([d.qpos[a] for a in ik.qadr["L"][:6]]) + rng.uniform(-0.25, 0.25, 6)
        for i in range(6):
            d.qpos[ik.qadr["L"][i]] = q[i]
        mujoco.mj_forward(m, d)
        tcp, Rt = sim.tcp()
        cp_model = d.cam_xpos[sim.cid["L_wristcam"]].copy()
        cR_model = d.cam_xmat[sim.cid["L_wristcam"]].reshape(3, 3).copy()
        cp_fk, cR_fk = core.cam_pose_from_tcp(tcp, Rt)
        ext.append(dict(pos_diff_mm=float(1000 * np.linalg.norm(cp_fk - cp_model)),
                        rot_diff_rad=float(np.abs(cR_fk - cR_model).max())))
    sim.reset(0)
    yb = sim.body_pos("yellow_block").copy()
    block_top = np.array([yb[0], yb[1], core.BLOCK_TOP_Z])

    # ---------- (a) analytic roundtrip at 10 random poses ----------
    rows_a = []
    rng = np.random.default_rng(7)
    for k in range(10):
        sim.reset(0)
        sim.park()
        # random hover-like TCP pose: local IK to a random point near the block
        tgt = np.array([yb[0] + rng.uniform(-0.03, 0.03), yb[1] + rng.uniform(-0.03, 0.03),
                        rng.uniform(0.10, 0.13)])
        q, pe, ra = sim._local_solve(tgt, jaw_deg=0.0, w_rot=0.30)
        for i in range(6):
            d.qpos[ik.qadr["L"][i]] = q[i]
        mujoco.mj_forward(m, d)
        tcp, Rt = sim.tcp()
        cam_pos, cam_R = d.cam_xpos[sim.cid["L_wristcam"]].copy(), d.cam_xmat[sim.cid["L_wristcam"]].reshape(3, 3)
        u, v, depth = core.project_point(cam_pos, cam_R, core.WRIST_FY, block_top)
        p_rec = core.pixel_relative_tcp(u, v, tcp, Rt, core.BLOCK_TOP_Z)
        p_true = Rt.T @ (block_top - tcp)
        err3 = float(np.linalg.norm(p_rec - p_true))
        rows_a.append(dict(k=k, tcp_pos=[round(float(x), 4) for x in tcp], uv=[round(u, 2), round(v, 2)],
                           depth_m=round(float(depth), 4),
                           rel_true_mm=[round(1000 * float(x), 2) for x in p_true],
                           rel_recon_mm=[round(1000 * float(x), 2) for x in p_rec],
                           err_mm=round(1000 * err3, 4),
                           tilt_deg=round(math.degrees(math.acos(np.clip(-Rt[2, 2], -1, 1))), 2)))
    errs_a = [r["err_mm"] for r in rows_a]

    # ---------- (b) rendered: 10 random hover poses, real wrist renders ----------
    rows_b = []
    rng = np.random.default_rng(11)
    tiles = []
    for k in range(10):
        sim.reset(0)
        sim.park()
        tgt = np.array([yb[0] + rng.uniform(-0.022, 0.022), yb[1] + rng.uniform(-0.022, 0.022),
                        rng.uniform(0.103, 0.125)])
        # move physically to the hover pose (first move from park via DualPiperIK, then local)
        ik.move_to("L", tgt, 0.0, grip_open=1.0)
        tcp, Rt = sim.tcp()
        im = sim.render("L_wristcam")
        det = core.detect_wrist_block(im)
        p_true = Rt.T @ (block_top - tcp)
        row = dict(k=k, tcp_pos=[round(float(x), 4) for x in tcp], tilt_deg=round(math.degrees(math.acos(np.clip(-Rt[2, 2], -1, 1))), 2),
                   found=bool(det is not None))
        if det is not None:
            p_rec = core.pixel_relative_tcp(det["u"], det["v"], tcp, Rt, core.BLOCK_TOP_Z)
            # the relative xy offset (the quantity the servo uses) is measured against the
            # block top-face centre (what the bbox centre of the top face corresponds to)
            err_xy = float(np.linalg.norm(p_rec[:2] - p_true[:2]))
            err3 = float(np.linalg.norm(p_rec - p_true))
            row.update(uv=[round(det["u"], 2), round(det["v"], 2)], area=int(det["area"]), clipped=bool(det["clipped"]),
                       rel_true_mm=[round(1000 * float(x), 2) for x in p_true],
                       rel_recon_mm=[round(1000 * float(x), 2) for x in p_rec],
                       err_xy_mm=round(1000 * err_xy, 3), err_3d_mm=round(1000 * err3, 3))
            # annotate tile: green cross = measured bbox centre; white x = truth projection via model cam pose
            cam_pos, cam_R = d.cam_xpos[sim.cid["L_wristcam"]].copy(), d.cam_xmat[sim.cid["L_wristcam"]].reshape(3, 3)
            ut, vt, _ = core.project_point(cam_pos, cam_R, core.WRIST_FY, block_top)
            pil = Image.fromarray(im).resize((320, 240))
            dr = ImageDraw.Draw(pil)
            x0, y0, x1, y1 = det["bbox"]
            dr.rectangle([x0 / 2, y0 / 2, x1 / 2, y1 / 2], outline=(0, 255, 255), width=2)
            dr.line([det["u"] / 2 - 6, det["v"] / 2, det["u"] / 2 + 6, det["v"] / 2], fill=(0, 255, 0), width=2)
            dr.line([det["u"] / 2, det["v"] / 2 - 6, det["u"] / 2, det["v"] / 2 + 6], fill=(0, 255, 0), width=2)
            dr.line([ut / 2 - 5, vt / 2 - 5, ut / 2 + 5, vt / 2 + 5], fill=(255, 255, 255), width=1)
            dr.line([ut / 2 - 5, vt / 2 + 5, ut / 2 + 5, vt / 2 - 5], fill=(255, 255, 255), width=1)
            dr.text((6, 4), f"k={k} err_xy={row['err_xy_mm']:.2f}mm", fill=(255, 255, 255))
            tiles.append(pil)
        else:
            row.update(err_xy_mm=None, err_3d_mm=None)
        rows_b.append(row)
    errs_b = [r["err_xy_mm"] for r in rows_b if r.get("err_xy_mm") is not None]
    # montage 5x2
    if tiles:
        mont = Image.new("RGB", (320 * 5, 240 * 2), (0, 0, 0))
        for i, t in enumerate(tiles):
            mont.paste(t, (320 * (i % 5), 240 * (i // 5)))
        mont.save(OUT_FIG)

    out = dict(
        description="Wrist eye-in-hand relative measurement self-check: project known block top-centre into wrist "
                    "camera at random TCP poses, invert pixel -> block position in TCP frame using only FK + fixed "
                    "mounting extrinsic (R_REL, P_REL) + known block-top plane height.",
        mounting_extrinsic=dict(R_rel_tcp_from_cam=core.R_REL.tolist(), p_rel_cam_in_tcp_m=core.P_REL.tolist(),
                                wrist_fovy_deg=core.WRIST_FOVY, fy_px=core.WRIST_FY, cx=core.CX, cy=core.CY,
                                model_vs_fk_consistency=ext),
        analytic_roundtrip=dict(n=len(rows_a), err_mm_max=round(max(errs_a), 4), err_mm_mean=round(float(np.mean(errs_a)), 4),
                                threshold_mm=2.0, passed=bool(max(errs_a) < 2.0), rows=rows_a),
        rendered_check=dict(n=len(rows_b), found=int(sum(r["found"] for r in rows_b)),
                            err_xy_mm_max=round(max(errs_b), 3) if errs_b else None,
                            err_xy_mm_mean=round(float(np.mean(errs_b)), 3) if errs_b else None,
                            threshold_mm=2.0, passed=bool(errs_b and max(errs_b) < 2.0), rows=rows_b),
        overdetermined_formula="x_tcp=(tcp_z-0.0494)*(u-cx)/fy ; y_tcp=(tcp_z-0.0494)*(v-cy)/fy (vertical gripper)",
    )
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("analytic_roundtrip", "rendered_check")}, indent=1, ensure_ascii=False))
    print("analytic: max %.4f mm mean %.4f mm passed %s" % (out["analytic_roundtrip"]["err_mm_max"], out["analytic_roundtrip"]["err_mm_mean"], out["analytic_roundtrip"]["passed"]))
    print("rendered: found %d/%d max %.3f mm mean %.3f mm passed %s" % (out["rendered_check"]["found"], len(rows_b), out["rendered_check"]["err_xy_mm_max"], out["rendered_check"]["err_xy_mm_mean"], out["rendered_check"]["passed"]))
    for r in rows_b:
        print("  ", r["k"], "tilt", r["tilt_deg"], "uv", r.get("uv"), "area", r.get("area"), "err_xy", r.get("err_xy_mm"))
    sim.close()


if __name__ == "__main__":
    main()
