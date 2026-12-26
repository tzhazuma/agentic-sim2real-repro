# -*- coding: utf-8 -*-
"""Sweep pre-grasp hover poses (lateral offset + height) to find reachable poses
where the wrist camera sees the target block lit (not under gripper shadow)."""
import sys, os, math, json, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK

ORIG = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
MESH = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\meshes"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"
WZ, WF = 0.105, 60.0

base = open(ORIG, encoding="utf-8").read().replace('meshdir="meshes"', 'meshdir="%s"' % MESH.replace("\\", "/"))
for side in ("L", "R"):
    tag = '<body name="%s_link6"' % side
    i = base.index(tag); e = base.index(">", i) + 1
    base = base[:e] + '<camera name="%s_wcam" pos="0 0 %.4f" quat="0 1 0 0" fovy="%.1f"/>' % (side, WZ, WF) + base[e:]
TMP = os.path.join(OUT, "_tmp_sweep.xml"); open(TMP, "w", encoding="utf-8").write(base)

PARK = [-90, 0, -140, 0, 0, 0]
def park(ik):
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians(PARK[i]); ik.d.qpos[ik.qadr[s][i]] = q; ik.d.ctrl[ik.aid[s][i]] = q
    mujoco.mj_forward(ik.m, ik.d)

def color_mask(im, kind):
    a = im.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if kind == "yellow":
        return (R > 130) & (G > 95) & (G / (R + 1) > 0.62) & (G / (R + 1) < 0.95) & (B < 0.4 * R) & (R - B > 90)
    else:
        return (R > 130) & (G > 35) & (G / (R + 1) > 0.27) & (G / (R + 1) < 0.60) & (B < 0.35 * R) & (R - G > 70)

def proj_cam(cam_pos, cam_R, fovy, pw):
    c = cam_pos; R = cam_R
    pc = R.T @ (np.asarray(pw) - c)
    depth = -pc[2]
    fy = 240.0 / math.tan(math.radians(fovy) / 2.0)
    return 320 + fy * pc[0] / depth, 240 - fy * pc[1] / depth, depth

t0 = time.time()
rows = []
for side, bname, kind, offsets in [
    ("L", "yellow_block", "yellow", [0.03, 0.06, 0.09, 0.12, -0.04]),
    ("R", "orange_block", "orange", [-0.03, -0.06, -0.09, -0.12, 0.04]),
]:
    for dx in offsets:
        for z in [0.14, 0.18, 0.22]:
            m = mujoco.MjModel.from_xml_path(TMP); d = mujoco.MjData(m)
            ik = DualPiperIK(m, d); ik.init_home(); park(ik)
            bp = ik.body_pos(bname).copy()
            tgt = [bp[0] + dx, bp[1], z]
            ok, err = ik.move_to(side, tgt, jaw_angle_deg=0.0, grip_open=1.0)
            tcp = d.site_xpos[ik.sid[side]].copy()
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"{side}_wcam")
            r = mujoco.Renderer(m, width=640, height=480)
            r.update_scene(d, camera=cid)
            im = r.render().copy(); r.close()
            mask = color_mask(im, kind)
            ys, xs = np.where(mask)
            area = int(mask.sum())
            # expected top-face projected area & centroid
            hx = 0.0233 if kind == "yellow" else 0.0298
            hy = 0.0280 if kind == "yellow" else 0.0286
            zt = 0.0514 if kind == "yellow" else 0.055
            cxs = [bp[0] - hx, bp[0] + hx]; cys = [bp[1] - hy, bp[1] + hy]
            corners = [[cx, cy, zt] for cx in cxs for cy in cys]
            cpx = [proj_cam(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), WF, p) for p in corners]
            ucs = [p[0] for p in cpx]; vcs = [p[1] for p in cpx]
            exp_area = max(1.0, (max(ucs) - min(ucs)) * (max(vcs) - min(vcs)))
            exp_u = (min(ucs) + max(ucs)) / 2; exp_v = (min(vcs) + max(vcs)) / 2
            uc = float(xs.mean()) if len(xs) else np.nan; vc = float(ys.mean()) if len(ys) else np.nan
            # world unproject detected centroid at zt
            cam_R = d.cam_xmat[cid].reshape(3, 3); cam_p = d.cam_xpos[cid]
            fy = 240.0 / math.tan(math.radians(WF) / 2)
            ray = cam_R @ np.array([(uc - 320) / fy, -(vc - 240) / fy, -1.0]) if len(xs) else np.zeros(3)
            tt = (zt - cam_p[2]) / ray[2] if len(xs) and abs(ray[2]) > 1e-9 else np.nan
            wp = cam_p + tt * ray if len(xs) else np.full(3, np.nan)
            werr = float(np.hypot(wp[0] - bp[0], wp[1] - bp[1])) * 1000 if len(xs) else np.nan
            row = dict(side=side, dx=dx, z=z, ok=bool(ok), ik_err_mm=round(float(err) * 1000, 1),
                       tcp=[round(float(v), 3) for v in tcp],
                       n_px=area, exp_area=int(exp_area), coverage=round(area / exp_area, 2),
                       det_uv=[round(uc, 1), round(vc, 1)], exp_uv=[round(exp_u, 1), round(exp_v, 1)],
                       det_err_px=round(float(np.hypot(uc - exp_u, vc - exp_v)), 1) if len(xs) else None,
                       det_err_mm=round(werr, 1) if len(xs) else None,
                       in_frame=bool(len(xs) > 0))
            rows.append(row)
            print(json.dumps(row), flush=True)
            if dx in (0.09, -0.09) and z in (0.14, 0.22) and len(xs):
                Image.fromarray(im).save(os.path.join(OUT, f"sweep_{side}_dx{dx:+.2f}_z{z:.2f}.png"))
json.dump(rows, open(os.path.join(OUT, "sweep_offsets.json"), "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
