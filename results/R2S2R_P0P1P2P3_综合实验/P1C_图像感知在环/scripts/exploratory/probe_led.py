# -*- coding: utf-8 -*-
"""Probe: wrist camera + co-located LED fill light; reachability from park vs home."""
import sys, os, math, json, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK

ORIG = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
MESH = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\meshes"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\figs\probe"
WZ, WF = 0.110, 55.0

base = open(ORIG, encoding="utf-8").read().replace('meshdir="meshes"', 'meshdir="%s"' % MESH.replace("\\", "/"))
for side in ("L", "R"):
    tag = '<body name="%s_link6"' % side
    i = base.index(tag); e = base.index(">", i) + 1
    ins = ('<camera name="%s_wcam" pos="0 0 %.4f" quat="0 1 0 0" fovy="%.1f"/>' % (side, WZ, WF) +
           '<light name="%s_wlight" pos="0 0 %.4f" diffuse="0.75 0.75 0.75" ambient="0.12 0.12 0.12" specular="0.0 0.0 0.0" castshadow="false"/>' % (side, WZ))
    base = base[:e] + ins + base[e:]
TMP = os.path.join(OUT, "_tmp_led.xml"); open(TMP, "w", encoding="utf-8").write(base)

PARK = [-90, 0, -140, 0, 0, 0]
def park(ik):
    for s in ("L", "R"):
        for i in range(6):
            q = math.radians(PARK[i]); ik.d.qpos[ik.qadr[s][i]] = q; ik.d.ctrl[ik.aid[s][i]] = q
    mujoco.mj_forward(ik.m, ik.d)

def color_mask(im, kind):
    a = im.astype(np.float32); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if kind == "yellow":
        return (R > 130) & (G > 95) & (G / (R + 1) > 0.62) & (G / (R + 1) < 0.95) & (B < 0.4 * R) & (R - B > 90)
    return (R > 130) & (G > 35) & (G / (R + 1) > 0.27) & (G / (R + 1) < 0.60) & (B < 0.35 * R) & (R - G > 70)

def proj_cam(cam_pos, cam_R, fovy, pw):
    pc = cam_R.T @ (np.asarray(pw) - cam_pos); depth = -pc[2]
    fy = 240.0 / math.tan(math.radians(fovy) / 2.0)
    return 320 + fy * pc[0] / depth, 240 - fy * pc[1] / depth, depth

for side, bname, kind, offs in [("L", "yellow_block", "yellow", [0.0, 0.03, 0.05]), ("R", "orange_block", "orange", [0.0, -0.03, -0.05])]:
    for start in ["park", "home"]:
        for dx in offs:
            for z in [0.14, 0.18, 0.20, 0.22]:
                m = mujoco.MjModel.from_xml_path(TMP); d = mujoco.MjData(m)
                ik = DualPiperIK(m, d); ik.init_home()
                if start == "park":
                    park(ik)
                bp = ik.body_pos(bname).copy()
                ok, err = ik.move_to(side, [bp[0] + dx, bp[1], z], jaw_angle_deg=0.0, grip_open=1.0)
                tcp = d.site_xpos[ik.sid[side]].copy()
                cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"{side}_wcam")
                r = mujoco.Renderer(m, width=640, height=480); r.update_scene(d, camera=cid)
                im = r.render().copy(); r.close()
                mask = color_mask(im, kind); ys, xs = np.where(mask); area = int(mask.sum())
                hx, hy, zt = (0.0233, 0.0280, 0.0514) if kind == "yellow" else (0.0298, 0.0286, 0.055)
                corners = [[bp[0] + sx * hx, bp[1] + sy * hy, zt] for sx in (-1, 1) for sy in (-1, 1)]
                cpx = [proj_cam(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), WF, p) for p in corners]
                ucs = [p[0] for p in cpx]; vcs = [p[1] for p in cpx]
                exp_area = max(1.0, (max(ucs) - min(ucs)) * (max(vcs) - min(vcs)))
                exp_u = (min(ucs) + max(ucs)) / 2; exp_v = (min(vcs) + max(vcs)) / 2
                uc = float(xs.mean()) if len(xs) else np.nan; vc = float(ys.mean()) if len(ys) else np.nan
                print(json.dumps(dict(side=side, start=start, dx=dx, z=z, ok=bool(ok), err_mm=round(float(err) * 1000, 1),
                                      tcp=[round(float(v), 3) for v in tcp], cov=round(area / exp_area, 2),
                                      det=[round(uc, 1), round(vc, 1)], exp=[round(exp_u, 1), round(exp_v, 1)],
                                      err_px=round(float(np.hypot(uc - exp_u, vc - exp_v)), 1) if len(xs) else None)), flush=True)
                if start == "park" and dx == 0.0 and z in (0.14, 0.20):
                    Image.fromarray(im).save(os.path.join(OUT, f"led_{side}_park_dx0_z{int(z*100)}.png"))
                if start == "home" and dx == 0.0 and z in (0.14, 0.20):
                    Image.fromarray(im).save(os.path.join(OUT, f"led_{side}_home_dx0_z{int(z*100)}.png"))
                if start == "home" and dx != 0.0 and z == 0.20 and ok:
                    Image.fromarray(im).save(os.path.join(OUT, f"led_{side}_home_dx{dx:+.2f}_z{int(z*100)}.png"))
