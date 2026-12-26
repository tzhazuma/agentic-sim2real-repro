# -*- coding: utf-8 -*-
"""Projection/unprojection self-check: render small magenta marker spheres at
known world coordinates, detect their pixel centroids and compare with the
analytic pinhole projection.  Must pass (<2 px) before the formal experiment."""
import sys, os, math, json
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import perception_p1c as perc
from scene_p1c import ORIG_XML, MESH_DIR, DERIVED_DIR

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环"
FIG = os.path.join(ROOT, "figs"); DATA = os.path.join(ROOT, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DATA, exist_ok=True)

POINTS = [(-0.300, -0.120, 0.030), (-0.300, 0.140, 0.050), (-0.120, -0.245, 0.020),
          (0.050, -0.250, 0.040), (0.330, 0.140, 0.040), (0.280, 0.240, 0.050)]
RADIUS = 0.006


def build_check_xml():
    txt = open(ORIG_XML, encoding="utf-8").read()
    txt = txt.replace('meshdir="meshes"', 'meshdir="%s"' % MESH_DIR.replace("\\", "/"))
    extra = "".join(
        '<geom name="chk%d" type="sphere" size="%.4f" pos="%.4f %.4f %.4f" rgba="1 0 1 1" '
        'contype="0" conaffinity="0"/>' % (i, RADIUS, x, y, z) for i, (x, y, z) in enumerate(POINTS))
    txt = txt.replace('<camera name="topcam"', extra + '\n    <camera name="topcam"')
    p = os.path.join(DERIVED_DIR, "tmp_selfcheck_markers.xml")
    open(p, "w", encoding="utf-8").write(txt)
    return p


def main():
    xml = build_check_xml()
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    # park both arms out of the topcam view (same initial pose as the experiments)
    for side in ("L", "R"):
        for j in range(1, 7):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{j}")
            d.qpos[m.jnt_qposadr[jid]] = math.radians((-90.0, 0.0, -140.0, 0.0, 0.0, 0.0)[j - 1])
    mujoco.mj_forward(m, d)
    cam_pos, cam_quat, fovy = perc.topcam_pose(m)
    cam_R = np.eye(3)
    r = mujoco.Renderer(m, width=640, height=480)
    r.update_scene(d, camera="topcam"); im = r.render().copy(); r.close()
    a = im.astype(np.float32)
    mask = (a[..., 0] > 140) & (a[..., 2] > 140) & (a[..., 1] < 90)
    lab, n = ndi.label(mask)
    rows = []
    pil = Image.fromarray(im).convert("RGB"); dr = ImageDraw.Draw(pil)
    for i, (x, y, z) in enumerate(POINTS):
        u_exp, v_exp, dep = perc.project_point(cam_pos, cam_R, fovy, [x, y, z])
        # analytic roundtrip
        pw = perc.unproject_pixel(cam_pos, cam_R, fovy, u_exp, v_exp, z)
        rt_mm = 1000.0 * float(np.hypot(pw[0] - x, pw[1] - y))
        # nearest detected magenta component
        best = None
        for k in range(1, n + 1):
            ys, xs = np.where(lab == k)
            uc, vc = float(xs.mean()), float(ys.mean())
            dd = math.hypot(uc - u_exp, vc - v_exp)
            if best is None or dd < best[0]:
                best = (dd, uc, vc, len(xs))
        ddpx, uc, vc, area = best
        pw_det = perc.unproject_pixel(cam_pos, cam_R, fovy, uc, vc, z)
        det_mm = 1000.0 * float(np.hypot(pw_det[0] - x, pw_det[1] - y))
        rows.append(dict(i=i, world=[x, y, z], exp_uv=[round(u_exp, 3), round(v_exp, 3)],
                         det_uv=[round(uc, 3), round(vc, 3)], px_err=round(ddpx, 3),
                         unproj_rt_err_mm=round(rt_mm, 6), det_unproj_err_mm=round(det_mm, 3),
                         area=int(area)))
        dr.ellipse([u_exp - 4, v_exp - 4, u_exp + 4, v_exp + 4], outline=(0, 255, 255), width=2)
        dr.line([uc - 8, vc, uc + 8, vc], fill=(255, 255, 0), width=2)
        dr.line([uc, vc - 8, uc, vc + 8], fill=(255, 255, 0), width=2)
    pil.save(os.path.join(FIG, "selfcheck_projection_markers.png"))
    max_px = max(r_["px_err"] for r_ in rows)
    mean_px = float(np.mean([r_["px_err"] for r_ in rows]))
    out = dict(n_points=len(rows), max_px_err=round(max_px, 3), mean_px_err=round(mean_px, 3),
               threshold_px=2.0, passed=bool(max_px < 2.0), rows=rows)
    json.dump(out, open(os.path.join(DATA, "selfcheck_projection.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))
    if os.path.exists(xml):
        os.remove(xml)


if __name__ == "__main__":
    main()
