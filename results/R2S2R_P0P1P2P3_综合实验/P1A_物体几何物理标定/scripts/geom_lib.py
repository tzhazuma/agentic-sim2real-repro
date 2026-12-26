# -*- coding: utf-8 -*-
"""2.5D 真实轮廓刚体生成库：
- 面包: 由实测轮廓拟合 N 个沿长轴排列、沿宽轴/高轴圆润的椭球(overlapping ellipsoids) 组成复合刚体
- 蓝积木: 由实测顶面轮廓拆成 3 个盒子(主脊+双凸齿)组成凹/T 形复合刚体
同时提供 XML 片段生成与原始场景 XML 改写工具(只写新文件,不修改导出目录)。"""
import json, math, os
import numpy as np

OUT = r"C:\Users\tzh03\Downloads\复现结果\P1A_物体几何物理标定"
EXPORT = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
CONTOURS = json.load(open(os.path.join(OUT, "data", "contours.json"), encoding="utf-8"))


def rot2(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


# ---------------- bread profile ----------------
def bread_local_polygon():
    info = CONTOURS["bread"]["info"]
    P = np.array(CONTOURS["bread"]["contour_world_m"])
    c = np.array(info["centroid_m"])
    long = np.array(info["long_axis_vec"])
    long = long / np.linalg.norm(long)
    short = np.array([-long[1], long[0]])
    loc = np.column_stack([(P - c) @ long, (P - c) @ short])
    return loc, long, short


def profile_from_convex_polygon(poly, xs):
    """upper/lower y envelope of convex polygon at given x positions."""
    yhi, ylo = [], []
    n = len(poly)
    for x in xs:
        ys = []
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            if (a[0] - x) * (b[0] - x) <= 0 and abs(b[0] - a[0]) > 1e-12:
                t = (x - a[0]) / (b[0] - a[0])
                if 0 <= t <= 1:
                    ys.append(a[1] + t * (b[1] - a[1]))
        if ys:
            yhi.append(max(ys)); ylo.append(min(ys))
        else:
            yhi.append(np.nan); ylo.append(np.nan)
    return np.array(yhi), np.array(ylo)


def fit_bread_ellipsoids(N=7, H=0.048, seed=0):
    from scipy.optimize import least_squares
    loc, long, short = bread_local_polygon()
    xs = np.linspace(loc[:, 0].min(), loc[:, 0].max(), 160)
    yhi, ylo = profile_from_convex_polygon(loc, xs)
    ok = ~np.isnan(yhi)
    xs, yhi, ylo = xs[ok], yhi[ok], ylo[ok]
    xmin, xmax = xs.min(), xs.max()
    # parameter vector per ellipsoid: cx, cy, rx, ry
    sp = (xmax - xmin - 0.03) / max(N - 1, 1)
    p0 = []
    lb = []; ub = []
    for i in range(N):
        cx = xmin + 0.015 + (i * sp if N > 1 else 0)
        if i == N - 1:
            cx = xmax - 0.015
        cy = 0.0
        rx = 0.020
        ry = 0.024
        p0 += [cx, cy, rx, ry]
        lb += [xmin - 0.002, -0.015, 0.011, 0.008]
        ub += [xmax + 0.002, 0.015, 0.034, 0.045]
    p0 = np.array(p0)
    # fix last center start? allow free, add ordering penalty via residual

    def unpack(p):
        return p.reshape(N, 4)

    def env(p):
        E = unpack(p)
        hi = np.full_like(xs, -1e9); lo = np.full_like(xs, 1e9)
        for cx, cy, rx, ry in E:
            u = (xs - cx) / rx
            inside = np.abs(u) <= 1.0
            f = np.sqrt(np.clip(1 - u * u, 0, None))
            hi = np.where(inside, np.maximum(hi, cy + ry * f), hi)
            lo = np.where(inside, np.minimum(lo, cy - ry * f), lo)
        return hi, lo

    def resid(p):
        E = unpack(p)
        hi, lo = env(p)
        r_hi = np.where(hi < -1e8, 0.05, hi - yhi)
        r_lo = np.where(lo > 1e8, -0.05, ylo - lo)
        # 覆盖不足重点惩罚 (collider 不应小于真实轮廓)
        under_h = np.maximum(yhi - np.where(hi < -1e8, -1, hi), 0)
        under_l = np.maximum(np.where(lo > 1e8, 1, lo) - ylo, 0)
        # 过长惩罚
        r_x = np.array([max(0.0, (E[0, 0] - E[0, 2]) - xmin),
                        max(0.0, xmax - (E[-1, 0] + E[-1, 2]))])
        # 相邻间距保证连续/重叠
        order_pen = np.diff(np.sort(E[:, 0]))
        r_ord = np.minimum(order_pen - 0.006, 0.0)
        return np.concatenate([r_hi, r_lo, 2.5 * under_h, 2.5 * under_l, 5 * r_x, 5 * r_ord])

    sol = least_squares(resid, p0, bounds=(lb, ub), max_nfev=4000, xtol=1e-12, ftol=1e-12)
    E = unpack(sol.x)
    hi, lo = env(sol.x)
    over = np.maximum(hi - yhi, ylo - lo)
    under = np.maximum(yhi - hi, lo - ylo)
    fit_err = {
        "max_over_mm": float(over.max() * 1000),
        "mean_over_mm": float(np.mean(over) * 1000),
        "max_under_mm": float(under.max() * 1000),
        "rms_mm": float(np.sqrt(np.mean((hi - yhi) ** 2 + (lo - ylo) ** 2) / 2) * 1000),
    }
    ellipsoids = []
    for (cx, cy, rx, ry) in E:
        ellipsoids.append([float(cx), float(cy), float(rx), float(ry), H / 2.0])
    return {"ellipsoids": ellipsoids, "fit_err": fit_err, "profile": {"xs": xs.tolist(), "yhi": yhi.tolist(), "ylo": ylo.tolist()},
            "H": H}


def bread_geom_xml(name, fit, yaw_deg, pos, mu, rgba="0.90 0.66 0.30 1", mass=0.09, friction_rot="0.05 0.01"):
    info = CONTOURS["bread"]["info"]
    L, W, H = info["L_m"], info["W_m"], info["height_m"]
    # yaw_deg: angle of local x (long axis) in world
    h = H / 2.0
    geoms = []
    for k, (cx, cy, rx, ry, rz) in enumerate(fit["ellipsoids"]):
        geoms.append(
            f'<geom name="{name}_e{k}" type="ellipsoid" pos="{cx:.5f} {cy:.5f} {h:.5f}" size="{rx:.5f} {ry:.5f} {rz:.5f}" '
            f'rgba="{rgba}" friction="{mu:.3f} {friction_rot}"/>')
    # inertia of bounding box (union approx)
    Ix = mass / 12.0 * (W * W + H * H)
    Iy = mass / 12.0 * (L * L + H * H)
    Iz = mass / 12.0 * (L * L + W * W)
    qw, qz = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    body = (f'<body name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} 0.0" quat="{qw:.6f} 0 0 {qz:.6f}">'
            f'<freejoint/><inertial pos="0 0 {h:.5f}" mass="{mass}" diaginertia="{Ix:.7f} {Iy:.7f} {Iz:.7f}"/>'
            + "".join(geoms) + '</body>')
    return body


def blue_geom_xml(name, mu, rgba="0.05 0.34 0.76 1", mass=0.08, friction_rot="0.05 0.01"):
    b = CONTOURS["blue_block"]["info"]
    boxes = b["boxes_local_uv_m"]
    H = b["height_m"]
    de = math.degrees(math.atan2(b["ey_w"][1], b["ey_w"][0]))
    dx = math.degrees(math.atan2(b["ex_w"][1], b["ex_w"][0]))
    yaw_deg = b["frame_ex_deg_world"]
    geoms = []
    for k, (u, v, hu, hv) in enumerate(boxes):
        # 本地右手系: x=ex_w, y=perp(ex_w)= -ey_w (因为图像 v 轴朝下)
        geoms.append(
            f'<geom name="{name}_b{k}" type="box" pos="{u:.5f} {-v:.5f} {H/2:.5f}" size="{hu:.5f} {hv:.5f} {H/2:.5f}" '
            f'rgba="{rgba}" friction="{mu:.3f} {friction_rot}"/>')
    Ix = mass / 12.0 * (b["total_l_m"] ** 2 + H * H)
    Iy = mass / 12.0 * (b["total_w_m"] ** 2 + H * H)
    Iz = mass / 12.0 * (b["total_w_m"] ** 2 + b["total_l_m"] ** 2)
    qw, qz = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    cx, cy = b["centroid_m"]
    body = (f'<body name="{name}" pos="{cx:.5f} {cy:.5f} 0.0" quat="{qw:.6f} 0 0 {qz:.6f}">'
            f'<freejoint/><inertial pos="0 0 {H/2:.5f}" mass="{mass}" diaginertia="{Ix:.7f} {Iy:.7f} {Iz:.7f}"/>'
            + "".join(geoms) + '</body>')
    return body


# ---------------- XML rewriting ----------------
def base_scene_xml(task_xml_name):
    return open(os.path.join(EXPORT, task_xml_name), encoding="utf-8").read()


def patch_scene(xml, meshdir_abs=None, finger_range=0.04, pad_mu=None, bread_body_xml=None,
                blue_body_xml=None, bread_mu=None, bread_geom_patch=None):
    if meshdir_abs is None:
        meshdir_abs = EXPORT.replace("\\", "/") + "/meshes"
    xml = xml.replace('meshdir="meshes"', f'meshdir="{meshdir_abs}"')
    xml = xml.replace('file="../meshes/', 'file="')
    if finger_range is not None:
        old_r = 0.035 if 'range="0 0.035"' in xml else 0.04
        xml = xml.replace(f'range="0 {old_r}"', f'range="0 {finger_range}"').replace(f'range="-{old_r} 0"', f'range="-{finger_range} 0"')
    if pad_mu is not None:
        import re
        xml = re.sub(r'(name="[LR]_pad[78]"[^/]*?friction=")[0-9.]+', lambda m: m.group(1) + f"{pad_mu:.3f}", xml)
    if bread_body_xml is not None:
        import re
        xml = re.sub(r'<body name="bread"[^>]*>.*?</body>', lambda m: bread_body_xml, xml, count=1, flags=re.S)
    if blue_body_xml is not None:
        import re
        xml = re.sub(r'<body name="blue_block"[^>]*>.*?</body>', lambda m: blue_body_xml, xml, count=1, flags=re.S)
    return xml
