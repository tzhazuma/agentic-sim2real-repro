# -*- coding: utf-8 -*-
"""从 episode_000000 的 top_s0.jpg 颜色分割提取面包与蓝积木真实外轮廓(像素->世界米)，
并做相机透视还原(物体有高度，顶视轮廓会沿径向被"外扩")，输出 2.5D 几何参数。
输出: data/contours.json, data/segment_overlay*.png"""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SRC = r"C:\Users\tzh03\piper_extract_local"
OUT = r"C:\Users\tzh03\Downloads\复现结果\P1A_物体几何物理标定"
MAN = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\scenes_manifest.json"
man = json.load(open(MAN, encoding="utf-8"))
VIEW = man["view"]
CZ = VIEW["cz"]
FY = 240.0 / math.tan(math.radians(VIEW["fovy_deg"]) / 2.0)


def px_to_world(u, v, z_plane):
    t = (z_plane - CZ) / (-1.0)
    return ((u - 320.0) / FY * t, (240.0 - v) / FY * t)


def world_to_px(x, y, z_plane):
    t = CZ - z_plane
    return 320.0 + FY * x / t, 240.0 - FY * y / t


def largest_comp(mask):
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def clean_mask(mask, close_r=3, open_r=1):
    yy, xx = np.ogrid[-close_r:close_r + 1, -close_r:close_r + 1]
    m = ndimage.binary_closing(mask, structure=xx * xx + yy * yy <= close_r * close_r)
    m = ndimage.binary_fill_holes(m)
    if open_r:
        yy, xx = np.ogrid[-open_r:open_r + 1, -open_r:open_r + 1]
        m = ndimage.binary_opening(m, structure=xx * xx + yy * yy <= open_r * open_r)
    return m


def convex_hull_2d(points):
    pts = sorted(set((float(x), float(y)) for x, y in points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1])


def clip_halfplane(poly, n, h):
    out = []
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        da, db = a @ n - h, b @ n - h
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (da > 0 > db):
            t = da / (da - db)
            out.append(a + t * (b - a))
    return np.array(out)


# ---------------- bread ----------------
im_b = Image.open(os.path.join(SRC, "put_bread_inside_the_basket_new_episode_000000", "top_s0.jpg"))
a = np.asarray(im_b).astype(int)
r, g, b = a[..., 0], a[..., 1], a[..., 2]
mask_b = (r > 165) & (g > 90) & (b < 165) & (r - b > 55) & (g - b > 15) & (r >= g)
mask_b[:, :440] = False
mask_b = largest_comp(clean_mask(mask_b, 3, 1))
ys, xs = np.nonzero(mask_b)
print("bread mask px:", mask_b.sum(), "bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max())

Z_MID, H_BREAD = 0.024, 0.048
f_obs = (CZ - Z_MID) / FY
P_obs_px = convex_hull_2d(np.column_stack([xs, ys]).astype(float))
P_obs_w = np.column_stack([(P_obs_px[:, 0] - 320) * f_obs, (240 - P_obs_px[:, 1]) * f_obs])
# 顶视轮廓 = union_{z in [0,H]} s(z)*F, s(z)=(cz-zmid)/(cz-z). 用支撑函数半平面求逆还原真实底面 F。
s0, sH = (CZ - Z_MID) / CZ, (CZ - Z_MID) / (CZ - H_BREAD)
C0 = P_obs_w.mean(0)
poly = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
for ang in np.linspace(0, 2 * math.pi, 360, endpoint=False):
    n = np.array([math.cos(ang), math.sin(ang)])
    h = (P_obs_w @ n).max()
    hF = h / (sH if (n @ C0) > 0 else s0)
    poly = clip_halfplane(poly, n, hF)
bread_world = poly

x, y = bread_world[:, 0], bread_world[:, 1]
x1, y1 = np.roll(x, -1), np.roll(y, -1)
cr = x * y1 - x1 * y
A = cr.sum() / 2
cx, cy = ((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)
x, y = x - cx, y - cy
x1, y1 = np.roll(x, -1), np.roll(y, -1)
cr = x * y1 - x1 * y
Ixx = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12 / A
Iyy = ((y * y + y * y1 + y1 * y1) * cr).sum() / 12 / A
Ixy = ((2 * x * y + x * y1 + x1 * y + 2 * x1 * y1) * cr).sum() / 24 / A
_, Vv = np.linalg.eigh(np.array([[Ixx, Ixy], [Ixy, Iyy]]))
long_axis = Vv[:, 1] * (1 if Vv[0, 1] > 0 else -1)
short_axis = Vv[:, 0]
rel = bread_world - np.array([cx, cy])
pl, ps = rel @ long_axis, rel @ short_axis
bread_info = {
    "centroid_m": [float(cx), float(cy)],
    "long_axis_deg_world": float(math.degrees(math.atan2(long_axis[1], long_axis[0]))),
    "long_axis_vec": [float(long_axis[0]), float(long_axis[1])],
    "short_axis_vec": [float(short_axis[0]), float(short_axis[1])],
    "L_m": float(pl.max() - pl.min()),
    "W_m": float(ps.max() - ps.min()),
    "area_m2": float(abs(A)),
    "height_m": H_BREAD,
    "obs_silhouette_area_m2": float(mask_b.sum() * f_obs * f_obs),
    "obs_centroid_m": [float(C0[0]), float(C0[1])],
    "note": "顶视轮廓按支撑函数沿径向反向还原到高度区间[0,0.048]的最大截面; 未做还原时该轮廓长宽高估约1cm",
}
print("bread true: centroid", bread_info["centroid_m"], "long_deg", round(bread_info["long_axis_deg_world"], 2),
      "L", round(bread_info["L_m"], 4), "W", round(bread_info["W_m"], 4), "area cm2", round(bread_info["area_m2"] * 1e4, 2))

# ---------------- blue block (top face only) ----------------
im_k = Image.open(os.path.join(SRC, "put_block_in_bag_episode_000000", "top_s0.jpg"))
a2 = np.asarray(im_k).astype(float)
r2, g2, b2 = a2[..., 0], a2[..., 1], a2[..., 2]
score = np.clip((b2 - 120) / 60, 0, 1) * np.clip((b2 - r2 - 25) / 30, 0, 1) * np.clip((b2 - g2 - 5) / 20, 0, 1)
mask_k = score > 0.5
mask_k[:, :480] = False
mask_k[:270, :] = False
mask_k[360:, :] = False
mask_k = ndimage.gaussian_filter(mask_k.astype(float), 1.2) > 0.5
mask_k = largest_comp(mask_k)
yk, xk = np.nonzero(mask_k)
Z_TOP_K, H_K = 0.035, 0.035
f_k = (CZ - Z_TOP_K) / FY
cxk, cyk = float(xk.mean()), float(yk.mean())
P0 = np.column_stack([xk - cxk, yk - cyk]).astype(float)

best = None
for deg in np.arange(-90, 90, 0.25):
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    X = P0[:, 0] * c + P0[:, 1] * s
    Y = -P0[:, 0] * s + P0[:, 1] * c
    area = (X.max() - X.min()) * (Y.max() - Y.min())
    if best is None or area < best[0]:
        best = (area, deg, X.min(), X.max(), Y.min(), Y.max())
_, rect_deg, Xmin, Xmax, Ymin, Ymax = best
th = math.radians(rect_deg)
c, s = math.cos(th), math.sin(th)
X = P0[:, 0] * c + P0[:, 1] * s
Y = -P0[:, 0] * s + P0[:, 1] * c
# local frame: u = short (X, 48.6mm), v = long (Y, 69.9mm); world unit vectors:
ex_w = np.array([c, -s])   # X axis in image (c,s) -> world (x, -v)
ey_w = np.array([-s, -c])  # Y axis in image (-s,c) -> world (x, -v)
cxw, cyw = (cxk - 320) * f_k, (240 - cyk) * f_k
# row profile along v (long axis) to locate notch/prongs
nb = 28
v_edges = np.linspace(Ymin, Ymax, nb + 1)
rows = []
for i in range(nb):
    sel = (Y >= v_edges[i]) & (Y < v_edges[i + 1])
    if sel.sum() > 3:
        rows.append((float(v_edges[i]), float(v_edges[i + 1]), float(X[sel].min()), float(X[sel].max())))
x_full_min = float(min(r[2] for r in rows))
x_full_max = float(max(r[3] for r in rows))
# 凹口行: Xmax 明显小于全宽, 且位于长轴中段(排除两端圆角)
v_lo_q, v_hi_q = np.percentile(Y, 22), np.percentile(Y, 78)
notch_rows = [r for r in rows if r[3] < x_full_min + 0.75 * (x_full_max - x_full_min)
              and r[1] > v_lo_q and r[0] < v_hi_q]
if notch_rows:
    v_notch_lo = min(r[0] for r in notch_rows)
    v_notch_hi = max(r[1] for r in notch_rows)
    x_spine_edge = float(np.median([r[3] for r in notch_rows]))
else:
    v_notch_lo = v_notch_hi = 0.5 * (Ymin + Ymax)
    x_spine_edge = x_full_max - 0.25 * (x_full_max - x_full_min)
# convert px to metres
to_m = f_k
spine_w = (x_spine_edge - x_full_min) * to_m
prong_ext = (x_full_max - x_spine_edge) * to_m
total_w = (x_full_max - x_full_min) * to_m
total_l = (Ymax - Ymin) * to_m
prong_top_len = (Ymax - v_notch_hi) * to_m
prong_bot_len = (v_notch_lo - Ymin) * to_m
notch_len = (v_notch_hi - v_notch_lo) * to_m
blue_info = {
    "centroid_m": [cxw, cyw],
    "z_top_m": Z_TOP_K,
    "height_m": H_K,
    "frame_ex_deg_world": float(math.degrees(math.atan2(ex_w[1], ex_w[0]))),  # short axis (spine width dir)
    "frame_ey_deg_world": float(math.degrees(math.atan2(ey_w[1], ey_w[0]))),  # long axis
    "ex_w": ex_w.tolist(), "ey_w": ey_w.tolist(),
    "minrect_deg_img": float(rect_deg),
    "total_w_m": float(total_w), "total_l_m": float(total_l),
    "spine_w_m": float(spine_w), "prong_ext_m": float(prong_ext),
    "prong_top_len_m": float(prong_top_len), "prong_bot_len_m": float(prong_bot_len),
    "notch_len_m": float(notch_len),
    "area_m2": float(mask_k.sum() * f_k * f_k),
    "px_area": int(mask_k.sum()),
    "px_bbox": [int(xk.min()), int(yk.min()), int(xk.max()), int(yk.max())],
    "note": "仅取亮蓝色顶面 z=0.035 的轮廓(剔除可见侧壁投影), 真实外形为带侧向凹口/双凸齿的块(类似凹字/旋转T形)",
}
print("blue true: centroid", blue_info["centroid_m"], "ex_deg", round(blue_info["frame_ex_deg_world"], 2),
      "ey_deg", round(blue_info["frame_ey_deg_world"], 2))
print("  total w x l mm", round(total_w * 1000, 1), round(total_l * 1000, 1), "spine w", round(spine_w * 1000, 1),
      "prong ext", round(prong_ext * 1000, 1), "prong top/bot", round(prong_top_len * 1000, 1), round(prong_bot_len * 1000, 1),
      "notch", round(notch_len * 1000, 1), "area cm2", round(blue_info["area_m2"] * 1e4, 2))

out = {"view": VIEW, "bread": {"info": bread_info, "contour_world_m": bread_world.tolist()},
       "blue_block": {"info": blue_info}}
json.dump(out, open(os.path.join(OUT, "data", "contours.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ---------------- visual verification ----------------
ov = Image.new("RGB", (1280, 480))
ov.paste(im_b, (0, 0))
ov.paste(im_k, (640, 0))
dr = ImageDraw.Draw(ov)


def poly_px(Pw, z):
    return [world_to_px(x, y, z) for x, y in Pw]


# bread: observed (blue) vs corrected true footprint projected back at z_mid (magenta)
obs_px = poly_px(P_obs_w, Z_MID)
dr.line(obs_px + [obs_px[0]], fill=(0, 180, 255), width=1)
dr.line(obs_px + [obs_px[0]], fill=(0, 180, 255), width=1)
dr.line([(p[0] + 640, p[1]) for p in obs_px] + [(obs_px[0][0] + 640, obs_px[0][1])], fill=(0, 180, 255), width=1)
true_px = poly_px(bread_world, Z_MID)
dr.line(true_px + [true_px[0]], fill=(255, 0, 255), width=2)
for p in true_px:
    dr.ellipse([p[0] - 1.5, p[1] - 1.5, p[0] + 1.5, p[1] + 1.5], fill=(255, 0, 255))
# blue: mask-derived boxes projected (true top face at z_top)
bx = blue_info
# local box layout in (u,v) metres relative to centroid: spine + 2 prongs
hw = bx["spine_w_m"] / 2
u0 = -hw + (bx["spine_w_m"] + bx["prong_ext_m"]) / 2 - 0.0  # center of total width so that Xmin=-total/2
u_center = 0.0  # defined below explicitly
# local coords: u along ex (X), v along ey (Y); mask local X ranges [Xmin,Xmax], Y [Ymin,Ymax]
uc = (Xmin + Xmax) / 2 * to_m
vc = (Ymin + Ymax) / 2 * to_m
boxes_uv = [
    ((x_full_min * to_m + x_spine_edge * to_m) / 2, (Ymin * to_m + Ymax * to_m) / 2, spine_w / 2, total_l / 2),
    (((x_spine_edge + x_full_max) * to_m / 2 - 0.002), ((v_notch_hi * to_m + Ymax * to_m) / 2), (prong_ext / 2 + 0.002), prong_top_len / 2),
    (((x_spine_edge + x_full_max) * to_m / 2 - 0.002), ((Ymin * to_m + v_notch_lo * to_m) / 2), (prong_ext / 2 + 0.002), prong_bot_len / 2),
]
blue_boxes_world = []
for (u, v, hu, hv) in boxes_uv:
    corners = []
    for su, sv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        uw = cxw + ex_w[0] * (u + su * hu) + ey_w[0] * (v + sv * hv)
        yw = cyw + ex_w[1] * (u + su * hu) + ey_w[1] * (v + sv * hv)
        corners.append((uw, yw))
    blue_boxes_world.append(corners)
    cp = poly_px(corners, Z_TOP_K)
    dr.line([(p[0] + 640, p[1]) for p in cp] + [(cp[0][0] + 640, cp[0][1])], fill=(255, 140, 0), width=2)
blue_info["boxes_local_uv_m"] = [[float(x) for x in row] for row in boxes_uv]
json.dump(out, open(os.path.join(OUT, "data", "contours.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
ov.save(os.path.join(OUT, "data", "segment_overlay.png"))

# zoom
z1 = ov.crop((465, 150, 580, 270)).resize((460, 480), Image.NEAREST)
z2 = ov.crop((640 + 480, 268, 640 + 585, 358)).resize((462, 396), Image.NEAREST)
comp = Image.new("RGB", (940, 480), (20, 20, 20))
comp.paste(z1, (0, 0))
comp.paste(z2, (470, 0))
comp.save(os.path.join(OUT, "data", "segment_overlay_zoom.png"))
print("saved contours.json + overlays")
