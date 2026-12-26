# -*- coding: utf-8 -*-
"""P1C perception module.

All target coordinates used by the strategies come from colour segmentation +
connected-component filtering on MuJoCo rendered RGB images, followed by exact
pinhole back-projection with the known camera intrinsics/extrinsics.
"""
import math
import numpy as np
from scipy import ndimage as ndi

W, H = 640, 480
CX, CY = 320.0, 240.0

# Object geometry from the scene (metres). Used only to choose the plane on
# which a detected pixel centre is back-projected.
YELLOW_TOP_Z = 0.0514
ORANGE_TOP_Z = 0.0550
YELLOW_MID_Z = 0.0257
ORANGE_MID_Z = 0.0275
BASKET_FLOOR_Z = 0.005
Z_TOP = {"yellow": YELLOW_TOP_Z, "orange": ORANGE_TOP_Z}
Z_MID = {"yellow": YELLOW_MID_Z, "orange": ORANGE_MID_Z}

# Nominal (un-jittered) base positions of the two blocks in the scene; used
# ONLY by the disturbance generator to place glare/clutter patches near them,
# and as a last-resort fallback if a detector returns nothing.
NOMINAL_BLOCK_XY = {"yellow": (-0.2066, 0.0152), "orange": (0.3157, -0.0111)}

# ---------------------------------------------------------------- camera math

def cam_fy(fovy_deg):
    return CY / math.tan(math.radians(fovy_deg) / 2.0)


def project_point(cam_pos, cam_R, fovy_deg, pw):
    """World point -> pixel (u, v, depth) for a MuJoCo camera frame
    (camera looks along -z, +x right, +y up)."""
    pc = cam_R.T @ (np.asarray(pw, dtype=float) - cam_pos)
    depth = -pc[2]
    fy = cam_fy(fovy_deg)
    u = CX + fy * pc[0] / depth
    v = CY - fy * pc[1] / depth
    return float(u), float(v), float(depth)


def unproject_pixel(cam_pos, cam_R, fovy_deg, u, v, z_plane):
    """Pixel -> world point on horizontal plane z = z_plane."""
    fy = cam_fy(fovy_deg)
    ray_c = np.array([(u - CX) / fy, -(v - CY) / fy, -1.0])
    ray_w = cam_R @ ray_c
    t = (z_plane - cam_pos[2]) / ray_w[2]
    return cam_pos + t * ray_w


def topcam_pose(m):
    """Fixed overhead camera calibration (from the model's camera definition)."""
    cid = m.camera("topcam").id
    return m.cam_pos[cid].copy(), m.cam_quat[cid], float(m.cam_fovy[cid])


# ------------------------------------------------------------- colour masks

def colour_masks(im):
    a = im.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) / (mx + 1e-6)
    gr = G / (R + 1e-6)
    br = B / (R + 1e-6)
    yellow = (R > 28) & (gr > 0.63) & (gr < 0.95) & (br < 0.35) & (sat > 0.55)
    orange = (R > 28) & (gr > 0.29) & (gr < 0.58) & (br < 0.30) & (sat > 0.55)
    gray = (mn > 150) & ((mx - mn) < 16)
    return yellow, orange, gray


def _largest_valid_component(mask, min_area, max_area, fill_min=0.0, bbox_wh=(0, 9999)):
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    best = None
    objs = ndi.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        comp = (lab[sl] == i)
        area = int(comp.sum())
        if area < min_area or area > max_area:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if w < bbox_wh[0] or h < bbox_wh[0] or w > bbox_wh[1] or h > bbox_wh[1]:
            continue
        fill = area / float(w * h)
        if fill < fill_min:
            continue
        ys, xs = np.nonzero(comp)
        cy = float(ys.mean() + sl[0].start)
        cx = float(xs.mean() + sl[1].start)
        info = dict(area=area, u=cx, v=cy, bbox=(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop),
                    fill=float(fill), comp=comp, sl=sl, lab=lab, idx=i)
        if best is None or area > best["area"]:
            best = info
    return best


# ------------------------------------------------------------ topcam detector

def detect_topcam(im, denoise=False, return_debug=False):
    """Detect yellow block, orange block and white basket in a topcam frame.

    Blocks: bright top-face pixels (R>120) give an unbiased centroid; if that
    fails (heavy occlusion) fall back to all yellow/orange-hue pixels.
    Basket: largest low-saturation bright gray component (its floor); the
    bbox centre is back-projected on the basket floor plane z=0.005.
    """
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    yellow, orange, gray = colour_masks(work)
    dbg = {}

    def block_det(kind):
        full = yellow if kind == "yellow" else orange
        bright = full & (np.asarray(work)[..., 0] > 120)
        c = _largest_valid_component(bright, 180, 9000, fill_min=0.30, bbox_wh=(12, 80))
        mode = "bright"
        if c is None:
            # top face heavily occluded / not visible -> fall back to all hue
            # pixels (includes dark side faces); biased under heavy occlusion.
            # Side strips are thin so their bbox fill ratio is small.
            c = _largest_valid_component(full, 250, 9000, fill_min=0.10, bbox_wh=(10, 80))
            mode = "hue"
        if c is None:
            return None
        out = dict(u=c["u"], v=c["v"], area=c["area"], bbox=c["bbox"], fill=c["fill"], mode=mode,
                   n_px_full=int(full.sum()), n_px_bright=int(bright.sum()))
        return out

    yd = block_det("yellow")
    od = block_det("orange")
    # basket: gray mask, ignore top wall strip, take biggest blob
    gm = gray.copy()
    gm[:60, :] = False
    bc = _largest_valid_component(gm, 20000, 200000, fill_min=0.45, bbox_wh=(160, 640))
    bd = None
    if bc is not None:
        x0, y0, x1, y1 = bc["bbox"]
        bd = dict(u=0.5 * (x0 + x1 - 1), v=0.5 * (y0 + y1 - 1), area=bc["area"], bbox=bc["bbox"],
                  bbox_u=0.5 * (x0 + x1 - 1), bbox_v=0.5 * (y0 + y1 - 1),
                  centroid_u=bc["u"], centroid_v=bc["v"], fill=bc["fill"])
    out = dict(yellow=yd, orange=od, basket=bd)
    if return_debug:
        out["debug"] = dbg
    return out


# ------------------------------------------------------------- wrist detector

def _touches_border(bbox, roi_box):
    x0, y0, x1, y1 = bbox
    xa, ya, xb, yb = roi_box
    return (x0 <= xa + 1) or (y0 <= ya + 1) or (x1 >= xb - 2) or (y1 >= yb - 2)


def detect_wrist(im, kind, cam_pos, cam_R, fovy_deg, prior_xy, denoise=True,
                 roi_half=200, min_area=1200, z_plane=None, method="bbox"):
    """Local-ROI re-detection of one block in the eye-in-hand wrist camera.

    prior_xy: world XY estimate for this block from the previous observation
    (used only to place the ROI window and to pick the nearest component).
    Returns dict with pixel centroid, bbox, world XY (unprojected on z_plane).
    """
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    yellow, orange, gray = colour_masks(work)
    full = yellow if kind == "yellow" else orange
    ztop = Z_TOP[kind]
    e_u, e_v, e_dep = project_point(cam_pos, cam_R, fovy_deg,
                                    [prior_xy[0], prior_xy[1], ztop])
    xu0 = int(max(0, math.floor(e_u - roi_half))); xu1 = int(min(W, math.ceil(e_u + roi_half)))
    yv0 = int(max(0, math.floor(e_v - roi_half))); yv1 = int(min(H, math.ceil(e_v + roi_half)))
    roi = np.zeros_like(full)
    if xu1 > xu0 and yv1 > yv0:
        roi[yv0:yv1, xu0:xu1] = full[yv0:yv1, xu0:xu1]
    def search(mask, roi_box):
        xa, ya, xb, yb = roi_box
        sub = np.zeros_like(mask)
        if xb > xa and yb > ya:
            sub[ya:yb, xa:xb] = mask[ya:yb, xa:xb]
        lab, n = ndi.label(sub)
        comps = []
        if n:
            objs = ndi.find_objects(lab)
            for i, sl in enumerate(objs, start=1):
                if sl is None:
                    continue
                comp = (lab[sl] == i)
                area = int(comp.sum())
                if area < min_area:
                    continue
                ys, xs = np.nonzero(comp)
                u = float(xs.mean() + sl[1].start); v = float(ys.mean() + sl[0].start)
                x0, x1 = sl[1].start, sl[1].stop - 1; y0, y1 = sl[0].start, sl[0].stop - 1
                dist = math.hypot(u - e_u, v - e_v)
                comps.append(dict(area=area, u=u, v=v, bbox=(x0, y0, x1, y1),
                                  bbox_u=0.5 * (x0 + x1), bbox_v=0.5 * (y0 + y1), dist=dist))
        comps.sort(key=lambda c: c["dist"])
        return comps

    roi_box = (xu0, yv0, xu1, yv1)
    comps = search(full, roi_box)
    expanded = False
    # If nothing found in the local ROI, or the chosen blob touches the ROI
    # border (blob clipped by the window), reopen the search to the full frame.
    if (not comps) or _touches_border(comps[0]["bbox"], roi_box):
        full_box = (0, 0, W, H)
        comps2 = search(full, full_box)
        if comps2:
            comps = comps2; roi_box = full_box; expanded = True
    if not comps:
        return dict(found=False, kind=kind, u=None, v=None, area=0, world=None,
                    expected_uv=[e_u, e_v], roi=list(roi_box), roi_expanded=expanded)
    c = comps[0]
    if method == "bbox":
        u, v = c["bbox_u"], c["bbox_v"]
    else:
        u, v = c["u"], c["v"]
    zp = z_plane if z_plane is not None else ztop
    pw = unproject_pixel(cam_pos, cam_R, fovy_deg, u, v, zp)
    return dict(found=True, kind=kind, u=u, v=v, area=c["area"], bbox=c["bbox"],
                bbox_u=c["bbox_u"], bbox_v=c["bbox_v"], centroid_u=c["u"], centroid_v=c["v"],
                world=(float(pw[0]), float(pw[1])), expected_uv=[e_u, e_v],
                roi=list(roi_box), roi_expanded=expanded, n_components=len(comps))


# ------------------------------------------------------------- disturbances

PATCH_RGB = (236, 228, 200)   # light warm-grey glare / debris patch


def apply_disturbance(im, rng, noise_std=8.0, patch_specs=()):
    """Image-space visual disturbance applied to a rendered frame.

    noise_std: additive Gaussian read-noise std (8 DN) on every pixel.
    patch_specs: list of (cu, cv, w, h) light rectangular glare/clutter patches
    in pixel coordinates (overlaid before the noise).
    """
    out = im.astype(np.float32).copy()
    for (cu, cv, w, h) in patch_specs:
        x0 = int(round(cu - w / 2.0)); y0 = int(round(cv - h / 2.0))
        x1 = x0 + int(w); y1 = y0 + int(h)
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(W, x1); y1 = min(H, y1)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = np.array(PATCH_RGB, dtype=np.float32)
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def topcam_patch_specs(rng, cam_pos, cam_R, fovy_deg, size_range=(28, 46), offset_px=20.0):
    """Two glare/clutter patches placed near the nominal projected positions
    of the two blocks (nominal scene layout only; does not use true state)."""
    specs = []
    for kind in ("yellow", "orange"):
        nx, ny = NOMINAL_BLOCK_XY[kind]
        u0, v0, _ = project_point(cam_pos, cam_R, fovy_deg, [nx, ny, Z_TOP[kind]])
        cu = u0 + float(rng.uniform(-offset_px, offset_px))
        cv = v0 + float(rng.uniform(-offset_px, offset_px))
        w = float(rng.uniform(*size_range)); h = float(rng.uniform(*size_range))
        specs.append((cu, cv, w, h))
    return specs


def random_patch_specs(rng, n=2, size_range=(28, 44)):
    """Same image-space artifact model for an arbitrary camera frame."""
    specs = []
    for _ in range(n):
        cu = float(rng.uniform(80, W - 80)); cv = float(rng.uniform(70, H - 50))
        w = float(rng.uniform(*size_range)); h = float(rng.uniform(*size_range))
        specs.append((cu, cv, w, h))
    return specs
