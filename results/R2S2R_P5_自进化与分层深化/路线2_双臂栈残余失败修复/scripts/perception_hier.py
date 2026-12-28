# -*- coding: utf-8 -*-
"""Image perception for the hierarchical stack experiment.

Extends the P1C perception module (colour segmentation + connected components
+ exact pinhole un-projection, glare/noise disturbance model) from the 2-block
yellow/orange scene to the 3-object scene (yellow_block, orange_block, blue_box)
and the white_basket container.  All robot-side coordinates come from rendered
RGB images only; ground-truth body positions are used exclusively for scoring.
"""
import math
import numpy as np
from scipy import ndimage as ndi

W, H = 640, 480
CX, CY = 320.0, 240.0

# top-face heights (metres) used as the back-projection plane
Z_TOP = {"yellow_block": 0.0514, "orange_block": 0.0550, "blue_box": 0.0500}
BASKET_FLOOR_Z = 0.005
BASKET_SIZE_M = (0.3304, 0.3897, 0.10)
# known inner cavity half extents (metres) of white_basket, used by the model fit
BASKET_HALF_IN = (0.160, 0.190)

# nominal (un-jittered) anchor positions, used only to place glare patches and
# as a last-resort fallback when topcam detection misses an object
NOMINAL_XY = {
    "yellow_block": (-0.250, -0.120),
    "blue_box": (-0.280, 0.130),
    "orange_block": (0.305, 0.015),
}
NOMINAL_BASKET_XY = (0.0708, 0.0104)

KIND_OF = {"yellow_block": "yellow", "orange_block": "orange", "blue_box": "blue"}
OBJ_OF_KIND = {v: k for k, v in KIND_OF.items()}


def cam_fy(fovy_deg):
    return CY / math.tan(math.radians(fovy_deg) / 2.0)


def project_point(cam_pos, cam_R, fovy_deg, pw):
    pc = cam_R.T @ (np.asarray(pw, dtype=float) - cam_pos)
    depth = -pc[2]
    fy = cam_fy(fovy_deg)
    u = CX + fy * pc[0] / depth
    v = CY - fy * pc[1] / depth
    return float(u), float(v), float(depth)


def unproject_pixel(cam_pos, cam_R, fovy_deg, u, v, z_plane):
    fy = cam_fy(fovy_deg)
    ray_c = np.array([(u - CX) / fy, -(v - CY) / fy, -1.0])
    ray_w = cam_R @ ray_c
    t = (z_plane - cam_pos[2]) / ray_w[2]
    return cam_pos + t * ray_w


def topcam_pose(m):
    cid = m.camera("topcam").id
    return m.cam_pos[cid].copy(), m.cam_quat[cid], float(m.cam_fovy[cid])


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
    blue = (B > 36) & (R / (B + 1e-6) < 0.55) & (G / (B + 1e-6) < 0.78) & (sat > 0.40)
    gray = (mn > 150) & ((mx - mn) < 16)
    return dict(yellow=yellow, orange=orange, blue=blue, gray=gray)


def _components(mask, min_area, max_area, fill_min=0.0, bbox_wh=(0, 9999)):
    lab, n = ndi.label(mask)
    out = []
    if n == 0:
        return out
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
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
        out.append(dict(area=area, u=float(xs.mean() + sl[1].start),
                        v=float(ys.mean() + sl[0].start),
                        bbox=(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop),
                        fill=float(fill)))
    return out


def detect_topcam(im, denoise=False):
    """Detect the three blocks and the white_basket floor in a topcam frame."""
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    masks = colour_masks(work)
    out = {}
    for kind in ("yellow", "orange", "blue"):
        full = masks[kind]
        if kind == "blue":
            bright = full & (work[..., 2] > 105)
            bmin, bmax = 180, 12000
        else:
            bright = full & (work[..., 0] > 120)
            bmin, bmax = 180, 9000
        cands = _components(bright, bmin, bmax, fill_min=0.30, bbox_wh=(12, 80))
        mode = "bright"
        if not cands:
            cands = _components(full, 250, bmax, fill_min=0.10, bbox_wh=(10, 80))
            mode = "hue"
        if not cands:
            out[kind] = None
            continue
        c = max(cands, key=lambda d: d["area"])
        out[kind] = dict(u=c["u"], v=c["v"], area=c["area"], bbox=c["bbox"], fill=c["fill"], mode=mode)
    gm = masks["gray"].copy()
    gm[:60, :] = False
    cands = _components(gm, 20000, 200000, fill_min=0.45, bbox_wh=(160, 640))
    if cands:
        c = max(cands, key=lambda d: d["area"])
        x0, y0, x1, y1 = c["bbox"]
        bu, bv = 0.5 * (x0 + x1 - 1), 0.5 * (y0 + y1 - 1)
        out["basket"] = dict(u=bu, v=bv, area=c["area"], bbox=c["bbox"], fill=c["fill"])
    else:
        out["basket"] = None
    return out


def _touches_border(bbox, roi_box):
    x0, y0, x1, y1 = bbox
    xa, ya, xb, yb = roi_box
    return (x0 <= xa + 1) or (y0 <= ya + 1) or (x1 >= xb - 2) or (y1 >= yb - 2)


def detect_wrist_block(im, kind, cam_pos, cam_R, fovy_deg, prior_xy, denoise=True,
                       roi_half=200, min_area=1200, z_plane=None):
    """Local-ROI re-detection of one block in the eye-in-hand wrist camera."""
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    masks = colour_masks(work)
    full = masks[kind]
    ztop = Z_TOP[OBJ_OF_KIND[kind]]
    e_u, e_v, _ = project_point(cam_pos, cam_R, fovy_deg, [prior_xy[0], prior_xy[1], ztop])

    def search(mask, box):
        xa, ya, xb, yb = box
        sub = np.zeros_like(mask)
        if xb > xa and yb > ya:
            sub[ya:yb, xa:xb] = mask[ya:yb, xa:xb]
        lab, n = ndi.label(sub)
        comps = []
        if n:
            for i, sl in enumerate(ndi.find_objects(lab), start=1):
                if sl is None:
                    continue
                comp = (lab[sl] == i)
                area = int(comp.sum())
                if area < min_area:
                    continue
                ys, xs = np.nonzero(comp)
                u = float(xs.mean() + sl[1].start)
                v = float(ys.mean() + sl[0].start)
                x0, x1 = sl[1].start, sl[1].stop - 1
                y0, y1 = sl[0].start, sl[0].stop - 1
                dist = math.hypot(u - e_u, v - e_v)
                comps.append(dict(area=area, u=u, v=v, bbox=(x0, y0, x1, y1),
                                  bbox_u=0.5 * (x0 + x1), bbox_v=0.5 * (y0 + y1), dist=dist))
        comps.sort(key=lambda c: c["dist"])
        return comps

    xu0 = int(max(0, math.floor(e_u - roi_half)))
    xu1 = int(min(W, math.ceil(e_u + roi_half)))
    yv0 = int(max(0, math.floor(e_v - roi_half)))
    yv1 = int(min(H, math.ceil(e_v + roi_half)))
    roi_box = (xu0, yv0, xu1, yv1)
    comps = search(full, roi_box)
    expanded = False
    if (not comps) or _touches_border(comps[0]["bbox"], roi_box):
        comps2 = search(full, (0, 0, W, H))
        if comps2:
            comps = comps2
            roi_box = (0, 0, W, H)
            expanded = True
    if not comps:
        return dict(found=False, kind=kind, world=None, expected_uv=[e_u, e_v],
                    roi=list(roi_box), roi_expanded=expanded)
    c = comps[0]
    u, v = c["bbox_u"], c["bbox_v"]
    zp = z_plane if z_plane is not None else ztop
    pw = unproject_pixel(cam_pos, cam_R, fovy_deg, u, v, zp)
    return dict(found=True, kind=kind, u=u, v=v, area=c["area"], bbox=c["bbox"],
                bbox_u=c["bbox_u"], bbox_v=c["bbox_v"], world=(float(pw[0]), float(pw[1])),
                expected_uv=[e_u, e_v], roi=list(roi_box), roi_expanded=expanded,
                n_components=len(comps))


def held_fraction(im, kind, denoise=True):
    """Fraction of wrist-camera pixels matching the object colour (diagnostic)."""
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    m = colour_masks(work)[kind]
    return float(m.mean())


def grasp_check_wrist(im, kind, denoise=True):
    """Image-based grasp check at the lift pose, eye-in-hand wrist camera.

    The wrist camera sits 2 mm behind the TCP; a held block surrounds the
    camera (the LED fill saturates it and the near plane clips it, so no
    object-hue pixels appear) while its original table spot is empty.  If the
    grasp missed, the block is still on the table ~15 cm below the camera and
    shows up as a clear object-colour connected component.
    Rule: held  <=>  largest object-colour component is tiny (<1500 px) or
    fills the frame (>40000 px, held block visible close-up).
    """
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    m = colour_masks(work)[kind]
    lab, n = ndi.label(m)
    max_area = 0
    ncomp = 0
    if n:
        areas = ndi.sum(m, lab, range(1, n + 1))
        areas = [int(a) for a in areas if a >= 300]
        if areas:
            max_area = int(max(areas))
            ncomp = len(areas)
    held = (max_area < 1500) or (max_area > 40000)
    return dict(held=bool(held), max_area=int(max_area), ncomp=int(ncomp),
                frac=round(float(m.mean()), 4))


# ------------------------------------------------------------- disturbances
PATCH_RGB = (236, 228, 200)


def apply_disturbance(im, rng, noise_std=8.0, patch_specs=()):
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


def topcam_patch_specs(rng, cam_pos, cam_R, fovy_deg, size_range=(50, 84), offset_px=32.0):
    """Glare/clutter patches near the nominal projected positions of the blocks."""
    specs = []
    for name, (nx, ny) in NOMINAL_XY.items():
        u0, v0, _ = project_point(cam_pos, cam_R, fovy_deg, [nx, ny, Z_TOP[name]])
        cu = u0 + float(rng.uniform(-offset_px, offset_px))
        cv = v0 + float(rng.uniform(-offset_px, offset_px))
        w = float(rng.uniform(*size_range))
        h = float(rng.uniform(*size_range))
        specs.append((cu, cv, w, h))
    return specs


def random_patch_specs(rng, n=2, size_range=(50, 84)):
    specs = []
    for _ in range(n):
        cu = float(rng.uniform(80, W - 80))
        cv = float(rng.uniform(70, H - 50))
        w = float(rng.uniform(*size_range))
        h = float(rng.uniform(*size_range))
        specs.append((cu, cv, w, h))
    return specs


def topcam_patch_specs_at(rng, cam_pos, cam_R, fovy_deg, objects_xy_m, n=4,
                          size_range=(64, 100), offset_px=14.0):
    """Severe-condition glare patches: larger patches placed close to the
    actual top-face centres of the task's objects (plus a trailing 4th patch
    near a randomly chosen object)."""
    names = [k for k in ("yellow_block", "orange_block", "blue_box") if k in objects_xy_m]
    specs = []
    order = list(names)
    while len(order) < n:
        order.append(names[int(rng.integers(0, len(names)))])
    for i, name in enumerate(order[:n]):
        u0, v0, _ = project_point(cam_pos, cam_R, fovy_deg,
                                  [objects_xy_m[name][0], objects_xy_m[name][1], Z_TOP[name]])
        spread = offset_px if i < len(names) else offset_px * 2.5
        cu = u0 + float(rng.uniform(-spread, spread))
        cv = v0 + float(rng.uniform(-spread, spread))
        w = float(rng.uniform(*size_range))
        h = float(rng.uniform(*size_range))
        specs.append((cu, cv, w, h))
    return specs


def fit_basket_center(im, cam_pos, cam_R, fovy_deg, anchor_xy, denoise=True,
                      half_xy=(0.12, 0.12), coarse=0.014, fine=0.003,
                      margin=0.010, ring=0.035, min_valid=0.40):
    """Wrist-camera white_basket cavity model fit (eye-in-hand).

    Projects the known 320 x 380 mm inner-floor rectangle (minus a 10 mm wall
    margin) plus a 35 mm outer ring onto the known floor plane
    z = BASKET_FLOOR_Z from the current camera pose (FK), and maximises the
    pixel-classification agreement (bright floor vs. wall/table = IoU-like
    balanced agreement) over a 2-level grid of candidate centres around
    ``anchor_xy``.  Dark gripper/self-occlusion pixels are ignored in both the
    inner and outer sets, so the asymmetric black gripper silhouette in the
    tilted view does not bias the fitted centre (no coverage/hiding preference
    as in a one-sided bright-fraction score).  Glare-patch pixels
    (236,228,200) are rejected from the bright floor mask by the near-gray
    chroma gate (mx - mn < 16).  Denoising uses a 3x3 median filter so the
    Gaussian noise does not break the mask.

    Returns dict(found, cx, cy, score, npts).  ``cx, cy`` is the world xy (m)
    of the basket cavity centre.
    """
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    a = work.astype(np.float32)
    mn = a.min(axis=2)
    mx = a.max(axis=2)
    bright = (mn > 170) & ((mx - mn) < 16)
    dark = mx < 70
    fy = cam_fy(fovy_deg)
    gx = np.linspace(-(BASKET_HALF_IN[0] - margin), BASKET_HALF_IN[0] - margin, 21)
    gy = np.linspace(-(BASKET_HALF_IN[1] - margin), BASKET_HALF_IN[1] - margin, 25)
    GX, GY = np.meshgrid(gx, gy)
    gx2 = np.linspace(-(BASKET_HALF_IN[0] + ring), BASKET_HALF_IN[0] + ring, 17)
    gy2 = np.linspace(-(BASKET_HALF_IN[1] + ring), BASKET_HALF_IN[1] + ring, 21)
    OX, OY = np.meshgrid(gx2, gy2)
    inx = (np.abs(OX) <= BASKET_HALF_IN[0] - margin) & (np.abs(OY) <= BASKET_HALF_IN[1] - margin)
    RX = np.concatenate([GX.ravel(), OX[~inx].ravel()])
    RY = np.concatenate([GY.ravel(), OY[~inx].ravel()])
    pred = np.concatenate([np.ones(GX.size), np.zeros(int((~inx).sum()))]) > 0.5
    zf = np.full_like(RX, BASKET_FLOOR_Z)

    def score(cx, cy):
        P = np.stack([cx + RX, cy + RY, zf], axis=1)
        pc = (P - cam_pos) @ cam_R
        depth = -pc[:, 2]
        ok = depth > 0.02
        if ok.sum() < min_valid * pred.size:
            return -1.0, 0
        dd = np.where(ok, depth, 1.0)
        u = CX + fy * pc[:, 0] / dd
        v = CY - fy * pc[:, 1] / dd
        ui = np.round(u).astype(int)
        vi = np.round(v).astype(int)
        inside = ok & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        idx = np.nonzero(inside)[0]
        valid = idx[~dark[vi[idx], ui[idx]]]
        if len(valid) < min_valid * pred.size:
            return -1.0, len(valid)
        lab = bright[vi[valid], ui[valid]]
        p = pred[valid]
        tp = int(np.sum(p & lab))
        fp = int(np.sum(p & ~lab))
        fn = int(np.sum(~p & lab))
        tn = int(np.sum(~p & ~lab))
        return float((tp + tn) / float(tp + fp + fn + tn)), int(tp + fp + fn + tn)

    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    best = (-9.0, ax, ay, 0)
    for dx in np.arange(-half_xy[0], half_xy[0] + 1e-9, coarse):
        for dy in np.arange(-half_xy[1], half_xy[1] + 1e-9, coarse):
            s, n = score(ax + dx, ay + dy)
            if s > best[0]:
                best = (s, ax + dx, ay + dy, n)
    if best[0] < 0.0:
        return dict(found=False, cx=ax, cy=ay, score=float(best[0]), npts=int(best[3]))
    s0, bx, by, _ = best
    best2 = (s0, bx, by, best[3])
    for dx in np.arange(-coarse, coarse + 1e-9, fine):
        for dy in np.arange(-coarse, coarse + 1e-9, fine):
            s, n = score(bx + dx, by + dy)
            if s > best2[0]:
                best2 = (s, bx + dx, by + dy, n)
    return dict(found=bool(best2[0] > 0.55), cx=float(best2[1]), cy=float(best2[2]),
                score=float(best2[0]), npts=int(best2[3]))


def detect_wrist_block_3d(im, kind, cam_pos, cam_R, fovy_deg, prior_xy, obj_size_m,
                          denoise=True, roi_half=220, min_area=150):
    """Detect a block held in the air with the wrist camera and estimate its 3D
    position: XY from the bbox centre un-projected on the estimated top-face
    plane, depth (hence top-face height) from the apparent bbox size
    (depth = fy * obj_size / bbox_size_px).  Used for the visual hand-off."""
    work = ndi.median_filter(im, size=(3, 3, 1)) if denoise else im
    full = colour_masks(work)[kind]
    fy = cam_fy(fovy_deg)
    e_u, e_v, _ = project_point(cam_pos, cam_R, fovy_deg, [prior_xy[0], prior_xy[1], 0.15])

    def search(box):
        xa, ya, xb, yb = box
        sub = np.zeros_like(full)
        if xb > xa and yb > ya:
            sub[ya:yb, xa:xb] = full[ya:yb, xa:xb]
        lab, n = ndi.label(sub)
        comps = []
        if n:
            for i, sl in enumerate(ndi.find_objects(lab), start=1):
                if sl is None:
                    continue
                comp = (lab[sl] == i)
                area = int(comp.sum())
                if area < min_area:
                    continue
                ys, xs = np.nonzero(comp)
                u = float(xs.mean() + sl[1].start)
                v = float(ys.mean() + sl[0].start)
                x0, x1 = sl[1].start, sl[1].stop - 1
                y0, y1 = sl[0].start, sl[0].stop - 1
                comps.append(dict(area=area, u=u, v=v, bbox=(x0, y0, x1, y1),
                                  bu=0.5 * (x0 + x1), bv=0.5 * (y0 + y1),
                                  w=x1 - x0 + 1, h=y1 - y0 + 1,
                                  dist=math.hypot(u - e_u, v - e_v)))
        comps.sort(key=lambda c: c["dist"])
        return comps

    box = (max(0, int(e_u - roi_half)), max(0, int(e_v - roi_half)),
           min(W, int(e_u + roi_half)), min(H, int(e_v + roi_half)))
    comps = search(box)
    if not comps:
        comps = search((0, 0, W, H))
    if not comps:
        return dict(found=False, kind=kind, world=None)
    # merge all components near the prior (top face + visible side faces of the
    # same box) so the bbox centre is the silhouette centre, not one face's
    near = [c for c in comps if c["dist"] < 260.0][:4]
    if len(near) > 1:
        x0 = min(c["bbox"][0] for c in near); y0 = min(c["bbox"][1] for c in near)
        x1 = max(c["bbox"][2] for c in near); y1 = max(c["bbox"][3] for c in near)
        c = dict(area=sum(c["area"] for c in near), bbox=(x0, y0, x1, y1),
                 bu=0.5 * (x0 + x1), bv=0.5 * (y0 + y1), w=x1 - x0 + 1, h=y1 - y0 + 1,
                 u=comps[0]["u"], v=comps[0]["v"])
    else:
        c = comps[0]
    bsize = 0.5 * (c["w"] + c["h"])
    depth = fy * obj_size_m / max(1.0, bsize)
    z_top = float(cam_pos[2] - depth)
    pw = unproject_pixel(cam_pos, cam_R, fovy_deg, c["bu"], c["bv"], z_top)
    return dict(found=True, kind=kind, u=c["bu"], v=c["bv"], area=c["area"], bbox=c["bbox"],
                depth=float(depth), z_top=float(z_top),
                world=(float(pw[0]), float(pw[1]), float(z_top)))
