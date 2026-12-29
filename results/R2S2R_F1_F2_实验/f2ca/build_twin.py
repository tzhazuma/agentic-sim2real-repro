# -*- coding: utf-8 -*-
"""F2-Ca one-click calibration & digital-twin builder: build_twin.py
CLI:
  python build_twin.py --images <dir> --square-mm 25 --out <outdir>

Method (pure OpenCV + numpy, no scipy/numpy.random needed):
  1. Synthetic clean board render -> ArucoDetector gives exact detector-order 4-corner 2D positions per ID,
     converted to metric 3D right-handed board coordinates (X right, Y up, Z toward viewer) using physical square length.
     This avoids OpenCV 5.1 getObjPoints() grouping-order pitfalls.
  2. Real photos: ArUco marker corners matched by ID via synthetic reference -> non-circular real 3D-2D pairs.
     RANSAC + SQPNP (all points in front of camera) -> LM refine.
  3. Deterministic 75/25 train/held-out split: shared pinhole focal f calibrated ONLY on train views via golden search
     (principal point fixed at image center). Held-out views solve ONLY extrinsics with shared K.
  4. Multi-view positive-depth triangulation of static color objects; oriented footprint boxes from PCA of table-plane
     unprojected blob pixels; projected 3D box mask IoU on held-out camera views (never used for intrinsics).
"""
import os, sys, json, math, glob, time, random, itertools, argparse
import numpy as np
import cv2


def imread_uni(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_uni(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(path)


def build_reference(square_m):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    board = cv2.aruco.CharucoBoard((7, 5), float(square_m), float(0.7 * square_m), dic)
    board.setLegacyPattern(True)
    bw, bh = 1400, 1000
    bimg = board.generateImage((bw, bh), marginSize=0, borderBits=1)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    adet = cv2.aruco.ArucoDetector(dic, params)
    scorn, sids, _ = adet.detectMarkers(bimg)
    Lx, Ly = 7.0 * square_m, 5.0 * square_m
    id_to_3d = {}
    for c, i in zip(scorn, sids):
        pts = c.reshape(-1, 2)
        id_to_3d[int(i)] = np.array([[u * Lx / bw, (bh - v) * Ly / bh, 0.0] for u, v in pts], dtype=np.float64)
    # inner chessboard 3D positions from synthetic CharucoDetector corners
    cc_s, cids_s, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(bimg)
    cb3d = np.array([[pt[0] * Lx / bw, (bh - pt[1]) * Ly / bh, 0.0] for pt in cc_s.reshape(-1, 2)], dtype=np.float64)
    return dic, board, id_to_3d, cb3d


def detect_marker_corners(im, dic):
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 61
    params.adaptiveThreshWinSizeStep = 8
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(dic, params).detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(-1, 2).astype(np.float64) for c, i in zip(corners, ids)}


def solve_pose_sqnp(obj, img, K):
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 1, 3)
    img = np.asarray(img, dtype=np.float64).reshape(-1, 1, 2)
    # first RANSAC to reject gross outlier corners
    ok, rv0, tv0, inl = cv2.solvePnPRansac(obj.astype(np.float32), img.astype(np.float32), K, None,
                                          reprojectionError=4.0, iterationsCount=500, confidence=0.999)
    if ok and inl is not None and inl.shape[0] >= 6:
        obj_r = obj[inl.ravel()].reshape(-1, 1, 3)
        img_r = img[inl.ravel()].reshape(-1, 1, 2)
    else:
        obj_r, img_r = obj, img
    best = None
    for meth in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        try:
            if meth == cv2.SOLVEPNP_ITERATIVE:
                ret = cv2.solvePnP(obj_r, img_r, K, None, flags=meth)
                cands = [(ret[1], ret[2])] if ret[0] else []
            else:
                sols = cv2.solvePnPGeneric(obj_r, img_r, K, None, flags=meth)
                if not sols:
                    cands = []
                elif len(sols) == 2:
                    rvecs, tvecs = sols[0], sols[1]
                    cands = list(zip(rvecs, tvecs))
                else:
                    rvecs, tvecs = sols[1], sols[2]
                    cands = list(zip(rvecs, tvecs)) if len(rvecs) > 0 else []
        except Exception:
            continue
        for rv, tv in cands:
            rv = np.asarray(rv, dtype=np.float64).reshape(3, 1)
            tv = np.asarray(tv, dtype=np.float64).reshape(3, 1)
            R, _ = cv2.Rodrigues(rv)
            zc = ((R @ obj.reshape(-1, 3).T).T + tv.reshape(1, 3))[:, 2]
            if np.min(zc) < 0.05:
                continue
            pr, _ = cv2.projectPoints(obj_r, rv, tv, K, None)
            err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - img_r.reshape(-1, 2), axis=1)))
            if best is None or err < best[0]:
                best = (err, rv, tv)
    if best is None:
        # fallback standard solvePnP ITERATIVE from RANSAC solution
        if ok and rv0 is not None:
            rv, tv = cv2.solvePnPRefineLM(obj_r, img_r, K, None, rv0, tv0)
            return rv, tv, inl
        raise RuntimeError("pose solve failed")
    rv, tv = best[1], best[2]
    rv, tv = cv2.solvePnPRefineLM(obj_r, img_r, K, None, rv, tv)
    return rv, tv, inl


def reprojection_errors(obj, img, K, rv, tv):
    pr, _ = cv2.projectPoints(np.asarray(obj, np.float32).reshape(-1, 1, 3), rv, tv, K, None)
    e = np.linalg.norm(pr.reshape(-1, 2) - np.asarray(img).reshape(-1, 2), axis=1)
    return e


def obj_ray(K, rv, tv, u, v):
    R, _ = cv2.Rodrigues(rv)
    ray_c = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    dw = R.T @ ray_c
    C = (-R.T @ tv.reshape(3)).ravel()
    return C, dw / np.linalg.norm(dw)


def triangulate(rs):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in rs:
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ o
    p = np.linalg.solve(A + 1e-9 * np.eye(3), b)
    r = float(np.mean([np.linalg.norm(np.cross(p - o, d)) for o, d in rs]))
    return p, r


def depth_in_cam(pt, rv, tv):
    R, _ = cv2.Rodrigues(rv)
    return float((R @ pt + tv.reshape(3))[2])


def color_mask_for(im, cmask_name):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    if cmask_name == "blue_brick":
        return ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 125) & (hsv[..., 1] > 150) & (hsv[..., 2] > 110)).astype(np.uint8)
    return (((hsv[..., 0] <= 4) | (hsv[..., 0] >= 175)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 120)).astype(np.uint8)


def select_blob(im, cmask_name):
    m = color_mask_for(im, cmask_name)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None, None
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 2500:
            continue
        aspect = max(w, h) / float(max(1, min(w, h)))
        if cmask_name == "blue_brick" and (area > 18000 or aspect < 1.7):
            continue
        if best is None or area > best[0]:
            best = (area, i)
    if best is None:
        return None, None
    comp = (lab == best[1]).astype(np.uint8)
    ys, xs = np.nonzero(comp)
    return comp, (float(xs.mean()), float(ys.mean()))


def project_box_mask(uv):
    mask = np.zeros((uv["H"], uv["W"]), dtype=np.uint8)
    hull = cv2.convexHull(uv["pts"].astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def build_mujoco_xml(out_xml, objs_3d):
    lines = ['<mujoco model="calibrated_twin">',
             '  <option timestep="0.002" gravity="0 0 -9.81"/>',
             '  <worldbody>',
             '    <light pos="0.1 0.05 0.8" dir="0 0 -1"/>',
             '    <geom name="table_plane" type="plane" pos="0 0 -0.004" size="2 2 0.1" rgba="0.25 0.52 0.48 1"/>']
    lines.append('    <geom name="board_pad" type="box" pos="0.0875 0.0625 -0.0015" size="0.105 0.080 0.0015" rgba="0.94 0.94 0.92 1"/>')
    for o in objs_3d:
        x, y, z = o["pos_m"]
        yaw = float(o.get("yaw_rad", 0.0))
        qw, qz = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        lines.append(f'    <geom name="{o["name"]}" type="box" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{qw:.5f} 0 0 {qz:.5f}" size="{o["size"][0]:.4f} {o["size"][1]:.4f} {o["size"][2]:.4f}" rgba="{o["rgba"]}" mass="{o["mass"]}"/>')
    lines += ['  </worldbody>', '</mujoco>', '']
    xml = "\n".join(lines)
    open(out_xml, "w", encoding="utf-8").write(xml)
    return xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    for f in glob.glob(os.path.join(args.out, "heldout_overlay_*.jpg")):
        try: os.remove(f)
        except Exception: pass

    square_m = args.square_mm / 1000.0
    dic, board, id_to_3d, cb3d = build_reference(square_m)
    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    views = []
    for p in paths:
        im = imread_uni(p)
        if im is None: continue
        Wn, Hn = im.shape[1], im.shape[0]
        im_s = cv2.resize(im, (1920, int(round(1920 * Hn / Wn))))
        idc = detect_marker_corners(im_s, dic)
        op, ip = [], []
        for did, o3 in id_to_3d.items():
            if did in idc:
                for o, d in zip(o3, idc[did]):
                    op.append(o); ip.append(d)
        if len(op) >= 12:
            views.append(dict(path=p, W=1920, H=im_s.shape[0], Wn=Wn, Hn=Hn,
                              obj=np.asarray(op, np.float32), img=np.asarray(ip, np.float32)))
    print(f"board marker views >=12 pts: {len(views)} / {len(paths)}", flush=True)

    perm = list(range(len(views)))
    random.Random(args.seed).shuffle(perm)
    nh = max(3, int(round(0.25 * len(views))))
    hset = set(perm[:nh])
    tr = [v for i, v in enumerate(views) if i not in hset]
    te = [v for i, v in enumerate(views) if i in hset]

    def view_pose_err(v, f):
        W, H = v["W"], v["H"]
        K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])
        try:
            rv, tv, inl = solve_pose_sqnp(v["obj"], v["img"], K)
            e = reprojection_errors(v["obj"], v["img"], K, rv, tv)
            if inl is not None and inl.shape[0] >= 6:
                return float(e[inl.ravel()].mean())
            return float(e.mean())
        except Exception:
            return 10.0

    def tr_loss(f):
        return sum(view_pose_err(v, f) for v in tr) / len(tr)

    a, b = 900.0, 3500.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a); d = a + gr * (b - a)
    fc, fd = tr_loss(c), tr_loss(d)
    for _ in range(26):
        if fc < fd:
            b, d, fd = d, c, fc; c = b - gr * (b - a); fc = tr_loss(c)
        else:
            a, c, fc = c, d, fd; d = a + gr * (b - a); fd = tr_loss(d)
    f_s = 0.5 * (a + b)
    W, H = views[0]["W"], views[0]["H"]
    K = np.array([[f_s, 0, W / 2.0], [0, f_s, H / 2.0], [0, 0, 1.0]])

    poses = {}
    held_in_errs, held_all_errs = [], []
    for v in views:
        try:
            rv, tv, inl = solve_pose_sqnp(v["obj"], v["img"], K)
            e = reprojection_errors(v["obj"], v["img"], K, rv, tv)
            ein = float(e[inl.ravel()].mean()) if (inl is not None and inl.shape[0] >= 6) else float(e.mean())
            poses[v["path"]] = dict(rv=rv, tv=tv, K=K, n_inl=int(inl.shape[0]) if inl is not None else len(e), n_pts=len(e),
                                    inlier_err=round(ein, 4), all_err=round(float(e.mean()), 4))
            if v in te:
                held_in_errs.append(ein); held_all_errs.append(float(e.mean()))
        except Exception as ex:
            print("pose fail", v["path"], ex, flush=True)

    held_mean_in = float(np.mean(held_in_errs))
    print(f"shared f={f_s:.1f}px @1920: held n={len(held_in_errs)} inlier-reproj mean={held_mean_in:.3f}px all-point mean={np.mean(held_all_errs):.3f}px", flush=True)

    # triangulate static color objects across views with valid poses
    objs_3d = []
    tri_info = {}
    for cname, rgba, mass in (("blue_brick", "0.05 0.38 0.95 1", 0.05), ("red_holder", "0.88 0.18 0.12 1", 0.04)):
        rays, files, view_pts, uvs = [], [], [], []
        for v in views:
            if v["path"] not in poses: continue
            ps = poses[v["path"]]
            im_s = cv2.resize(imread_uni(v["path"]), (960, 540))
            comp, cent = select_blob(im_s, cname)
            if cent is None: continue
            u, vv = cent[0] * 2.0, cent[1] * 2.0
            o, dvec = obj_ray(K, ps["rv"], ps["tv"], u, vv)
            rays.append((o, dvec)); files.append(v["path"])
            view_pts.append((v, comp)); uvs.append((u, vv))
        best = None
        for comb in itertools.combinations(range(len(rays)), min(4, len(rays))):
            pt, res = triangulate([rays[i] for i in comb])
            if res > 0.02: continue
            inl = [i for i, (o, dv) in enumerate(rays)
                   if np.linalg.norm(np.cross(pt - o, dv)) < 0.015 and depth_in_cam(pt, poses[files[i]]["rv"], poses[files[i]]["tv"]) > 0.1]
            if len(inl) >= 3 and (best is None or len(inl) > len(best[0])):
                best = (inl, pt)
        if best is None:
            continue
        inl, _ = best
        pt, rmean = triangulate([rays[i] for i in inl])
        # footprint & yaw from unprojected blob pixels on horizontal plane z = pt[2] across inlier views
        pts_plane = []
        for i in inl:
            v, comp = view_pts[i]
            im_s = cv2.resize(imread_uni(v["path"]), (960, 540))
            comp_s, _ = select_blob(im_s, cname)
            if comp_s is None: continue
            yy, xx = np.nonzero(comp_s)
            step = max(1, len(xx) // 300)
            ps = poses[v["path"]]
            for k in range(0, len(xx), step):
                u = xx[k] * (v["W"] / 960.0); vv = yy[k] * (v["W"] / 960.0)
                o, dv = obj_ray(K, ps["rv"], ps["tv"], u, vv)
                # plane parallel to board: find plane height at pt (ray plane at depth along board normal ~ world Z in our right-handed frame)
                if abs(dv[2]) > 1e-6:
                    t = (pt[2] - o[2]) / dv[2]
                    if t > 0:
                        q = o + t * dv
                        if np.linalg.norm(q[:2] - pt[:2]) < 0.12:
                            pts_plane.append(q[:2])
        yaw, sx_m, sy_m = 0.0, 0.05, 0.03
        if len(pts_plane) >= 40:
            pp = np.asarray(pts_plane); ppc = pp - pp.mean(0)
            vals, vecs = np.linalg.eigh(ppc.T @ ppc / len(ppc))
            a1, a2 = vecs[:, 1], vecs[:, 0]
            yaw = float(math.atan2(a1[1], a1[0]))
            pr1 = ppc @ a1; pr2 = ppc @ a2
            sx_m = max(0.012, min(0.10, 0.46 * float(np.percentile(pr1, 94) - np.percentile(pr1, 6))))
            sy_m = max(0.010, min(0.10, 0.46 * float(np.percentile(pr2, 94) - np.percentile(pr2, 6))))
        sz = max(0.008, min(0.025, 0.55 * float(pt[2])))
        z_c = sz
        pos_m = [float(pt[0]), float(pt[1]), z_c]
        objs_3d.append(dict(name=cname, type="box", pos_m=pos_m, size=[round(sx_m, 4), round(sy_m, 4), round(sz, 4)],
                            yaw_rad=round(yaw, 4), rgba=rgba, mass=mass))
        tri_info[cname] = dict(n_inlier_views=len(inl), inlier_files=[os.path.basename(files[i]) for i in inl],
                               ray_residual_m=round(rmean, 5), pos_m=[round(x, 4) for x in pos_m],
                               size_m=[round(sx_m, 4), round(sy_m, 4), round(sz, 4)], yaw_deg=round(math.degrees(yaw), 1))

    out_xml = os.path.join(args.out, "twin_scene.xml")
    build_mujoco_xml(out_xml, objs_3d)

    # Held-out IoU: only evaluate objects that appear in that held view's color components (check blob exists)
    iou_records = []
    for v in te:
        if v["path"] not in poses: continue
        ps = poses[v["path"]]
        im_full = imread_uni(v["path"])
        im_s = cv2.resize(im_full, (960, 540))
        for o in objs_3d:
            cx, cy, cz = o["pos_m"]; sx, sy, sz = o["size"]; yaw = o["yaw_rad"]
            corners3 = []
            for dx in (-sx, sx):
                for dy in (-sy, sy):
                    for dz in (-sz, sz):
                        rx = dx * math.cos(yaw) - dy * math.sin(yaw)
                        ry = dx * math.sin(yaw) + dy * math.cos(yaw)
                        corners3.append([cx + rx, cy + ry, max(0.002, dz + sz)])
            uv = project_points = reprojection_errors  # avoid name clash (use explicit cv2 below)
            pr, _ = cv2.projectPoints(np.asarray(corners3, np.float32).reshape(-1, 1, 3), ps["rv"], ps["tv"], K, None)
            uv = pr.reshape(-1, 2) * (v["Wn"] / float(v["W"]))
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            mask_pred = np.zeros((v["Hn"], v["Wn"]), dtype=np.uint8)
            cv2.fillConvexPoly(mask_pred, hull, 1)
            # find matching component near projected center
            m_s = color_mask_for(im_s, o["name"])
            n, lab, stats, cents = cv2.connectedComponentsWithStats(m_s, 8)
            pc = uv.mean(0)
            cand = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 2000]
            if not cand:
                continue
            best_i = min(cand, key=lambda i: np.hypot(cents[i][0] * v["Wn"] / 960.0 - pc[0], cents[i][1] * v["Hn"] / 540.0 - pc[1]))
            # only evaluate if predicted center is reasonably close to that blob (same object in view, not matched to a far distractor)
            blob_cx = cents[best_i][0] * v["Wn"] / 960.0; blob_cy = cents[best_i][1] * v["Hn"] / 540.0
            if math.hypot(blob_cx - pc[0], blob_cy - pc[1]) > 0.25 * max(v["Wn"], v["Hn"]):
                continue
            mask_gt = (cv2.resize(lab, (v["Wn"], v["Hn"]), interpolation=cv2.INTER_NEAREST) == best_i).astype(np.uint8)
            inter = int(np.logical_and(mask_pred, mask_gt).sum()); uni = int(np.logical_or(mask_pred, mask_gt).sum())
            iou = inter / max(1, uni)
            iou_records.append(dict(view=os.path.basename(v["path"]), obj=o["name"], iou=round(iou, 4),
                                    center_err_px=round(float(math.hypot(blob_cx - pc[0], blob_cy - pc[1])), 1)))

    # render clean overlay images for first up-to-4 held views showing board outline + triangulated box polygons
    shown = 0
    for v in te:
        if shown >= 4: break
        if v["path"] not in poses: continue
        ps = poses[v["path"]]
        im_ov = cv2.resize(imread_uni(v["path"]), (1280, int(1280 * v["Hn"] / v["Wn"])))
        # board corners box
        bx = [0.0, 7 * square_m, 7 * square_m, 0.0]; by = [0.0, 0.0, 5 * square_m, 5 * square_m]
        bc = np.array([[x, y, 0.0] for x, y in zip(bx, by)], dtype=np.float32)
        prb, _ = cv2.projectPoints(bc.reshape(-1, 1, 3), ps["rv"], ps["tv"], K, None)
        bpu = (prb.reshape(-1, 2) * (1280.0 / v["W"])).astype(np.int32)
        cv2.polylines(im_ov, [bpu], True, (0, 255, 255), 3)
        for o in objs_3d:
            cx, cy, cz = o["pos_m"]; sx, sy, sz = o["size"]; yaw = o["yaw_rad"]
            c3 = [[cx + dx*math.cos(yaw) - dy*math.sin(yaw), cy + dx*math.sin(yaw) + dy*math.cos(yaw), max(0.002, cz + dz)]
                  for dx in (-sx, sx) for dy in (-sy, sy) for dz in (-sz, sz)]
            pr, _ = cv2.projectPoints(np.asarray(c3, np.float32).reshape(-1, 1, 3), ps["rv"], ps["tv"], K, None)
            uv = pr.reshape(-1, 2) * (1280.0 / v["W"])
            cv2.polylines(im_ov, [cv2.convexHull(uv.astype(np.float32)).astype(np.int32)], True, (0, 255, 0), 3)
        imwrite_uni(os.path.join(args.out, f"heldout_overlay_{shown}_{v['path'][-10:]}"), im_ov)
        shown += 1

    mean_iou = float(np.mean([r["iou"] for r in iou_records])) if iou_records else 0.0
    max_iou = float(max(r["iou"] for r in iou_records)) if iou_records else 0.0
    calib = dict(K_at_1920_work=K.tolist(), shared_f_px=round(f_s, 2), work_size=[W, H],
                 native_size=[views[0]["Wn"], views[0]["Hn"]], square_length_m=square_m,
                 poses={k: dict(rvec=v["rv"].tolist(), tvec=v["tv"].tolist(), inlier_err_px=v["inlier_err"], n_inl=v["n_inl"]) for k, v in poses.items()},
                 triangulated_objects=tri_info)
    json.dump(calib, open(os.path.join(args.out, "calibration.json"), "w"), ensure_ascii=False, indent=2)
    rep = dict(
        n_photos_total=len(paths), n_board_views=len(views), n_train_views=len(tr), n_held_out_views=len(held_in_errs),
        work_width_px=1920, shared_f_px=round(f_s, 2),
        held_out_inlier_reproj_mean_px=round(held_mean_in, 4) if held_in_errs else None,
        held_out_all_point_reproj_mean_px=round(float(np.mean(held_all_errs)), 4) if held_all_errs else None,
        held_out_lt_1p5px_pass=bool(held_in_errs and held_mean_in < 1.5),
        held_out_per_view_inlier_err_px=[round(e, 3) for e in held_in_errs],
        triangulated_objects=tri_info,
        held_out_3d_box_projection_iou_mean=round(mean_iou, 4) if iou_records else None,
        held_out_3d_box_projection_iou_max=round(max_iou, 4) if iou_records else None,
        held_out_iou_records=iou_records,
        mask_iou_note="仅用标定内参在训练视图拟合，留出视图只解外参（真实非循环角点）。物体IoU在留出机位上对已三角化并在该视图中可见的物体投影盒掩码计算。",
        wall_s=round(time.time() - t0, 1),
    )
    json.dump(rep, open(os.path.join(args.out, "error_report.json"), "w"), ensure_ascii=False, indent=2)
    print("BUILD_TWIN DONE", json.dumps({k: v for k, v in rep.items() if k != "held_out_iou_records"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
