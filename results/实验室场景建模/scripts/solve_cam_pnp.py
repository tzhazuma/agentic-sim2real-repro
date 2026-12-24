import cv2, json, numpy as np

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
board = cv2.aruco.CharucoBoard((7, 5), 25.0, 17.5, dictionary)
board.setLegacyPattern(True)
ids_b = [int(i) for i in board.getIds().flatten()]
id_to_obj = {bid: np.array(board.getObjPoints()[k], dtype=np.float64).reshape(-1, 3)
             for k, bid in enumerate(ids_b)}

out = {}
for name in ["p092", "p099", "p110", "p132"]:
    img = cv2.imread(f"/dev/shm/aruco_in/{name}.jpg")
    H_img, W_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    id_to_det = {int(i): c.reshape(-1, 2).astype(np.float64) for c, i in zip(corners, ids)}
    obj_pts, img_pts = [], []
    for did, obj in id_to_obj.items():
        if did in id_to_det:
            for o, d in zip(obj, id_to_det[did]):
                obj_pts.append(o); img_pts.append(d)
    obj_pts = np.array(obj_pts, np.float64); img_pts = np.array(img_pts, np.float64)
    # Estimate focal length from homography orthogonality (assume cx,cy at principal point, zero skew, square pixels)
    H, _ = cv2.findHomography(obj_pts, img_pts, 0)  # maps board mm -> px (homogeneous)
    # camera center principal point
    cx, cy = W_img / 2.0, H_img / 2.0
    # build in image-centered coords by shifting
    T_shift = np.array([[1,0,-cx],[0,1,-cy],[0,0,1.0]])
    Hc = T_shift @ H
    h1, h2 = Hc[:,0], Hc[:,1]
    # constraint h1^T diag(1/f^2,1/f^2,1) h2 = 0 => (h1x*h2x + h1y*h2y)/f^2 + h1z*h2z = 0
    # and h1^T h1/f^2 + h1z^2 = h2^T h2/f^2 + h2z^2
    f_estimates = []
    f1 = -h1[0]*h2[0] + h1[1]*h2[1]
    denom = h1[2]*h2[2]
    # h1 and h2 from findHomography may have scale; solve least squares for B = 1/f^2 using both equations with unknown scale s
    # equations: A * s - B = 0 where A = [h1x*h2x+h1y*h2y, h1z*h2z] ... simpler: use nonlinear least squares on f
    from scipy.optimize import least_squares
    def resid_f(p):
        f = p[0]
        K = np.array([[f,0,cx],[0,f,cy],[0,0,1.0]])
        _, rv, tv = cv2.solvePnP(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rv)
        cam_pts = (R @ obj_pts.T).T + tv.ravel()
        proj = (K @ cam_pts.T).T
        proj = proj[:, :2] / proj[:, 2:3]
        return (proj - img_pts).ravel()
    sol = least_squares(resid_f, [2500.0], bounds=([1000.0], [8000.0]))
    f_opt = float(sol.x[0])
    K = np.array([[f_opt,0,cx],[0,f_opt,cy],[0,0,1.0]])
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj_pts, img_pts, K, None, reprojectionError=3.0)
    R, _ = cv2.Rodrigues(rvec)
    # camera position in board frame: C = -R^T t
    C_board = (-R.T @ tvec).ravel()  # mm in board frame (z = up out of table plane!)
    # board frame axes in world/pixel relationship: board x, y, z vectors in camera frame:
    # store R (world-from-board), t, C_board, and K, plus a board normal point check
    reproj_err = np.sqrt(np.mean(np.sum(resid_f([f_opt])[:24]**2, axis=0)))
    # compute reprojection of 4 corners
    cam_pts = (R @ obj_pts.T).T + tvec.ravel()
    pr = (K @ cam_pts.T).T
    pr = pr[:, :2] / pr[:, 2:3]
    mean_err = float(np.mean(np.linalg.norm(pr - img_pts, axis=1)))
    out[name] = {
        "f_px": f_opt, "cx": cx, "cy": cy, "W": W_img, "H": H_img,
        "R_board_to_cam": R.tolist(), "t_board_to_cam_mm": tvec.ravel().tolist(),
        "camera_pos_in_board_mm": C_board.tolist(),
        "mean_reproj_px": mean_err,
        "board_normal_in_cam": R[:, 2].tolist(),
    }
    print(name, f"f={f_opt:.0f}px ({f_opt/W_img:.2f}*W) cam_pos_mm_in_board={np.round(C_board,1).tolist()} reproj_err={mean_err:.2f}px")

json.dump(out, open("/dev/shm/cam_pnp.json", "w"), indent=2)
