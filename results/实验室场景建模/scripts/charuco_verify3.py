import cv2, json, numpy as np

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
out = {}
for name in ["p092", "p110", "p099", "p132"]:
    img = cv2.imread(f"/dev/shm/aruco_in/{name}.jpg")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    adet = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = adet.detectMarkers(gray)
    best_all = None
    if ids is not None and len(ids) >= 4:
        id_to_corners = {int(i): c.reshape(-1, 2) for c, i in zip(corners, ids)}
        for sx, sy in [(7, 5), (5, 7), (6, 6), (6, 5), (5, 6), (8, 6)]:
            for legacy in [True, False]:
                board = cv2.aruco.CharucoBoard((sx, sy), 1.0, 0.7, dictionary)
                board.setLegacyPattern(legacy)
                ids_b = [int(i) for i in board.getIds().flatten()]
                obj_all = board.getObjPoints()
                id_to_obj = {bid: np.array(obj_all[k]).reshape(-1, 3)[:, :2] for k, bid in enumerate(ids_b)}
                src, dst = [], []
                for did, obj_pts in id_to_obj.items():
                    if did in id_to_corners:
                        for op, dp in zip(obj_pts, id_to_corners[did]):
                            src.append(op); dst.append(dp)
                if len(src) < 12:
                    continue
                src = np.array(src, np.float64); dst = np.array(dst, np.float64)
                H, _ = cv2.findHomography(src, dst, 0)
                proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
                err = float(np.mean(np.linalg.norm(proj - dst, axis=1)))
                if best_all is None or err < best_all[0]:
                    cb = board.getChessboardCorners().reshape(-1, 2)
                    best_all = (err, sx, sy, legacy, H, cb.min(0).tolist(), cb.max(0).tolist(), ids_b[:20])
    out[name] = {"err": best_all[0], "sx": best_all[1], "sy": best_all[2], "legacy": best_all[3],
                 "H": best_all[4].tolist(), "cb_min": best_all[5], "cb_max": best_all[6], "ids": best_all[7]} if best_all else {}
    print(name, "err_px=", round(best_all[0], 3) if best_all else None, "sx,sy=", (best_all[1], best_all[2]) if best_all else None,
          "legacy=", best_all[3] if best_all else None, "cbmin/max=", best_all[5:7] if best_all else None, "ids=", best_all[7][:10] if best_all else None)
json.dump(out, open("/dev/shm/charuco_verify.json", "w"), indent=2)
