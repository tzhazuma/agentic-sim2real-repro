import os
import shutil
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NP_DIR = os.path.join(HERE, "number_png")
SIZE = 32


def white_interior_box(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = (g > 190).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w < 20 or h < 20:
            continue
        if best is None or a > best[0]:
            best = (a, x, y, w, h)
    if best is None:
        return None
    _, x, y, w, h = best
    return (x, y, w, h), g


def extract_digit_upright(g_full, box):
    x, y, w, h = box
    sub = g_full[y:y + h, x:x + w]
    thr = min(170.0, 0.62 * float(np.percentile(sub, 90)))
    dark = (sub < thr).astype(np.uint8)
    b = max(2, int(0.06 * min(w, h)))
    dark[:b, :] = 0; dark[-b:, :] = 0; dark[:, :b] = 0; dark[:, -b:] = 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dark, 8)
    # find underline bar = highest aspect ratio component with area >= 20
    ul_dir = None
    ul_area = 0
    comps = []
    for i in range(1, n):
        cx, cy, ww, hh, area = stats[i]
        if area < 15:
            continue
        ar = max(ww, hh) / max(1.0, float(min(ww, hh)))
        comps.append((area, cx, cy, ww, hh, ar, i))
        if ar > 5.0 and area > ul_area:
            ul_area = area
            # direction from center
            dx = (cx + ww / 2.0) - w / 2.0
            dy = (cy + hh / 2.0) - h / 2.0
            if abs(dx) > abs(dy):
                ul_dir = "R" if dx > 0 else "L"
            else:
                ul_dir = "D" if dy > 0 else "U"
    # rotate full sub so underline at bottom (or default keep)
    k_map = {"D": 0, "R": 1, "U": 2, "L": 3}  # np.rot90 k CCW: R->U? right (1,0)->(0,1)? np.rot90 k=1: (x,y)->(-y,x) so right->top!
    # np.rot90 k=1 maps right side to TOP, so to move R to bottom use k=3; L->bottom use k=1; U->bottom use k=2; D->bottom k=0
    k_rot = {"D": 0, "L": 1, "U": 2, "R": 3}.get(ul_dir, 0)
    rot = np.rot90(sub, k_rot).copy()
    H, W = rot.shape
    # inner digit region: exclude underline near bottom (>0.68H) and borders
    y0, y1 = int(0.13 * H), int(0.68 * H)
    x0, x1 = int(0.16 * W), int(0.84 * W)
    inner = rot[y0:y1, x0:x1]
    thr2 = min(170.0, 0.62 * float(np.percentile(rot, 90)))
    dk = (inner < thr2).astype(np.uint8)
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(dk, 8)
    best = None
    for i in range(1, n2):
        cx, cy, ww, hh, area = stats2[i]
        if area < 15:
            continue
        if best is None or area > best[0]:
            best = (area, cx, cy, ww, hh, i)
    if best is None:
        return None, rot
    _, cx, cy, ww, hh, idx = best
    comp = (lab2[cy:cy + hh, cx:cx + ww] == idx).astype(np.uint8)
    S = max(ww, hh)
    pad = np.zeros((S, S), np.float32)
    pad[(S - hh) // 2:(S - hh) // 2 + hh, (S - ww) // 2:(S - ww) // 2 + ww] = comp.astype(np.float32)
    t = cv2.resize(pad, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    t = cv2.GaussianBlur(t, (3, 3), 0.6)
    t = (t - t.mean()) / (float(t.std()) + 1e-6)
    return t, rot


def extract_digit_mask_v2(crop_rgb, size=SIZE):
    g = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    if h < 10 or w < 10:
        return None
    thr = min(168.0, 0.62 * float(np.percentile(g, 92)))
    dark = (g < thr).astype(np.uint8)
    b = max(2, int(0.09 * min(h, w)))
    dark[:b, :] = 0; dark[-b:, :] = 0; dark[:, :b] = 0; dark[:, -b:] = 0
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    best = None
    for i in range(1, nlab):
        x, y, ww, hh, area = [int(v) for v in stats[i]]
        if area < 12:
            continue
        ar = max(ww, hh) / max(1.0, float(min(ww, hh)))
        score_a = area * (0.12 if ar > 3.6 else 1.0)
        if best is None or score_a > best[0]:
            best = (score_a, x, y, ww, hh, i)
    if best is None:
        return None
    _, x, y, ww, hh, idx = best
    comp = (lab[y:y + hh, x:x + ww] == idx).astype(np.uint8)
    H, W = comp.shape
    S = max(H, W)
    pad = np.zeros((S, S), np.uint8)
    pad[(S - H) // 2:(S - H) // 2 + H, (S - W) // 2:(S - W) // 2 + W] = comp
    t = cv2.resize(pad.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    t = cv2.GaussianBlur(t, (3, 3), 0.6)
    return t


def classify_digit_mask_v2(mask, temps):
    if mask is None:
        return None, None, []
    scores = []
    center = (SIZE / 2.0, SIZE / 2.0)
    for ang in range(0, 360, 30):
        M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        m = cv2.warpAffine(mask, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0.0)
        a = m - m.mean()
        na = float(np.linalg.norm(a)) + 1e-6
        for n, t in temps.items():
            b = t - t.mean()
            s = float((a * b).sum() / (na * (np.linalg.norm(b) + 1e-6)))
            scores.append((s, n, ang))
    per_digit = {}
    for s, n, ang in scores:
        if n not in per_digit or s > per_digit[n][0]:
            per_digit[n] = (s, ang)
    ranked = sorted(((v[0], k, v[1]) for k, v in per_digit.items()), reverse=True)
    best_s, best_n, best_ang = ranked[0]
    return best_n, best_s, [(round(float(s), 3), int(n)) for s, n, _a in ranked[:3]]


def load_temps_v2(path):
    d = np.load(path)
    return {int(k[1:]): d[k].astype(np.float32) for k in d.files}


def main():
    backs = {}
    # backup original templates once
    orig_npz = os.path.join(HERE, "ocr_templates.npz")
    if not os.path.exists(os.path.join(HERE, "ocr_templates_v1_backup.npz")):
        shutil.copy2(orig_npz, os.path.join(HERE, "ocr_templates_v1_backup.npz"))

    temps = {}
    debug_rows = []
    for n in range(1, 7):
        ts = []
        rots = []
        for kind in ("front", "back"):
            bgr = cv2.imread(os.path.join(NP_DIR, f"tube_{n}_{kind}.png"))
            box_g = white_interior_box(bgr)
            if box_g is None:
                bgr = cv2.imread(os.path.join(NP_DIR, f"carton_{n}_{kind}.png"))
                box_g = white_interior_box(bgr)
            box, g = box_g
            t, rot = extract_digit_upright(g, box)
            ts.append(t)
            rots.append(rot)
        avg = 0.5 * (ts[0] + ts[1])
        avg = (avg - avg.mean()) / (float(avg.std()) + 1e-6)
        temps[n] = avg
        row = np.hstack([cv2.cvtColor(r, cv2.COLOR_GRAY2BGR) for r in rots])
        row_s = cv2.resize(row, (row.shape[1] // 2, row.shape[0] // 2))
        bar = np.zeros((row_s.shape[0], 40, 3), np.uint8)
        bar[:] = (0, 0, 200)
        cv2.putText(bar, str(n), (8, row_s.shape[0] // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        debug_rows.append(np.hstack([bar, row_s, np.full((row_s.shape[0], 12, 3), 255, np.uint8)]))

    out_npz = os.path.join(HERE, "ocr_templates_v2.npz")
    np.savez(out_npz, **{f"t{k}": v for k, v in temps.items()})
    print("SAVED", out_npz)

    # montage of upright templates + rotated full labels
    trow = []
    for n in range(1, 7):
        im = (np.clip(temps[n], 0, 2) / 2.0 * 255).astype(np.uint8)
        im = cv2.resize(im, (96, 96))
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(im, (0, 0), (95, 95), (0, 255, 0), 1)
        trow.append(im)
    # stack using fixed width
    maxw = max(len(r) for r in debug_rows)
    # pad rows to same width
    padded = []
    for r in debug_rows:
        if r.shape[1] < maxw:
            r = np.hstack([r, np.full((r.shape[0], maxw - r.shape[1], 3), 255, np.uint8)])
        padded.append(r)
    canvas = np.vstack(padded)
    cv2.imwrite(os.path.join(HERE, "clean_rot_debug.png"), canvas)
    cv2.imwrite(os.path.join(HERE, "clean_temps_debug.png"), np.hstack(trow))

    # synthetic test: crop white interior of rotated textures and run v2 pipeline
    for n in range(1, 7):
        acc_n = 0
        confs = []
        wrong = []
        for kind in ("front", "back"):
            bgr = cv2.imread(os.path.join(NP_DIR, f"tube_{n}_{kind}.png"))
            box, _ = white_interior_box(bgr)
            x, y, w, h = box
            white_sq = bgr[y:y + h, x:x + w]
            for ang in range(0, 360, 30):
                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(ang), 1.0)
                rot = cv2.warpAffine(white_sq, M, (w, h), borderValue=(245, 245, 245))
                rgb = cv2.cvtColor(rot, cv2.COLOR_BGR2RGB)
                mask = extract_digit_mask_v2(rgb)
                pred, conf, _ = classify_digit_mask_v2(mask, temps)
                if pred == n:
                    acc_n += 1
                else:
                    wrong.append((kind, ang, pred, round(conf, 3) if conf else None))
                confs.append(conf or 0)
        print(f"DIGIT {n}: synth acc={acc_n}/24 mean_conf={np.mean(confs):.3f} wrong={wrong[:6]}")


if __name__ == "__main__":
    main()
