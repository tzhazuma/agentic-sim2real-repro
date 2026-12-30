import cv2
import numpy as np

TEMPLATE_SIZE = 32


def find_white_labels(rgb, roi):
    x0, y0, x1, y1 = roi
    sub = rgb[y0:y1, x0:x1].astype(np.int16)
    mn = sub.min(axis=2)
    mx = sub.max(axis=2)
    sat = mx - mn
    raw = ((mn > 175) & (sat < 20)).astype(np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kern)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 300 or w < 16 or h < 16:
            continue
        if w > 150 or h > 150:
            continue
        ar = max(w, h) / float(min(w, h))
        if ar > 1.85:
            continue
        fill = float(raw[y:y + h, x:x + w].mean())
        if fill < 0.40:
            continue
        out.append({"x": x + x0, "y": y + y0, "w": w, "h": h, "area": area,
                    "cx": float(cent[i][0] + x0), "cy": float(cent[i][1] + y0), "fill": fill})
    out.sort(key=lambda d: -d["area"])
    return out


def extract_digit_mask(crop_rgb, size=TEMPLATE_SIZE):
    g = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    if h < 10 or w < 10:
        return None
    thr = min(168.0, 0.62 * float(np.percentile(g, 92)))
    dark = (g < thr).astype(np.uint8)
    b = max(2, int(0.09 * min(h, w)))
    dark[:b, :] = 0
    dark[-b:, :] = 0
    dark[:, :b] = 0
    dark[:, -b:] = 0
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


def classify_digit_mask(mask, temps):
    if mask is None:
        return None, None, []
    scores = []
    center = (TEMPLATE_SIZE / 2.0, TEMPLATE_SIZE / 2.0)
    # Precompute rotated masks for 15-degree steps
    mats = []
    for ang in range(0, 360, 15):
        M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        m = cv2.warpAffine(mask, M, (TEMPLATE_SIZE, TEMPLATE_SIZE), flags=cv2.INTER_LINEAR, borderValue=0.0)
        a = m - m.mean()
        mats.append((ang, a, float(np.linalg.norm(a)) + 1e-6))
    tnorm = {n: (t - t.mean(), float(np.linalg.norm(t - t.mean())) + 1e-6) for n, t in temps.items()}
    for ang, a, na in mats:
        for n, (b, nb) in tnorm.items():
            s = float((a * b).sum() / (na * nb))
            scores.append((s, n, ang))
    per_digit = {}
    for s, n, ang in scores:
        if n not in per_digit or s > per_digit[n][0]:
            per_digit[n] = (s, ang)
    ranked = sorted(((v[0], k, v[1]) for k, v in per_digit.items()), reverse=True)
    best_s, best_n, _ = ranked[0]
    return best_n, best_s, [(round(float(s), 3), int(n)) for s, n, _ang in ranked[:3]]
