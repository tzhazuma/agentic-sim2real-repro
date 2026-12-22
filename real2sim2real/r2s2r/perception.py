"""Color-blob perception: shared by ingest (real frames) and sim-image residuals.

Classification uses chromaticity (unit RGB direction), which is invariant to
neutral brightness/shading changes from lighting and blur.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .scene_spec import COLOR_RGB255

PALETTE_NAMES = list(COLOR_RGB255.keys())
_PALETTE = np.array([COLOR_RGB255[k] for k in PALETTE_NAMES], dtype=np.float32)
_PALETTE_U = _PALETTE / np.linalg.norm(_PALETTE, axis=1, keepdims=True)


def detect_color_blobs(img: np.ndarray, min_area: int = 12, cos_min: float = 0.985, min_norm: float = 28.0) -> dict:
    """Return {color: {u, v, area, bbox, sqrt_area}} for the largest blob of each palette color.

    img: HxWx3 uint8 RGB.
    """
    img = np.asarray(img)
    h, w = img.shape[:2]
    px = img.reshape(-1, 3).astype(np.float32)
    norms = np.linalg.norm(px, axis=1)
    unit = px / np.maximum(norms, 1e-6)[:, None]
    cos = unit @ _PALETTE_U.T  # (N, K)
    idx = np.argmax(cos, axis=1)
    best = cos[np.arange(px.shape[0]), idx]
    mask_all = (best > cos_min) & (norms > min_norm)

    out = {}
    for k, name in enumerate(PALETTE_NAMES):
        mask = (mask_all & (idx == k)).reshape(h, w)
        if mask.sum() < min_area:
            continue
        lab, n = ndimage.label(mask)
        if n == 0:
            continue
        sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
        biggest = int(np.argmax(sizes)) + 1
        area = float(sizes[biggest - 1])
        if area < min_area:
            continue
        ys, xs = np.where(lab == biggest)
        out[name] = dict(
            u=float(xs.mean()),
            v=float(ys.mean()),
            area=float(area),
            sqrt_area=float(np.sqrt(area)),
            bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        )
    return out
