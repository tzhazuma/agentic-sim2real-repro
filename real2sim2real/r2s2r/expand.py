"""RoboExpand-style layout expansion + quality filter + relation-anchor check."""
from __future__ import annotations

import copy

import numpy as np

from .scene_spec import CameraSpec, SceneSpec
from .verify import check_scene, scene_ok


def _relation_graph(spec: SceneSpec) -> dict:
    """Pairwise relative-position signs -> simple relation anchors."""
    rel = {}
    objs = spec.objects
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i], objs[j]
            dx = a.xy[0] - b.xy[0]
            dy = a.xy[1] - b.xy[1]
            rel[f"{a.name}|{b.name}"] = (int(np.sign(dx)), int(np.sign(dy)))
    return rel


def anchor_agreement(spec: SceneSpec, ref: SceneSpec) -> float:
    ra, rb = _relation_graph(spec), _relation_graph(ref)
    keys = [k for k in rb if k in ra]
    if not keys:
        return float("nan")
    return float(np.mean([ra[k] == rb[k] for k in keys]))


def expand_layout(spec: SceneSpec, n: int = 16, seed: int = 0, sigma: float = 0.06,
                  bound: float = 0.26, camera_jitter: bool = False, max_tries: int = 40) -> tuple[list[SceneSpec], dict]:
    """Resample object layout around the revised scene; reject invalid candidates."""
    rng = np.random.default_rng(seed)
    ref_rel = _relation_graph(spec)
    out: list[SceneSpec] = []
    attempts = 0
    rejected_struct = 0
    while len(out) < n and attempts < n * max_tries:
        attempts += 1
        cand = spec.copy()
        for o in cand.objects:
            if o.kind == "plate" or o.movable:
                nx = float(np.clip(o.xy[0] + rng.normal(0.0, sigma), -bound, bound))
                ny = float(np.clip(o.xy[1] + rng.normal(0.0, sigma), -bound, bound))
                o.xy = [nx, ny]
        if camera_jitter:
            c = cand.camera
            c.pos = [c.pos[0] + float(rng.normal(0, 0.02)), c.pos[1], c.pos[2] + float(rng.normal(0, 0.015))]
            c.lookat = [c.lookat[0] + float(rng.normal(0, 0.004)), c.lookat[1] + float(rng.normal(0, 0.004)), c.lookat[2]]
        if scene_ok(check_scene(cand, bound=0.30)):
            out.append(cand)
            ref_rel_c = ref_rel
        else:
            rejected_struct += 1
    anchors = [anchor_agreement(c, spec) for c in out]
    stats = {
        "requested": n,
        "generated": len(out),
        "attempts": attempts,
        "rejected_structural": rejected_struct,
        "valid_rate": float(len(out) / max(1, attempts)),
        "anchor_mean": float(np.nanmean(anchors)) if anchors else float("nan"),
        "anchor_min": float(np.nanmin(anchors)) if anchors else float("nan"),
        "sigma": sigma,
        "camera_jitter": camera_jitter,
    }
    return out, stats
