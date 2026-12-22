"""Ingest: reference frames + nominal calibration -> observed blobs -> initial SceneSpec."""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from .perception import detect_color_blobs
from .scene_spec import CameraSpec, OBJECT_TEMPLATE, ObjSpec, SceneSpec, TaskSpec


def _vis_height(name: str, tpl: dict) -> float:
    # height at which the visible blob centroid sits (approx)
    if tpl["kind"] == "cube":
        return tpl["z_rest"] + 0.5 * tpl["half"]
    if tpl["kind"] == "cylinder":
        return tpl["z_rest"] + 0.3 * tpl["h"]
    return tpl["z_rest"]


def ingest_reference(frames_dir: str, cam_nominal: CameraSpec, frame_name: str = "frame_000.png"):
    """Return (initial SceneSpec, observation dict)."""
    frame_path = os.path.join(frames_dir, frame_name)
    img = np.array(Image.open(frame_path).convert("RGB"))
    blobs = detect_color_blobs(img)

    objects = []
    obs = {"frame": frame_path, "blobs": {}, "objects": {}}
    for name, tpl in OBJECT_TEMPLATE.items():
        color = tpl["color"]
        if color in blobs:
            b = blobs[color]
            uv = (b["u"], b["v"])
            xy = cam_nominal.backproject(uv, _vis_height(name, tpl))
            obs["blobs"][color] = {"u": b["u"], "v": b["v"], "area": b["area"], "sqrt_area": b["sqrt_area"]}
            obs["objects"][name] = {"color": color, "xy_est": [float(xy[0]), float(xy[1])], "source": "observed"}
            objects.append(
                ObjSpec(
                    name=name,
                    kind=tpl["kind"],
                    half=tpl["half"],
                    color=color,
                    xy=[float(xy[0]), float(xy[1])],
                    z_rest=tpl["z_rest"],
                    movable=tpl["movable"],
                    h=tpl.get("h", 0.0),
                )
            )
        else:
            obs["objects"][name] = {"color": color, "source": "missing"}
            obs.setdefault("missing", []).append(name)
    spec = SceneSpec(objects, cam_nominal, TaskSpec())
    return spec, obs


def save_observation(obs: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obs, f, ensure_ascii=False, indent=2)
