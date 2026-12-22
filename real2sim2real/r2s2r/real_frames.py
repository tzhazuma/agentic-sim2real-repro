"""Stand-in 'real robot' reference frames.

Without the 314-arm rig attached, we synthesise the real reference by rendering a
hidden ground-truth world with sensor-like corruption (noise, blur) from a TRUE
camera. The pipeline only receives the frames + a NOMINAL calibration (with
error), exactly as in a real Real2Sim capture. When real videos are available
they are dropped into the same frames directory / ingest API.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from .scene_spec import CameraSpec, ObjSpec, SceneSpec, TaskSpec, default_scene
from .sim_world import SimEnv


def make_true_world(seed: int = 0) -> SceneSpec:
    """Hidden ground-truth world used to render the 'real' reference frames."""
    rng = np.random.default_rng(seed)
    cam = CameraSpec(
        pos=[0.015 + 0.01 * rng.standard_normal(), -0.60, 0.54 + 0.01 * rng.standard_normal()],
        lookat=[0.0, 0.0, 0.02],
        fovy=45.0,
        width=320,
        height=240,
    )
    objs = [
        ObjSpec("red_cube", "cube", 0.02, "red", [0.070, 0.050], 0.02, True),
        ObjSpec("blue_cube", "cube", 0.02, "blue", [-0.090, 0.085], 0.02, True),
        ObjSpec("yellow_cyl", "cylinder", 0.022, "yellow", [-0.035, -0.095], 0.022, True, h=0.022),
        ObjSpec("green_plate", "plate", 0.055, "green", [0.115, -0.065], 0.004, False, h=0.004),
    ]
    return SceneSpec(objs, cam, TaskSpec())


def make_nominal_calibration(true_cam: CameraSpec) -> CameraSpec:
    """Nominal calibration shipped to the pipeline: perturbed from the true camera."""
    return CameraSpec(
        pos=[true_cam.pos[0] - 0.014, true_cam.pos[1] + 0.004, true_cam.pos[2] - 0.022],
        lookat=[true_cam.lookat[0] + 0.010, true_cam.lookat[1] - 0.006, true_cam.lookat[2]],
        fovy=true_cam.fovy,
        width=true_cam.width,
        height=true_cam.height,
    )


def _sensor_corrupt(img: np.ndarray, rng) -> np.ndarray:
    out = img.astype(np.float32)
    out = ndimage.gaussian_filter(out, sigma=(0.8, 0.8, 0))
    out = out + rng.normal(0.0, 3.0, size=out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_real_frames(true_spec: SceneSpec, out_dir: str, n_frames: int = 3, seed: int = 0) -> list[str]:
    """Render a short 'real demo' frame sequence (noise+blur) + GIF."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    env = SimEnv(true_spec)
    paths = []
    for i in range(n_frames):
        # small arm motion drifting in from the side to make it a clip
        env.set_eef([-0.22 + 0.02 * i, -0.16 + 0.005 * i, 0.16 - 0.004 * i])
        env.step(0.02)
        img = _sensor_corrupt(env.render("ext"), rng)
        p = os.path.join(out_dir, f"frame_{i:03d}.png")
        Image.fromarray(img).save(p)
        paths.append(p)
    env.close()
    try:
        frames = [Image.open(p) for p in paths]
        frames[0].save(os.path.join(out_dir, "real_demo.gif"), save_all=True, append_images=frames[1:], duration=200, loop=0)
    except Exception:
        pass
    return paths


def save_calibration(cam_nominal: CameraSpec, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cam_nominal.__dict__, f, indent=2)
