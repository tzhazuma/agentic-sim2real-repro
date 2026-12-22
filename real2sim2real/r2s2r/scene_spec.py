"""Scene specification: dataclasses shared by ingest / writer / verifier / eval."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

# Palette used for both rendering (rgba) and color segmentation (rgb 0-255).
COLOR_RGBA = {
    "red": (0.85, 0.20, 0.20, 1.0),
    "blue": (0.20, 0.45, 0.85, 1.0),
    "green": (0.20, 0.70, 0.30, 1.0),
    "yellow": (0.92, 0.80, 0.20, 1.0),
    "cyan": (0.20, 0.80, 0.80, 1.0),
}
COLOR_RGB255 = {k: tuple(int(255 * c) for c in v[:3]) for k, v in COLOR_RGBA.items()}

# Task template: object roles used by ingest/SceneWriter.
# half: cube half-size / cylinder radius / plate radius;  h: half height for cylinders/plates.
OBJECT_TEMPLATE = {
    "red_cube": dict(kind="cube", half=0.02, color="red", movable=True, z_rest=0.02),
    "blue_cube": dict(kind="cube", half=0.02, color="blue", movable=True, z_rest=0.02),
    "yellow_cyl": dict(kind="cylinder", half=0.022, h=0.022, color="yellow", movable=True, z_rest=0.022),
    "green_plate": dict(kind="plate", half=0.055, h=0.004, color="green", movable=False, z_rest=0.004),
}


@dataclass
class CameraSpec:
    pos: list[float]
    lookat: list[float]
    fovy: float = 45.0
    width: int = 320
    height: int = 240

    def axes(self) -> np.ndarray:
        """Columns [x, y, z] of camera frame in world (MuJoCo/GL convention: looks along -z)."""
        pos = np.asarray(self.pos, float)
        look = np.asarray(self.lookat, float)
        z = pos - look
        z = z / np.linalg.norm(z)
        up = np.array([0.0, 0.0, 1.0])
        x = np.cross(up, z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        return np.stack([x, y, z], axis=1)

    def focal(self) -> float:
        return (self.height / 2.0) / math.tan(math.radians(self.fovy) / 2.0)

    def project(self, pts) -> np.ndarray:
        """World points (N,3) -> pixel (N,2) [u,v]."""
        pts = np.atleast_2d(np.asarray(pts, float))
        R = self.axes()
        pc = (pts - np.asarray(self.pos, float)) @ R  # camera-frame coords
        depth = -pc[:, 2]
        f = self.focal()
        u = self.width / 2.0 + f * pc[:, 0] / np.maximum(depth, 1e-6)
        v = self.height / 2.0 - f * pc[:, 1] / np.maximum(depth, 1e-6)
        return np.stack([u, v], axis=1)

    def backproject(self, uv, z_plane: float) -> np.ndarray:
        """Pixel (u,v) -> world xy on plane z=z_plane."""
        u, v = float(uv[0]), float(uv[1])
        R = self.axes()
        f = self.focal()
        d_cam = np.array([(u - self.width / 2.0) / f, -(v - self.height / 2.0) / f, -1.0])
        d_world = R @ d_cam
        o = np.asarray(self.pos, float)
        t = (z_plane - o[2]) / d_world[2]
        p = o + t * d_world
        return p[:2]


@dataclass
class ObjSpec:
    name: str
    kind: str  # cube | cylinder | plate
    half: float
    color: str
    xy: list[float]
    z_rest: float
    movable: bool = True
    yaw_deg: float = 0.0
    h: float = 0.0  # half height for cylinder/plate

    @property
    def footprint(self) -> float:
        return float(self.half)


@dataclass
class TaskSpec:
    kind: str = "pick_place"
    target: str = "red_cube"
    goal_region: str = "green_plate"


@dataclass
class SceneSpec:
    objects: list[ObjSpec]
    camera: CameraSpec
    task: TaskSpec = field(default_factory=TaskSpec)
    meta: dict = field(default_factory=dict)

    def obj(self, name: str) -> ObjSpec:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(name)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict) -> "SceneSpec":
        objs = [ObjSpec(**o) for o in d["objects"]]
        cam = CameraSpec(**d["camera"])
        task = TaskSpec(**d.get("task", {}))
        return SceneSpec(objs, cam, task, d.get("meta", {}))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "SceneSpec":
        with open(path, "r", encoding="utf-8") as f:
            return SceneSpec.from_dict(json.load(f))

    def copy(self) -> "SceneSpec":
        return SceneSpec.from_dict(self.to_dict())


def default_scene() -> SceneSpec:
    """A nominal starting scene (used as prior before seeing observations)."""
    cam = CameraSpec(pos=[0.0, -0.62, 0.52], lookat=[0.0, 0.0, 0.02], fovy=45.0)
    objs = [
        ObjSpec("red_cube", "cube", 0.02, "red", [0.08, 0.02], 0.02, True),
        ObjSpec("blue_cube", "cube", 0.02, "blue", [-0.10, 0.06], 0.02, True),
        ObjSpec("yellow_cyl", "cylinder", 0.022, "yellow", [-0.02, -0.10], 0.022, True, h=0.022),
        ObjSpec("green_plate", "plate", 0.055, "green", [0.10, -0.08], 0.004, False, h=0.004),
    ]
    return SceneSpec(objs, cam)
