"""MuJoCo backend: SceneSpec -> MJCF + SimEnv runtime (mocap EEF, weld grasp, render)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

import mujoco

from .scene_spec import COLOR_RGBA, SceneSpec, CameraSpec

EEF_HOME = np.array([-0.16, -0.12, 0.14])
EEF_RADIUS = 0.005


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def _cam_xyaxes(cam: CameraSpec) -> str:
    R = cam.axes()
    x = R[:, 0]
    y = R[:, 1]
    return _fmt(np.concatenate([x, y]))


def build_mjcf(spec: SceneSpec) -> str:
    """Generate an MJCF string from a SceneSpec (the 'scene writer' emits code)."""
    cam = spec.camera
    lines = [
        '<mujoco model="r2s2r">',
        f'  <option timestep="0.002" gravity="0 0 -9.81" />',
        f'  <visual><global offwidth="{cam.width}" offheight="{cam.height}"/></visual>',
        "  <worldbody>",
        '    <light pos="0.2 -0.2 1.2" dir="-0.1 0.15 -1" diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35"/>',
        '    <geom name="table" type="plane" size="0.7 0.7 0.01" rgba="0.86 0.86 0.88 1" friction="1 0.005 0.0001"/>',
        f'    <camera name="ext" pos="{_fmt(cam.pos)}" xyaxes="{_cam_xyaxes(cam)}" fovy="{cam.fovy}"/>',
    ]
    for o in spec.objects:
        rgba = COLOR_RGBA[o.color]
        c = " ".join(f"{x:.3f}" for x in rgba)
        if o.kind == "plate":
            # kinematic goal region (mocap, no collision)
            lines.append(
                f'    <body name="{o.name}" mocap="true" pos="{o.xy[0]:.6f} {o.xy[1]:.6f} {o.z_rest:.6f}">\n'
                f'      <geom name="{o.name}_g" type="cylinder" size="{o.half:.4f} {o.h:.4f}" rgba="{c}" contype="0" conaffinity="0"/>\n'
                f"    </body>"
            )
            continue
        if o.kind == "cube":
            geom = f'<geom name="{o.name}_g" type="box" size="{o.half:.4f} {o.half:.4f} {o.half:.4f}" rgba="{c}" mass="0.05" friction="1 0.005 0.0001"/>'
        elif o.kind == "cylinder":
            geom = f'<geom name="{o.name}_g" type="cylinder" size="{o.half:.4f} {o.h:.4f}" rgba="{c}" mass="0.05" friction="1 0.005 0.0001"/>'
        else:
            raise ValueError(o.kind)
        lines.append(
            f'    <body name="{o.name}" pos="{o.xy[0]:.6f} {o.xy[1]:.6f} {o.z_rest:.6f}">\n'
            f'      <freejoint name="{o.name}"/>\n'
            f"      {geom}\n"
            f"    </body>"
        )
    # end-effector: mocap body, action interface is delta-EEF in world XYZ
    lines += [
        f'    <body name="eef" mocap="true" pos="{_fmt(EEF_HOME)}">',
        f'      <geom name="eef_g" type="sphere" size="{EEF_RADIUS}" rgba="0.15 0.15 0.18 1" contype="0" conaffinity="0"/>',
        "    </body>",
        "  </worldbody>",
    ]
    tgt = spec.task.target
    if any(o.name == tgt and o.kind != "plate" for o in spec.objects):
        lines.append(f'  <equality><weld name="grasp" body1="eef" body2="{tgt}" active="false"/></equality>')
    lines.append("</mujoco>")
    return "\n".join(lines)


class SimEnv:
    """Thin runtime wrapper over Mujoco model/data for the pick-place task."""

    def __init__(self, spec: SceneSpec, control_dt: float = 0.05, substeps: int = 25):
        self.spec = spec.copy()
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(spec))
        self.data = mujoco.MjData(self.model)
        self.control_dt = control_dt
        self.substeps = substeps
        self._renderer: Optional[mujoco.Renderer] = None
        self._render_cache_key = None

        self.eef_mid = int(self.model.body_mocapid[self.model.body("eef").id])
        self.plate_ids = {}
        for o in spec.objects:
            if o.kind == "plate":
                self.plate_ids[o.name] = int(self.model.body_mocapid[self.model.body(o.name).id])
        self.weld_id = int(self.model.equality("grasp").id) if self.model.neq > 0 else -1
        self._free_qadr = {}
        for o in spec.objects:
            if o.kind != "plate":
                self._free_qadr[o.name] = int(self.model.joint(o.name).qposadr[0])
        self.reset()

    # ---- state -----------------------------------------------------------
    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for o in self.spec.objects:
            if o.kind == "plate":
                self.set_plate_xy(o.name, o.xy)
            else:
                self.set_object_xy(o.name, o.xy, yaw_deg=o.yaw_deg)
        self.data.mocap_pos[self.eef_mid] = EEF_HOME
        if self.weld_id >= 0:
            self.data.eq_active[self.weld_id] = 0
        mujoco.mj_forward(self.model, self.data)

    def set_object_xy(self, name: str, xy, yaw_deg: float = 0.0) -> None:
        o = self.spec.obj(name)
        adr = self._free_qadr[name]
        self.data.qpos[adr : adr + 3] = [xy[0], xy[1], o.z_rest]
        a = math.radians(yaw_deg) / 2.0
        self.data.qpos[adr + 3 : adr + 7] = [math.cos(a), 0.0, 0.0, math.sin(a)]

    def set_plate_xy(self, name: str, xy) -> None:
        mid = self.plate_ids[name]
        self.data.mocap_pos[mid] = [xy[0], xy[1], self.spec.obj(name).z_rest]

    def get_plate_xy(self, name: str = "green_plate") -> np.ndarray:
        return np.array(self.data.mocap_pos[self.plate_ids[name]][:2], float)

    def set_eef(self, xyz) -> None:
        self.data.mocap_pos[self.eef_mid] = np.asarray(xyz, float)

    def get_eef(self) -> np.ndarray:
        return np.array(self.data.mocap_pos[self.eef_mid], float)

    def grasp(self, on: bool) -> None:
        if self.weld_id < 0:
            return
        if on and not self.data.eq_active[self.weld_id]:
            # write the weld reference pose at activation time (model.eq_data defaults to qpos0)
            cube = self.obj_pos(self.spec.task.target)
            delta = cube - self.get_eef()
            self.model.eq_data[self.weld_id, 3:6] = delta
            self.model.eq_data[self.weld_id, 6:10] = [1.0, 0.0, 0.0, 0.0]
        self.data.eq_active[self.weld_id] = 1 if on else 0

    def obj_pos(self, name: str) -> np.ndarray:
        return np.array(self.data.body(name).xpos, float)

    def step(self, dt: Optional[float] = None) -> None:
        """Advance physics by dt seconds (default: one control step)."""
        dt = self.control_dt if dt is None else dt
        n = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    # ---- rendering -------------------------------------------------------
    def render(self, camera: str = "ext") -> np.ndarray:
        """Return HxWx3 uint8 RGB frame rendered at the spec's camera."""
        cam = self.spec.camera
        key = (cam.width, cam.height)
        if self._renderer is None or self._render_cache_key != key:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, cam.height, cam.width)
            self._render_cache_key = key
        self._renderer.update_scene(self.data, camera=camera)
        return np.array(self._renderer.render(), dtype=np.uint8)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
