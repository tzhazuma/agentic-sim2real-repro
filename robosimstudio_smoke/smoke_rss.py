# SPDX-License-Identifier: Apache-2.0
"""Headless smoke test of RoboSimStudio: hello_world + friction ramp sweep.

Replicates examples/00_getting_started/00_hello_world.py without rss.view()
(which blocks serving the browser studio), then runs a small rigid-body
friction sweep on a 12-degree ramp with MUJOCO_500HZ.
"""

import json
import math
import os
import sys
import time

import numpy as np
import robosimstudio as rss

OUT = os.environ.get("RSS_OUT", "/dev/shm/tangzh_rss/smoke_out")
os.makedirs(OUT, exist_ok=True)
report = {"platform": str(rss.machine) if hasattr(rss, "machine") else "", "hello_world": {}, "friction_sweep": {}, "render": {}, "errors": []}


def main() -> None:
    # ---------------- hello_world (identical scene to the official example) ----------------
    t0 = time.perf_counter()
    scene = rss.Scene(cell="bench_075", physics=rss.MUJOCO_500HZ)
    cube = scene.add(rss.box(name="cube", half=(0.025, 0.025, 0.025), at=(-0.143, -0.115, 0.1)))
    scene.add(rss.robot("panda"))
    t_scene = time.perf_counter()
    sim = scene.build()
    t_build = time.perf_counter()
    start_z = float(cube.position[2])
    sim.run(150).sync()
    t_run = time.perf_counter()

    height = float(cube.position[2])
    line = f"the cube came to rest at z={height:.3f} m, on a bench whose top is at 0.750 m"
    print(line, flush=True)
    report["hello_world"] = {
        "start_z": start_z,
        "rest_z": height,
        "sim_time_s": float(sim.time),
        "names": list(sim.names()),
        "build_s": t_build - t_scene,
        "run_150_steps_s": t_run - t_build,
        "total_s": t_run - t0,
        "output_line": line,
    }

    # ---------------- headless render (tiled on CPU) ----------------
    try:
        import imageio.v3 as iio

        tr0 = time.perf_counter()
        frame = sim.render()
        tr1 = time.perf_counter()
        rgb = frame["rgb"]
        p = os.path.join(OUT, "hello_world.png")
        iio.imwrite(p, rgb)
        report["render"] = {
            "ok": True,
            "shape": list(rgb.shape),
            "dtype": str(rgb.dtype),
            "first_frame_s": tr1 - tr0,
            "path": p,
            "mean_rgb": [float(x) for x in rgb.mean(axis=(0, 1))],
        }
        print(f"render ok: rgb {rgb.shape} in {tr1 - tr0:.2f} s -> {p}", flush=True)
    except Exception as exc:  # noqa: BLE001
        report["render"] = {"ok": False, "error": repr(exc)}
        report["errors"].append(f"render: {exc!r}")
        print("render failed:", repr(exc), flush=True)

    # ---------------- friction sweep on a 12-degree ramp ----------------
    # A fixed slab tilted 12 deg about +y, a 50 mm cube released near the top.
    # Static friction threshold is mu = tan(12 deg) ~= 0.2126.
    angle = math.radians(12.0)
    qx, qy, qz, qw = 0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2)
    half = (0.25, 0.15, 0.01)
    cx, cy, cz = 0.0, 0.0, 0.30
    start_x_local = -0.16
    # surface height at start_x_local (cube resting on ramp top face)
    top_offset = (half[2] + 0.025) / math.cos(angle)
    cube_z = cz - start_x_local * math.tan(angle) + top_offset + 0.005

    sweep = []
    # NOTE: MuJoCo combines the two geoms' sliding friction by max(mu_a, mu_b),
    # so both the ramp and the cube must carry the same mu for the sweep to vary
    # the effective contact friction (measured in a separate debug run).
    for mu in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 1.00):
        try:
            s = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ)
            s.add(rss.slab(name="ramp", half=half, at=(cx, cy, cz, qx, qy, qz, qw), friction=mu))
            c = s.add(rss.box(name="cube", half=(0.025,) * 3, at=(start_x_local, 0.0, cube_z), friction=mu))
            sim2 = s.build()
            sim2.run(100).sync()  # 2.0 s at 50 Hz
            pos = np.asarray(c.position, dtype=float)
            vel = np.asarray(c.velocity, dtype=float)
            dx = float(pos[0] - start_x_local)
            sweep.append(
                {
                    "mu": mu,
                    "start_xyz": [start_x_local, 0.0, float(cube_z)],
                    "end_xyz": [float(v) for v in pos],
                    "dx_m": dx,
                    "end_speed_mps": float(np.linalg.norm(vel[:3])),
                    "sim_time_s": float(sim2.time),
                }
            )
            print(f"mu={mu:.2f}: dx={dx:+.4f} m  end_xyz=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})  |v|={np.linalg.norm(vel[:3]):.4f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            report["errors"].append(f"mu={mu}: {exc!r}")
            print(f"mu={mu:.2f} FAILED: {exc!r}", flush=True)
            sweep.append({"mu": mu, "error": repr(exc)})
    report["friction_sweep"] = {
        "ramp_angle_deg": 12.0,
        "static_threshold_mu": math.tan(angle),
        "steps": 100,
        "dt_s": 0.02,
        "trials": sweep,
    }

    with open(os.path.join(OUT, "smoke_raw.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("WROTE", os.path.join(OUT, "smoke_raw.json"), flush=True)


if __name__ == "__main__":
    main()
