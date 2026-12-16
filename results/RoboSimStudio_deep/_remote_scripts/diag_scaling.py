"""Targeted diagnostic for GPU MuJoCo-Warp scaling / warnings and CPU serial baseline."""
import json
import math
import os
import sys
import time

import numpy as np
import robosimstudio as rss


def make_scene(n, yaw, spacing=0.075, flat_grid=False, njmax=None):
    physics = rss.MUJOCO_500HZ
    if njmax is not None:
        spec = rss.backend("mujoco", nconmax=njmax, njmax=njmax, enable_multiccd=True)
        physics = rss.replace(physics, backends=(("*", spec),))
    s = rss.Scene(cell="void", physics=physics)
    refs = []
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = math.ceil(n / cols)
    for i in range(n):
        gx, gy = i % cols, i // cols
        x = (gx - (cols - 1) / 2.0) * spacing
        y = (gy - (rows - 1) / 2.0) * spacing
        if flat_grid:
            z = 0.10 + (i % 2) * 0.001
        else:
            z = 0.03 if i == 0 else 0.08 + ((i * 7) % 6) * 0.07
        kw = dict(name=f"box_{i}", half=(0.025, 0.025, 0.025), at=(x, y, z), friction=0.5)
        if yaw:
            a = (i * 0.7) % math.pi
            kw["quat"] = (0.0, 0.0, math.sin(a / 2), math.cos(a / 2))
        refs.append(s.add(rss.box(**kw)))
    return s, refs


def find_mjw(sim):
    seen = set()
    stack = [("sim", sim)]
    for _ in range(5):
        nxt = []
        while stack:
            name, obj = stack.pop()
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            if hasattr(obj, "mjw_model"):
                return name, obj
            if isinstance(obj, dict):
                for k, v in obj.items():
                    nxt.append((f"{name}[{k}]", v))
            elif hasattr(obj, "__dict__"):
                for k, v in vars(obj).items():
                    if not k.startswith("__"):
                        nxt.append((f"{name}.{k}", v))
        stack = nxt
    return None, None


def main():
    mode = sys.argv[1]
    device = sys.argv[2]
    n = int(sys.argv[3])
    yaw = sys.argv[4] == "1"
    suppress = sys.argv[5] == "1"
    flat = len(sys.argv) > 6 and sys.argv[6] == "1"
    njmax = int(sys.argv[7]) if len(sys.argv) > 7 else None
    steps = 100
    t0 = time.perf_counter()
    s, refs = make_scene(n, yaw, flat_grid=flat, njmax=njmax)
    sim = s.build(device=device)
    build_s = time.perf_counter() - t0
    solver = None
    found = None
    if device != "cpu":
        found, solver = find_mjw(sim)
        if solver is not None and suppress:
            try:
                solver.mjw_model.opt.warn_overflow = 0
                # also set underlying model opt if exists
                for attr in ("mj_model", "mjm"):
                    m = getattr(solver, attr, None)
                    if m is not None and hasattr(m, "opt"):
                        try:
                            m.opt.warn_overflow = 0
                        except Exception:
                            pass
                print("SUPPRESSED_WARNINGS on", found, flush=True)
            except Exception as exc:
                print("SUPPRESS_FAIL", repr(exc), flush=True)
    times = []
    for _ in range(2):
        t = time.perf_counter()
        sim.run(steps).sync()
        times.append(time.perf_counter() - t)
    pos = [float(v) for v in refs[0].position]
    out = {
        "mode": mode, "device": device, "n": n, "yaw": yaw, "suppress": suppress,
        "flat_grid": flat, "njmax": njmax, "build_s": build_s, "run1_s": times[0], "run2_s": times[1],
        "ms_per_step_run1": 1000.0 * times[0] / steps,
        "ms_per_step_run2": 1000.0 * times[1] / steps,
        "pos0": pos, "sim_time": float(sim.time),
        "finite": bool(sim.state_is_finite()) if hasattr(sim, "state_is_finite") else None,
        "solver_path": found,
    }
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
