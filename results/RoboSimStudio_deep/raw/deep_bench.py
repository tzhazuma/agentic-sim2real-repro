# SPDX-License-Identifier: Apache-2.0
"""Deep CPU vs GPU benchmark for RoboSimStudio (headless, real measurements only)."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
import traceback

import numpy as np
import robosimstudio as rss


def now():
    return time.perf_counter()


def smi_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()
        idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        return int(out[int(idx)].strip())
    except Exception:
        return None


def warp_mempool_mib():
    try:
        import warp as wp
        wp.init()
        d = wp.get_device()
        if not d.is_cuda:
            return None
        return float(wp.get_mempool_used_mem_current()) / (1024.0 * 1024.0)
    except Exception:
        return None


def make_cube_scene(n_boxes=1, camera=False, friction=0.5, mass=None, quat_yaw=False):
    scene = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ)
    refs = []
    cols = max(1, math.ceil(math.sqrt(n_boxes)))
    rows = math.ceil(n_boxes / cols)
    spacing = 0.075
    for i in range(n_boxes):
        gx = i % cols
        gy = i // cols
        x = (gx - (cols - 1) / 2.0) * spacing
        y = (gy - (rows - 1) / 2.0) * spacing
        z = 0.03 if i == 0 else 0.08 + ((i * 7) % 6) * 0.07
        kw = dict(name=f"box_{i}", half=(0.025, 0.025, 0.025), at=(x, y, z), friction=friction)
        if mass is not None:
            kw["mass"] = mass
        if quat_yaw:
            yaw = (i * 0.7) % math.pi
            kw["quat"] = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        refs.append(scene.add(rss.box(**kw)))
    if camera:
        scene.add(
            rss.CameraSpec(
                name="bench", width=960, height=540, fov_y=45.0,
                eye=(0.55, -0.95, 0.85), look_at=(0.0, 0.0, 0.15),
                up=(0.0, 0.0, 1.0), near=0.01, far=8.0,
            )
        )
    return scene, refs


def timed_run(sim, steps):
    t0 = now()
    sim.run(steps).sync()
    return now() - t0


def sum_positions(refs):
    return [float(np.sum(np.asarray(r.position, dtype=float))) for r in refs[:3]]


def part_scaling(device, outdir, steps=100, render_frames=4):
    res = {"device": device, "platform": "", "scale": []}
    for n in (1, 4, 16, 64):
        rec = {"n_boxes": n, "steps": steps}
        rec["smi_used_before_mib"] = smi_used_mib()
        rec["warp_mempool_before_mib"] = warp_mempool_mib()
        try:
            scene, refs = make_cube_scene(n, camera=True, quat_yaw=(n > 1))
            t_build0 = now()
            sim = scene.build(device=device)
            rec["build_s"] = now() - t_build0
            rec["platform"] = str(sim.platform)
            rec["num_worlds"] = int(sim.num_worlds)
            res["platform"] = rec["platform"]
            rec["warp_mempool_after_build_mib"] = warp_mempool_mib()
            rec["smi_used_after_build_mib"] = smi_used_mib()

            t_run1 = timed_run(sim, steps)
            pos1 = sum_positions(refs)
            t_run2 = timed_run(sim, steps)
            pos2 = sum_positions(refs)
            rec["run1_s"] = t_run1
            rec["run2_s"] = t_run2
            rec["ms_per_step_run1"] = 1000.0 * t_run1 / steps
            rec["ms_per_step_run2"] = 1000.0 * t_run2 / steps
            rec["sim_time_s"] = float(sim.time)
            rec["pos_sum_first3_after_1"] = pos1
            rec["pos_sum_first3_after_2"] = pos2
            rec["finite"] = bool(sim.state_is_finite()) if hasattr(sim, "state_is_finite") else None
            rec["warp_mempool_after_run_mib"] = warp_mempool_mib()
            rec["smi_used_after_run_mib"] = smi_used_mib()

            frame_times = []
            t_r0 = now()
            frame = sim.render("bench")
            rec["render_first_s"] = now() - t_r0
            rgb = frame["rgb"]
            rec["render_shape"] = list(rgb.shape)
            rec["render_mean_rgb"] = [float(v) for v in rgb.mean(axis=(0, 1))]
            for _ in range(render_frames):
                tr = now()
                _ = sim.render("bench")
                frame_times.append(now() - tr)
            rec["render_warm_s"] = frame_times
            rec["render_warm_median_s"] = statistics.median(frame_times)
            rec["render_warm_min_s"] = min(frame_times)
            if n in (16, 64):
                try:
                    import imageio.v3 as iio
                    p = os.path.join(outdir, f"scale_{device.replace(':', '_')}_{n}.png")
                    iio.imwrite(p, rgb)
                    rec["image"] = p
                except Exception as exc:
                    rec["image_error"] = repr(exc)
            sim.close()
        except Exception as exc:
            rec["error"] = repr(exc)
            rec["traceback"] = traceback.format_exc()[-1500:]
        print(json.dumps({"scaling": rec}, ensure_ascii=False), flush=True)
        res["scale"].append(rec)
    return res


def part_batch(device, outdir, steps=100):
    res = {"device": device, "batch": [], "errors": []}
    worlds_list = (1, 4, 16, 64, 256) if device != "cpu" else (1, 4)
    for w in worlds_list:
        rec = {"num_worlds": w, "boxes_per_world": 1, "steps": steps}
        rec["warp_mempool_before_mib"] = warp_mempool_mib()
        rec["smi_used_before_mib"] = smi_used_mib()
        try:
            scene, refs = make_cube_scene(1, camera=False)
            t0 = now()
            sim = scene.build(num_worlds=w, device=device)
            rec["build_s"] = now() - t0
            rec["platform"] = str(sim.platform)
            rec["sim_num_worlds"] = int(sim.num_worlds)
            rec["warp_mempool_after_build_mib"] = warp_mempool_mib()
            rec["smi_used_after_build_mib"] = smi_used_mib()
            tr = timed_run(sim, steps)
            tr2 = timed_run(sim, steps)
            rec["run_s"] = tr
            rec["run2_s"] = tr2
            rec["ms_per_step_total"] = 1000.0 * tr / steps
            rec["ms_per_step_per_world"] = 1000.0 * tr / steps / w
            rec["world_steps_per_s"] = (steps * w) / tr
            rec["world_steps_per_s_second"] = (steps * w) / tr2
            rec["sim_time_s"] = float(sim.time)
            rec["finite"] = bool(sim.state_is_finite()) if hasattr(sim, "state_is_finite") else None
            rec["pos_box0_world0"] = [float(v) for v in refs[0].position]
            if w > 1:
                try:
                    rec["pos_box0_world1"] = [float(v) for v in refs[0].world(1).position]
                except Exception as exc:
                    rec["world1_error"] = repr(exc)
            rec["warp_mempool_after_run_mib"] = warp_mempool_mib()
            rec["smi_used_after_run_mib"] = smi_used_mib()
            sim.close()
        except Exception as exc:
            rec["error"] = repr(exc)
            res["errors"].append(f"num_worlds={w}: {exc!r}")
        print(json.dumps({"batch": rec}, ensure_ascii=False), flush=True)
        res["batch"].append(rec)
    return res


def part_demos(device, outdir, steps=100):
    res = {"device": device, "demo_throughput": [],
           "note": "synthetic single-cube demos, 100 control steps each, no policy/no render/no collection; not the paper's 500-demo pipeline"}
    counts = (10, 50, 100) if device != "cpu" else (10, 50)
    for n in counts:
        rec = {"demos": n, "steps_per_demo": steps}
        try:
            if device == "cpu":
                t_all = now()
                t_build = 0.0
                t_run = 0.0
                finals = []
                for i in range(n):
                    scene, refs = make_cube_scene(1, camera=False)
                    tb = now()
                    sim = scene.build(device=device)
                    t_build += now() - tb
                    tr = now()
                    sim.run(steps).sync()
                    t_run += now() - tr
                    finals.append(float(refs[0].position[2]))
                    sim.close()
                total = now() - t_all
                rec["mode"] = "serial_independent_sims"
                rec["build_total_s"] = t_build
                rec["run_total_s"] = t_run
                rec["wall_total_s"] = total
                rec["wall_s_per_demo"] = total / n
                rec["run_s_per_demo"] = t_run / n
                rec["final_z_min_max"] = [min(finals), max(finals)]
            else:
                scene, refs = make_cube_scene(1, camera=False)
                t_all = now()
                tb = now()
                sim = scene.build(num_worlds=n, device=device)
                t_build = now() - tb
                tr = now()
                sim.run(steps).sync()
                t_run = now() - tr
                total = now() - t_all
                rec["mode"] = "replicated_batch_one_model"
                rec["build_total_s"] = t_build
                rec["run_total_s"] = t_run
                rec["wall_total_s"] = total
                rec["wall_s_per_demo"] = total / n
                rec["run_s_per_demo"] = t_run / n
                rec["sim_num_worlds"] = int(sim.num_worlds)
                rec["platform"] = str(sim.platform)
                rec["finite"] = bool(sim.state_is_finite()) if hasattr(sim, "state_is_finite") else None
                zs = []
                for w in (0, n // 2, n - 1):
                    try:
                        zs.append(float(refs[0].world(int(w)).position[2]))
                    except Exception:
                        pass
                rec["final_z_samples"] = zs
                sim.close()
            rec["run_world_steps_per_s"] = (n * steps) / rec["run_total_s"]
        except Exception as exc:
            rec["error"] = repr(exc)
            rec["traceback"] = traceback.format_exc()[-1000:]
        print(json.dumps({"demos": rec}, ensure_ascii=False), flush=True)
        res["demo_throughput"].append(rec)
    return res


def make_ramp_scene(angle_deg, mu, mass=None):
    angle = math.radians(angle_deg)
    qx, qy, qz, qw = 0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2)
    half = (0.25, 0.15, 0.01)
    cx, cy, cz = 0.0, 0.0, 0.30
    start_x = -0.16
    top_offset = (half[2] + 0.025) / math.cos(angle)
    cube_z = cz - start_x * math.tan(angle) + top_offset + 0.005
    s = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ)
    s.add(rss.slab(name="ramp", half=half, at=(cx, cy, cz, qx, qy, qz, qw), friction=mu))
    kw = dict(name="cube", half=(0.025,) * 3, at=(start_x, 0.0, cube_z), friction=mu)
    if mass is not None:
        kw["mass"] = mass
    c = s.add(rss.box(**kw))
    return s, c, start_x, cube_z


def part_param(device, outdir):
    res = {"device": device, "ramp_trials": [], "drop_trials": [], "errors": []}
    trials = []
    for mu in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 0.80, 1.00):
        trials.append({"kind": "friction", "angle_deg": 12.0, "mu": mu, "mass": None, "steps": 100})
    for ang in (5.0, 10.0, 15.0, 20.0, 25.0):
        trials.append({"kind": "angle", "angle_deg": ang, "mu": 0.30, "mass": None, "steps": 100})
    for m in (0.02, 0.10, 0.50, 2.00):
        trials.append({"kind": "mass", "angle_deg": 12.0, "mu": 0.20, "mass": m, "steps": 100})

    for spec in trials:
        rec = dict(spec)
        try:
            s, c, start_x, cube_z = make_ramp_scene(spec["angle_deg"], spec["mu"], spec["mass"])
            t0 = now()
            sim = s.build(device=device)
            rec["build_s"] = now() - t0
            t1 = now()
            sim.run(spec["steps"]).sync()
            rec["run_s"] = now() - t1
            pos = np.asarray(c.position, dtype=float)
            vel = np.asarray(c.velocity, dtype=float)
            rec["end_xyz"] = [float(v) for v in pos]
            rec["dx_m"] = float(pos[0] - start_x)
            rec["dz_m"] = float(pos[2] - cube_z)
            rec["end_speed_mps"] = float(np.linalg.norm(vel[:3]))
            rec["sim_time_s"] = float(sim.time)
            rec["finite"] = bool(sim.state_is_finite()) if hasattr(sim, "state_is_finite") else None
            rec["static_threshold_mu"] = math.tan(math.radians(spec["angle_deg"]))
            rec["slides_by_threshold"] = bool(spec["mu"] < math.tan(math.radians(spec["angle_deg"])))
            sim.close()
        except Exception as exc:
            rec["error"] = repr(exc)
            rec["traceback"] = traceback.format_exc()[-1000:]
            res["errors"].append(f"{spec}: {exc!r}")
        print(json.dumps({"ramp_trial": rec}, ensure_ascii=False), flush=True)
        res["ramp_trials"].append(rec)

    for rest in (0.0, 0.3, 0.6, 0.9):
        rec = {"kind": "restitution", "restitution": rest, "steps": 100}
        try:
            s = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ)
            slab = s.add(rss.slab(name="floor", half=(0.4, 0.4, 0.05), at=(0.0, 0.0, 0.0), friction=0.5))
            ball = s.add(rss.sphere(name="ball", radius=0.025, at=(0.0, 0.0, 0.35), friction=0.5))
            sim = s.build(device=device, warmup=False)
            written = {}
            for rname, ref in (("slab", slab), ("ball", ball)):
                for tun in ref.tunables():
                    if tun.name == "contact":
                        written[rname] = bool(tun.write("restitution", rest))
            rec["tunable_write"] = written
            sim.reset()
            t1 = now()
            zs = []
            for _ in range(rec["steps"]):
                sim.run(1).sync()
                zs.append(float(ball.position[2]))
            rec["run_s"] = now() - t1
            rec["start_z"] = 0.35
            rec["min_z"] = float(min(zs))
            rec["max_z_after_first_contact"] = float(max(zs[5:])) if len(zs) > 5 else float(max(zs))
            rec["final_z"] = float(zs[-1])
            rec["z_series_every10"] = [float(v) for v in zs[::10]]
            rec["finite"] = bool(sim.state_is_finite()) if hasattr(sim, "state_is_finite") else None
            sim.close()
        except Exception as exc:
            rec["error"] = repr(exc)
            rec["traceback"] = traceback.format_exc()[-1000:]
            res["errors"].append(f"restitution={rest}: {exc!r}")
        print(json.dumps({"drop_trial": rec}, ensure_ascii=False), flush=True)
        res["drop_trials"].append(rec)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--part", default="all", choices=["scaling", "batch", "demos", "param", "all"])
    ap.add_argument("--out", default="/dev/shm/tangzh_rss/deep_out")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = args.device.replace(":", "_")
    result = {"device": args.device, "part": args.part,
              "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "errors": []}
    t0 = now()
    if args.part in ("scaling", "all"):
        result["scaling"] = part_scaling(args.device, args.out, steps=args.steps)
    if args.part in ("batch", "all"):
        result["batch"] = part_batch(args.device, args.out, steps=args.steps)
    if args.part in ("demos", "all"):
        result["demos"] = part_demos(args.device, args.out, steps=args.steps)
    if args.part in ("param", "all"):
        result["param"] = part_param(args.device, args.out)
    result["elapsed_s"] = now() - t0
    path = os.path.join(args.out, f"deep_{tag}_{args.part}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print("WROTE", path, "elapsed_s=", result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
