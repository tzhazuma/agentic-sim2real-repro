# -*- coding: utf-8 -*-
"""P6 Task 4a: official LIBERO-plus perturbation benchmark on libero_object (149, liberoplus_venv).

Groups (N=30 episodes each):
  Official shipped .bddl perturbation files (classified by suffix on canonical libero_object task names):
    Base (30 episodes over 10 canonical tasks x 3 pruned_init states)
    Background Textures   (_table_N.bddl)
    Light Conditions      (_light_N.bddl)
    Language Instructions (_language_N.bddl)
    Objects Layout        (_add_N.bddl)
  Controlled perturbation axes applied on official Base scenes (documented explicitly in report;
  LIBERO-plus task_classification.json lists composite _view_/_noise_ names whose .bddl files are
  not shipped in the repo's bddl_files directory):
    CameraView_Controlled : agentview camera body translated +-3.5cm in x/y, +-1.5cm z, rotated +-6 deg pitch
    RobotInit_Controlled  : 6 arm joint positions perturbed by N(0, 0.08 rad) at episode start
Policy: StateOracle scripted pick-and-place (P3 verified ScriptedPickPlace using GT state) + RandomBaseline (20).
Perception sensitivity metric (offline, exact pinhole geometry): project each target object's GT 3D
position into agentview using current extrinsics, then unproject that pixel back to the object's
reference z-plane using (a) current extrinsics (sanity, ~0mm when z matches) and (b) BASE nominal
camera extrinsics (stale-calibration localization error in mm induced by viewpoint shift). Also
measure ground-plane unprojection shift under perturbed lighting? Camera extrinsics unchanged there.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("LIBERO_CONFIG_PATH", "/data/tangzh/r2s2r_libero_eval/liberoplus_cfg")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import sys, json, time, math, random, re
import numpy as np
from pathlib import Path
import multiprocessing as _mp
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "/data/tangzh/r2s2r_libero_eval")
sys.path.insert(0, "/data/tangzh/liberoplus_dl/stubs")
sys.path.insert(0, "/data/tangzh/LIBERO-plus-main")

import eval_libero_p3 as E

ROOT = Path("/data/tangzh/LIBERO-plus-main/libero/libero")
N_PER_GROUP = 30


def is_canonical_base(stem):
    return bool(re.match(r"^pick_up_the_[a-z_]+_and_place_it_in_the_basket$", stem))


def build_jobs(ref):
    bdir = ROOT / "bddl_files" / "libero_object"
    all_f = [f for f in bdir.glob("*.bddl") if " " not in f.name]
    bases = sorted(f.stem for f in all_f if is_canonical_base(f.stem))
    rng = random.Random(20261229)
    groups = {}
    pat_map = {
        "Background Textures": r"_table_\d+$",
        "Light Conditions": r"_light_\d+$",
        "Language Instructions": r"_language_\d+$",
        "Objects Layout": r"_add_\d+$",
    }
    for g, pat in pat_map.items():
        cand = sorted(f for f in all_f if re.search(pat, f.stem))
        rng.shuffle(cand)
        groups[g] = [(str(f), 0, f.stem) for f in cand[:N_PER_GROUP]]
    groups["Base"] = [(str(bdir / (bases[i % len(bases)] + ".bddl")), i // len(bases),
                       bases[i % len(bases)]) for i in range(N_PER_GROUP)]
    for g in ("CameraView_Controlled", "RobotInit_Controlled"):
        groups[g] = [(str(bdir / (bases[i % len(bases)] + ".bddl")), i, bases[i % len(bases)])
                     for i in range(N_PER_GROUP)]
    order = ["Base", "Background Textures", "Light Conditions", "Language Instructions",
             "Objects Layout", "CameraView_Controlled", "RobotInit_Controlled"]
    jobs = []
    for g in order:
        for (bp, off, stem) in groups[g]:
            jobs.append((g, bp, off, ref))
    return jobs, order, bases


def calibrate_reference():
    bdir = ROOT / "bddl_files" / "libero_object"
    base = bdir / "pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=str(base), camera_heights=E.CAM_H, camera_widths=E.CAM_W,
                             use_camera_obs=False, ignore_done=True, horizon=10 ** 7)
    try:
        env.reset()
        sim = env.env.sim
        pos = np.array(sim.data.get_camera_xpos("agentview"), dtype=float)
        R = np.array(sim.data.get_camera_xmat("agentview"), dtype=float).reshape(3, 3)
        fovy = 45.0
        try:
            cnames = [str(x) for x in sim.model.camera_names]
            cid = cnames.index("agentview")
            fovy = float(np.array(sim.model.cam_fovy)[cid])
        except Exception:
            pass
        # table reference plane z: mean z of target objects at settled initial state
        for _ in range(10):
            env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        sob = E.scene_objects(env)
        zs = [v[2] for k, v in sob.items() if "basket" not in k]
        z_ref = float(np.median(zs)) if zs else float(np.median([v[2] for v in sob.values()]))
        return dict(pos_nom=pos.tolist(), R_nom=R.tolist(), fovy=fovy, z_ref=z_ref)
    finally:
        try:
            env.close()
        except Exception:
            pass


def unproj_uv(cam_pos, cam_R, fovy, u, v, W, H, z_plane):
    fy = 0.5 * H / math.tan(math.radians(fovy) / 2.0)
    ray_c = np.array([(u - W / 2.0) / fy, -(v - H / 2.0) / fy, -1.0])
    ray_w = cam_R @ ray_c
    denom = ray_w[2] if abs(ray_w[2]) > 1e-9 else (1e-9 if ray_w[2] >= 0 else -1e-9)
    t = (z_plane - cam_pos[2]) / denom
    return cam_pos + t * ray_w


def _perturb_camera(sim, rng):
    import mujoco
    mraw = sim.model._model if hasattr(sim.model, "_model") else sim.model
    d_raw = sim.data._data if hasattr(sim.data, "_data") else sim.data
    cid = int(mujoco.mj_name2id(mraw, mujoco.mjtObj.mjOBJ_CAMERA, "agentview"))
    cbody = int(mraw.cam_bodyid[cid])
    mraw.body_pos[cbody, 0] += float(rng.uniform(-0.035, 0.035))
    mraw.body_pos[cbody, 1] += float(rng.uniform(-0.035, 0.035))
    mraw.body_pos[cbody, 2] += float(rng.uniform(-0.015, 0.015))
    ang = float(rng.uniform(-0.10, 0.10))
    q_delta = np.array([math.cos(ang / 2), math.sin(ang / 2), 0.0, 0.0])
    q_new = np.zeros(4)
    mujoco.mju_mulQuat(q_new, np.array(mraw.body_quat[cbody], dtype=float), q_delta)
    mraw.body_quat[cbody] = q_new
    mujoco.mj_forward(mraw, d_raw)


def _perturb_robot_qpos(sim, rng):
    q0 = np.array(sim.data.qpos[:6], dtype=float)
    q1 = q0 + rng.normal(0.0, 0.08, size=6)
    sim.data.qpos[:6] = q1
    sim.data.qvel[:6] = 0.0
    sim.forward()


def run_oracle_episode(env, meta, sob0):
    pol = E.ScriptedPickPlace(dict(meta, objects=sob0))
    steps = 0
    success = bool(env.check_success())
    while steps < E.MAX_STEPS_DEFAULT and not success:
        env.step(pol.act(E.get_obs(env)))
        steps += 1
        success = bool(env.check_success())
    return bool(success), int(steps)


def run_random_episode(env):
    rng = np.random.RandomState(12345)
    steps = 0
    success = bool(env.check_success())
    while steps < 200 and not success:
        act = rng.uniform(-1.0, 1.0, size=7)
        act[6] = 1.0 if act[6] > 0 else -1.0
        env.step(act)
        steps += 1
        success = bool(env.check_success())
    return bool(success), int(steps)


def run_job(job):
    group, bddl_path, init_off, ref = job
    from libero.libero.envs import OffScreenRenderEnv
    t0 = time.time()
    try:
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=E.CAM_H, camera_widths=E.CAM_W,
                                 use_camera_obs=False, ignore_done=True, horizon=10 ** 7)
        try:
            env.reset()
            sim = env.env.sim
            used_init = "reset"
            if group == "Base" and init_off > 0:
                init_p = ROOT / "init_files/libero_object" / (Path(bddl_path).stem + ".pruned_init")
                if init_p.exists():
                    sts = E.load_init_states(init_p)
                    cand = np.asarray(sts[init_off % len(sts)]).reshape(-1)
                    if cand.shape[0] == len(np.asarray(sim.get_state().flatten()).reshape(-1)):
                        env.set_init_state(cand)
                        sim.forward()
                        used_init = "pruned_init"
            elif group == "Base":
                # also diversify Base via 10 pruned_init states: episode 0 uses state 0
                init_p = ROOT / "init_files/libero_object" / (Path(bddl_path).stem + ".pruned_init")
                if init_p.exists():
                    sts = E.load_init_states(init_p)
                    cand = np.asarray(sts[0]).reshape(-1)
                    if cand.shape[0] == len(np.asarray(sim.get_state().flatten()).reshape(-1)):
                        env.set_init_state(cand)
                        sim.forward()
                        used_init = "pruned_init"
            # settle 10 steps with gripper open so spawned objects rest at physical positions
            for _ in range(10):
                env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            if group == "CameraView_Controlled":
                _perturb_camera(sim, np.random.RandomState(7000 + init_off * 13))
            elif group == "RobotInit_Controlled":
                _perturb_robot_qpos(sim, np.random.RandomState(8000 + init_off * 17))
            meta = E.get_meta(env, Path(bddl_path))
            sob0 = E.scene_objects(env)

            # geometric perception metrics
            pos_cur = np.array(sim.data.get_camera_xpos("agentview"), dtype=float)
            R_cur = np.array(sim.data.get_camera_xmat("agentview"), dtype=float).reshape(3, 3)
            pos_nom = np.array(ref["pos_nom"], dtype=float)
            R_nom = np.array(ref["R_nom"], dtype=float)
            fovy = float(ref["fovy"])
            z_ref = float(ref["z_ref"])
            cam_dev_mm = float(np.linalg.norm(pos_cur - pos_nom) * 1000.0)
            cosang = float(np.clip((np.trace(R_cur.T @ R_nom) - 1.0) / 2.0, -1.0, 1.0))
            cam_rot_deg = float(math.degrees(math.acos(cosang)))
            # projection of object GT point into image then unprojection with current vs stale extrinsics
            pt = None
            for k in meta.get("goal_objects", []):
                for sk, v in sob0.items():
                    if sk == k or sk.startswith(k):
                        pt = np.array(v, dtype=float); break
                if pt is not None:
                    break
            proj_err_cur_mm = None; proj_err_nom_mm = None
            if pt is not None:
                vc = R_cur.T @ (pt - pos_cur)
                fy = 0.5 * E.CAM_H / math.tan(math.radians(fovy) / 2.0)
                u = fy * (vc[0] / (-vc[2])) + E.CAM_W / 2.0
                v = -fy * (vc[1] / (-vc[2])) + E.CAM_H / 2.0
                # reference plane height = object top reference z so current-extrinsic unprojection is exact when z=z_ref? use pt[2] for sanity check too
                p_cur = unproj_uv(pos_cur, R_cur, fovy, u, v, E.CAM_W, E.CAM_H, float(pt[2]))
                p_nom = unproj_uv(pos_nom, R_nom, fovy, u, v, E.CAM_W, E.CAM_H, float(pt[2]))
                proj_err_cur_mm = float(np.linalg.norm(p_cur[:2] - pt[:2]) * 1000.0)
                proj_err_nom_mm = float(np.linalg.norm(p_nom[:2] - pt[:2]) * 1000.0)

            ok, steps = run_oracle_episode(env, meta, sob0)
            return dict(group=group, task=Path(bddl_path).name, init_off=int(init_off),
                        success=bool(ok), steps=int(steps), sim_time_s=round(steps * 0.05, 2),
                        cam_dev_mm=round(cam_dev_mm, 2), cam_rot_deg=round(cam_rot_deg, 2),
                        proj_err_cur_mm=round(proj_err_cur_mm, 3) if proj_err_cur_mm is not None else None,
                        proj_err_nom_mm=round(proj_err_nom_mm, 2) if proj_err_nom_mm is not None else None,
                        wall_s=round(time.time() - t0, 2))
        finally:
            try:
                env.close()
            except Exception:
                pass
    except Exception as ex:
        return dict(group=group, task=Path(bddl_path).name, success=False, error=repr(ex),
                    wall_s=round(time.time() - t0, 2))


def run_rand_job(args):
    bddl_path, seed = args
    from libero.libero.envs import OffScreenRenderEnv
    try:
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=E.CAM_H, camera_widths=E.CAM_W,
                                 use_camera_obs=False, ignore_done=True, horizon=10 ** 7)
        try:
            env.reset()
            ok, steps = run_random_episode(env)
            return dict(group="RandomBaseline", task=Path(bddl_path).name, success=bool(ok), steps=int(steps))
        finally:
            try:
                env.close()
            except Exception:
                pass
    except Exception as ex:
        return dict(group="RandomBaseline", success=False, error=repr(ex))


def summarize(sub):
    n = len(sub)
    return dict(
        n=n, n_ok=sum(1 for r in sub if r.get("success")),
        n_errors=sum(1 for r in sub if "error" in r),
        sr=round(sum(1 for r in sub if r.get("success")) / n, 4) if n else None,
        cam_dev_mm_mean=round(float(np.mean([r["cam_dev_mm"] for r in sub if "cam_dev_mm" in r])), 2) if any("cam_dev_mm" in r for r in sub) else None,
        cam_rot_deg_mean=round(float(np.mean([r["cam_rot_deg"] for r in sub if "cam_rot_deg" in r])), 2) if any("cam_rot_deg" in r for r in sub) else None,
        proj_err_cur_mm_mean=round(float(np.mean([r["proj_err_cur_mm"] for r in sub if r.get("proj_err_cur_mm") is not None])), 3) if any(r.get("proj_err_cur_mm") is not None for r in sub) else None,
        proj_err_nom_mm_mean=round(float(np.mean([r["proj_err_nom_mm"] for r in sub if r.get("proj_err_nom_mm") is not None])), 2) if any(r.get("proj_err_nom_mm") is not None for r in sub) else None,
        sim_time_succ_mean_s=round(float(np.mean([r["sim_time_s"] for r in sub if r.get("success")])), 2) if any(r.get("success") for r in sub) else None,
    )


def main():
    from scipy.stats import binomtest
    t0 = time.time()
    ref = calibrate_reference()
    print("ref:", ref, flush=True)
    jobs, order, bases = build_jobs(ref)
    res = []
    ctx = _mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        for i, r in enumerate(ex.map(run_job, jobs, chunksize=1)):
            res.append(r)
            if (i + 1) % 10 == 0 or "error" in r:
                print(f"done {i+1}/{len(jobs)} elapsed={time.time()-t0:.0f}s {r['group']} ok={r['success']} err={r.get('error')}", flush=True)
                json.dump({"partial": True, "results": res}, open("/data/tangzh/p6_libero_plus_results.json", "w"))

    rjobs = [(jobs[i][1], 500 + i) for i in range(10)] + [(jobs[4 * N_PER_GROUP + i][1], 700 + i) for i in range(10)]
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        rand_res = list(ex.map(run_rand_job, rjobs))

    summary = {g: summarize([r for r in res if r["group"] == g]) for g in order}
    summary["RandomBaseline"] = dict(n=len(rand_res), n_ok=sum(r["success"] for r in rand_res),
                                     sr=round(sum(r["success"] for r in rand_res) / len(rand_res), 4))
    base_sr = summary["Base"]["sr"]
    for g in order:
        summary[g]["retention_vs_base"] = round(summary[g]["sr"] / base_sr, 4) if base_sr and base_sr > 0 else None
        # McNemar-like binomial paired test on matched task sequence positions where pairable
        a_sub = [r for r in res if r["group"] == "Base"]
        b_sub = [r for r in res if r["group"] == g]
        n_cmp = min(len(a_sub), len(b_sub))
        b = sum(1 for i in range(n_cmp) if b_sub[i]["success"] and not a_sub[i]["success"])
        c = sum(1 for i in range(n_cmp) if not b_sub[i]["success"] and a_sub[i]["success"])
        summary[g]["mcnemar_vs_base"] = dict(a_only=b, b_only=c,
                                             p=round(1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue), 5))
    out = {"reference": ref, "summary": summary, "results": res, "random_results": rand_res,
           "partial": False, "note": "CameraView_Controlled and RobotInit_Controlled are controlled parameter perturbations on official Base scenes; Background/Light/Language/Layout groups use official shipped .bddl files of libero_object."}
    json.dump(out, open("/data/tangzh/p6_libero_plus_results.json", "w"), indent=2)
    print("SUMMARY", json.dumps(summary), flush=True)
    print("LIBERO OBJECT DONE wall_s=", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
