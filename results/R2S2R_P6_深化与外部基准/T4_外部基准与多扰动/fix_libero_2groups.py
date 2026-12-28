import os, sys, json, math, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("LIBERO_CONFIG_PATH", "/data/tangzh/r2s2r_libero_eval/liberoplus_cfg")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
sys.path.insert(0, "/data/tangzh/liberoplus_dl/stubs")
sys.path.insert(0, "/data/tangzh/LIBERO-plus-main")
sys.path.insert(0, "/data/tangzh")
import numpy as np, mujoco
import p6_libero_object_plus as P
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest

def _cam_perturb(sim, rng):
    m = sim.model._model; d = sim.data._data
    cid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "agentview"))
    m.cam_pos[cid, 0] += float(rng.uniform(-0.035, 0.035))
    m.cam_pos[cid, 1] += float(rng.uniform(-0.035, 0.035))
    m.cam_pos[cid, 2] += float(rng.uniform(-0.015, 0.015))
    ang = float(rng.uniform(-0.12, 0.12))
    qd = np.array([math.cos(ang/2), math.sin(ang/2), 0.0, 0.0])
    qn = np.zeros(4); mujoco.mju_mulQuat(qn, np.array(m.cam_quat[cid]), qd)
    m.cam_quat[cid] = qn
    mujoco.mj_forward(m, d)

def _qpos_perturb(sim, rng):
    m = sim.model._model; d = sim.data._data
    # perturb all 7 arm joints by N(0, 0.12 rad), reset qvel to 0
    d.qpos[:7] = d.qpos[:7] + rng.normal(0.0, 0.12, size=7)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

def run_one(job):
    group, bddl_path, init_off, ref = job
    from libero.libero.envs import OffScreenRenderEnv
    import eval_libero_p3 as E
    t0 = time.time()
    env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=E.CAM_H, camera_widths=E.CAM_W,
                             use_camera_obs=False, ignore_done=True, horizon=10**7)
    try:
        env.reset()
        sim = env.env.sim
        for _ in range(10): env.step(np.array([0,0,0,0,0,0,-1.0]))
        if group == "CameraView_Controlled":
            _cam_perturb(sim, np.random.RandomState(7000 + init_off * 13))
        else:
            _qpos_perturb(sim, np.random.RandomState(8000 + init_off * 17))
        meta = E.get_meta(env, __import__("pathlib").Path(bddl_path))
        sob0 = E.scene_objects(env)
        pos_cur = np.array(sim.data.get_camera_xpos("agentview"), dtype=float)
        R_cur = np.array(sim.data.get_camera_xmat("agentview"), dtype=float).reshape(3,3)
        pos_nom = np.array(ref["pos_nom"]); R_nom = np.array(ref["R_nom"])
        fovy = float(ref["fovy"])
        cam_dev_mm = float(np.linalg.norm(pos_cur - pos_nom) * 1000.0)
        cosang = float(np.clip((np.trace(R_cur.T @ R_nom) - 1.0) / 2.0, -1.0, 1.0))
        cam_rot_deg = float(math.degrees(math.acos(cosang)))
        pt = None
        for k in meta.get("goal_objects", []):
            for sk, v in sob0.items():
                if sk == k or sk.startswith(k): pt = np.array(v, dtype=float); break
            if pt is not None: break
        proj_err_nom_mm = None; proj_err_cur_mm = None
        if pt is not None:
            vc = R_cur.T @ (pt - pos_cur)
            fy = 0.5 * E.CAM_H / math.tan(math.radians(fovy) / 2.0)
            u = fy * (vc[0] / (-vc[2])) + E.CAM_W / 2.0
            v = -fy * (vc[1] / (-vc[2])) + E.CAM_H / 2.0
            pc = P.unproj_uv(pos_cur, R_cur, fovy, u, v, E.CAM_W, E.CAM_H, float(pt[2]))
            pn = P.unproj_uv(pos_nom, R_nom, fovy, u, v, E.CAM_W, E.CAM_H, float(pt[2]))
            proj_err_cur_mm = float(np.linalg.norm(pc[:2] - pt[:2]) * 1000.0)
            proj_err_nom_mm = float(np.linalg.norm(pn[:2] - pt[:2]) * 1000.0)
        ok, steps = P.run_oracle_episode(env, meta, sob0)
        return dict(group=group, task=__import__("pathlib").Path(bddl_path).name, init_off=int(init_off),
                    success=bool(ok), steps=int(steps), sim_time_s=round(steps*0.05,2),
                    cam_dev_mm=round(cam_dev_mm,2), cam_rot_deg=round(cam_rot_deg,2),
                    proj_err_cur_mm=round(proj_err_cur_mm,3) if proj_err_cur_mm is not None else None,
                    proj_err_nom_mm=round(proj_err_nom_mm,2) if proj_err_nom_mm is not None else None,
                    wall_s=round(time.time()-t0,2))
    finally:
        try: env.close()
        except Exception: pass

if __name__ == "__main__":
    path = "/data/tangzh/p6_libero_plus_results.json"
    d = json.load(open(path))
    ref = d["reference"]
    bdir = P.ROOT / "bddl_files" / "libero_object"
    bases = sorted(p.stem for p in bdir.glob("*.bddl") if P.is_canonical_base(p.stem))
    new_res = []
    for g in ("CameraView_Controlled", "RobotInit_Controlled"):
        jobs = [(g, str(bdir/(bases[i%len(bases)]+".bddl")), i, ref) for i in range(30)]
        with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
            rr = list(ex.map(run_one, jobs))
        new_res.extend(rr)
        s = P.summarize(rr)
        base_sr = d["summary"]["Base"]["sr"]
        a_sub = [r for r in d["results"] if r["group"] == "Base"]
        n_cmp = min(len(a_sub), len(rr))
        b = sum(1 for i in range(n_cmp) if rr[i]["success"] and not a_sub[i]["success"])
        c = sum(1 for i in range(n_cmp) if not rr[i]["success"] and a_sub[i]["success"])
        s["retention_vs_base"] = round(s["sr"]/base_sr, 4)
        s["mcnemar_vs_base"] = dict(a_only=b, b_only=c, p=round(1.0 if b+c==0 else float(binomtest(b, b+c, 0.5).pvalue), 5))
        d["summary"][g] = s
        print("FIXED", g, json.dumps(s), flush=True)
    d["results"] = [r for r in d["results"] if r["group"] not in ("CameraView_Controlled", "RobotInit_Controlled")] + new_res
    json.dump(d, open(path, "w"), indent=2)
    print("FIX LIBERO 2 GROUPS DONE", flush=True)
