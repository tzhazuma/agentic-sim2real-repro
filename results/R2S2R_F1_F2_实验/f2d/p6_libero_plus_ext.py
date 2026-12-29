# -*- coding: utf-8 -*-
"""F2-D LIBERO-plus extension: two official perturbation groups NOT covered by the P6 runs.

Groups (both use official shipped .bddl + official init files of LIBERO-plus libero_object):
  1. tb_floor_textures : official `*_tb_*.bddl` files (LIBERO-plus combined floor/wall/table
     texture scenes, e.g. problem `Libero_Floor_Manipulation_Combined_Floorbrick_disp_Wallgray_plaster`),
     which were not sampled by the P6 object run (it used _table_/_light_/_language_/_add_ only).
  2. level45_hard      : official `*_level4_sample*.bddl` / `*_level5_sample*.bddl` difficulty-level
     task instances (libero_object), also not covered by P6.

Policy (identical to P6 object run p6_libero_object_plus.py, so numbers are comparable):
  StateOracle scripted pick-and-place (eval_libero_p3.ScriptedPickPlace, ground-truth state).

Run: /data/tangzh/liberoplus_venv/bin/python p6_libero_plus_ext.py [--smoke]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("LIBERO_CONFIG_PATH", "/data/tangzh/r2s2r_libero_eval/liberoplus_cfg")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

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
BDIR = ROOT / "bddl_files" / "libero_object"
N_PER_GROUP = 12
OUT_PATH = "/data/tangzh/p6_libero_plus_ext_results.json"


def build_groups():
    all_f = sorted(f for f in BDIR.glob("*.bddl") if " " not in f.name)
    rng = random.Random(20261229)
    tb = sorted(f for f in all_f if "_tb_" in f.stem)
    lvl = sorted(f for f in all_f if re.search(r"_level[45]_sample\d+$", f.stem))
    rng.shuffle(tb); rng.shuffle(lvl)
    groups = {
        "tb_floor_textures": {"files": tb[:N_PER_GROUP], "source": "official_bddl",
                              "note": "official LIBERO-plus *_tb_* combined table/wall/floor texture scenes (libero_object)"},
        "level45_hard": {"files": lvl[:N_PER_GROUP], "source": "official_bddl",
                         "note": "official LIBERO-plus *_level4/_level5_sample* difficulty-level tasks (libero_object)"},
    }
    return groups


def run_job(job):
    group, bddl_path, init_idx = job
    from libero.libero.envs import OffScreenRenderEnv
    t0 = time.time()
    try:
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=E.CAM_H, camera_widths=E.CAM_W,
                                 use_camera_obs=False, ignore_done=True, horizon=10 ** 7)
        try:
            env.reset()
            sim = env.env.sim
            used_init = "reset"
            init_p = None
            try:
                init_p = E.init_file_for(ROOT, Path(bddl_path))
            except Exception:
                base = Path(bddl_path).stem.split("_level")[0]
                for cand in (ROOT / "init_files/libero_newobj/libero_object" / (Path(bddl_path).stem + ".pruned_init"),
                             ROOT / "init_files/libero_object" / (base + ".pruned_init")):
                    if cand.exists():
                        init_p = cand
                        break
            if init_p is not None and Path(init_p).exists():
                sts = E.load_init_states(Path(init_p))
                cand = np.asarray(sts[init_idx % len(sts)]).reshape(-1)
                if cand.shape[0] == len(np.asarray(sim.get_state().flatten()).reshape(-1)):
                    env.set_init_state(cand)
                    sim.forward()
                    used_init = "pruned_init"
            for _ in range(10):
                env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            meta = E.get_meta(env, Path(bddl_path))
            sob0 = E.scene_objects(env)
            pol = E.ScriptedPickPlace(dict(meta, objects=sob0))
            steps = 0
            success = bool(env.check_success())
            while steps < E.MAX_STEPS_DEFAULT and not success:
                env.step(pol.act(E.get_obs(env)))
                steps += 1
                success = bool(env.check_success())
            return dict(group=group, task=Path(bddl_path).name, init_file=Path(init_p).name if init_p else None,
                        used_init=used_init, init_idx=int(init_idx), success=bool(success),
                        steps=int(steps), sim_time_s=round(steps * 0.05, 2),
                        instruction=meta.get("instruction"), goal_objects=meta.get("goal_objects"),
                        wall_s=round(time.time() - t0, 2))
        finally:
            try:
                env.close()
            except Exception:
                pass
    except Exception as ex:
        return dict(group=group, task=Path(bddl_path).name, success=False, error=repr(ex),
                    wall_s=round(time.time() - t0, 2))


def summarize(sub):
    n = len(sub)
    if n == 0:
        return {}
    ok = [r for r in sub if r.get("success")]
    return dict(n=n, n_ok=len(ok), n_errors=sum(1 for r in sub if "error" in r),
                SR=round(len(ok) / n, 4),
                sim_time_success_mean_s=round(float(np.mean([r["sim_time_s"] for r in ok])), 2) if ok else None,
                steps_mean=round(float(np.mean([r["steps"] for r in sub if "steps" in r])), 1))


def main():
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    groups = build_groups()
    jobs = []
    for g, info in groups.items():
        files = info["files"][:2] if smoke else info["files"]
        for k, f in enumerate(files):
            jobs.append((g, str(f), k))
    print("jobs", len(jobs), {g: len(v["files"]) for g, v in groups.items()}, flush=True)
    ctx = _mp.get_context("spawn")
    res = []
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        for i, r in enumerate(ex.map(run_job, jobs, chunksize=1)):
            res.append(r)
            print(f"done {i+1}/{len(jobs)} {r['group']} {r['task']} ok={r.get('success')} steps={r.get('steps')} err={r.get('error')}", flush=True)
            json.dump({"partial": True, "results": res}, open(OUT_PATH if not smoke else "/data/tangzh/p6_libero_plus_ext_smoke.json", "w"), indent=1)
    summary = {g: summarize([r for r in res if r["group"] == g]) for g in groups}
    out = {"source": "LIBERO-plus official libero_object bddl + init files",
           "policy": "StateOracle scripted pick-and-place (eval_libero_p3.ScriptedPickPlace, GT state) -- same as P6 object run",
           "groups": {g: {"source": v["source"], "note": v["note"],
                          "files": [Path(f).name for f in (v["files"][:2] if smoke else v["files"])]} for g, v in groups.items()},
           "summary": summary, "results": res, "partial": bool(smoke),
           "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(OUT_PATH if not smoke else "/data/tangzh/p6_libero_plus_ext_smoke.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)
    print("DONE wall_s=", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
