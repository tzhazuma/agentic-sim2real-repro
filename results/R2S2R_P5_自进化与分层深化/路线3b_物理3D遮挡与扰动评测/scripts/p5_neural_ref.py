# -*- coding: utf-8 -*-
"""Optional 4th method reference: P2 pure-vision neural policy (vision_policy_runner + seed0_E_r3.pt)
on a subset of paired seeds under the physical perturbation levels."""
import os, sys, json, time
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
import p5_scene as S
import p5_bench as B
import p5_scene as PS

CKPT = r"C:\Users\tzh03\piper_hier_bridge\evo_ckpts\seed0_E_r3.pt"
OUT = os.path.join(S.OUT_DIR, "scripts", "neural_ref_results.json")
N_SEEDS = 12


def apply_cfg_generic(m, cfg):
    gn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
    bn = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    blk_b, blk_g = bn("yellow_block"), gn("yellow_block_g")
    occ_b, occ_g = bn("p5_occluder"), gn("p5_occluder_g")
    m.geom_friction[blk_g, 0] = B.BLOCK_MU_BASE * cfg["mu_scale"]
    # inertia base from the original unscaled model (0.06 mass box)
    iner0 = m.body_inertia[blk_b] * (B.BLOCK_MASS_BASE / max(m.body_mass[blk_b], 1e-9))
    m.body_mass[blk_b] = B.BLOCK_MASS_BASE * cfg["mass_scale"]
    m.body_inertia[blk_b] = iner0 * cfg["mass_scale"]
    occ = cfg["occluder"]
    if occ is None:
        m.body_pos[occ_b] = [3.0, 3.0, 0.0]
        m.geom_contype[occ_g] = 0; m.geom_conaffinity[occ_g] = 0
        m.geom_size[occ_g] = [0.025, 0.04, 0.10]; m.geom_pos[occ_g] = [0, 0, 0.10]
    else:
        m.body_pos[occ_b] = [occ["xy"][0], occ["xy"][1], 0.0]
        m.body_quat[occ_b] = PS.yaw_quat(occ["yaw"])
        m.geom_pos[occ_g] = [0.0, 0.0, occ["H"] / 2.0]
        m.geom_size[occ_g] = [occ["depth"] / 2.0, occ["width"] / 2.0, occ["H"] / 2.0]
        m.geom_contype[occ_g] = 1; m.geom_conaffinity[occ_g] = 1
    cl = cfg["clutter"]
    for i in range(S.N_CLUTTER):
        g = gn(f"p5_clutter_{i}_g"); b = bn(f"p5_clutter_{i}")
        if i < len(cl):
            hs = cl[i]["hs"]
            m.geom_size[g] = [hs, hs, hs]
            mass = 900.0 * (2 * hs) ** 3
            m.body_mass[b] = mass
            iner = mass * (2 * hs) ** 2 / 6.0
            m.body_inertia[b] = [iner, iner, iner]
            m.geom_contype[g] = 1; m.geom_conaffinity[g] = 1
        else:
            m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
            m.body_pos[b] = [2.0 + 0.2 * i, 2.0, 0.017]
    mujoco.mj_setConst(m, mujoco.MjData(m))


def main():
    from vision_policy_runner import VisionPolicyRunner
    from nets import load_actor, actor_to_numpy, numpy_actor_det
    w = actor_to_numpy(load_actor(CKPT)[0])
    runner = VisionPolicyRunner(S.XML_DERIVED)
    env = runner.env; m = env.m
    arm_ids = set(g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("L_"))
    obs_ids = set(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "p5_occluder_g") for _ in [0])
    obs_ids |= set(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"p5_clutter_{i}_g") for i in range(S.N_CLUTTER))
    mon = {"on": False, "steps": 0, "occ": 0, "clut": 0}
    orig_step = mujoco.mj_step
    occ_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "p5_occluder_g")

    def mon_step(mm, dd, *a, **k):
        r = orig_step(mm, dd, *a, **k)
        if mon["on"] and dd is env.datas[0] and dd.ncon:
            nc = dd.ncon
            g1 = dd.contact.geom1[:nc]; g2 = dd.contact.geom2[:nc]
            for ci in range(nc):
                a1, b1 = int(g1[ci]), int(g2[ci])
                if (a1 in obs_ids and b1 in arm_ids) or (b1 in obs_ids and a1 in arm_ids):
                    mon["steps"] += 1
                    if a1 == occ_g or b1 == occ_g:
                        mon["occ"] += 1
                    else:
                        mon["clut"] += 1
        return r
    mujoco.mj_step = mon_step

    ts = json.load(open(B.TESTSEEDS_JSON))
    seeds = [t["seed"] for t in ts["trials"]][:N_SEEDS]
    out = []
    t0 = time.time()
    for level in ["L0_clean", "L2_occluder", "L4_severe_physics"]:
        for seed in seeds:
            cfg = B.build_cfg(level, seed, B.raw_candidate(seed))
            apply_cfg_generic(m, cfg)
            runner.global_bias = np.array(cfg["bias"], dtype=float)
            runner.topcam_noise = float(cfg["noise"]); runner.topcam_glare = False
            runner.n_wrist_blk_hits = 0; runner.n_wrist_bas_hits = 0; runner._step_count = 0
            runner.held_rel = None; runner.block_init_hint = (cfg["bx"], cfg["by"]); runner.close_ticks = 0
            env.reset(cfg["bx"], cfg["by"], cfg["yaw"], cfg["tx"], cfg["ty"], settle=10)
            d = env.datas[0]
            for i, c in enumerate(cfg["clutter"]):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"p5_clutter_{i}_j")
                q = m.jnt_qposadr[jid]; dd = m.jnt_dofadr[jid]
                d.qpos[q:q + 3] = [c["xy"][0], c["xy"][1], c["hs"] + 0.0005]
                d.qpos[q + 3:q + 7] = PS.yaw_quat(c["yaw"]); d.qvel[dd:dd + 6] = 0.0
            mujoco.mj_forward(m, d)
            for _ in range(25):
                orig_step(m, d)
            runner._top_obs_init()
            o = runner._current_obs()
            mon["on"] = True; mon["steps"] = 0; mon["occ"] = 0; mon["clut"] = 0
            done = False; info = {"success": False}; steps = 0
            for t in range(150):
                a = numpy_actor_det(w, o[None])[0]
                o, r, done, info = runner.step(a)
                steps = t + 1
                if done:
                    break
            mon["on"] = False
            rec = dict(level=level, seed=seed, success=bool(info["success"]), oob=bool(info.get("oob", False)),
                       steps=int(steps), coll_steps=int(mon["steps"]), occ_steps=int(mon["occ"]),
                       clutter_steps=int(mon["clut"]), blk_final=[round(float(x), 4) for x in d.xpos[env.b_blk]])
            out.append(rec)
        rs = [r for r in out if r["level"] == level]
        print(f"{level}: success {sum(r['success'] for r in rs)}/{len(rs)}  collided {sum(r['coll_steps']>0 for r in rs)}/{len(rs)}  "
              f"mean coll steps {np.mean([r['coll_steps'] for r in rs]):.1f}  elapsed {time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(OUT, "w"), indent=2)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
