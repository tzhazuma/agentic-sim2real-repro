# -*- coding: utf-8 -*-
"""Build the paired test-set seeds for P5.

A candidate seed is accepted only if its scene is well-posed for ALL methods:
  * block radius r_b >= 0.25 m (so a 3D pillar of height <= 0.25 m with >=3 cm gap
    can physically occlude part of the block in the topcam view)
  * at the initial ready pose the arm does not cover the block in the topcam view
    (clean bright-yellow area >= 0.88 of nominal, centroid error <= 6 mm) and the
    basket is detected
  * the worst-case occluder (H=0.25, gap=3 cm, +12 mm clearance margin) does not
    touch the arm at the initial ready pose (no "dead-start" layout)
  * stock tool-down IK can reach hover/grasp/drop targets accurately
"""
import os, sys, math, json
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
import p5_scene as S
import p5_bench as B
import perception_p1c as perc

N_TARGET = 40


def check_candidate(sm, skill, seed):
    base = B.raw_candidate(seed)
    cfg = B.build_cfg("L0_clean", seed, base)
    sm.apply_cfg(cfg)
    env = sm.env; m, d = sm.m, sm.d
    # ---- clean topcam at ready pose
    env.reset(cfg["bx"], cfg["by"], cfg["yaw"], cfg["tx"], cfg["ty"], settle=10)
    skill.d = d; skill.ik.d = d
    skill.global_bias = np.zeros(2); skill.topcam_noise = 0.0
    est_blk, est_bas = skill.obs_top()
    diag = skill._last_top_diag
    if est_blk is None or diag["yellow"] is None or diag["basket"] is None:
        return None, "detect_fail"
    area_ratio = diag["yellow"]["area"] / B.AREA_REF_YELLOW
    err_blk = float(np.linalg.norm(est_blk[:2] - [cfg["bx"], cfg["by"]]))
    err_bas = float(np.linalg.norm(est_bas[:2] - [cfg["tx"], cfg["ty"]]))
    if diag["yellow"]["mode"] != "bright" or area_ratio < 0.88 or err_blk > 0.006:
        return None, "arm_occludes_topcam"
    if err_bas > 0.02:
        return None, "basket_est_bad"
    # ---- IK feasibility (stock _fast_ik path from ready pose)
    q_ready = env.q_ready
    def ik_err(target, q0):
        q, pe, ang, sc = env._ik_solve(np.asarray(target, float), 0.0, q0, iters=22, w_rot=0.05)
        return q, pe, ang
    q_h, pe_h, ang_h = ik_err([cfg["bx"], cfg["by"], B.HOVER_Z], q_ready)
    q_g, pe_g, ang_g = ik_err([cfg["bx"], cfg["by"], B.GRASP_Z], q_h)
    q_d, pe_d, ang_d = ik_err([cfg["tx"], cfg["ty"], 0.135], q_ready)
    if pe_h > 0.010 or ang_h > 0.16 or pe_g > 0.010 or ang_g > 0.16:
        return None, "ik_block_infeasible"
    if pe_d > 0.020:
        return None, "ik_drop_infeasible"
    # ---- worst-case occluder vs ready arm pose (+12 mm clearance margin)
    cfg_occ = B.build_cfg("L4_severe_physics", seed, base)
    if cfg_occ["occluder"] is None:
        return None, "no_occluder"
    occ = dict(cfg_occ["occluder"]); occ["H"] = 0.36; occ["xy"] = list(S.occluder_pose(
        cfg["bx"], cfg["by"], 0.36, S.MIN_GAP)[0])
    cfg_chk = dict(cfg); cfg_chk["occluder"] = occ; cfg_chk["clutter"] = []
    sm.apply_cfg(cfg_chk)
    env.reset(cfg["bx"], cfg["by"], cfg["yaw"], cfg["tx"], cfg["ty"], settle=10)
    # inflate occluder in xy by 12 mm
    g = sm.occ_geom
    sz = m.geom_size[g].copy()
    m.geom_size[g] = [sz[0] + 0.012, sz[1] + 0.012, sz[2]]
    mujoco.mj_forward(m, d)
    hits = sm.arm_obs_contacts()
    m.geom_size[g] = sz
    if hits:
        return None, "occluder_hits_ready_arm"
    diag_out = dict(seed=int(seed), area_ratio=float(area_ratio), err_blk=float(err_blk),
                    pe_h=float(pe_h), pe_g=float(pe_g), pe_d=float(pe_d),
                    r_b=float(math.hypot(cfg["bx"], cfg["by"])), base=base)
    return diag_out, "ok"


def main():
    S.build_derived_xml()
    sm = B.SceneManager(S.XML_DERIVED)
    skill = B.P5Skill(sm)
    accepted = []
    reasons = {}
    seed = 100000
    t0 = 0
    import time
    ts = time.time()
    while len(accepted) < N_TARGET and seed < 101200:
        d, why = check_candidate(sm, skill, seed)
        reasons[why] = reasons.get(why, 0) + 1
        if d is not None:
            accepted.append(d)
            print(f"[{len(accepted):2d}] seed={seed} r_b={d['r_b']:.3f} area={d['area_ratio']:.2f} "
                  f"pe_h={d['pe_h']*1000:.1f} pe_g={d['pe_g']*1000:.1f} bx={d['base']['bx']:.3f} by={d['base']['by']:.3f}",
                  flush=True)
        seed += 1
    print("reasons:", reasons, "elapsed", round(time.time() - ts, 1))
    json.dump(dict(n=len(accepted), reasons=reasons, trials=accepted), open(B.TESTSEEDS_JSON, "w"), indent=2)
    print("saved", B.TESTSEEDS_JSON)


if __name__ == "__main__":
    main()
