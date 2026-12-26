# -*- coding: utf-8 -*-
import sys, time, math
import numpy as np

sys.path.insert(0, "/tmp/r2s2r_t1_148")
from piper_env import PiperVecEnv, sample_params, MAX_STEPS


def run_episode(env, params, trace=False, dist=None):
    bx, by, yaw, tx, ty = params
    obs = env.reset(0, bx, by, yaw, tx, ty)
    phase = 0
    total_r = 0.0
    for t in range(MAX_STEPS):
        act, phase = env.expert_action(0, phase)
        obs, r, done, info = env.step(0, act)
        total_r += r
        if trace and t % 5 == 0:
            d = env.datas[0]
            tcp = d.site_xpos[env.tcp]; blk = d.xpos[env.b_blk]; bas = d.xpos[env.b_bas]
            print("t=%3d ph=%d tcp=(%.3f,%.3f,%.3f) blk=(%.3f,%.3f,%.3f) bas=(%.3f,%.3f) grasp=%s r=%.2f" % (
                t, phase, tcp[0], tcp[1], tcp[2], blk[0], blk[1], blk[2], bas[0], bas[1], info["grasped"], r))
        if done:
            return info["success"], t + 1, total_r, phase, info
    return False, MAX_STEPS, total_r, phase, info


def worker(args):
    wid, seeds = args
    env = PiperVecEnv(1)
    out = []
    for (bx, by, yaw, tx, ty) in seeds:
        succ, n, r, ph, info = run_episode(env, (bx, by, yaw, tx, ty))
        d = env.datas[0]
        out.append((succ, n, ph, info["blk_z"], info["grasped"], float(d.xpos[env.b_blk][0]), float(d.xpos[env.b_blk][1]), float(d.site_xpos[env.tcp][0]), float(d.site_xpos[env.tcp][1]), float(d.site_xpos[env.tcp][2])))
    return out


def sample(seed, n, dist="train"):
    rng = np.random.default_rng(seed)
    return [sample_params(rng, dist) for _ in range(n)]


if __name__ == "__main__":
    import multiprocessing as mp
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "trace":
        env = PiperVecEnv(1)
        q, pe, ra = env.q_ready, *env.ready_ik_err
        print("ready q", np.round(np.degrees(q), 2), "ik err", pe, ra)
        for nm, p in [("default", (-0.2066, 0.0152, 0.0, 0.0708, 0.0104)),
                      ("leftfar", (-0.25, 0.09, 20.0, 0.09, -0.03)),
                      ("rightfar", (-0.13, -0.07, -20.0, 0.03, 0.04)),
                      ("hard1", (-0.27, 0.11, 15.0, 0.09, -0.03)),
                      ("hard2", (-0.12, -0.09, -15.0, 0.03, 0.04))]:
            print("====", nm, p)
            t0 = time.time()
            succ, n, r, ph, info = run_episode(env, p, trace=True)
            print("RESULT", nm, "success", succ, "steps", n, "phase", ph, "R", round(r, 2), "t=%.2fs" % (time.time() - t0), info)
    else:
        N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
        dist = sys.argv[3] if len(sys.argv) > 3 else "train"
        params = sample(12345, N, dist)
        nw = 16
        chunks = [(w, params[w::nw]) for w in range(nw)]
        t0 = time.time()
        with mp.Pool(nw) as pool:
            res = pool.map(worker, chunks)
        flat = [x for sub in res for x in sub]
        t1 = time.time()
        succ = [x[0] for x in flat]
        print("dist", dist, "N", N, "success_rate", sum(succ) / N, "avg_steps", np.mean([x[1] for x in flat]),
              "avg_final_phase", np.mean([x[2] for x in flat]), "wall %.2fs" % (t1 - t0))
        fails = [params[i] for i in range(N) if not succ[i]]
        print("n_fail", len(fails))
        if fails:
            fa = np.array(fails)
            print("fail bx range", fa[:, 0].min(), fa[:, 0].max(), "by range", fa[:, 1].min(), fa[:, 1].max(),
                  "tx range", fa[:, 3].min(), fa[:, 3].max(), "ty range", fa[:, 4].min(), fa[:, 4].max())
            print("first fails [bx,by,yaw,tx,ty]:")
            for f in fails[:15]:
                print("   ", [round(v, 3) for v in f])
            info_f = [flat[i] for i in range(N) if not succ[i]]
            print("fail phases", [x[2] for x in info_f])
            print("fail blk_z", [round(x[3], 3) for x in info_f])
            print("fail grasped", [x[4] for x in info_f])
            print("fail blk_xy", [(round(x[5], 3), round(x[6], 3)) for x in info_f][:15])
            print("fail tcp", [(round(x[7], 3), round(x[8], 3), round(x[9], 3)) for x in info_f][:15])
