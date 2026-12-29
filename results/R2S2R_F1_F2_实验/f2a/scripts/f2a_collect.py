# -*- coding: utf-8 -*-
"""Collect closed-loop teacher (GeoExpert) rollouts with 84x84 topcam RGB + obs + actions for route 2 / route 3."""
import os, sys, time, json
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
from f2a_common import (EnvRunner, TeacherPolicy, run_episode, get_train_seeds, WORK, IMG_SIZE)

def main():
    runner = EnvRunner()
    pol = TeacherPolicy()
    seeds = get_train_seeds(80, seed=20261229)
    obs_all, act_all, img_all, lens = [], [], [], []
    n_ok = 0
    n_attempt = 0
    t0 = time.time()
    for i, params in enumerate(seeds):
        if sum(lens) >= 3200 or n_attempt >= 80:
            break
        # run teacher and record per-step obs/image/action
        r = runner.r
        o = runner.reset(params)
        pol.reset()
        ob_l, ac_l, im_l = [], [], []
        done = False
        info = {"success": False}
        for t in range(150):
            a = pol.ex.act(o, r.env.p_ref.copy())
            im = runner.render84()
            ob_l.append(np.asarray(o, dtype=np.float32).copy())
            ac_l.append(np.asarray(a, dtype=np.float32).copy())
            im_l.append(im.copy())
            o, rw, done, info = r.step(a)
            if done:
                break
        n_attempt += 1
        if info.get("success", False) and len(ob_l) >= 8:
            n_ok += 1
            obs_all.append(np.stack(ob_l)); act_all.append(np.stack(ac_l)); img_all.append(np.stack(im_l))
            lens.append(len(ob_l))
        if (i + 1) % 10 == 0:
            print(f"[collect] attempted={n_attempt} ok={n_ok} windows={sum(lens)} wall={time.time()-t0:.1f}s", flush=True)
    obs = np.concatenate(obs_all, 0); act = np.concatenate(act_all, 0); img = np.concatenate(img_all, 0)
    lens = np.asarray(lens, dtype=np.int64)
    np.savez_compressed(os.path.join(WORK, "train_data.npz"), obs=obs, act=act, img=img, lens=lens)
    meta = {"n_attempt": n_attempt, "n_success_traj": n_ok, "train_teacher_sr": round(n_ok / max(1, n_attempt), 4),
            "n_windows_steps": int(len(obs)), "img_size": IMG_SIZE, "wall_s": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(WORK, "collect_meta.json"), "w"), indent=2)
    print("[collect] DONE", json.dumps(meta), flush=True)

if __name__ == "__main__":
    main()
