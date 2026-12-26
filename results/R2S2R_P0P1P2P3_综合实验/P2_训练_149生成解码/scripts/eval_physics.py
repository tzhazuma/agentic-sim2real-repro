# -*- coding: utf-8 -*-
"""Local MuJoCo physics evaluation of P2 decoded trajectories (runs on Windows Python 3.14 + mujoco).

Replays each predicted (80,7) trajectory on the left arm from home, 16 mj_step per frame,
then settles 40 steps. Success = yellow_block centroid inside white_basket cavity.
"""
import os, sys, json, time
import numpy as np
import mujoco

XML = r"C:/Users/tzh03/Downloads/复现结果/PiPER_PiPER数据集建模/导出场景_待确认/07_put_block_inside_basket.xml"
IK_DIR = r"C:/Users/tzh03/piper_extract_local"
sys.path.insert(0, IK_DIR)
from ik_controller import DualPiperIK

_M = None
_BID_BLK = None
_BID_BAS = None
_JID_BLK = None


def _init_worker():
    global _M, _BID_BLK, _BID_BAS, _JID_BLK
    if _M is None:
        _M = mujoco.MjModel.from_xml_path(XML)
        _BID_BLK = mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
        _BID_BAS = mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, "white_basket")
        _JID_BLK = [j for j in range(_M.njnt) if _M.jnt_bodyid[j] == _BID_BLK][0]


def run_episode(args):
    """args = (seq (80,7) float32, cond (4,) float32)."""
    seq, cond = args
    _init_worker()
    m = _M
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    ik.init_home()
    qa = m.jnt_qposadr[_JID_BLK]
    d.qpos[qa:qa + 3] = [float(cond[0]), float(cond[1]), 0.0257]
    d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    t0 = time.perf_counter()
    max_z = 0.0257
    aL = ik.aid["L"]
    for t in range(seq.shape[0]):
        for i in range(6):
            d.ctrl[aL[i]] = float(seq[t, i])
        g = float(np.clip(seq[t, 6], 0.0, 1.0))
        stroke = g * 0.035
        d.ctrl[aL[6]] = stroke
        d.ctrl[aL[7]] = -stroke
        for _ in range(16):
            mujoco.mj_step(m, d)
        z = float(d.xpos[_BID_BLK][2])
        if z > max_z:
            max_z = z
    for _ in range(40):
        mujoco.mj_step(m, d)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    bp = d.xpos[_BID_BLK].copy()
    bc = d.xpos[_BID_BAS].copy()
    ok = bool((abs(bp[0] - bc[0]) < 0.14) and (abs(bp[1] - bc[1]) < 0.16) and (0.005 < bp[2] < 0.09))
    return ok, float(max_z), float(bp[0]), float(bp[1]), float(bp[2]), float(bc[0]), float(bc[1]), wall_ms, float(d.time)


def main():
    import multiprocessing as mp
    pred_path = sys.argv[1]
    out_path = sys.argv[2]
    data = np.load(pred_path)
    cond_test = data["cond_test"]           # (263, 4)
    n = len(cond_test)
    methods = [k for k in data.files if k not in ("cond_test", "seq_test_expert")]
    # stable order
    pref = ["expert", "bc_mlp", "dp_ddim20", "dp_ddim10", "dp_ddim4", "v1_b16", "v1_b64",
            "vq_c1_k256", "vq_c4_k256", "vq_c4_k64"]
    ordered = [m for m in pref if m in methods] + [m for m in methods if m not in pref]
    methods = ordered
    print("methods:", methods, "n_test:", n, flush=True)
    _init_worker()
    nw = min(8, mp.cpu_count())
    summary = {}
    details = {}
    for meth in methods:
        seqs = data[meth].astype(np.float32)
        t0 = time.time()
        with mp.Pool(nw) as pool:
            res = pool.map(run_episode, [(seqs[i], cond_test[i]) for i in range(n)], chunksize=8)
        ok = np.array([r[0] for r in res], dtype=bool)
        maxz = np.array([r[1] for r in res])
        bp = np.array([[r[2], r[3], r[4]] for r in res])
        bc = np.array([[r[5], r[6]] for r in res])
        wall = np.array([r[7] for r in res])
        nval = 63
        summary[meth] = {
            "n_test": int(n),
            "success_rate": float(ok.mean()),
            "n_success": int(ok.sum()),
            "success_rate_val63": float(ok[:min(nval, n)].mean()),
            "success_rate_extra200": float(ok[nval:].mean()) if n > nval else None,
            "lift_rate_maxz_gt_0.08": float((maxz > 0.08).mean()),
            "basket_moved_rate_dx_gt_1cm": float((np.abs(bc[:, 0] - 0.0708) > 0.01).mean()),
            "block_final_xy_mean": [float(bp[:, 0].mean()), float(bp[:, 1].mean())],
            "block_final_z_mean": float(bp[:, 2].mean()),
            "episode_wall_ms_mean": float(wall.mean()),
            "sim_time_s": float(np.mean([r[8] for r in res])),
            "eval_wall_s": round(time.time() - t0, 1),
        }
        details[meth + "_ok"] = ok.astype(np.uint8)
        details[meth + "_maxz"] = maxz.astype(np.float32)
        print(f"{meth:16s} success {ok.sum():3d}/{n} ({ok.mean()*100:5.1f}%)  val63 {ok[:nval].mean()*100:5.1f}%  extra {ok[nval:].mean()*100 if n>nval else float('nan'):5.1f}%  "
              f"lift {100*(maxz>0.08).mean():5.1f}%  wall {wall.mean():.1f}ms  ({time.time()-t0:.1f}s)", flush=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(out_path.replace(".json", "_detail.npz"), cond_test=cond_test, **details)
    print("saved", out_path)


if __name__ == "__main__":
    main()
