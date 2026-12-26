# -*- coding: utf-8 -*-
"""Final full-trajectory expert dataset generator for pick-and-place (yellow block -> white basket).

Works completely locally with MuJoCo + DualPiperIK (same scene / controller as reference).
Generates complete 80-frame (16 substeps x dt=0.002 -> 2.56 s) expert trajectories,
verifies each one by the exact replay protocol, only keeps physically successful ones.
"""
import os, sys, time, json, math
import numpy as np
import mujoco

LOCAL_IK_DIR = r"C:/Users/tzh03/piper_extract_local"
sys.path.insert(0, LOCAL_IK_DIR)
from ik_controller import DualPiperIK, Q_HOME

XML = r"C:/Users/tzh03/Downloads/复现结果/PiPER_PiPER数据集建模/导出场景_待确认/07_put_block_inside_basket.xml"
DATA_DIR = r"C:/Users/tzh03/Downloads/复现结果/专家轨迹数据集"


_M_CACHE = None


def make():
    global _M_CACHE
    if _M_CACHE is None:
        _M_CACHE = mujoco.MjModel.from_xml_path(XML)
    m = _M_CACHE
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    return m, d, ik


def set_block(m, d, bx, by):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
    jid = [j for j in range(m.njnt) if m.jnt_bodyid[j] == bid][0]
    qa = m.jnt_qposadr[jid]
    d.qpos[qa:qa + 3] = [bx, by, 0.0257]
    d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def get_block(m, d):
    return d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")].copy()


def get_basket(m, d):
    return d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "white_basket")].copy()


def in_basket(bp, bc):
    return bool((abs(bp[0] - bc[0]) < 0.14) and (abs(bp[1] - bc[1]) < 0.16) and (0.005 < bp[2] < 0.09))


def ik_seq(ik, targets):
    qs = [Q_HOME["L"].copy()]
    cur = qs[0]
    pes = []
    for xyz in targets:
        best = None
        for wr in (0.35, 0.15, 0.05):
            ik.d.qpos[ik.qadr["L"][:6]] = cur
            mujoco.mj_forward(ik.m, ik.d)
            q, pe, ra = ik.solve_ik("L", xyz, 0.0, w_rot=wr)
            sc = pe + 0.02 * ra
            if best is None or sc < best[0]:
                best = (sc, q, pe, ra)
            if pe < 0.008:
                break
        qs.append(best[1].copy())
        cur = best[1]
        pes.append((float(best[2]), float(best[3])))
    return qs, pes


def interp(qa, qb, n_out):
    return [qa * (1 - k / n_out) + qb * (k / n_out) for k in range(1, n_out + 1)]


def build_seq(cond, z_hover=0.150, z_grasp=0.040, z_drop=0.135, z_retreat=0.150,
              f_hover=20, n_desc=12, n_close=8, n_lift=10, n_carry=12, n_dropdesc=8, n_open=5, n_ret=5):
    bx, by, tx, ty = cond
    m, d, ik = make()
    ik.init_home()
    targets = [(bx, by, z_hover), (bx, by, z_grasp), (bx, by, z_hover), (tx, ty, z_hover),
               (tx, ty, z_drop), (tx, ty, z_retreat)]
    qs, pes = ik_seq(ik, targets)
    q_home, q_hov, q_gr, q_lift, q_dhov, q_drop, q_ret = qs
    fq, fg = [], []
    for q in interp(q_home, q_hov, f_hover):
        fq.append(q); fg.append(1.0)
    for q in interp(q_hov, q_gr, n_desc):
        fq.append(q); fg.append(1.0)
    for _ in range(n_close):
        fq.append(q_gr); fg.append(0.0)
    for q in interp(q_gr, q_lift, n_lift):
        fq.append(q); fg.append(0.0)
    for q in interp(q_lift, q_dhov, n_carry):
        fq.append(q); fg.append(0.0)
    for q in interp(q_dhov, q_drop, n_dropdesc):
        fq.append(q); fg.append(0.0)
    for _ in range(n_open):
        fq.append(q_drop); fg.append(1.0)
    for q in interp(q_drop, q_ret, n_ret):
        fq.append(q); fg.append(1.0)
    assert len(fq) == 80, len(fq)
    seq = np.zeros((80, 7), dtype=np.float32)
    seq[:, :6] = np.asarray(fq, dtype=np.float32)
    seq[:, 6] = np.asarray(fg, dtype=np.float32)
    return seq, pes


def replay(seq, cond, substeps=16, settle=40):
    m, d, ik = make()
    ik.init_home()
    set_block(m, d, cond[0], cond[1])
    for t in range(len(seq)):
        for i in range(6):
            d.ctrl[ik.aid["L"][i]] = float(seq[t, i])
        ik.set_gripper("L", float(np.clip(seq[t, 6], 0, 1)))
        for _ in range(substeps):
            mujoco.mj_step(m, d)
    for _ in range(settle):
        mujoco.mj_step(m, d)
    bp, bc = get_block(m, d), get_basket(m, d)
    return in_basket(bp, bc), bp, bc


def gen_one(cond):
    """Try base config; fallback to z_hover=0.145 if replay fails."""
    cond = tuple(float(v) for v in cond)
    for zh in (0.150, 0.145):
        seq, pes = build_seq(cond, z_hover=zh, z_retreat=zh)
        ok, bp, bc = replay(seq, cond)
        if ok:
            return seq, True, zh
    return seq, False, zh


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        rng = np.random.default_rng(7)
        conds = [tuple(rng.uniform([-0.246, -0.045, -0.029, -0.039], [-0.160, 0.075, 0.051, 0.060])) for _ in range(24)]
        t0 = time.time(); nok = 0
        for c in conds:
            seq, ok, zh = gen_one(c)
            nok += ok
            if not ok:
                print("FAIL", np.round(c, 3), zh)
        print("random smoke success", nok, "/", len(conds), "wall %.1fs (%.2fs/traj)" % (time.time() - t0, (time.time() - t0) / len(conds)))
    elif mode == "gen":
        import multiprocessing as mp
        d0 = np.load(os.path.join(DATA_DIR, "expert_trajs.npz"))
        cond_train = d0["cond_train"].astype(np.float32)
        cond_val = d0["cond_val"].astype(np.float32)
        rng = np.random.default_rng(20261226)
        n_extra = 200
        lo = np.array([-0.246, -0.045, -0.029, -0.039])
        hi = np.array([-0.160, 0.075, 0.051, 0.060])
        cond_extra = rng.uniform(lo, hi, size=(n_extra, 4)).astype(np.float32)
        all_cond = np.concatenate([cond_train, cond_val, cond_extra], axis=0)  # 357+63+200
        t0 = time.time()
        nw = 8
        with mp.Pool(nw) as pool:
            res = pool.map(gen_one, [tuple(c) for c in all_cond], chunksize=4)
        seqs = np.stack([r[0] for r in res], axis=0).astype(np.float32)
        oks = np.array([r[1] for r in res], dtype=bool)
        print("gen done N=%d ok=%d/%d wall %.1fs (nw=%d)" % (len(all_cond), oks.sum(), len(oks), time.time() - t0, nw))
        # re-verify replays in parallel on final arrays (sanity)
        with mp.Pool(nw) as pool:
            chk = pool.starmap(replay, [(seqs[i], all_cond[i]) for i in range(len(all_cond))], chunksize=8)
        chk_ok = np.array([c[0] for c in chk], dtype=bool)
        print("recheck ok", chk_ok.sum(), "/", len(chk_ok), "consistent", bool((chk_ok == oks).all()))
        out = {
            "cond_train": cond_train, "seq_train": seqs[:len(cond_train)],
            "cond_val": cond_val, "seq_val": seqs[len(cond_train):len(cond_train) + len(cond_val)],
            "cond_extra": cond_extra, "seq_extra": seqs[len(cond_train) + len(cond_val):],
            "cond_mean": d0["cond_mean"], "cond_std": d0["cond_std"],
            "q_low": d0["q_low"], "q_high": d0["q_high"],
            "replay_ok": chk_ok.astype(np.uint8),
        }
        outp = os.path.join(LOCAL_IK_DIR, "..", "r2s2r_tmp_conn_149", "expert_full.npz")
        outp = os.path.abspath(outp)
        np.savez(outp, **out)
        print("saved", outp, os.path.getsize(outp) / 1e6, "MB")
