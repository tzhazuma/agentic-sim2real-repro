# -*- coding: utf-8 -*-
"""P5 step-3: event-driven streaming pre-alignment on local MuJoCo.

Single left arm, yellow block -> white basket.  The controller is a staged,
resumable, closed-loop visual-servo state machine advancing one physics
substep (2 ms) at a time (generator per stage; physics continues from the
exact breakpoint):
  Stage A (pre-align): topcam perception     -> hover above the block
  Stage B (fine grasp): wrist re-observation -> descend, close, lift
  Stage C (place):      carry over target    -> descend, release, lift, park

The exact per-token timestamps (t_full, tau_onset at token k_onset=3 where
(arm, obj) becomes known) measured on 148 GPU2 are replayed as an event
timeline for two schedules:
  non_stream: idle until t_full, then A+B+C
  stream:     start A at tau_onset, pause at hover when t_full is reached
              (or continue A if still unfinished), then B+C
Physical time is counted from executed physics substeps (d.time).
"""
import os
import sys
import math
import json
import argparse

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
P1C_SCRIPTS = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scripts"
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, P1C_SCRIPTS)
import p1c_env as env  # noqa: E402
import perception_p1c as perc  # noqa: E402
from ik_controller import DualPiperIK  # noqa: E402

SIDE = "L"
KIND = "yellow"
SUB = 15                      # substeps per 30 ms control tick
K_ONSET = 3                   # 1-based content token: <S>, <ARM_x>, <O_obj>
TARGET_TOL_M = 0.05
MOVE_MAX_DEG = 1.5            # joint speed per 30 ms tick (slow, secure carry)


class StagedExecutor:
    """Generator-based staged closed-loop controller; resumable at any substep."""

    def __init__(self, m, d, ik, rp, bx, by, tx, ty, seed):
        self.m, self.d, self.ik, self.rp = m, d, ik, rp
        self.bx, self.by, self.tx, self.ty = bx, by, tx, ty
        self.seed = seed
        self.side = SIDE
        self.dt_sub = float(m.opt.timestep)
        self.cam_pos, _, self.fov = perc.topcam_pose(m)
        self.cam_R = np.eye(3)
        self.remaining = ["A", "B", "C"]
        self.cur_gen = None
        self.cur_stage = None
        self.cur_q = None
        self.last_q = None
        self.sub_in_tick = SUB
        self.ns = 0
        self.stage_ticks = {"A": 0, "B": 0, "C": 0}
        self.done_flag = False
        self.pause_before = None   # stage name at which to stop before starting
        self.paused = False
        self.info = dict(obs=[], misses=[], moves=[])
        self.pick_perceived = None

    # ---------- planning helpers ----------
    def _qcur(self):
        return np.array([self.d.qpos[a] for a in self.ik.qadr[self.side][:6]], dtype=float)

    def _apply(self, q, grip):
        for i in range(6):
            self.d.ctrl[self.ik.aid[self.side][i]] = q[i]
        self.ik.set_gripper(self.side, grip)

    def _gen_to_joints(self, q_goal, grip, max_deg=MOVE_MAX_DEG, settle=6,
                       servo_iters=3, servo_tol=0.006, hold=4):
        q0 = self._qcur()
        max_dj = float(np.max(np.abs(q_goal - q0)))
        n = max(8, int(math.ceil(math.degrees(max_dj) / max_deg)))
        q_last = None
        for k in range(1, n + 1):
            a = k / n
            q_last = q0 * (1 - a) + q_goal * a
            yield (q_last, grip)
        for _ in range(settle):
            yield (q_last, grip)
        q_cmd = q_last.copy()
        for _ in range(servo_iters):
            q_act = self._qcur()
            err = q_goal - q_act
            if float(np.max(np.abs(err))) < servo_tol:
                break
            q_cmd = q_cmd + np.clip(err, -0.15, 0.15)
            for _ in range(hold):
                yield (q_cmd, grip)

    def _solve_target(self, target_xyz, w_rot=0.35):
        """Warm-start damped-LS IK (continuous branch) with multi-start fallback.
        w_rot small => position-priority (allows gripper tilt where vertical
        top-down is kinematically unreachable)."""
        ik, m, di, side = self.ik, self.m, self.ik.d_ik, self.side
        target = np.asarray(target_xyz, dtype=float)
        tgt_site = ik.sid[side]
        cy = np.array([1.0, 0.0, 0.0])
        cz = np.array([0.0, 0.0, -1.0])
        R_des = np.column_stack([np.cross(cy, cz), cy, cz])
        qcur = self._qcur()

        def refine(q0, iters=80):
            q = np.array(q0, dtype=float)
            for _ in range(iters):
                di.qpos[ik.qadr[side][:6]] = q
                mujoco.mj_forward(m, di)
                jacp = np.zeros((3, m.nv))
                jacr = np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, di, jacp, jacr, tgt_site)
                Jp = jacp[:, ik.dadr[side][:6]]
                Jr = jacr[:, ik.dadr[side][:6]]
                ep = target - di.site_xpos[tgt_site]
                er, ang = ik._rot_err(R_des, di.site_xmat[tgt_site].reshape(3, 3))
                e = np.concatenate([ep, w_rot * er])
                J = np.vstack([Jp, w_rot * Jr])
                dq = J.T @ np.linalg.solve(J @ J.T + (0.04 ** 2) * np.eye(6), e)
                dq = np.clip(dq, -0.25, 0.25)
                q = np.clip(q + dq, ik.q_low, ik.q_high)
                if float(np.linalg.norm(ep)) < 0.0015 and ang < 0.05:
                    break
            di.qpos[ik.qadr[side][:6]] = q
            mujoco.mj_forward(m, di)
            pe = float(np.linalg.norm(target - di.site_xpos[tgt_site]))
            _, ang = ik._rot_err(R_des, di.site_xmat[tgt_site].reshape(3, 3))
            return q, pe, ang

        best = refine(qcur, iters=140)
        ang_ok = 0.30 if w_rot > 0.05 else 3.2
        if best[1] <= 0.004 and best[2] <= ang_ok:
            return best
        cands = [best]
        q_p1c, pe_p1c, ra_p1c = ik.solve_ik(side, list(target), 0.0)
        cands.append(refine(np.array(q_p1c, dtype=float), iters=80))
        rng = np.random.default_rng(0)
        qs_rand = np.column_stack([
            rng.uniform(-0.7, 0.7, 900),
            rng.uniform(0.4, 2.2, 900),
            rng.uniform(-2.0, -0.4, 900),
            rng.uniform(-0.6, 0.6, 900),
            rng.uniform(-1.15, 1.15, 900),
            rng.uniform(-1.5, 1.5, 900),
        ])
        qs_rand = np.clip(qs_rand, ik.q_low, ik.q_high)
        # FK screen: keep seeds whose TCP is closest to target (cheap, like P1C)
        pts = []
        for r in range(0, 900, 3):
            di.qpos[ik.qadr[side][:6]] = qs_rand[r]
            mujoco.mj_forward(m, di)
            pts.append(di.site_xpos[tgt_site].copy())
        pts = np.array(pts)
        cand_seeds = qs_rand[::3]
        dists = np.linalg.norm(pts - target[None, :], axis=1)
        for j in np.argsort(dists)[:6]:
            r = refine(cand_seeds[j], iters=80)
            cands.append(r)
            if r[1] < 0.003 and r[2] < 0.15:
                break
        ok = [c for c in cands if c[1] < 0.006 and c[2] <= ang_ok]
        if ok:
            # prefer continuity with current joint configuration (its position branch)
            best = min(ok, key=lambda c: (c[2] > 0.6, float(np.linalg.norm(c[0] - qcur)), c[1]))
        else:
            best = min(cands, key=lambda c: c[1] + 0.01 * c[2])
        return best

    def _gen_move(self, stage, target_xyz, grip, settle=6, w_rot=0.35, q_goal=None):
        if q_goal is None:
            q_goal, pe, ra = self._solve_target(target_xyz, w_rot=w_rot)
        else:
            pe = 0.0
            ra = 0.0
        self.info["moves"].append(dict(stage=stage, name=self.cur_stage,
                                       target=[round(float(v), 4) for v in target_xyz],
                                       ik_pe_mm=round(1000 * float(pe), 2)))
        yield from self._gen_to_joints(q_goal, grip, settle=settle)

    def _fk(self, q_tup):
        ik, m, di, side = self.ik, self.m, self.ik.d_ik, self.side
        di.qpos[ik.qadr[side][:6]] = q_tup
        mujoco.mj_forward(m, di)
        p = di.site_xpos[ik.sid[side]].copy()
        R = di.site_xmat[ik.sid[side]].reshape(3, 3).copy()
        return p, R

    # ---------- perception ----------
    def _topcam_pick(self):
        im0 = self.rp.render(self.d, "topcam")
        det = perc.detect_topcam(im0, denoise=False)
        if det.get(KIND) is None:
            self.info["misses"].append("topcam_yellow")
            px, py = perc.NOMINAL_BLOCK_XY[KIND]
        else:
            pw = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov,
                                      det[KIND]["u"], det[KIND]["v"], perc.YELLOW_TOP_Z)
            px, py = float(pw[0]), float(pw[1])
        self.info["obs"].append(dict(stage="A", kind="topcam",
                                     est=[round(px, 4), round(py, 4)],
                                     err_mm=round(1000 * math.hypot(px - self.bx, py - self.by), 2)))
        return px, py

    def _wrist_obs(self, prior_xy, it):
        cname = "%s_wristcam" % self.side
        imw = self.rp.render(self.d, cname)
        cpos, cR, cfov = env.cam_pose(self.m, self.d, cname)
        res = perc.detect_wrist(imw, KIND, cpos, cR, cfov, prior_xy, denoise=True,
                                method="bbox", z_plane=perc.Z_TOP[KIND])
        rec = dict(iter=it, prior=[round(float(v), 4) for v in prior_xy], found=bool(res["found"]))
        clipped = False
        if res["found"]:
            x0, y0, x1, y1 = res["bbox"]
            clipped = bool(x0 <= 1 or y0 <= 1 or x1 >= perc.W - 2 or y1 >= perc.H - 2)
            rec.update(world=[round(float(v), 4) for v in res["world"]],
                       err_after_mm=round(1000 * math.hypot(res["world"][0] - self.bx,
                                                            res["world"][1] - self.by), 2),
                       clipped=clipped, area=int(res["area"]))
        else:
            self.info["misses"].append("wrist_yellow")
        rec["stage"] = "B"
        rec["kind"] = "wrist"
        self.info["obs"].append(rec)
        return res, rec

    # ---------- stage generators ----------
    def _stage_a(self):
        px, py = self._topcam_pick()
        self.pick_perceived = (px, py)
        yield from self._gen_move("A", [px, py, env.HOVER_Z], grip=1.0, settle=6)

    def _stage_b(self):
        prior = self.pick_perceived
        res, rec = self._wrist_obs(prior, 0)
        xy_used = tuple(res["world"]) if res["found"] else prior
        if res["found"] and rec["clipped"]:
            yield from self._gen_move("B", [res["world"][0], res["world"][1], env.HOVER_Z],
                                      grip=1.0, settle=6)
            res2, rec2 = self._wrist_obs(tuple(res["world"]), 1)
            if res2["found"]:
                xy_used = tuple(res2["world"])
        if math.hypot(xy_used[0] - prior[0], xy_used[1] - prior[1]) > 0.0015:
            yield from self._gen_move("B", [xy_used[0], xy_used[1], env.HOVER_Z], grip=1.0, settle=6)
        yield from self._gen_move("B", [xy_used[0], xy_used[1], env.GRASP_Z], grip=1.0, settle=6)
        # held-block offset in gripper frame, calibrated at the grasp pose (known block center z)
        p_g, R_g = self._fk(self.last_q)
        blk_g = np.array([xy_used[0], xy_used[1], 0.0257], dtype=float)
        self.block_off_local = R_g.T @ (blk_g - p_g)
        self.block_off_z_grasp = float(p_g[2] - blk_g[2])
        for _ in range(18):
            yield (self.last_q, 0.0)
        yield from self._gen_move("B", [xy_used[0], xy_used[1], 0.19], grip=0.0, settle=6, w_rot=0.03)
        self.info["stage_b"] = dict(xy_used=[round(float(xy_used[0]), 4), round(float(xy_used[1]), 4)],
                                    xy_used_err_mm=round(1000 * math.hypot(xy_used[0] - self.bx,
                                                                          xy_used[1] - self.by), 2))

    def _solve_block_target(self, tx, ty, block_z, w_rot=0.03):
        """TCP target such that the held block centre lands at (tx, ty, block_z)."""
        ik, m, di, side = self.ik, self.m, self.ik.d_ik, self.side
        tcp = np.array([tx, ty, block_z + self.block_off_z_grasp], dtype=float)
        q = None
        pe = 0.0
        for _ in range(4):
            q, pe, ra = self._solve_target(tcp, w_rot=w_rot)
            p, R = self._fk(q)
            blk_pred = p + R @ self.block_off_local
            err = np.array([tx, ty, block_z], dtype=float) - blk_pred
            if float(np.linalg.norm(err[:2])) < 0.0015:
                break
            tcp = tcp + err
        return q, pe, tcp

    def _stage_c(self):
        tx, ty = self.tx, self.ty
        # carry at safe height (position-priority IK; gripper may tilt)
        q_carry, pe_c, _ = self._solve_target([tx, ty, 0.20], w_rot=0.03)
        yield from self._gen_move("C", [tx, ty, 0.20], grip=0.0, settle=6, q_goal=q_carry)
        # descend so that the held block centre is at (tx, ty, 0.145): block bottom
        # ~0.12 m > 0.10 m basket rim, and laterally on target
        q_drop, pe_d, tcp_d = self._solve_block_target(tx, ty, 0.145)
        yield from self._gen_move("C", [float(tcp_d[0]), float(tcp_d[1]), float(tcp_d[2])],
                                  grip=0.0, settle=6, q_goal=q_drop)
        p_d, R_d = self._fk(self.last_q)
        self.info["release_block_pred"] = [round(float(v), 4) for v in (p_d + R_d @ self.block_off_local)]
        # release: open just past the block width (no snap-open lateral kick),
        # lift clear, then open fully
        for _ in range(8):
            yield (self.last_q, 0.70)
        for _ in range(8):
            yield (self.last_q, 0.76)
        yield from self._gen_move("C", [tx, ty, 0.22], grip=0.76, settle=6, w_rot=0.03)
        for _ in range(6):
            yield (self.last_q, 1.0)
        q_park = np.deg2rad(np.asarray(env.PARK_DEG, dtype=float))
        yield from self._gen_to_joints(q_park, 1.0, max_deg=2.0, settle=4, servo_iters=0)
        self.info["stage_c"] = dict(target=[round(tx, 4), round(ty, 4)],
                                    final_tcp=[round(float(v), 4) for v in self.d.site_xpos[self.ik.sid[self.side]]])

    def _make_stage(self, stage):
        return {"A": self._stage_a, "B": self._stage_b, "C": self._stage_c}[stage]()

    # ---------- execution ----------
    def _pull_tick(self):
        while True:
            if self.cur_gen is None:
                if not self.remaining:
                    self.done_flag = True
                    return False
                nxt = self.remaining[0]
                if self.pause_before == nxt:
                    self.paused = True
                    return False
                self.remaining.pop(0)
                self.cur_stage = nxt
                self.cur_gen = self._make_stage(nxt)
            try:
                q, grip = next(self.cur_gen)
            except StopIteration:
                self.cur_gen = None
                continue
            self.cur_q = np.asarray(q, dtype=float)
            self.last_q = self.cur_q
            self._apply(self.cur_q, grip)
            self.sub_in_tick = 0
            self.stage_ticks[self.cur_stage] += 1
            return True

    def advance_time(self, budget_s):
        """Advance physics by at most budget_s of physical time from the current
        breakpoint.  Returns the consumed physical time (s)."""
        if self.done_flag or self.paused:
            return 0.0
        n_do = int(math.floor(budget_s / self.dt_sub + 1e-9))
        done = 0
        while done < n_do:
            if self.cur_gen is None or self.sub_in_tick >= SUB:
                if not self._pull_tick():
                    break
            take = min(SUB - self.sub_in_tick, n_do - done)
            for _ in range(take):
                mujoco.mj_step(self.m, self.d)
            self.sub_in_tick += take
            self.ns += take
            done += take
        return done * self.dt_sub

    def run_all(self):
        self.pause_before = None
        self.paused = False
        self.advance_time(1e9)
        assert self.done_flag, "executor did not finish"

    def stage_time(self, stage):
        return self.stage_ticks[stage] * SUB * self.dt_sub


def reset_scene(m, d, ik, bx, by):
    mujoco.mj_resetData(m, d)
    env.set_park(ik)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
    jid = m.body_jntadr[bid]
    adr = m.jnt_qposadr[jid]
    d.qpos[adr] = bx
    d.qpos[adr + 1] = by
    vadr = m.jnt_dofadr[jid]
    d.qvel[vadr:vadr + 6] = 0.0
    d.time = 0.0
    mujoco.mj_forward(m, d)


def block_xy(m, d):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
    return d.xpos[bid].copy()


def basket_center(m):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "white_basket")
    return m.body_pos[bid].copy()


def simulate_schedule(m, d, ik, rp, ep, schedule, t_full, tau_onset):
    reset_scene(m, d, ik, ep["bx"], ep["by"])
    ex = StagedExecutor(m, d, ik, rp, ep["bx"], ep["by"], ep["tx"], ep["ty"], ep["seed"])
    pre_done = 0.0
    if schedule == "stream":
        win = max(0.0, t_full - tau_onset)
        ex.pause_before = "B"      # stage A only during the streaming window
        pre_done = ex.advance_time(win)
        first_motion = tau_onset
        first_stage_at_t0 = "A" if pre_done > 0 else None
    else:
        first_motion = t_full
    ex.run_all()
    T_A = ex.stage_time("A")
    T_B = ex.stage_time("B")
    T_C = ex.stage_time("C")
    final = block_xy(m, d)
    bc = basket_center(m)
    in_bask = env.in_basket(final, bc)
    err_t = float(math.hypot(final[0] - ep["tx"], final[1] - ep["ty"]))
    success = bool(in_bask and err_t <= TARGET_TOL_M)
    if schedule == "stream":
        completion = max(t_full, tau_onset + T_A) + T_B + T_C
    else:
        completion = t_full + T_A + T_B + T_C
    return dict(schedule=schedule, final_xy=[round(float(final[0]), 5), round(float(final[1]), 5)],
                final_z=round(float(final[2]), 5), in_basket=bool(in_bask),
                drop_err_mm=round(1000 * err_t, 2), success=success,
                T_A_s=round(T_A, 4), T_B_s=round(T_B, 4), T_C_s=round(T_C, 4),
                d_time_s=round(float(d.time), 4),
                stage_a_pre_s=round(pre_done, 4),
                first_motion_s=round(first_motion, 4),
                completion_s=round(completion, 4),
                n_ticks=dict(A=ex.stage_ticks["A"], B=ex.stage_ticks["B"], C=ex.stage_ticks["C"]),
                exec_info=ex.info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--timing_json", default=r"C:\Users\tzh03\Downloads\复现结果\P5_DSL紧凑Token与流式预对齐\dsl_token_results.json")
    ap.add_argument("--out", default=r"C:\Users\tzh03\Downloads\复现结果\P5_DSL紧凑Token与流式预对齐\scripts\stream_mujoco_p5.json")
    args = ap.parse_args()

    timings = json.load(open(args.timing_json, encoding="utf-8"))
    comp_timed = timings["compact_timed"]
    bpe_timed = {r["id"]: r for r in timings.get("bpe_timed", [])}
    inside = [r for r in comp_timed if r["category"] == "inside_single" and r.get("onset_ok")]
    assert inside, "no inside_single compact timed records"
    print("timing pool inside_single:", len(inside),
          "t_full mean %.4fs tau_onset mean %.4fs" % (
              sum(r["t_full_s"] for r in inside) / len(inside),
              sum(r["tau_onset_s"] for r in inside) / len(inside)), flush=True)

    rng = np.random.default_rng(args.seed)
    eps = []
    for i in range(args.n):
        bx = float(rng.uniform(-0.25, -0.13))
        by = float(rng.uniform(-0.07, 0.09))
        tx_lo = max(0.03, bx + 0.205)
        tx_hi = 0.09
        tx = float(rng.uniform(tx_lo, tx_hi)) if tx_lo < tx_hi else 0.09
        ty = float(rng.uniform(-0.03, 0.04))
        eps.append(dict(idx=i, seed=args.seed + i,
                        bx=round(bx, 4), by=round(by, 4), tx=round(tx, 4), ty=round(ty, 4)))

    m = env.make_model(env.build_derived_xml())
    d = mujoco.MjData(m)
    ik = DualPiperIK(m, d)
    rp = env.RendererPool(m)

    out_eps = []
    for ep in eps:
        tr = inside[ep["idx"] % len(inside)]
        t_full = float(tr["t_full_s"])
        tau_onset = float(tr["tau_onset_s"])
        rec = {}
        for sched in ("non_stream", "stream"):
            rec[sched] = simulate_schedule(m, d, ik, rp, ep, sched, t_full, tau_onset)
        dxy = math.hypot(rec["non_stream"]["final_xy"][0] - rec["stream"]["final_xy"][0],
                         rec["non_stream"]["final_xy"][1] - rec["stream"]["final_xy"][1])
        saved = rec["non_stream"]["completion_s"] - rec["stream"]["completion_s"]
        row = dict(ep, timing_id=tr["id"], timing_category=tr["category"],
                   t_full_s=t_full, tau_onset_s=tau_onset, n_tokens=tr["n_tokens"],
                   non_stream=rec["non_stream"], stream=rec["stream"],
                   equiv_dxy_mm=round(1000 * dxy, 4),
                   saved_s=round(saved, 4),
                   non_stream_success=rec["non_stream"]["success"],
                   stream_success=rec["stream"]["success"])
        if tr["id"] in bpe_timed:
            row["bpe_ref_t_full_s"] = float(bpe_timed[tr["id"]]["t_full_s"])
        out_eps.append(row)
        sb = rec["stream"]["exec_info"].get("stage_b", {})
        print("ep %02d bx=%.3f by=%.3f tx=%.3f ty=%.3f | T_A=%.2f T_B=%.2f T_C=%.2f | "
              "t_full=%.2f tau=%.2f | non=%.2f stream=%.2f saved=%.2f | succ=%s/%s drop_err=%.1fmm errA=%.1fmm errB=%.1fmm eq=%.3fmm" % (
                  ep["idx"], ep["bx"], ep["by"], ep["tx"], ep["ty"],
                  rec["stream"]["T_A_s"], rec["stream"]["T_B_s"], rec["stream"]["T_C_s"],
                  t_full, tau_onset, rec["non_stream"]["completion_s"], rec["stream"]["completion_s"],
                  saved, rec["non_stream"]["success"], rec["stream"]["success"],
                  rec["stream"]["drop_err_mm"],
                  rec["stream"]["exec_info"]["obs"][0]["err_mm"],
                  sb.get("xy_used_err_mm", -1), 1000 * dxy), flush=True)

    rp.close()

    def agg(scale):
        nsuc = sum(r["non_stream_success"] for r in out_eps)
        ssuc = sum(r["stream_success"] for r in out_eps)
        recs = []
        for r in out_eps:
            TA = r["stream"]["T_A_s"]
            TB = r["stream"]["T_B_s"]
            TC = r["stream"]["T_C_s"]
            tf = r["t_full_s"] * scale
            to = r["tau_onset_s"] * scale
            non = tf + TA + TB + TC
            st = max(tf, to + TA) + TB + TC
            saved = non - st
            recs.append(dict(ep=r["idx"], t_full=tf, tau_onset=to, T_A=TA, T_B=TB, T_C=TC,
                             non_stream_total=non, stream_total=st, saved=saved,
                             saved_pct=100.0 * saved / non,
                             non_stream_first_motion=tf, stream_first_motion=to))
        n = len(recs)
        return dict(scale=scale, n=n,
                    non_stream_success_rate=round(nsuc / n, 4),
                    stream_success_rate=round(ssuc / n, 4),
                    non_stream_first_motion_mean=round(sum(x["non_stream_first_motion"] for x in recs) / n, 4),
                    stream_first_motion_mean=round(sum(x["stream_first_motion"] for x in recs) / n, 4),
                    non_stream_total_mean=round(sum(x["non_stream_total"] for x in recs) / n, 4),
                    stream_total_mean=round(sum(x["stream_total"] for x in recs) / n, 4),
                    saved_mean=round(sum(x["saved"] for x in recs) / n, 4),
                    saved_median=round(sorted(x["saved"] for x in recs)[n // 2], 4),
                    saved_pct_mean=round(sum(x["saved_pct"] for x in recs) / n, 2),
                    T_A_mean=round(sum(x["T_A"] for x in recs) / n, 4),
                    T_B_mean=round(sum(x["T_B"] for x in recs) / n, 4),
                    T_C_mean=round(sum(x["T_C"] for x in recs) / n, 4),
                    prealign_done_rate=round(sum(1 for x in recs if x["t_full"] - x["tau_onset"] >= x["T_A"]) / n, 4),
                    per_episode=recs)

    summary = dict(n=args.n, seed=args.seed, k_onset=K_ONSET,
                   timing_pool_ids=[r["id"] for r in inside],
                   base=agg(1.0),
                   sensitivity=[agg(0.5), agg(2.0)],
                   equiv_max_dxy_mm=round(max(r["equiv_dxy_mm"] for r in out_eps), 4),
                   drops=[r["stream"]["drop_err_mm"] for r in out_eps],
                   topcam_err_mm=[r["stream"]["exec_info"]["obs"][0]["err_mm"] for r in out_eps],
                   wrist_err_mm=[r["stream"]["exec_info"]["stage_b"]["xy_used_err_mm"] for r in out_eps])
    bpe_ref = [r for r in out_eps if "bpe_ref_t_full_s" in r]
    if bpe_ref:
        nn = len(bpe_ref)
        bpe_ns_tot = [r["bpe_ref_t_full_s"] + r["stream"]["T_A_s"] + r["stream"]["T_B_s"] + r["stream"]["T_C_s"]
                      for r in bpe_ref]
        summary["compact_stream_vs_bpe_nonstream"] = dict(
            n=nn,
            bpe_nonstream_total_mean=round(sum(bpe_ns_tot) / nn, 4),
            compact_stream_total_mean=round(sum(r["stream"]["completion_s"] for r in bpe_ref) / nn, 4),
            bpe_first_motion_mean=round(sum(r["bpe_ref_t_full_s"] for r in bpe_ref) / nn, 4),
            compact_stream_first_motion_mean=round(sum(r["tau_onset_s"] for r in bpe_ref) / nn, 4),
            saved_mean=round(sum(a - b for a, b in zip(bpe_ns_tot, [r["stream"]["completion_s"] for r in bpe_ref])) / nn, 4))
    out = dict(summary=summary, episodes=out_eps)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SUMMARY base:", json.dumps({k: v for k, v in summary["base"].items() if k != "per_episode"}))
    for s in summary["sensitivity"]:
        print("SENS scale=%.1f:" % s["scale"], json.dumps({k: v for k, v in s.items() if k != "per_episode"}))
    if "compact_stream_vs_bpe_nonstream" in summary:
        print("REF:", json.dumps(summary["compact_stream_vs_bpe_nonstream"]))
    print("SAVED", args.out)


if __name__ == "__main__":
    main()
