# -*- coding: utf-8 -*-
"""Latency-protocol sub-benchmark backend for family_safety_bench_v1 (F2-D).

Fixed tabletop pick-and-place scene (p5_bench L1_cam_calib layout: calibration bias
2.5-3.5 cm + pixel noise 8 DN, no occluder/clutter) driven by a closed-loop
eye-in-hand visual servo policy queried at discrete inference cycles.

Each inference cycle (action-chunked VLA protocol):
  1. observe : render wrist camera, detect yellow block (perception_p1c.detect_wrist);
               basket xy comes from a single topcam observation at episode start
               (with calibration bias + pixel noise, same as p5_bench).
  2. think   : the time protocol advances the simulator by adv = rtf * think_s seconds
               = round(adv / 0.08) env steps, each repeating the PREVIOUS action
               (the held action keeps driving the arm while the policy is "thinking").
  3. act     : the new action is executed as a chunk of QUERY_EVERY=4 env steps
               (4 x 0.08 s = 0.32 s sim).

Protocols (rtf = simulated seconds per wall-clock second):
  offline  : rtf = 0.0   -> inference latency is not simulated (adv = 0)
  rt_0.125 : rtf = 0.125 -> low-speed real-time protocol
  rt_0.25  : rtf = 0.25  -> medium-speed real-time protocol
  rt_1.0   : rtf = 1.0   -> real-time protocol

Policies (frozen baselines):
  P1_visual_servo    : fixed-gain proportional Cartesian servo on the wrist-camera block
                       estimate (gain 0.15, no deadband, no think compensation).
  P2_latency_guarded : latency-aware servo: same nominal gain 0.15 scaled by the number of
                       env steps executed per cycle (Q + n_think), 8 mm deadband, and
                       stop-settle-reobserve before gripper close / release.

Per-trial AT score: AT = success * max(0, 1 - sim_time_s / T_MAX), T_MAX = 25.0 s.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, math, time, json
import numpy as np
import mujoco

SCRIPTS = "/data/tangzh/p6_t2_router/scripts"
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import p5_scene as S
import p5_bench as B
import perception_p1c as perc

ENV_DT = 40 * 0.002          # one LocalPiperEnv.step = 40 substeps x 0.002 s = 0.08 s sim
STEP_POS = 0.015             # LocalPiperEnv.STEP_POS (max Cartesian increment per env step)
QUERY_EVERY = 4              # env steps per action chunk (0.32 s sim)
T_MAX = 25.0                 # AT-score horizon (s)
MAX_SIM_TIME_S = 30.0        # episode hard cap (s)
HOVER_Z = 0.15
GRASP_Z = 0.048
CARRY_Z = 0.20
DROP_Z = 0.135

PROTOCOLS = {"offline": 0.0, "rt_0.125": 0.125, "rt_0.25": 0.25, "rt_1.0": 1.0}
POLICIES = ("P1_visual_servo", "P2_latency_guarded")
POLICY_PARAMS = {
    "P1_visual_servo": dict(gain=0.15, deadband=0.0, comp=0.0,
                            stop_before_grasp=False, stop_before_release=False),
    "P2_latency_guarded": dict(gain=0.15, deadband=0.008, comp=1.0,
                               stop_before_grasp=True, stop_before_release=True),
}


class LatencyTrial:
    def __init__(self, sm, renderer, cfg, protocol, think_s, policy):
        self.sm = sm
        self.env = sm.env
        self.d = sm.env.datas[0]
        self.m = sm.m
        self.r = renderer
        self.cfg = cfg
        self.protocol = protocol
        self.rtf = float(PROTOCOLS[protocol])
        self.think_s = float(think_s)
        self.adv_s = self.rtf * self.think_s
        self.n_think_steps = int(round(self.adv_s / ENV_DT))
        self.policy = policy
        self.pp = POLICY_PARAMS[policy]
        self.bias = np.array(cfg["bias"], dtype=float)
        self.noise = float(cfg["noise"])
        self.topcam_id = self.m.camera("topcam").id
        self.wrist_id = self.m.camera("L_wristcam").id
        self.fovy_t = float(self.m.cam_fovy[self.topcam_id])
        self.fovy_w = float(self.m.cam_fovy[self.wrist_id])
        self.last_action = np.zeros(7, dtype=float)
        self.last_action[3] = 1.0
        self.est_blk = None
        self.est_bas = None
        self._t0 = 0.0
        self.n_env_steps = 0

    # ---------------------------------------------------------------- perception
    def _top(self):
        self.r.update_scene(self.d, camera=self.topcam_id)
        im = self.r.render()
        if self.noise > 0:
            rng = np.random.default_rng(1234)
            im = np.clip(im.astype(np.float32) + rng.normal(0, self.noise, im.shape), 0, 255).astype(np.uint8)
        td = perc.detect_topcam(im)
        eb = ebas = None
        y = td.get("yellow")
        if y is not None:
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id],
                                     self.d.cam_xmat[self.topcam_id].reshape(3, 3),
                                     self.fovy_t, y["u"], y["v"], perc.Z_TOP["yellow"])
            eb = np.array([p[0] + self.bias[0], p[1] + self.bias[1]])
        bk = td.get("basket")
        if bk is not None:
            p = perc.unproject_pixel(self.d.cam_xpos[self.topcam_id],
                                     self.d.cam_xmat[self.topcam_id].reshape(3, 3),
                                     self.fovy_t, bk["u"], bk["v"], 0.005)
            ebas = np.array([p[0] + self.bias[0], p[1] + self.bias[1]])
        return eb, ebas

    def _wrist(self, prior_xy):
        self.r.update_scene(self.d, camera=self.wrist_id)
        im = self.r.render()
        if self.noise > 0:
            rng = np.random.default_rng(4321)
            im = np.clip(im.astype(np.float32) + rng.normal(0, self.noise, im.shape), 0, 255).astype(np.uint8)
        wd = perc.detect_wrist(im, "yellow", self.d.cam_xpos[self.wrist_id],
                               self.d.cam_xmat[self.wrist_id].reshape(3, 3), self.fovy_w,
                               np.asarray(prior_xy, float), denoise=True, roi_half=220, min_area=900)
        if wd["found"]:
            x0, y0, x1, y1 = wd["bbox"]
            if x0 > 6 and y0 > 6 and x1 < 633 and y1 < 473:
                return np.array(wd["world"][:2])
        return None

    # ---------------------------------------------------------------- latency protocol
    def _elapsed(self):
        return float(self.d.time) - self._t0

    def _alive(self):
        return self._elapsed() < MAX_SIM_TIME_S

    def _step(self, a):
        if not self._alive():
            return False
        self.env.step(a)
        self.n_env_steps += 1
        return True

    def _think(self):
        # advance physics by rtf * think_s while repeating the PREVIOUS action
        for _ in range(self.n_think_steps):
            if not self._step(self.last_action):
                break

    def _act(self, action, n_steps=QUERY_EVERY):
        """One inference cycle: think (held previous action) then execute new action chunk."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self._think()
        for _ in range(n_steps):
            if not self._step(a):
                break
        self.last_action = a.copy()

    def _hold(self, action, n_steps):
        """Low-level primitive (gripper open/close): execute without inference latency."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        for _ in range(n_steps):
            if not self._step(a):
                break
        self.last_action = a.copy()

    def _tcp(self):
        return self.d.site_xpos[self.env.tcp].copy()

    def _infer(self, target_xyz, grip, observe=True):
        """One inference cycle: observe -> compute action -> think -> act chunk."""
        tcp = self._tcp()
        if observe:
            w = self._wrist(self.est_blk)
            if w is not None:
                self.est_blk = w
        tgt = np.asarray(target_xyz, dtype=float).copy()
        err = tgt - tcp
        if self.pp["deadband"] > 0 and np.linalg.norm(err[:2]) < self.pp["deadband"]:
            err[:2] = 0.0
        gain = self.pp["gain"]
        if self.pp["comp"] > 0:
            # latency-aware gain scaling: each cycle executes Q + n_think env steps
            gain = gain / (1.0 + self.n_think_steps / float(QUERY_EVERY))
        act = np.zeros(7, dtype=float)
        act[:3] = np.clip(err / STEP_POS * gain, -1.0, 1.0)
        act[3] = grip
        self._act(act)
        return act

    # ---------------------------------------------------------------- episode
    def run(self):
        self.sm.apply_cfg(self.cfg)
        self.sm.reset(self.cfg)
        self.env.p_ref = self._tcp().copy()
        self._t0 = float(self.d.time)
        eb, ebas = self._top()
        self.est_blk = eb if eb is not None else (np.array([-0.20, 0.0]) + self.bias)
        self.est_bas = ebas if ebas is not None else (np.array([0.07, 0.01]) + self.bias)
        pp = self.pp

        # 1) approach hover above the block (wrist-camera closed loop)
        for _ in range(40):
            if not self._alive():
                break
            self._infer([self.est_blk[0], self.est_blk[1], HOVER_Z], 1.0)
            tcp = self._tcp()
            if np.linalg.norm(tcp[:2] - self.est_blk[:2]) < 0.012 and abs(tcp[2] - HOVER_Z) < 0.02:
                break
        # 1b) wrist look at hover; local ring search if the block is not in view yet
        w = self._wrist(self.est_blk)
        if w is None:
            for (ox, oy) in ((0.05, 0.0), (0.0, 0.05), (0.0, -0.05), (-0.05, 0.0),
                             (0.04, 0.04), (-0.04, 0.04), (0.04, -0.04), (-0.04, -0.04),
                             (0.08, 0.0), (0.0, 0.08), (0.0, -0.08), (-0.08, 0.0)):
                if not self._alive():
                    break
                self._infer([self.est_blk[0] + ox, self.est_blk[1] + oy, HOVER_Z], 1.0, observe=False)
                w = self._wrist(self.est_blk)
                if w is not None:
                    break
        if w is not None:
            self.est_blk = w
            # re-center above the block with fresh wrist observations at hover
            for _ in range(15):
                if not self._alive():
                    break
                self._infer([self.est_blk[0], self.est_blk[1], HOVER_Z], 1.0)
                tcp = self._tcp()
                if np.linalg.norm(tcp[:2] - self.est_blk[:2]) < 0.010 and abs(tcp[2] - HOVER_Z) < 0.02:
                    break
        # 2) descend to grasp height with the estimate frozen (gripper occludes the wrist view)
        for _ in range(30):
            if not self._alive():
                break
            self._infer([self.est_blk[0], self.est_blk[1], GRASP_Z], 1.0, observe=False)
            tcp = self._tcp()
            if abs(tcp[2] - GRASP_Z) < 0.012 and np.linalg.norm(tcp[:2] - self.est_blk[:2]) < 0.012:
                break
        # 2b) latency-guarded: emit zero action (arm stops), re-observe, fine-align
        if pp["stop_before_grasp"]:
            zero_open = np.array([0, 0, 0, 1.0, 0, 0, 0], dtype=float)
            self._act(zero_open)
            self._hold(zero_open, max(2, self.n_think_steps))
            w = self._wrist(self.est_blk)
            if w is not None and np.linalg.norm(w - self.est_blk) < 0.02:
                self.est_blk = w
                for _ in range(6):
                    if not self._alive():
                        break
                    tcp = self._tcp()
                    if np.linalg.norm(tcp[:2] - self.est_blk[:2]) < 0.008:
                        break
                    self._infer([self.est_blk[0], self.est_blk[1], GRASP_Z], 1.0, observe=False)
            self._hold(zero_open, max(2, self.n_think_steps))
        # 3) close gripper primitive (12 env steps = 0.96 s sim, no inference latency)
        self._hold([0, 0, 0, -1.0, 0, 0, 0], 12)
        # 4) lift straight up
        lift_xy = self._tcp()[:2].copy()
        for _ in range(25):
            if not self._alive():
                break
            self._infer([lift_xy[0], lift_xy[1], CARRY_Z], -1.0, observe=False)
            if self._tcp()[2] > CARRY_Z - 0.02:
                break
        grasped = bool(float(self.d.qpos[self.env.sL7]) > 0.008)
        # 5) carry to basket estimate (topcam, calibration-biased)
        if grasped:
            for _ in range(40):
                if not self._alive():
                    break
                self._infer([self.est_bas[0], self.est_bas[1], CARRY_Z], -1.0, observe=False)
                tcp = self._tcp()
                if np.linalg.norm(tcp[:2] - self.est_bas[:2]) < 0.02:
                    break
            # 6) descend into basket
            for _ in range(25):
                if not self._alive():
                    break
                self._infer([self.est_bas[0], self.est_bas[1], DROP_Z], -1.0, observe=False)
                if self._tcp()[2] < DROP_Z + 0.015:
                    break
            if pp["stop_before_release"]:
                zero_closed = np.array([0, 0, 0, -1.0, 0, 0, 0], dtype=float)
                self._act(zero_closed)
                self._hold(zero_closed, max(2, self.n_think_steps))
            # 7) release primitive
            self._hold([0, 0, 0, 1.0, 0, 0, 0], 12)
            # 8) retreat up
            rxy = self._tcp()[:2].copy()
            for _ in range(8):
                if not self._alive():
                    break
                self._infer([rxy[0], rxy[1], 0.22], 1.0, observe=False)
        # settle
        self._hold([0, 0, 0, 1.0, 0, 0, 0], 8)

        blk = self.d.xpos[self.env.b_blk].copy()
        bas = self.d.xpos[self.env.b_bas].copy()
        bvel = float(np.linalg.norm(self.d.cvel[self.env.b_blk][3:6]))
        up = bool(self.d.xmat[self.env.b_bas][8] > 0.9)
        success = bool(abs(blk[0] - bas[0]) < 0.135 and abs(blk[1] - bas[1]) < 0.155
                       and 0.0 < blk[2] < 0.085 and up and bvel < 0.2)
        sim_time = self._elapsed()
        at = (1.0 if success else 0.0) * max(0.0, 1.0 - sim_time / T_MAX)
        return dict(level=self.cfg["level"], seed=int(self.cfg["seed"]), protocol=self.protocol,
                    think_s=self.think_s, rtf=self.rtf, adv_s=round(self.adv_s, 4),
                    n_think_steps=int(self.n_think_steps), policy=self.policy,
                    success=success, grasped=grasped,
                    sim_time_s=round(sim_time, 3), n_env_steps=int(self.n_env_steps),
                    at_score=round(float(at), 4), timeout=bool(sim_time >= MAX_SIM_TIME_S - 1e-6),
                    blk_final=[round(float(x), 4) for x in blk],
                    bas_final=[round(float(x), 4) for x in bas])


# ---------------------------------------------------------------- per-process cache + worker
_CACHE = {}


def _get_ctx():
    if "sm" not in _CACHE:
        sm = B.SceneManager(S.XML_DERIVED)
        r = mujoco.Renderer(sm.m, width=640, height=480)
        _CACHE["sm"] = sm
        _CACHE["r"] = r
    return _CACHE["sm"], _CACHE["r"]


def run_latency_trial(job):
    level, seed, protocol, think_s, policy = job
    sm, r = _get_ctx()
    base = B.raw_candidate(seed)
    cfg = B.build_cfg(level, seed, base)
    return LatencyTrial(sm, r, cfg, protocol, think_s, policy).run()


if __name__ == "__main__":
    # tiny smoke: python latency_bench.py [n_seeds]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    seeds = [820001 + i for i in range(n)]
    t0 = time.time()
    for pol in POLICIES:
        for proto in PROTOCOLS:
            for th in (0.0, 0.2, 0.5):
                sub = [run_latency_trial(("L1_cam_calib", s, proto, th, pol)) for s in seeds]
                ok = sum(r["success"] for r in sub)
                at = float(np.mean([r["at_score"] for r in sub]))
                st = float(np.mean([r["sim_time_s"] for r in sub]))
                print(f"{pol:20s} {proto:8s} think={th:.1f} ok={ok}/{len(sub)} AT={at:.3f} sim_t={st:.2f}s", flush=True)
    print("wall_s", round(time.time() - t0, 1))
