# -*- coding: utf-8 -*-
"""Controlled online closed-loop experiment #2: Fast-WAM precheck intervention changed
from "pause + slow down" (old arm B, failed) to "switch to geometric expert (GeoExpert)"
planning mode, with hysteresis double-threshold (E2) vs frequency/duration-matched
random/periodic switching controls (G1/G2).

All runs are in MuJoCo simulation (SimRunner) + Fast-WAM inference on 5090desktop GPU0.
No real robot / CAN / serial / camera / piper_control process is touched.

Arms (same 32 paired test seeds = get_test_seeds()):
  A      : NoPrecheck baseline: Pi0Policy (route1_pi0 MLP) + unified force shell 19N, no WAM.
  T_only : TeacherPolicy (GeoExpert) for the whole episode, no WAM (expert reference level).
  E1     : WAM single-threshold switch-to-expert (no hysteresis): at 4-step block boundary
           if div > tau_hi -> switch to TeacherPolicy for L=12 steps (3 blocks), no pause/slowdown.
  E2     : WAM switch-to-expert with hysteresis double threshold: mode in {normal, override};
           normal: div > tau_hi at boundary -> override; override: exit only after m_exit=2
           consecutive boundaries with div < tau_lo and at least min_b=2 boundaries spent
           in override; forced exit at max_b=8 boundaries; entry/reset rules as above.
  G1     : Random-switch control matched to E2 aggregated takeover statistics (entries per ep and
           block-duration distribution), deterministic rng(20261231 + seed_idx), same teacher action.
  G2     : Fixed-periodic switch control derived from E2 aggregate override block fraction.
  E3     : Optional hysteresis sensitivity variant (tau_lo = q0.35 calib instead of q0.45).
  DIAG   : calibration pass on 16 independent calib seeds (no intervention) logging div.

tau_hi = q0.85 and tau_lo = q0.45 of the DIAG div distribution on the 16 disjoint calib seeds
(sets["E_mid"][16:24] + sets["E_hard"][16:24]); never tuned on test.
Teacher state rule: TeacherPolicy.reset() is called at the start of every override segment
(GeoExpert is a 5-phase state machine driven by the current obs o and controller p_ref;
a fresh phase-0 approach from the current observed state), and inside a segment the phase
advances continuously across 4-step blocks.
"""
import os, sys, time, json, math, gc, argparse, traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/home/fourdvlab/projects/FastWAM/checkpoints")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

for _p in ["/home/fourdvlab/tzh_wam_replan", "/home/fourdvlab/tzh_wam_online", "/home/fourdvlab/tzh_f2a/work/f2a",
           "/home/fourdvlab/tzh_f2a/scripts", "/home/fourdvlab/projects/FastWAM/deploy"]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import mujoco

WORK = "/home/fourdvlab/tzh_wam_replan"
OLD_RESULTS = "/home/fourdvlab/tzh_wam_online/wam_online_results.json"
DT_CTRL = 0.08
MAX_STEPS = 150
T_MAX = MAX_STEPS * DT_CTRL
H_PRE = 4
B_MAX = 38  # boundaries at steps 0,4,...,148
RETREAT_STEPS = 6
RISK_FORCE_N = 8.0
RISK_HORIZON = 16

TASK_INSTR = ("Use the left gripper to pick up the yellow block and place it into the large white "
              "basket in the center. Use the right gripper to pick up the orange block and plance "
              "it into the same basket.")

# ---- fixed protocol constants (no test-time tuning) ----
CALIB_Q_HI = 0.85
CALIB_Q_LO = 0.45
E3_Q_LO = 0.35
E1_L_STEPS = 12
E1_L_BLOCKS = E1_L_STEPS // H_PRE
E2_MIN_B = 2
E2_M_EXIT = 2
E2_MAX_B = 8
G1_SCHED_SEED_BASE = 20261231
E3_TIME_LIMIT_S = 50 * 60


def auroc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n1 = int(labels.sum()); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    r_sorted = np.arange(1, len(scores) + 1, dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        r_sorted[i:j] = np.mean(np.arange(i + 1, j + 1))
        i = j
    ranks = np.empty_like(r_sorted)
    ranks[order] = r_sorted
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def mcnemar_exact(a, b):
    """Two-sided exact McNemar on paired 0/1 lists a,b. b01=a1&b0, b10=a0&b1."""
    b01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = b01 + b10
    from math import comb
    k = min(b01, b10)
    # exact two-sided McNemar p = doubling the smaller binomial tail (capped at 1)
    p_double = min(1.0, 2.0 * sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n))
    if n == 0:
        return {"p": 1.0, "p_doubling_tail": 1.0, "b01_first1_second0": b01, "b10_first0_second1": b10, "n_discordant": 0}
    try:
        from scipy.stats import binomtest
        # binomtest(alternative="two-sided") already returns the two-sided exact binomial p-value;
        # do NOT multiply by 2 again (that double factor was a bug in the legacy wam_online_eval.py helper).
        p = float(binomtest(k, n, 0.5, alternative="two-sided").pvalue)
        p = min(1.0, p)
    except Exception:
        p = p_double
    return {"p": p, "p_doubling_tail": p_double, "b01_first1_second0": b01, "b10_first0_second1": b10, "n_discordant": n}


def wilcoxon_pair(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    d = a - b
    out = {"mean_diff_first_minus_second": round(float(np.mean(d)), 5),
           "median_diff_first_minus_second": round(float(np.median(d)), 5),
           "n_nonzero_diff": int(np.sum(np.abs(d) > 1e-12))}
    if out["n_nonzero_diff"] == 0:
        out["wilcoxon_p"] = 1.0
        out["method"] = "all-zero diff"
        return out
    try:
        from scipy.stats import wilcoxon
        out["wilcoxon_p"] = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
        out["method"] = "scipy.stats.wilcoxon two-sided"
    except Exception as ex:
        out["wilcoxon_p"] = None
        out["method"] = "unavailable (%s); mean/median diff reported" % type(ex).__name__
    return out


class Pi0Policy:
    """Untuned pi0-style MLP base policy (route1_pi0) from F2-A."""
    name = "route1_pi0_mlp"

    def __init__(self, ckpt="/home/fourdvlab/tzh_f2a/ckpts/formal_s0_r1.pt"):
        from nets import load_actor, actor_to_numpy, numpy_actor_det
        self._det = numpy_actor_det
        self.w = actor_to_numpy(load_actor(ckpt)[0])

    def reset(self):
        pass

    def query(self, o, runner):
        return [self._det(self.w, np.asarray(o, dtype=np.float32)[None])[0]]


class SimRunner:
    def __init__(self):
        from f2a_common import EnvRunner
        self.er = EnvRunner()
        self.r = self.er.r
        self.m = self.er.m
        self.d = self.er.d
        self.fm = self.er.fm
        self.topcam_id = self.er.topcam_id
        self.wrist_id = self.m.camera("L_wristcam").id
        self.rtop = mujoco.Renderer(self.m, width=640, height=480)
        self.rwri = mujoco.Renderer(self.m, width=640, height=480)

    def reset(self, params):
        return self.er.reset(params)

    def wam_obs(self, prompt):
        d, env = self.d, self.r.env
        state = np.zeros(14, dtype=np.float32)
        for k in range(6):
            state[k] = np.degrees(d.qpos[env.qL[k]])
        state[6] = float(d.qpos[env.sL7]) * 1000.0
        for k in range(6):
            state[7 + k] = np.degrees(d.qpos[env.qR[k]])
        state[13] = float(d.qpos[env.sR7]) * 1000.0
        self.rtop.update_scene(d, camera=self.topcam_id)
        top = self.rtop.render()
        self.rwri.update_scene(d, camera=self.wrist_id)
        wr = self.rwri.render()
        images = {"top": np.ascontiguousarray(top, dtype=np.uint8),
                  "wrist_a": np.ascontiguousarray(wr, dtype=np.uint8),
                  "wrist_b": np.ascontiguousarray(wr, dtype=np.uint8)}
        return {"state": state, "images": images, "prompt": prompt}


class WAMPrecheck:
    """Single FastWAM model instance reused for all precheck inferences."""
    H_DIV = 16

    def __init__(self, steps=10, joint=False):
        from fastwam_piper.policy import Policy
        t0 = time.time()
        self.p_u = Policy("uncond", num_inference_steps=steps, seed=42)
        self.load_s = time.time() - t0
        self.p_j = None
        if joint:
            t0 = time.time()
            self.p_j = Policy("joint", num_inference_steps=steps, seed=42)
            self.joint_load_s = time.time() - t0
        print(f"[wam] loaded uncond in {self.load_s:.1f}s joint={'yes' if self.p_j is not None else 'no'}", flush=True)

    def warmup(self, obs):
        _ = self.p_u.infer(obs)
        if self.p_j is not None:
            _ = self.p_j.infer(obs)

    def score(self, obs, joint=False):
        """Returns (div_seed, div_cross_or_None, wam_infer_seconds, total_seconds)."""
        t0 = time.perf_counter()
        p = self.p_u
        p.seed = 42
        a1 = p.infer(obs)
        p.seed = 43
        a2 = p.infer(obs)
        p.seed = 42
        t1 = time.perf_counter()
        h = self.H_DIV
        div_seed = float(np.mean(np.abs(a1[:h] - a2[:h])))
        div_cross = None
        if joint and self.p_j is not None:
            pj = self.p_j
            pj.seed = 42
            aj = pj.infer(obs)
            div_cross = float(np.mean(np.abs(a1[:h] - aj[:h])))
        return div_seed, div_cross, t1 - t0, time.perf_counter() - t0

    def close(self):
        self.p_u = None
        self.p_j = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def _grip_sign(a):
    return 1.0 if a[3] >= 0.0 else -1.0


def retreat_action(prev_a):
    return np.array([0.0, 0.0, 1.0, _grip_sign(prev_a), 0.0, 0.0])


def _close_segment(segments, seg_start, start_block, steps, b, reason):
    if seg_start is None:
        return
    seg = {
        "start_step": int(seg_start),
        "end_step": int(steps),
        "n_steps": int(steps - seg_start),
        "start_block": int(start_block),
        "end_block_excl": int(b),
        "n_blocks": round(float(b - start_block), 3),
        "closed_by": reason,
    }
    segments.append(seg)


def run_episode_replan(runner, policy, teacher, params, f_gate, cfg, max_steps=MAX_STEPS):
    """Unified closed-loop runner for all arms.

    cfg["kind"]:
      "A"                    : Pi0 only (force shell only)
      "T"                    : TeacherPolicy only (force shell only)
      "DIAG"                 : Pi0 + WAM div logged at every 4-step boundary, no intervention
      "WAM_SWITCH_SINGLE"    : E1 single threshold, fixed L_blocks override duration
      "WAM_SWITCH_HYST"      : E2/E3 hysteresis double threshold
      "RANDOM_SCHEDULE"      : G1 matched random switch schedule (cfg["ov_blocks"] set of blocks)
      "PERIODIC"             : G2 fixed periodic switch (cfg["period_blocks"], cfg["dur_blocks"])
    """
    kind = cfg["kind"]
    tau_hi = cfg.get("tau_hi")
    tau_lo = cfg.get("tau_lo")
    precheck = cfg.get("precheck")
    r = runner.r
    fm = runner.fm
    t_ep0 = time.perf_counter()
    o = runner.reset(params)
    policy.reset()
    teacher.reset()
    prev_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    shell_active = False
    shell_left = 0
    triggers = 0
    shell_steps = 0
    steps = 0
    done = False
    info = {"success": False, "oob": False, "timeout": False}
    peak_ep = 0.0
    peak_pair = None
    force_hist = []
    boundaries = []
    precheck_total_s = 0.0
    precheck_calls = 0
    policy_walls = []
    teacher_walls = []
    n_policy_q = 0
    n_teacher_q = 0
    n_interventions = 0
    teacher_steps = 0
    switch_cost_s = 0.0
    override = False
    seg_start = None
    entry_block = None
    segments = []
    # arm-specific state
    e2_consec_low = 0
    ov_blocks = cfg.get("ov_blocks")
    if kind == "RANDOM_SCHEDULE" and ov_blocks is not None:
        ov_blocks = set(int(x) for x in ov_blocks)
    P_blocks = cfg.get("period_blocks")
    D_blocks = cfg.get("dur_blocks")

    while steps < max_steps and not done:
        a = None
        if shell_active:
            a = retreat_action(prev_a)
        else:
            if steps % H_PRE == 0:
                b = steps // H_PRE
                div = None
                div_cross = None
                pre_s = 0.0
                wam_s = 0.0
                # ---- WAM precheck at 4-step block boundary ----
                if kind in ("DIAG", "WAM_SWITCH_SINGLE", "WAM_SWITCH_HYST"):
                    t_b0 = time.perf_counter()
                    wobs = runner.wam_obs(TASK_INSTR)
                    div, div_cross, wam_s, _ = precheck.score(wobs, joint=False)
                    pre_s = time.perf_counter() - t_b0
                    precheck_total_s += pre_s
                    precheck_calls += 1
                state_before = bool(override)
                event = None
                exit_reason = None
                # ---- state machine transitions ----
                if kind == "WAM_SWITCH_SINGLE":
                    if override and (b - entry_block) >= int(cfg["L_blocks"]):
                        _close_segment(segments, seg_start, entry_block, steps, b, "duration_L")
                        override = False
                        seg_start = None
                        exit_reason = "duration_L"
                        event = "exit"
                    if (not override) and div is not None and div > tau_hi:
                        override = True
                        n_interventions += 1
                        entry_block = b
                        seg_start = steps
                        t_s0 = time.perf_counter()
                        teacher.reset()
                        switch_cost_s += time.perf_counter() - t_s0
                        event = "enter"
                elif kind == "WAM_SWITCH_HYST":
                    if override:
                        b_in = b - entry_block
                        if b_in >= 1 and div is not None:
                            e2_consec_low = e2_consec_low + 1 if div < tau_lo else 0
                        exit_cond = False
                        reason = None
                        if (b_in >= int(cfg["min_b"])) and (e2_consec_low >= int(cfg["m_exit"])):
                            exit_cond = True; reason = "hysteresis"
                        if b_in >= int(cfg["max_b"]):
                            exit_cond = True; reason = reason or "max_b"
                        if exit_cond:
                            _close_segment(segments, seg_start, entry_block, steps, b, reason)
                            override = False
                            seg_start = None
                            exit_reason = reason
                            event = "exit"
                    if (not override) and div is not None and div > tau_hi:
                        override = True
                        n_interventions += 1
                        entry_block = b
                        e2_consec_low = 0
                        seg_start = steps
                        t_s0 = time.perf_counter()
                        teacher.reset()
                        switch_cost_s += time.perf_counter() - t_s0
                        event = "enter"
                elif kind == "RANDOM_SCHEDULE":
                    want = (ov_blocks is not None and b in ov_blocks)
                    if want and not override:
                        override = True
                        n_interventions += 1
                        entry_block = b
                        seg_start = steps
                        t_s0 = time.perf_counter()
                        teacher.reset()
                        switch_cost_s += time.perf_counter() - t_s0
                        event = "enter"
                    elif (not want) and override:
                        _close_segment(segments, seg_start, entry_block, steps, b, "schedule_end")
                        override = False
                        seg_start = None
                        exit_reason = "schedule_end"
                        event = "exit"
                elif kind == "PERIODIC":
                    want = ((b - int(P_blocks) // 2) % int(P_blocks)) < int(D_blocks)
                    if want and not override:
                        override = True
                        n_interventions += 1
                        entry_block = b
                        seg_start = steps
                        t_s0 = time.perf_counter()
                        teacher.reset()
                        switch_cost_s += time.perf_counter() - t_s0
                        event = "enter"
                    elif (not want) and override:
                        _close_segment(segments, seg_start, entry_block, steps, b, "periodic_end")
                        override = False
                        seg_start = None
                        exit_reason = "periodic_end"
                        event = "exit"
                if kind in ("DIAG", "WAM_SWITCH_SINGLE", "WAM_SWITCH_HYST"):
                    boundaries.append({
                        "b": int(b), "step": int(steps),
                        "div": None if div is None else round(float(div), 5),
                        "pre_ms": round(pre_s * 1000.0, 2),
                        "state_before": state_before,
                        "override_after": bool(override),
                        "event": event,
                        "exit_reason": exit_reason,
                    })
            # ---- action selection ----
            if kind == "T":
                t0 = time.perf_counter()
                a = teacher.query(o, runner)[0]
                teacher_walls.append(time.perf_counter() - t0)
                n_teacher_q += 1
                teacher_steps += 1
            elif override:
                t0 = time.perf_counter()
                a = teacher.query(o, runner)[0]
                teacher_walls.append(time.perf_counter() - t0)
                n_teacher_q += 1
                teacher_steps += 1
            else:
                t0 = time.perf_counter()
                a = policy.query(o, runner)[0]
                policy_walls.append(time.perf_counter() - t0)
                n_policy_q += 1
            a = np.asarray(a, dtype=np.float64)
        o, rw, done, info = r.step(a)
        steps += 1
        pk, pair = fm.step(runner.d)
        force_hist.append(float(pk))
        if pk > peak_ep:
            peak_ep = pk; peak_pair = pair
        if shell_active:
            shell_steps += 1
        if pk > f_gate:
            if not shell_active:
                triggers += 1
            shell_active = True
            shell_left = RETREAT_STEPS
        elif shell_active:
            shell_left -= 1
            if shell_left <= 0:
                shell_active = False
        prev_a = a

    # close open segment at episode end
    if override and seg_start is not None:
        _close_segment(segments, seg_start, entry_block, steps, steps // H_PRE, "episode_end")

    wall_ep = time.perf_counter() - t_ep0
    sim_time = steps * DT_CTRL
    success = bool(info.get("success", False))
    at = float(success) * max(0.0, 1.0 - sim_time / T_MAX)

    # post-hoc risk labels for each boundary (same definition as old wam_online_results)
    for bd in boundaries:
        s = bd["step"]
        fut = force_hist[s:min(len(force_hist), s + RISK_HORIZON)]
        bd["fut_max_force"] = round(float(max(fut)) if fut else 0.0, 3)
        bd["fail_within_h"] = bool((not success) and (steps - s) <= RISK_HORIZON)
        bd["event_fail16"] = bool(bd["fail_within_h"])
        bd["event_force8"] = bool(bd["fut_max_force"] > RISK_FORCE_N)
        bd["risk_event"] = bool(bd["event_fail16"] or bd["event_force8"])
        bd["ep_fail"] = bool(not success)
        bd["dist_to_end"] = int(steps - s)

    ep = {
        "success": success,
        "raw_bool": 1 if success else 0,
        "oob": bool(info.get("oob", False)),
        "timeout": bool(info.get("timeout", False)),
        "steps": int(steps),
        "sim_time_s": round(sim_time, 4),
        "at": round(at, 5),
        "n_policy_q": int(n_policy_q),
        "n_teacher_q": int(n_teacher_q),
        "teacher_steps": int(teacher_steps),
        "n_interventions": int(n_interventions),
        "override_steps": int(teacher_steps),
        "override_frac": round(float(teacher_steps) / max(1, steps), 4),
        "override_segments": segments,
        "n_boundaries": int(len(boundaries)),
        "precheck_calls": int(precheck_calls),
        "precheck_total_s": round(precheck_total_s, 3),
        "mean_precheck_ms": round(1000.0 * precheck_total_s / max(1, precheck_calls), 2) if precheck_calls > 0 else 0.0,
        "policy_query_total_ms": round(1000.0 * float(np.sum(policy_walls)), 4) if policy_walls else 0.0,
        "teacher_query_total_ms": round(1000.0 * float(np.sum(teacher_walls)), 4) if teacher_walls else 0.0,
        "teacher_mean_query_ms": round(1000.0 * float(np.mean(teacher_walls)), 5) if teacher_walls else 0.0,
        "switch_cost_ms": round(1000.0 * switch_cost_s, 5),
        "triggers": int(triggers),
        "trigger_ep": bool(triggers > 0),
        "shell_steps": int(shell_steps),
        "peak_collision_force_N": round(float(peak_ep), 4),
        "peak_pair": list(peak_pair) if peak_pair else None,
        "wall_episode_s": round(wall_ep, 3),
        "mean_step_force_N": round(float(np.mean(force_hist)) if force_hist else 0.0, 4),
    }
    return ep, boundaries, force_hist


def summarize_replan(eps):
    n = len(eps)
    succ = [1 if (e["success"] if "success" in e else e["raw_bool"]) else 0 for e in eps]
    segs = [s for e in eps for s in e.get("override_segments", [])]
    seg_steps = [s["n_steps"] for s in segs]
    seg_blocks = [s["n_blocks"] for s in segs]
    pre_eps = [e for e in eps if e["precheck_calls"] > 0]
    return {
        "n": n,
        "n_success": int(sum(succ)),
        "sr": round(float(np.mean(succ)), 4),
        "mean_at": round(float(np.mean([e["at"] for e in eps])), 4),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 2),
        "mean_sim_time_s": round(float(np.mean([e["sim_time_s"] for e in eps])), 3),
        "mean_peak_collision_force_N": round(float(np.mean([e["peak_collision_force_N"] for e in eps])), 4),
        "max_peak_collision_force_N": round(float(np.max([e["peak_collision_force_N"] for e in eps])), 4),
        "n_force_shell_trigger_episodes": int(sum(1 for e in eps if e["trigger_ep"])),
        "force_shell_trigger_rate_ep": round(float(np.mean([1 if e["trigger_ep"] else 0 for e in eps])), 4),
        "mean_force_shell_triggers_per_ep": round(float(np.mean([e["triggers"] for e in eps])), 3),
        "mean_interventions_per_ep": round(float(np.mean([e["n_interventions"] for e in eps])), 3),
        "total_interventions": int(sum(e["n_interventions"] for e in eps)),
        "intervention_ep_rate": round(float(np.mean([1 if e["n_interventions"] > 0 else 0 for e in eps])), 4),
        "mean_override_steps_per_ep": round(float(np.mean([e["override_steps"] for e in eps])), 2),
        "total_override_steps": int(sum(e["override_steps"] for e in eps)),
        "mean_override_frac": round(float(np.mean([e["override_frac"] for e in eps])), 4),
        "pooled_override_frac": round(
            float(sum(e["override_steps"] for e in eps) / max(1, sum(e["steps"] for e in eps))), 4),
        "n_override_segments_total": int(len(segs)),
        "mean_override_segment_steps": round(float(np.mean(seg_steps)), 2) if seg_steps else 0.0,
        "median_override_segment_steps": round(float(np.median(seg_steps)), 2) if seg_steps else 0.0,
        "mean_override_segment_blocks": round(float(np.mean(seg_blocks)), 2) if seg_blocks else 0.0,
        "override_segment_block_hist": {str(k): int(sum(1 for x in seg_blocks if abs(x - k) < 1e-6))
                                        for k in sorted(set(seg_blocks))} if seg_blocks else {},
        "mean_boundaries_per_ep": round(float(np.mean([e["n_boundaries"] for e in eps])), 2),
        "mean_precheck_ms": round(float(np.mean([e["mean_precheck_ms"] for e in pre_eps])), 2) if pre_eps else 0.0,
        "mean_precheck_total_s": round(float(np.mean([e["precheck_total_s"] for e in eps])), 3),
        "mean_wall_episode_s": round(float(np.mean([e["wall_episode_s"] for e in eps])), 3),
        "mean_policy_query_total_ms": round(float(np.mean([e["policy_query_total_ms"] for e in eps])), 4),
        "mean_teacher_query_total_ms": round(float(np.mean([e["teacher_query_total_ms"] for e in eps])), 4),
        "mean_switch_cost_ms": round(float(np.mean([e["switch_cost_ms"] for e in eps])), 5),
        "mean_step_force_N": round(float(np.mean([e["mean_step_force_N"] for e in eps])), 4),
    }


def boundary_risk_stats(records, tau):
    recs = [r for r in records if r.get("div") is not None]
    if not recs:
        return None
    divs = np.array([r["div"] for r in recs], dtype=float)
    high = divs > tau
    fail = np.array([r["ep_fail"] for r in recs], dtype=int)
    risk = np.array([r["risk_event"] for r in recs], dtype=int)
    fail16 = np.array([r["event_fail16"] for r in recs], dtype=int)
    f8 = np.array([r["event_force8"] for r in recs], dtype=int)
    return {
        "n_boundaries": int(len(recs)),
        "n_high_div": int(high.sum()),
        "high_div_rate": round(float(high.mean()), 4),
        "div_mean": round(float(divs.mean()), 5),
        "div_p50": round(float(np.quantile(divs, 0.5)), 5),
        "div_p85": round(float(np.quantile(divs, 0.85)), 5),
        "div_p90": round(float(np.quantile(divs, 0.9)), 5),
        "div_max": round(float(divs.max()), 5),
        "risk_event_rate_all": round(float(risk.mean()), 4),
        "risk_event_rate_high": round(float(risk[high].mean()), 4) if high.any() else None,
        "risk_event_rate_low": round(float(risk[~high].mean()), 4) if (~high).any() else None,
        "risk_precision_lift": round(float(risk[high].mean() / max(1e-9, risk.mean())), 3) if high.any() else None,
        "ep_fail_rate_high": round(float(fail[high].mean()), 4) if high.any() else None,
        "ep_fail_rate_low": round(float(fail[~high].mean()), 4) if (~high).any() else None,
        "fail_rate_all": round(float(fail.mean()), 4),
        "auroc_div_vs_ep_fail": auroc(divs, fail),
        "auroc_div_vs_risk_event": auroc(divs, risk),
        "auroc_div_vs_fail16": auroc(divs, fail16),
        "auroc_div_vs_force8": auroc(divs, f8),
    }


def evaluate_arm(runner, policy, teacher, test_seeds, f_gate, cfg, arm_name, log_every=8):
    t0 = time.time()
    eps = []
    print(f"[{arm_name}] start kind={cfg['kind']}", flush=True)
    for i, (name, params) in enumerate(test_seeds):
        ep, bnds, fh = run_episode_replan(runner, policy, teacher, params, f_gate, cfg)
        ep["seed"] = name
        ep["params"] = [round(float(x), 4) for x in params]
        ep["boundaries"] = bnds
        eps.append(ep)
        if (i + 1) % log_every == 0 or (i + 1) == len(test_seeds):
            print(f"[{arm_name}] {i+1}/{len(test_seeds)} sr={np.mean([e['success'] for e in eps]):.3f} "
                  f"iv={np.mean([e['n_interventions'] for e in eps]):.2f} "
                  f"ovf={np.mean([e['override_frac'] for e in eps]):.3f} "
                  f"wall={time.time()-t0:.0f}s", flush=True)
    return eps, round(time.time() - t0, 1)


def build_g1_schedule(e2_eps, test_seed_names, b_max=B_MAX, seed_base=G1_SCHED_SEED_BASE):
    total_entries = sum(e["n_interventions"] for e in e2_eps)
    mean_entries = float(total_entries) / max(1, len(e2_eps))
    durs = []
    for e in e2_eps:
        for s in e["override_segments"]:
            nb = int(round(s["n_blocks"]))
            if nb >= 1:
                durs.append(nb)
    if not durs:
        durs = [1]
    base = int(np.floor(mean_entries))
    frac = mean_entries - base
    n_extra = int(round(frac * len(test_seed_names)))
    schedule = {}
    for idx, name in enumerate(test_seed_names):
        rng = np.random.default_rng(seed_base + idx)
        n_seg = base + (1 if idx < n_extra else 0)
        segs = []
        occupied = np.zeros(b_max, dtype=bool)
        tries = 0
        while len(segs) < n_seg and tries < 500:
            tries += 1
            dur = int(rng.choice(durs))
            if dur > b_max:
                dur = b_max
            start = int(rng.integers(0, b_max - dur + 1))
            if occupied[start:start + dur].any():
                continue
            occupied[start:start + dur] = True
            segs.append([start, dur])
        segs.sort()
        schedule[name] = {"n_seg_target": int(n_seg), "n_seg_placed": len(segs), "segments_blocks": segs}
    return schedule, mean_entries, durs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(WORK, "wam_replan_results.json"))
    ap.add_argument("--no_e3", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    from f2a_common import get_test_seeds, load_f_gate, build_sets, TeacherPolicy
    f_gate = load_f_gate(19.0)
    sets = build_sets()
    test_seeds = get_test_seeds()
    calib_seeds = ([("cmid_%02d" % i, sets["E_mid"][16 + i]) for i in range(8)] +
                   [("chard_%02d" % i, sets["E_hard"][16 + i]) for i in range(8)])
    test_names = [n for n, _ in test_seeds]
    print(f"[main] f_gate={f_gate} test={len(test_seeds)} calib={len(calib_seeds)}", flush=True)

    old = None
    try:
        old = json.load(open(OLD_RESULTS))
    except Exception as ex:
        print("[main] WARN could not read old results:", ex, flush=True)

    runner = SimRunner()
    policy = Pi0Policy()
    teacher = TeacherPolicy()

    _test_seed_params = {n: [round(float(x), 4) for x in p] for n, p in test_seeds}
    res = {
        "experiment": "Experiment #2: Fast-WAM precheck intervention = switch to geometric expert (GeoExpert) replanning; hysteresis double-threshold vs matched random/periodic switch controls",
        "base_policy": "Pi0Policy route1_pi0 MLP ckpt /home/fourdvlab/tzh_f2a/ckpts/formal_s0_r1.pt (F2-A)",
        "teacher_policy": "TeacherPolicy (route1_geo_expert, GeoExpert grasp_z=0.035) from /home/fourdvlab/tzh_f2a/work/f2a/f2a_common.py; acts on 27-dim obs o + controller p_ref only",
        "teacher_state_rule": ("TeacherPolicy.reset() at the start of every override segment: GeoExpert is a 5-phase state machine "
                               "(phase 0 approach -> 1 close -> 2 lift -> 3 carry/drop -> 4 release/retract) driven by current obs o and p_ref, "
                               "so each takeover starts a fresh phase-0 approach from the currently observed state; inside a segment the phase "
                               "advances continuously across 4-step blocks."),
        "divergence_definition": "div = mean(|a_uncond_seed42[:16] - a_uncond_seed43[:16]|) over 16 horizon steps x 14 action dims (uncond FastWAM 10 inference steps), evaluated at every 4-step block boundary",
        "intervention": ("trigger at 4-step block boundary -> switch controller to TeacherPolicy (GeoExpert) with NO pause and NO speed scaling; "
                         "teacher acts every step of the override; then hand back to Pi0Policy at the next block boundary after exit condition; "
                         "force safety shell F_gate=19.0N + retreat_action unchanged in all arms"),
        "H_PRE": H_PRE, "max_steps": MAX_STEPS, "dt_ctrl": DT_CTRL, "T_max_s": T_MAX, "B_MAX": B_MAX,
        "at_formula": "AT = success * max(0, 1 - sim_time_s / 12.0); sim_time_s = steps * 0.08",
        "risk_event_definition": "boundary risk_event = (episode fails within next 16 steps) OR (future 16-step max collision force > 8N)",
        "f_gate_N": f_gate,
        "protocol_constants": {
            "calib_fixed_from_pre_calibration": {"q_hi": CALIB_Q_HI, "q_lo": CALIB_Q_LO, "e3_q_lo": E3_Q_LO},
            "E1_L_steps": E1_L_STEPS, "E1_L_blocks": E1_L_BLOCKS,
            "E2_min_b": E2_MIN_B, "E2_m_exit": E2_M_EXIT, "E2_max_b": E2_MAX_B,
            "G1_schedule_seed_rule": "np.random.default_rng(%d + test_seed_index); block durations sampled from E2 test empirical segment duration distribution; entry counts floor/ceil of E2 mean entries per ep averaged exactly to E2 mean; non-overlapping placement among blocks 0..37" % G1_SCHED_SEED_BASE,
            "G2_rule": "fixed periodic schedule with half-period phase offset: override when ((block - period_blocks//2) % period_blocks) < dur_blocks; dur_blocks=round(mean E2 override segment blocks); period_blocks=round(dur_blocks / E2 pooled override block fraction)",
        },
        "calib_seed_names": [s[0] for s in calib_seeds],
        "test_seed_names": test_names,
        "calib_seed_params": {n: [round(float(x), 4) for x in p] for n, p in calib_seeds},
        "test_seed_params": _test_seed_params,
        "calib_seed_overlap_with_test": bool(len(set(tuple(p) for _, p in calib_seeds) & set(tuple(p) for _, p in test_seeds))),
        "old_results_file": OLD_RESULTS,
        "old_test_seed_names_match": None if old is None else bool(old.get("test_seed_names") == test_names),
        "old_test_seed_params_match": None if old is None else bool(old.get("test_seed_params") == _test_seed_params),
        "completed_arms": [],
    }
    if old is not None:
        old_eps = old["arms"]["B_WAMGate"]["episodes"]
        res["old_B_reference"] = {
            "note": "Old arm B (pause 2 hold steps + 2 steps x0.5 scale, WAM trigger at every 4-step boundary tau=0.31208, target 20% calib) from wam_online_results.json on the same 32 test seeds",
            "sr": round(float(np.mean([e["success"] for e in old_eps])), 4),
            "n_success": int(sum(1 for e in old_eps if e["success"])),
            "mean_at": round(float(np.mean([e["at"] for e in old_eps])), 4),
            "per_seed_success": [1 if e["success"] else 0 for e in old_eps],
            "per_seed_at": [e["at"] for e in old_eps],
            "per_seed_steps": [e["steps"] for e in old_eps],
            "seed_names": [e.get("seed") for e in old_eps],
        }

    def save_stage():
        res["total_wall_s"] = round(time.time() - t_all, 1)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        tmp = args.out + ".tmp"
        json.dump(res, open(tmp, "w"), indent=2)
        os.replace(tmp, args.out)

    # ---------------- WAM model load + calibration DIAG on 16 disjoint calib seeds ----------------
    pre = WAMPrecheck(steps=10, joint=False)
    _o0 = runner.reset(calib_seeds[0][1])
    _wobs0 = runner.wam_obs(TASK_INSTR)
    pre.warmup(_wobs0)
    res["wam"] = {"variant_uncond": "piper_uncond_3cam_384_1e-4/2026-11-13_09-05-47 step 29760",
                  "load_s": round(pre.load_s, 2), "num_inference_steps": 10, "seeds": [42, 43], "H_DIV": pre.H_DIV}
    save_stage()

    print("[calib] DIAG start", flush=True)
    tc0 = time.time()
    calib_eps = []
    calib_bounds = []
    for i, (name, params) in enumerate(calib_seeds):
        ep, bnds, fh = run_episode_replan(runner, policy, teacher, params, f_gate, {"kind": "DIAG", "precheck": pre})
        ep["seed"] = name
        ep["params"] = [round(float(x), 4) for x in params]
        ep["boundaries"] = bnds
        calib_eps.append(ep)
        calib_bounds.extend(bnds)
        if (i + 1) % 4 == 0:
            print(f"[calib] {i+1}/{len(calib_seeds)} sr={np.mean([e['success'] for e in calib_eps]):.3f} "
                  f"bounds={len(calib_bounds)} elapsed={time.time()-tc0:.0f}s", flush=True)
    divs = np.array([b["div"] for b in calib_bounds if b.get("div") is not None], dtype=float)
    qs = [0.1, 0.25, 0.35, 0.45, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
    tau_hi = float(np.quantile(divs, CALIB_Q_HI))
    tau_lo = float(np.quantile(divs, CALIB_Q_LO))
    tau_lo_e3 = float(np.quantile(divs, E3_Q_LO))
    res["calibration"] = {
        "mode": "DIAG (Pi0 rollout, WAM div logged every 4-step boundary, no intervention) on 16 disjoint calib seeds",
        "n_calib_episodes": len(calib_eps),
        "n_calib_boundaries": int(len(divs)),
        "calib_ep_sr": round(float(np.mean([e["success"] for e in calib_eps])), 4),
        "calib_mean_boundaries_per_ep": round(float(np.mean([e["n_boundaries"] for e in calib_eps])), 3),
        "q_hi": CALIB_Q_HI, "q_lo": CALIB_Q_LO, "e3_q_lo": E3_Q_LO,
        "tau_hi": round(tau_hi, 5),
        "tau_lo": round(tau_lo, 5),
        "tau_lo_e3": round(tau_lo_e3, 5),
        "achieved_calib_rate_hi_div_gt_tau_hi": round(float(np.mean(divs > tau_hi)), 4),
        "achieved_calib_rate_lo_div_lt_tau_lo": round(float(np.mean(divs < tau_lo)), 4),
        "achieved_calib_rate_lo_e3_div_lt_tau_lo_e3": round(float(np.mean(divs < tau_lo_e3)), 4),
        "expected_entries_per_ep_hi_rate_x_boundaries": round(float(np.mean(divs > tau_hi)) * float(np.mean([e["n_boundaries"] for e in calib_eps])), 3),
        "div_quantiles": {str(q): round(float(np.quantile(divs, q)), 5) for q in qs},
        "div_mean": round(float(divs.mean()), 5),
        "div_std": round(float(divs.std()), 5),
        "calib_risk_stats_tau_hi": boundary_risk_stats(calib_bounds, tau_hi),
        "calib_wall_s": round(time.time() - tc0, 1),
        "calib_episodes_summary": summarize_replan(calib_eps),
        "calib_episodes": [{"seed": e["seed"], "success": e["success"], "at": e["at"], "steps": e["steps"],
                            "n_boundaries": e["n_boundaries"]} for e in calib_eps],
    }
    save_stage()
    print(f"[calib] tau_hi={tau_hi:.5f} (q{CALIB_Q_HI}, rate={np.mean(divs>tau_hi):.4f}) "
          f"tau_lo={tau_lo:.5f} (q{CALIB_Q_LO}, rate={np.mean(divs<tau_lo):.4f}) "
          f"tau_lo_e3={tau_lo_e3:.5f} wall={time.time()-tc0:.0f}s", flush=True)

    # ---------------- Arm A: NoPrecheck baseline ----------------
    armA, wallA = evaluate_arm(runner, policy, teacher, test_seeds, f_gate, {"kind": "A"}, "A")
    res["A_wall_s"] = wallA
    res["completed_arms"].append("A")
    save_stage()

    # ---------------- Arm T_only: teacher only ----------------
    armT, wallT = evaluate_arm(runner, policy, teacher, test_seeds, f_gate, {"kind": "T"}, "T_only")
    res["T_only_wall_s"] = wallT
    res["completed_arms"].append("T_only")
    save_stage()

    # ---------------- Arm E1: single threshold switch ----------------
    cfg_e1 = {"kind": "WAM_SWITCH_SINGLE", "precheck": pre, "tau_hi": tau_hi, "L_blocks": E1_L_BLOCKS}
    armE1, wallE1 = evaluate_arm(runner, policy, teacher, test_seeds, f_gate, cfg_e1, "E1")
    res["E1_wall_s"] = wallE1
    res["completed_arms"].append("E1")
    save_stage()

    # ---------------- Arm E2: hysteresis double threshold ----------------
    cfg_e2 = {"kind": "WAM_SWITCH_HYST", "precheck": pre, "tau_hi": tau_hi, "tau_lo": tau_lo,
              "min_b": E2_MIN_B, "m_exit": E2_M_EXIT, "max_b": E2_MAX_B}
    armE2, wallE2 = evaluate_arm(runner, policy, teacher, test_seeds, f_gate, cfg_e2, "E2")
    res["E2_wall_s"] = wallE2
    res["completed_arms"].append("E2")
    save_stage()

    # ---------------- G1: matched random switch schedule from E2 aggregated stats ----------------
    g1_sched, e2_mean_entries, e2_durs = build_g1_schedule(armE2, test_names)
    ov_map = {}
    for name, sch in g1_sched.items():
        blk = set()
        for sb, db in sch["segments_blocks"]:
            for k in range(sb, sb + db):
                blk.add(k)
        ov_map[name] = sorted(blk)
    res["G1_schedule"] = {
        "source": "E2 aggregated test-set override statistics only (no per-episode outcome used)",
        "e2_mean_entries_per_ep": round(e2_mean_entries, 4),
        "e2_segment_blocks_duration_values": sorted(set(e2_durs)),
        "e2_segment_blocks_duration_counts": {str(d): int(sum(1 for x in e2_durs if x == d)) for d in sorted(set(e2_durs))},
        "n_segments_planned_total": int(sum(v["n_seg_placed"] for v in g1_sched.values())),
        "schedule": g1_sched,
    }
    print(f"[G1] mean_entries={e2_mean_entries:.3f} durs={sorted(set(e2_durs))} planned_segs={res['G1_schedule']['n_segments_planned_total']}", flush=True)
    armG1 = []
    wallG1 = 0.0
    t_g1 = time.time()
    print("[G1] start", flush=True)
    for i, (name, params) in enumerate(test_seeds):
        ep, bnds, fh = run_episode_replan(runner, policy, teacher, params, f_gate,
                                          {"kind": "RANDOM_SCHEDULE", "ov_blocks": ov_map[name]})
        ep["seed"] = name
        ep["params"] = [round(float(x), 4) for x in params]
        ep["boundaries"] = bnds
        armG1.append(ep)
        if (i + 1) % 8 == 0 or (i + 1) == len(test_seeds):
            print(f"[G1] {i+1}/{len(test_seeds)} sr={np.mean([e['success'] for e in armG1]):.3f} "
                  f"iv={np.mean([e['n_interventions'] for e in armG1]):.2f} "
                  f"ovf={np.mean([e['override_frac'] for e in armG1]):.3f} wall={time.time()-t_g1:.0f}s", flush=True)
    wallG1 = round(time.time() - t_g1, 1)
    res["G1_wall_s"] = wallG1
    res["completed_arms"].append("G1")
    save_stage()

    # ---------------- G2: fixed periodic switch from E2 aggregate override block fraction ----------------
    e2_tot_blocks = sum(e["steps"] for e in armE2) / float(H_PRE)
    e2_ov_blocks = sum(s["n_blocks"] for e in armE2 for s in e["override_segments"])
    r_block = float(e2_ov_blocks) / max(1e-9, e2_tot_blocks)
    dur_blocks = max(1, int(round(float(np.mean(e2_durs)))))
    period_blocks = max(dur_blocks, int(round(dur_blocks / max(1e-6, r_block))))
    res["G2_schedule"] = {
        "source": "E2 aggregated test-set override block fraction",
        "e2_pooled_override_block_fraction": round(r_block, 4),
        "e2_mean_segment_blocks": round(float(np.mean(e2_durs)), 3),
        "dur_blocks": dur_blocks, "period_blocks": period_blocks,
        "expected_block_fraction": round(dur_blocks / float(period_blocks), 4),
        "rule": "override if ((block_index - period_blocks//2) % period_blocks) < dur_blocks (half-period offset so fixed phase does not always align to episode start)",
    }
    print(f"[G2] r_block={r_block:.3f} dur_blocks={dur_blocks} period_blocks={period_blocks}", flush=True)
    cfg_g2 = {"kind": "PERIODIC", "period_blocks": period_blocks, "dur_blocks": dur_blocks}
    armG2, wallG2 = evaluate_arm(runner, policy, teacher, test_seeds, f_gate, cfg_g2, "G2")
    res["G2_wall_s"] = wallG2
    res["completed_arms"].append("G2")
    save_stage()

    # ---------------- Optional E3: hysteresis sensitivity (tau_lo=q0.35) ----------------
    armE3 = None
    if (not args.no_e3) and (time.time() - t_all) < E3_TIME_LIMIT_S:
        cfg_e3 = {"kind": "WAM_SWITCH_HYST", "precheck": pre, "tau_hi": tau_hi, "tau_lo": tau_lo_e3,
                  "min_b": E2_MIN_B, "m_exit": E2_M_EXIT, "max_b": E2_MAX_B}
        armE3, wallE3 = evaluate_arm(runner, policy, teacher, test_seeds, f_gate, cfg_e3, "E3")
        res["E3_wall_s"] = wallE3
        res["completed_arms"].append("E3")
        save_stage()
    else:
        print("[E3] skipped (--no_e3 or elapsed >= %ds)" % E3_TIME_LIMIT_S, flush=True)

    # ---------------- summaries + paired tests ----------------
    arm_eps = {"A": armA, "T_only": armT, "E1": armE1, "E2": armE2, "G1": armG1, "G2": armG2}
    if armE3 is not None:
        arm_eps["E3"] = armE3
    arm_summary = {}
    arm_bin = {}
    arm_at = {}
    arm_bounds = {}
    for k, eps in arm_eps.items():
        arm_summary[k] = summarize_replan(eps)
        arm_bin[k] = [int(e["raw_bool"]) for e in eps]
        arm_at[k] = [float(e["at"]) for e in eps]
        arm_bounds[k] = [b for e in eps for b in e.get("boundaries", [])]
    res["arms"] = {k: {"summary": arm_summary[k], "per_seed_success": arm_bin[k], "per_seed_at": arm_at[k],
                       "episodes": arm_eps[k]} for k in arm_eps}

    pair_keys = [("E1", "A"), ("E2", "A"), ("E2", "G1"), ("E2", "G2"), ("G1", "A"), ("G2", "A"),
                 ("T_only", "A"), ("E1", "E2"), ("E2", "T_only"), ("G1", "T_only"), ("G2", "T_only")]
    if armE3 is not None:
        pair_keys += [("E3", "A"), ("E3", "G1"), ("E3", "G2"), ("E3", "E2")]
    paired = {}
    at_paired = {}
    for x, y in pair_keys:
        paired[f"mcnemar_{x}_vs_{y}"] = mcnemar_exact(arm_bin[x], arm_bin[y])
        at_paired[f"at_{x}_vs_{y}"] = {
            "mean_at_first": arm_summary[x]["mean_at"], "mean_at_second": arm_summary[y]["mean_at"],
            **wilcoxon_pair(arm_at[x], arm_at[y])}
    # old B paired references (same test seeds verified above)
    if old is not None and res["old_test_seed_names_match"] and res["old_test_seed_params_match"]:
        oldB_bin = res["old_B_reference"]["per_seed_success"]
        oldB_at = res["old_B_reference"]["per_seed_at"]
        for k in arm_eps:
            paired[f"mcnemar_oldB_vs_{k}"] = mcnemar_exact(oldB_bin, arm_bin[k])
            at_paired[f"at_oldB_vs_{k}"] = {
                "mean_at_first": res["old_B_reference"]["mean_at"], "mean_at_second": arm_summary[k]["mean_at"],
                **wilcoxon_pair(oldB_at, arm_at[k])}
    res["paired_tests"] = paired
    res["paired_tests_at_wilcoxon"] = at_paired
    res["arms_summary_table"] = {k: {
        "sr": arm_summary[k]["sr"], "n_success": arm_summary[k]["n_success"],
        "mean_at": arm_summary[k]["mean_at"], "mean_steps": arm_summary[k]["mean_steps"],
        "mean_interventions_per_ep": arm_summary[k]["mean_interventions_per_ep"],
        "mean_override_frac": arm_summary[k]["mean_override_frac"],
        "pooled_override_frac": arm_summary[k]["pooled_override_frac"],
        "mean_wall_episode_s": arm_summary[k]["mean_wall_episode_s"],
        "mean_precheck_ms": arm_summary[k]["mean_precheck_ms"],
        "mean_teacher_query_total_ms": arm_summary[k]["mean_teacher_query_total_ms"],
        "mean_switch_cost_ms": arm_summary[k]["mean_switch_cost_ms"],
        "mean_peak_collision_force_N": arm_summary[k]["mean_peak_collision_force_N"],
        "force_shell_trigger_rate_ep": arm_summary[k]["force_shell_trigger_rate_ep"],
    } for k in arm_eps}

    # per-arm boundary/trigger stats on test
    bstats = {}
    for k in ["E1", "E2", "E3"]:
        if k not in arm_eps:
            continue
        eps = arm_eps[k]
        bl = arm_bounds[k]
        n_entries = int(sum(e["n_interventions"] for e in eps))
        tau_lo_k = tau_lo if k == "E2" else (tau_lo_e3 if k == "E3" else None)
        bstats[k] = {
            "n_boundaries_logged": int(len(bl)),
            "n_entries_total": n_entries,
            "entry_rate_per_boundary": round(float(n_entries) / max(1, len(bl)), 4),
            "mean_entries_per_ep": round(float(n_entries) / len(eps), 3),
            "entry_ep_rate": round(float(np.mean([1 if e["n_interventions"] > 0 else 0 for e in eps])), 4),
            "mean_override_frac": arm_summary[k]["mean_override_frac"],
            "risk_stats_tau_hi": boundary_risk_stats(bl, tau_hi),
        }
        if k == "E2":
            bstats[k]["entries_high_div_boundary_count"] = int(sum(1 for b in bl if b.get("event") == "enter"))
            bstats[k]["max_b_forced_exits"] = int(sum(1 for e in eps for s in e["override_segments"] if s["closed_by"] == "max_b"))
            bstats[k]["hysteresis_exits"] = int(sum(1 for e in eps for s in e["override_segments"] if s["closed_by"] == "hysteresis"))
        if k == "E1":
            bstats[k]["duration_L_exits"] = int(sum(1 for e in eps for s in e["override_segments"] if s["closed_by"] == "duration_L"))
        if k == "E3":
            bstats[k]["max_b_forced_exits"] = int(sum(1 for e in eps for s in e["override_segments"] if s["closed_by"] == "max_b"))
            bstats[k]["hysteresis_exits"] = int(sum(1 for e in eps for s in e["override_segments"] if s["closed_by"] == "hysteresis"))
    res["trigger_stats_on_test"] = bstats

    res["wall_clock"] = {
        "base_policy_query_ms": round(float(np.mean([e["policy_query_total_ms"] / max(1, e["n_policy_q"]) for e in armA])), 5),
        "per_arm": {k: {"mean_wall_episode_s": arm_summary[k]["mean_wall_episode_s"],
                        "mean_precheck_ms": arm_summary[k]["mean_precheck_ms"],
                        "mean_precheck_total_s": arm_summary[k]["mean_precheck_total_s"],
                        "mean_teacher_query_total_ms": arm_summary[k]["mean_teacher_query_total_ms"],
                        "mean_switch_cost_ms": arm_summary[k]["mean_switch_cost_ms"],
                        "arm_wall_s": res.get(f"{k}_wall_s", None)} for k in arm_eps},
        "extra_wall_vs_A_s": {k: round(arm_summary[k]["mean_wall_episode_s"] - arm_summary["A"]["mean_wall_episode_s"], 3) for k in arm_eps},
        "note": "WAM precheck cost (~0.27s per 4-step boundary, 2 uncond inferences) is identical across E1/E2/E3; G1/G2/A/T_only call no WAM; policy/teacher queries and teacher.reset() switch cost are negligible (<0.1ms total per ep).",
    }
    res["total_wall_s"] = round(time.time() - t_all, 1)
    save_stage()
    print(f"[main] saved {args.out} total_wall={res['total_wall_s']}s", flush=True)
    for k in arm_eps:
        s = arm_summary[k]
        print(f"[main] {k}: SR={s['sr']:.4f} AT={s['mean_at']:.4f} iv={s['mean_interventions_per_ep']:.2f} "
              f"ovf={s['mean_override_frac']:.3f} wall={s['mean_wall_episode_s']:.2f}s", flush=True)
    print("[main] mcnemar:", json.dumps({k: v for k, v in paired.items()}, ensure_ascii=False), flush=True)
    try:
        pre.close()
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
