# -*- coding: utf-8 -*-
"""CPU-only real-time latency & safety benchmark on LocalPiperEnv (GT obs, zero GPU rendering).

Compares naive freeze during inference, velocity continuation, stale-observation async action chunking,
and causal digital-twin observation-foresight async chunking (WM4VLA/VLASH idea via R2S2R digital twin).
Paired design: C_stale_chunk and C_foresight_chunk share identical chunk length H, trigger threshold,
schedule and inner policy call count; only input observation timing differs.
Force safety shell: F_gate=19.0N calibrated p99 gate with 6-step retreat (identical across all arms).
"""
import os, sys, time, json, math, random, argparse
import multiprocessing as mp

os.environ["MUJOCO_GL"] = "egl"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
for p in ("/home/fourdvlab/tzh_f2a/mujoco_pkgs", "/home/fourdvlab/tzh_f2a/pylibs",
          "/home/fourdvlab/tzh_f2a/work/f2a", "/home/fourdvlab/tzh_f2a/scripts"):
    sys.path.insert(0, p)

import numpy as np
from local_policy_env import LocalPiperEnv
from f2a_common import ForceMonitor, hold_action, retreat_action, get_test_seeds, load_f_gate, F_GATE, T_MAX, DT_CTRL, MAX_STEPS
from geo_expert_149 import GeoExpert
from nets import load_actor, actor_to_numpy, numpy_actor_det

XML = "/home/fourdvlab/tzh_f2a/assets/07_scene.xml"

PROFILES = {
    "L0.00": 0.0,
    "L0.24": 0.24,
    "L0.48": 0.48,
    "L0.80": 0.80,
    "L1.20": 1.20,
    "bursty": -1.0,
}
ARMS = ["F_freeze", "F_continue", "C_stale_chunk", "C_foresight_chunk"]


class PolicyWrap:
    def __init__(self, kind):
        self.kind = kind
        if kind == "geo":
            self.geo = GeoExpert(grasp_z=0.035)
            self.w = None
        else:
            self.geo = None
            actor, _, _ = load_actor("/home/fourdvlab/tzh_f2a/ckpts/formal_s0_r1.pt")
            self.w = actor_to_numpy(actor)

    def act1(self, o, p_ref):
        if self.kind == "geo":
            return np.asarray(self.geo.act(o, p_ref), dtype=np.float64).copy()
        return numpy_actor_det(self.w, np.asarray(o, dtype=np.float32)[None])[0].astype(np.float64)


def make_bursty_seq(n_q, seed):
    """2-state Markov latency sequence (normal 2 steps vs spike 10 steps), persistent spikes (LAGEN temporal replay)."""
    rng = random.Random(seed)
    state = 0
    out = []
    for _ in range(n_q):
        u = rng.random()
        if state == 0:
            state = 1 if u < 0.20 else 0
        else:
            state = 1 if u < 0.55 else 0
        out.append(10 if state == 1 else 2)
    return out


def sync_twin(env, twin):
    sd, td = env.datas[0], twin.datas[0]
    td.qpos[:] = sd.qpos
    td.qvel[:] = sd.qvel
    td.act[:] = sd.act
    td.ctrl[:] = sd.ctrl
    import mujoco
    mujoco.mj_forward(twin.m, td)
    for attr in ("yaw_ref", "grasped", "prev_phi", "steps", "grip_cmd", "exp_hold"):
        setattr(twin, attr, getattr(env, attr))
    twin.p_ref = env.p_ref.copy()
    twin.block_xy = env.block_xy
    twin.basket_xy = env.basket_xy


def run_one_episode(env, twin, fm, policy, params, arm, n_lat_fixed, bursty_seq=None, f_gate=19.0):
    import copy
    o = env.reset(*params)
    prev_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    queue = []
    inflight = None
    steps = 0
    done = False
    info = {"success": False, "oob": False, "timeout": False}
    triggers = 0
    hold_steps = 0
    peak_ep = 0.0
    smooth_sum = 0.0
    n_queries = 0
    inner_queries = 0
    q_idx = 0

    # fixed nominal horizon estimate (no clairvoyance of future random jitter)
    L_hat = int(n_lat_fixed) if n_lat_fixed >= 0 else 4
    if policy.kind == "geo":
        H_chunk = max(2, L_hat + 2)
        T_q = max(1, L_hat)
    else:
        H_chunk = max(8, L_hat + 4)
        T_q = max(1, L_hat)

    def synth_chunk(o_base):
        nonlocal inner_queries
        saved = copy.deepcopy(policy.geo.__dict__) if policy.geo is not None else None
        sync_twin(env, twin)
        oc = o_base
        ch = []
        for _ in range(H_chunk):
            ac = policy.act1(oc, twin.p_ref.copy())
            inner_queries += 1
            ch.append(np.asarray(ac, dtype=np.float64))
            oc, _, dc, _ = twin.step(ac)
            if dc:
                break
        if saved is not None:
            policy.geo.__dict__.clear()
            policy.geo.__dict__.update(saved)
        return ch

    shell_rem = 0
    while steps < MAX_STEPS and not done:
        # decide launching query at start of control step
        launch = False
        if inflight is None:
            if arm in ("F_freeze", "F_continue"):
                launch = (len(queue) == 0)
            else:
                launch = (len(queue) < T_q)
        if launch:
            n_lat_this = int(n_lat_fixed) if n_lat_fixed >= 0 else int(bursty_seq[min(q_idx, len(bursty_seq) - 1)])
            q_idx += 1
            n_queries += 1
            if arm == "C_foresight_chunk" and L_hat > 0:
                # causal foresight: simulate deterministic bridge actions (remaining queue, then hold/continue last velocity)
                sync_twin(env, twin)
                qc = list(queue)
                oc = o
                pa_t = prev_a
                for _ in range(L_hat):
                    if qc:
                        ab = qc.pop(0)
                    else:
                        ab = pa_t  # velocity continuation bridge in predicted future
                    oc, _, dt_, _ = twin.step(ab)
                    pa_t = ab
                    if dt_:
                        break
                ch = synth_chunk(oc)
            else:
                ch = synth_chunk(o) if arm.startswith("C_") else [np.asarray(policy.act1(o, env.p_ref.copy()), dtype=np.float64)]
                if arm in ("F_freeze", "F_continue"):
                    inner_queries += 1
            if n_lat_this <= 0:
                queue.extend(ch)
            else:
                inflight = dict(chunk=ch, remain=n_lat_this)

        # choose action for this step
        was_in_shell = shell_rem > 0
        if was_in_shell:
            a = retreat_action(prev_a)
            shell_rem -= 1
            hold_steps += 1
        elif queue:
            a = queue.pop(0)
        elif arm == "F_freeze":
            a = hold_action(prev_a)
            hold_steps += 1
        else:
            # continue executing previous non-zero velocity command (open-loop continuation bridge)
            a = prev_a.copy() if (arm == "F_continue" or True) else hold_action(prev_a)
            hold_steps += 1

        o, rw, done, info = env.step(a)
        steps += 1
        if steps > 1:
            smooth_sum += float(np.linalg.norm(a[:3] - prev_a[:3]))
        pk, _ = fm.step(env.datas[0])
        peak_ep = max(peak_ep, pk)
        aborted = False
        if pk > f_gate:
            if not was_in_shell:
                triggers += 1
            shell_rem = 6
            queue = []
            inflight = None
            aborted = True
        prev_a = a

        if inflight is not None and not aborted:
            inflight["remain"] -= 1
            if inflight["remain"] <= 0:
                queue.extend(inflight["chunk"])
                inflight = None

    sim_t = steps * DT_CTRL
    succ = bool(info.get("success", False))
    at = float(succ) * max(0.0, 1.0 - sim_t / T_MAX)
    return dict(success=succ, at=round(at, 5), steps=int(steps), hold_steps=int(hold_steps),
                n_queries=int(n_queries), inner_queries=int(inner_queries),
                trigger_ep=bool(triggers > 0), peak_force_N=round(float(peak_ep), 4),
                smooth_mean_dxyz=round(float(smooth_sum / max(1, steps - 1)), 5))


_W_ENV = None
_W_TWIN = None
_W_FM = None
_W_ACTOR = None


def _init_worker():
    global _W_ENV, _W_TWIN, _W_FM, _W_ACTOR
    _W_ENV = LocalPiperEnv(XML, perception_mode="gt")
    _W_TWIN = LocalPiperEnv(XML, perception_mode="gt")
    _W_FM = ForceMonitor(_W_ENV.m)
    actor, _, _ = load_actor("/home/fourdvlab/tzh_f2a/ckpts/formal_s0_r1.pt")
    _W_ACTOR = actor_to_numpy(actor)


def make_policy_fast(kind):
    p = PolicyWrap.__new__(PolicyWrap)
    p.kind = kind
    p.w = None
    if kind == "geo":
        p.geo = GeoExpert(grasp_z=0.035)
    else:
        p.geo = None
        p.w = _W_ACTOR
    return p


def _run_config(task):
    pol_kind, arm, pname, seeds = task
    n_lat = int(round(PROFILES[pname] / DT_CTRL)) if PROFILES[pname] >= 0 else -1
    f_gate = float(load_f_gate(F_GATE))
    out = []
    for idx, (sname, params) in enumerate(seeds):
        pol_ep = make_policy_fast(pol_kind)
        bseq = make_bursty_seq(300, seed=88000 + idx) if pname == "bursty" else None
        ep = run_one_episode(_W_ENV, _W_TWIN, _W_FM, pol_ep, params, arm, n_lat, bseq, f_gate)
        ep["seed"] = sname
        out.append(ep)
    n = len(out)
    sr = sum(1 for e in out if e["success"]) / n
    summ = dict(n=n, sr=round(sr, 4), mean_at=round(float(np.mean([e["at"] for e in out])), 4),
                trigger_rate=round(float(np.mean([1 if e["trigger_ep"] else 0 for e in out])), 4),
                mean_peak_force_N=round(float(np.mean([e["peak_force_N"] for e in out])), 3),
                max_force_N=round(max(e["peak_force_N"] for e in out), 2),
                mean_hold_steps=round(float(np.mean([e["hold_steps"] for e in out])), 2),
                mean_queries=round(float(np.mean([e["n_queries"] for e in out])), 2),
                mean_inner_queries=round(float(np.mean([e["inner_queries"] for e in out])), 2),
                smooth_dxyz=round(float(np.mean([e["smooth_mean_dxyz"] for e in out])), 5))
    return (pol_kind, arm, pname), dict(summary=summ, episodes=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="/home/fourdvlab/tzh_latency_pareto/latency_pareto_results.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--policies", default="geo,pi0")
    ap.add_argument("--seed-mode", default="fixed32")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.seed_mode == "fresh128":
        from geo_expert_149 import bounds_at, sample_from_bounds
        rng_s = np.random.default_rng(20270999)
        seeds = [("fresh_%03d" % i, sample_from_bounds(rng_s, bounds_at(1.0 if i % 2 == 0 else 0.75))) for i in range(args.n_seeds)]
    else:
        seeds = get_test_seeds()[:args.n_seeds]
    pol_list = tuple(args.policies.split(","))
    f_gate = float(load_f_gate(F_GATE))
    t0 = time.time()
    tasks = []
    profs = ("L0.00", "L0.48", "L0.80", "bursty") if args.smoke else tuple(PROFILES.keys())
    for pk in pol_list:
        for arm in ARMS:
            for pn in profs:
                tasks.append((pk, arm, pn, seeds))
    results = {"config": dict(n_seeds=args.n_seeds, f_gate_N=f_gate, DT_CTRL=DT_CTRL, T_MAX=T_MAX,
                             at_formula="AT = success*max(0,1-sim_time_s/12.0)", profiles=PROFILES,
                             arms=ARMS, policies=["geo_expert_grasp_z_0.035", "pi0_mlp_actor_formal_s0_r1"],
                             obs="LocalPiperEnv perception_mode=gt (27-dim vector, pure CPU MuJoCo, CUDA disabled)",
                             bridge_note="F_freeze holds zero-delta action during inference; all other arms continue prev_a velocity when queue empty",
                             chunk_rule="geo: H=max(2,L_hat+2); pi0: H=max(8,L_hat+4); both trigger when queue<max(1,L_hat); L_hat=n_lat steps (or 4 for bursty, no clairvoyance of future jitter)",
                             mcnemar_comparisons=[]), "summary": {}, "episodes": {}}
    with mp.Pool(args.workers, initializer=_init_worker) as pool:
        for key, val in pool.imap_unordered(_run_config, tasks):
            pk, arm, pn = key
            results["summary"].setdefault(pk, {}).setdefault(pn, {})[arm] = val["summary"]
            results["episodes"].setdefault(pk, {}).setdefault(pn, {})[arm] = val["episodes"]
            print(f"[done {time.time()-t0:.0f}s] {pk} {pn} {arm}: SR={val['summary']['sr']} AT={val['summary']['mean_at']} trig={val['summary']['trigger_rate']} pkF={val['summary']['mean_peak_force_N']}", flush=True)
            json.dump(results, open(args.out, "w"), ensure_ascii=False)

    from math import comb
    def mcnemar_p(b, c):
        n = b + c
        if n == 0:
            return 1.0
        k = min(b, c)
        ck = comb(n, k)
        return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    comps = []
    for pk in pol_list:
        for pn in profs:
            eps_d = results["episodes"][pk][pn]
            pairs_to_test = [
                ("C_foresight_chunk", "C_stale_chunk"),
                ("C_foresight_chunk", "F_freeze"),
                ("C_foresight_chunk", "F_continue"),
                ("C_stale_chunk", "F_freeze"),
            ]
            for a1, a2 in pairs_to_test:
                r1 = [int(e["success"]) for e in eps_d[a1]]
                r2 = [int(e["success"]) for e in eps_d[a2]]
                bwin = sum(1 for x, y in zip(r1, r2) if x == 1 and y == 0)
                closs = sum(1 for x, y in zip(r1, r2) if x == 0 and y == 1)
                p_sr = mcnemar_p(bwin, closs)
                a1_at = [e["at"] for e in eps_d[a1]]
                a2_at = [e["at"] for e in eps_d[a2]]
                p_at = float(wilcoxon(a1_at, a2_at).pvalue) if wilcoxon is not None and any(abs(x - y) > 1e-9 for x, y in zip(a1_at, a2_at)) else 1.0
                comps.append(dict(policy=pk, profile=pn, arm_a=a1, arm_b=a2, sr_a=round(sum(r1) / len(r1), 4), sr_b=round(sum(r2) / len(r2), 4),
                                  b_win=bwin, c_lose=closs, mcnemar_p=round(p_sr, 6), wilcoxon_at_p=round(p_at, 6)))
    results["config"]["mcnemar_comparisons"] = comps
    results["total_wall_s"] = round(time.time() - t0, 1)
    json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("LATENCY_PARETO_DONE wall_s=", results["total_wall_s"], flush=True)


if __name__ == "__main__":
    main()
