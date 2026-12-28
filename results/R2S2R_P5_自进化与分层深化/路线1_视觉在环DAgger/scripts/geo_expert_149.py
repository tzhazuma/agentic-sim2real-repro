# -*- coding: utf-8 -*-
"""Vision-only geometric teacher for P5-1 (runs on 149 Linux with EGL rendering)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, time, math, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

XML = os.environ.get("VJ_XML", "/data/tangzh/visdagger_p5_1/assets/07_scene.xml")


def bounds_at(s):
    D0 = {"bx": (-0.25, -0.13), "by": (-0.07, 0.09), "yaw": (-20.0, 20.0), "tx": (0.03, 0.09), "ty": (-0.03, 0.04)}
    D1 = {"bx": (-0.34, -0.085), "by": (-0.17, 0.17), "yaw": (-40.0, 40.0), "tx": (-0.005, 0.13), "ty": (-0.075, 0.075)}
    out = {}
    for k in D0:
        out[k] = (D0[k][0] + (D1[k][0] - D0[k][0]) * s, D0[k][1] + (D1[k][1] - D0[k][1]) * s)
    return out


D_OOD = {"bx": (-0.37, -0.06), "by": (-0.20, 0.20), "yaw": (-45.0, 45.0), "tx": (-0.02, 0.15), "ty": (-0.09, 0.09)}


def sample_from_bounds(rng, bounds):
    bx = rng.uniform(*bounds["bx"]); by = rng.uniform(*bounds["by"])
    yaw = rng.uniform(*bounds["yaw"]); ty = rng.uniform(*bounds["ty"])
    lo = max(bounds["tx"][0], bx + 0.205); hi = max(bounds["tx"][1], lo + 1e-6)
    tx = rng.uniform(lo, hi)
    return [float(bx), float(by), float(yaw), float(tx), float(ty)]


def build_sets():
    out = {}
    for name, seed, n, b in [("E_mid", 50001, 300, bounds_at(0.5)), ("E_hard", 50002, 500, bounds_at(1.0)), ("E_ood", 50003, 300, D_OOD)]:
        r = np.random.default_rng(seed)
        out[name] = [sample_from_bounds(r, b) for _ in range(n)]
    return out


class GeoExpert:
    """Reads ONLY observation vector o (and p_ref controller state) -- never GT body positions."""

    def __init__(self, grasp_z=0.044, drop_z=0.125):
        self.phase = 0
        self.dwell = 0
        self.phase4_n = 0
        self.grasp_z = grasp_z
        self.drop_z = drop_z
        self.n_regrasp = 0

    def reset(self):
        self.phase = 0; self.dwell = 0; self.phase4_n = 0

    def act(self, o, p_ref):
        o = np.asarray(o, dtype=np.float64)
        tcp_z = float(o[14])
        b_rel = o[16:19]
        bas_rel = o[19:21]
        jaw_open = float(o[15])
        grip_cmd = float(o[25])
        bxy = math.hypot(float(b_rel[0]), float(b_rel[1]))
        basxy = math.hypot(float(bas_rel[0]), float(bas_rel[1]))
        cur_xy = np.array([tcp_x for tcp_x in (o[12], o[13])])

        if self.phase == 0:
            # approach block XY; descend only when aligned
            aligned = bxy < 0.012
            tz = self.grasp_z if aligned else 0.135
            target_xy = np.array([o[12] + b_rel[0], o[13] + b_rel[1]])
            # damp lateral move so wrist estimate stays stable while descending
            goal = np.array([target_xy[0], target_xy[1], tz])
            a_xyz = np.clip((goal - p_ref) / 0.015, -1.0, 1.0)
            a = np.array([a_xyz[0], a_xyz[1], a_xyz[2], 1.0, 0.0, 0.0])
            if aligned and tcp_z < self.grasp_z + 0.012:
                self.phase = 1; self.dwell = 0
            return a

        if self.phase == 1:
            self.dwell += 1
            # fine center during close
            bx_rel = float(b_rel[0]) if bxy > 0.003 else 0.0
            by_rel = float(b_rel[1]) if bxy > 0.003 else 0.0
            goal = np.array([o[12] + (bx_rel * 0.5), o[13] + (by_rel * 0.5), self.grasp_z])
            a_xyz = np.clip((goal - p_ref) / 0.015, -1.0, 1.0)
            a = np.array([a_xyz[0], a_xyz[1], a_xyz[2], -1.0, 0.0, 0.0])
            if self.dwell >= 12:
                if jaw_open > 0.17:
                    self.phase = 2
                else:
                    # empty grasp: reopen and re-observe
                    self.phase = 0
                    self.n_regrasp += 1
            return a

        if self.phase == 2:
            # vertical lift keeping relative offset
            goal = np.array([o[12] + float(b_rel[0]) * 0.2, o[13] + float(b_rel[1]) * 0.2, 0.20])
            a_xyz = np.clip((goal - p_ref) / 0.015, -1.0, 1.0)
            a = np.array([a_xyz[0], a_xyz[1], a_xyz[2], -1.0, 0.0, 0.0])
            if jaw_open < 0.12 and grip_cmd < 0.3 and tcp_z > 0.10:
                # dropped during lift
                self.phase = 0; self.n_regrasp += 1
            elif tcp_z > 0.165:
                self.phase = 3
            return a

        if self.phase == 3:
            if basxy > 0.022:
                tz = 0.20
            else:
                tz = self.drop_z
            goal = np.array([o[12] + bas_rel[0], o[13] + bas_rel[1], tz])
            a_xyz = np.clip((goal - p_ref) / 0.015, -1.0, 1.0)
            a = np.array([a_xyz[0], a_xyz[1], a_xyz[2], -1.0, 0.0, 0.0])
            if basxy < 0.035 and tcp_z < self.drop_z + 0.02:
                self.phase = 4; self.phase4_n = 0
            return a

        # phase 4: release and retract upward
        self.phase4_n += 1
        goal = np.array([o[12], o[13], 0.22])
        a_xyz = np.clip((goal - p_ref) / 0.015, -1.0, 1.0)
        return np.array([a_xyz[0], a_xyz[1], a_xyz[2], 1.0, 0.0, 0.0])


_RUNNER = None
_W = None


def _get_runner():
    global _RUNNER
    if _RUNNER is None:
        from vision_policy_runner import VisionPolicyRunner
        _RUNNER = VisionPolicyRunner(XML)
    return _RUNNER


def run_episode(task):
    params, policy_mode, ckpt_path = task
    runner = _get_runner()
    runner.global_bias = np.zeros(2)
    runner.topcam_glare = False
    runner.topcam_noise = 0.0
    runner.env.perception_mode = "custom"
    o = runner.reset(params)
    ex = GeoExpert()
    ex.reset()
    obs_list, act_list = [], []
    wn = None
    if policy_mode == "policy":
        if getattr(run_episode, "_ckpt", None) != ckpt_path:
            from nets import load_actor, actor_to_numpy
            run_episode._w = actor_to_numpy(load_actor(ckpt_path)[0])
            run_episode._ckpt = ckpt_path
        wn = run_episode._w
        from nets import numpy_actor_det
    steps = 0
    done = False; info = {"success": False}
    for t in range(150):
        p_ref = runner.env.p_ref.copy()
        a_ex = ex.act(o, p_ref)
        if policy_mode == "expert":
            a = a_ex
        elif policy_mode == "expert_with_label":
            a = a_ex
        else:
            a = numpy_actor_det(wn, o[None])[0]
            a_ex_label = a_ex  # label from shadow geo expert? (phase desync risk) -- only used when policy_mode expert
        if policy_mode != "expert":
            # DAgger label from teacher: do NOT advance teacher phase with student actions -> phase desync!
            # Instead for policy rollout collection caller uses teacher rollout trajectories only.
            pass
        obs_list.append(np.asarray(o, dtype=np.float32).copy())
        act_list.append(np.asarray(a, dtype=np.float32).copy())
        o, r, done, info = runner.step(a)
        steps = t + 1
        if done:
            break
    return {
        "success": bool(info["success"]), "steps": steps, "regrasps": ex.n_regrasp,
        "params": params,
        "obs": np.stack(obs_list) if obs_list else np.zeros((0, 27), np.float32),
        "act": np.stack(act_list) if act_list else np.zeros((0, 6), np.float32),
    }


if __name__ == "__main__":
    sets = build_sets()
    jobs = []
    for name, n in (("E_mid", 120), ("E_hard", 150), ("E_ood", 100)):
        for i, p in enumerate(sets[name][:n]):
            jobs.append((p, "expert", None))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=24) as ex:
        res = list(ex.map(run_episode, jobs, chunksize=4))
    idx = 0
    summary = {}
    for name, n in (("E_mid", 120), ("E_hard", 150), ("E_ood", 100)):
        sub = res[idx:idx + n]; idx += n
        ok = sum(r["success"] for r in sub)
        summary[name] = {"n": n, "ok": ok, "sr": ok / n, "avg_steps": float(np.mean([r["steps"] for r in sub]))}
        print(f"GeoExpert {name}: {ok}/{n} ({100*ok/n:.1f}%) avg_steps={summary[name]['avg_steps']:.1f}", flush=True)
    print("wall_s:", round(time.time() - t0, 2), flush=True)
    # save teacher demo pool on wide mixture for training
    rng = np.random.default_rng(202601)
    pool_jobs = []
    # mixture: 40% D(1.0), 30% D(0.5), 15% D(0.75), 15% D_OOD-ish interpolation (avoid pure OOD overfit, include wider training box)
    for k in range(1400):
        u = k % 10
        if u < 4:
            b = bounds_at(1.0)
        elif u < 7:
            b = bounds_at(0.5)
        elif u < 9:
            b = bounds_at(0.75)
        else:
            b = bounds_at(0.0)
        pool_jobs.append((sample_from_bounds(rng, b), "expert", None))
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=24) as ex:
        pres = list(ex.map(run_episode, pool_jobs, chunksize=4))
    succ = [r for r in pres if r["success"]]
    obs = np.concatenate([r["obs"] for r in succ], axis=0)
    act = np.concatenate([r["act"] for r in succ], axis=0)
    lens = np.array([len(r["obs"]) for r in succ], dtype=np.int64)
    np.savez_compressed(os.path.join(HERE, "..", "data", "vision_teacher_demos.npz"),
                        obs=obs, act=act, lens=lens)
    out = {"expert_eval": summary, "pool_n_traj_attempted": len(pres), "pool_n_traj_kept": len(succ),
           "pool_n_transitions": int(len(obs)), "pool_collection_wall_s": round(time.time() - t1, 2),
           "eval_wall_s": round(t0 and (t1 - t0), 2)}
    json.dump(out, open(os.path.join(HERE, "..", "data", "geo_expert_eval.json"), "w"), indent=2)
    print("POOL SUMMARY:", json.dumps(out), flush=True)
