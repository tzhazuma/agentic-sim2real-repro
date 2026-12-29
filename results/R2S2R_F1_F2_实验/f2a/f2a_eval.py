# -*- coding: utf-8 -*-
"""Unified evaluation of the three routes on the paired test seeds under offline / rt_1.0 protocols."""
import os, sys, time, json, argparse
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
from f2a_common import (EnvRunner, TeacherPolicy, run_episode, get_test_seeds, summarize_episodes,
                        load_f_gate, WORK, F_GATE, AT_FORMULA, T_MAX, DT_CTRL, MAX_STEPS, H_CHUNK)


class Pi0Policy:
    name = "route1_alt_pi0_mlp"

    def __init__(self, ckpt="/home/fourdvlab/tzh_f2a/ckpts/formal_s0_r1.pt"):
        from nets import load_actor, actor_to_numpy, numpy_actor_det
        self._det = numpy_actor_det
        self.w = actor_to_numpy(load_actor(ckpt)[0])

    def reset(self):
        pass

    def query(self, o, runner):
        return [self._det(self.w, np.asarray(o, dtype=np.float32)[None])[0]]


def build_policy(route):
    if route == "route1":
        return TeacherPolicy()
    if route == "route1_pi0":
        return Pi0Policy()
    if route == "route2_sft":
        from f2a_vlm_policy import VLMPolicy
        return VLMPolicy(adapter=os.path.join(WORK, "vlm_sft"))
    if route == "route2_rft":
        from f2a_vlm_policy import VLMPolicy
        return VLMPolicy(adapter=os.path.join(WORK, "vlm_rft"))
    if route == "route3":
        from f2a_vqgpt import Route3Policy
        return Route3Policy(os.path.join(WORK, "vqgpt_ckpt.pt"))
    raise ValueError(route)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True)
    ap.add_argument("--protocols", default="offline,rt_1.0")
    ap.add_argument("--n_seeds", type=int, default=32)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    f_gate = load_f_gate(F_GATE)
    protos = args.protocols.split(",")
    seeds = get_test_seeds()[:args.n_seeds]
    runner = EnvRunner()
    t0 = time.time()
    policy = build_policy(args.route)
    print(f"[eval] route={args.route} n_seeds={len(seeds)} protocols={protos} f_gate={f_gate} policy={type(policy).__name__}", flush=True)
    result = {"route": args.route, "policy_class": type(policy).__name__, "f_gate_N": f_gate,
              "at_formula": AT_FORMULA, "T_max_s": T_MAX, "dt_ctrl_s": DT_CTRL, "max_steps": MAX_STEPS,
              "h_chunk": 1 if args.route.startswith("route1") else H_CHUNK,
              "test_seed_names": [s[0] for s in seeds], "protocols": {}}
    for proto in protos:
        eps = []
        parse_fail_total = 0
        calls_total = 0
        tp0 = time.time()
        for i, (name, params) in enumerate(seeds):
            policy.reset()
            ep = run_episode(runner, policy, params, protocol=proto, f_gate=f_gate)
            ep["seed"] = name
            ep["params"] = [round(float(x), 4) for x in params]
            if hasattr(policy, "n_parse_fail"):
                parse_fail_total += policy.n_parse_fail
                calls_total += policy.n_calls
            eps.append(ep)
            if (i + 1) % 4 == 0 or i == 0:
                ss = summarize_episodes(eps)
                print(f"[eval] {args.route} {proto} {i+1}/{len(seeds)} sr={ss['sr']} at={ss['mean_at']} "
                      f"mean_infer_ms={ss['mean_infer_ms']} trig={ss['trigger_rate']} wall={time.time()-tp0:.0f}s", flush=True)
        summary = summarize_episodes(eps)
        if calls_total > 0:
            summary["vlm_parse_fail_rate"] = round(parse_fail_total / calls_total, 4)
            summary["vlm_n_calls"] = int(calls_total)
        summary["eval_wall_s"] = round(time.time() - tp0, 1)
        result["protocols"][proto] = {"summary": summary, "episodes": eps}
        print(f"[eval] DONE {args.route} {proto} summary={json.dumps(summary)}", flush=True)
    result["total_wall_s"] = round(time.time() - t0, 1)
    out = args.out or ("eval_" + args.route + ".json")
    outp = os.path.join(WORK, out)
    json.dump(result, open(outp, "w"), indent=2)
    print(f"[eval] saved {outp}", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
