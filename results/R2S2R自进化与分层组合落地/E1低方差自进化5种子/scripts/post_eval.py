# -*- coding: utf-8 -*-
"""Post-hoc: evaluate fixed pi0 on the difficulty ladder D(s), store into results JSON."""
import os, sys, json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
BASE = os.environ.get("R2S2R_BASE", os.path.normpath(os.path.join(_HERE, "..")))
sys.path.insert(0, os.path.join(BASE, "scripts"))
import torch
from nets import load_actor, actor_to_numpy
import evo_train as E


def main():
    path = os.path.join(BASE, "logs", "dagger_evo_results.json")
    with open(path, encoding="utf-8") as f:
        R = json.load(f)
    sets = E.get_fixed_sets()
    keys = ["diff_%.2f" % s for s in E.DIFF_LEVELS]
    pi0, _, _ = load_actor(os.path.join(BASE, "ckpt", "init_pi0.pt"))
    ev = E.eval_sets(actor_to_numpy(pi0), sets, keys, nw=20)
    R["meta"]["pi0_diff_curve"] = {k: {"n": ev[k]["n"], "success_rate": ev[k]["success_rate"], "n_fail": ev[k]["n_fail"]} for k in keys}
    # also expert ceiling on the ladder
    exp = {}
    for k in keys:
        succ = E.collect_expert_success_params(sets[k], nw=20)
        exp[k] = {"n": len(succ), "success_rate": float(np.mean(succ))}
    R["meta"]["expert_diff_curve"] = exp
    E.save_json(path, R)
    print("pi0 diff ladder:", {k: round(R["meta"]["pi0_diff_curve"][k]["success_rate"], 4) for k in keys})
    print("expert diff ladder:", {k: round(exp[k]["success_rate"], 4) for k in keys})


if __name__ == "__main__":
    main()
