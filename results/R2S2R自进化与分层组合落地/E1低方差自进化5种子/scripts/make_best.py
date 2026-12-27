# -*- coding: utf-8 -*-
"""Select best final E / U checkpoints (highest mean success over E_mid/E_hard/E_ood, round 3)
and save copies ckpt/best_E.pt, ckpt/best_U.pt with meta; also write a budget table JSON."""
import os, sys, json, shutil
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
BASE = os.environ.get("R2S2R_BASE", os.path.normpath(os.path.join(_HERE, "..")))
sys.path.insert(0, os.path.join(BASE, "scripts"))
import torch
from nets import load_actor, save_ckpt
import evo_train as E


def main():
    path = os.path.join(BASE, "logs", "dagger_evo_results.json")
    with open(path, encoding="utf-8") as f:
        R = json.load(f)
    seeds = R["config"]["protocol"]["seeds"]
    rounds = R["config"]["protocol"]["rounds"]
    keys = ["E_mid", "E_hard", "E_ood"]
    best = {}
    for grp in ("E", "U"):
        rows = []
        for s in seeds:
            ev = R["seeds"][str(s)][grp]["rounds"][str(rounds)]["eval"]
            sr = {k: ev[k]["success_rate"] for k in keys}
            rows.append((float(np.mean(list(sr.values()))), s, sr))
        rows.sort(key=lambda x: -x[0])
        m, s_best, sr = rows[0]
        a, meta, _ = load_actor(os.path.join(BASE, "ckpt", f"seed{s_best}_{grp}_r{rounds}.pt"), map_location="cpu")
        out = os.path.join(BASE, "ckpt", f"best_{grp}.pt")
        save_ckpt(out, a, meta={"selected": f"seed{s_best}_{grp}_r{rounds}", "seed": s_best, "group": grp, "round": rounds,
                                "selection": "highest mean success over E_mid/E_hard/E_ood at round 3",
                                "eval": sr, "all_seed_scores": [{"seed": x[1], "mean": round(x[0], 4), **x[2]} for x in rows]})
        best[grp] = {"seed": s_best, "mean": round(m, 4), "eval": sr, "path": f"ckpt/best_{grp}.pt"}
        print("best", grp, best[grp])
    # budget table
    budget = []
    for s in seeds:
        for grp in ("U", "E"):
            for r in range(1, rounds + 1):
                rec = R["seeds"][str(s)][grp]["rounds"][str(r)]
                b = dict(rec["budget"])
                b.update({"seed": s, "group": grp, "round": r,
                          "n_expert_attempted": rec["data_collection"]["n_expert_attempted"],
                          "expert_success_rate": rec["data_collection"]["expert_success_rate"],
                          "n_transitions_submitted_to_pool_cum": b["n_pool_transitions"],
                          "epochs": R["config"]["protocol"]["finetune_epochs"],
                          "lr": R["config"]["protocol"]["lr"],
                          "ema_decay": R["config"]["protocol"]["ema_decay"],
                          "batch": R["config"]["protocol"]["batch"],
                          "optimizer_steps": rec["train"]["optimizer_steps"],
                          "batch_policy_sr": rec["data_collection"]["policy_success_on_sampled_batch"]})
                budget.append(b)
    R["budget_table"] = budget
    R["best_checkpoints"] = best
    E.save_json(path, R)
    with open(os.path.join(BASE, "logs", "budget_table.json"), "w") as f:
        json.dump(budget, f, indent=1)
    print("budget rows", len(budget))


if __name__ == "__main__":
    main()
