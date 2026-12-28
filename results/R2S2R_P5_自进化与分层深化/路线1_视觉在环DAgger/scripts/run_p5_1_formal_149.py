# -*- coding: utf-8 -*-
"""Formal 5-seed vision-native BC training & full fixed-set evaluation (149 GPU2 for train, 24 CPU for sim)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
import sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from train_student_cal_149 import train_one, eval_weights, build_cal_sets
from test_v3_149 import ev

BASE = "/data/tangzh/visdagger_p5_1"


def main():
    t0 = time.time()
    cal_prev = json.load(open(BASE + "/data/student_calibration.json"))
    prev_cal_sr = {tag: {s: v["sr"] for s, v in d.items()} for tag, d in cal_prev["cal_summary"].items()}
    print("[start] existing cal:", prev_cal_sr.get("scratch_lr1e-3_ep25"), flush=True)

    # evaluate 2 extra scratch candidates on held-out calibration sets
    w_extra = {}
    extra_cfg = {}
    for tag, lr, ep, ema in [
        ("scratch_lr1e-3_ep35", 1e-3, 35, 0.99),
        ("scratch_lr1.5e-3_ep30", 1.5e-3, 30, 0.99),
    ]:
        wn, p, vmse = train_one(tag, None, lr, ep, 512, ema, 0)
        w_extra[tag] = wn
        extra_cfg[tag] = {"lr": lr, "epochs": ep, "ema": ema, "val_mse": vmse}
    cal_sets = build_cal_sets()
    cal_new = eval_weights(w_extra, cal_sets, workers=24)
    all_cal = {}
    for tag, d in prev_cal_sr.items():
        all_cal[tag] = d
    for tag, d in cal_new.items():
        all_cal[tag] = {s: v["sr"] for s, v in d.items()}
    json.dump(all_cal, open(BASE + "/data/all_cal_summary.json", "w"), indent=2)
    for tag, d in all_cal.items():
        if "C_hard" in d:
            print(f"[cal] {tag}: mid={d.get('C_mid')} hard={d['C_hard']} ood={d['C_ood']}", flush=True)

    # Pre-registered selection: maximize mean(C_hard, C_ood), tie-break C_mid
    scratch_keys = [k for k in all_cal if k.startswith("scratch_") and "C_hard" in all_cal[k]]
    best_key = max(scratch_keys, key=lambda k: ((all_cal[k]["C_hard"] + all_cal[k]["C_ood"]) / 2.0, all_cal[k].get("C_mid", 0)))
    cfg_map = {
        "scratch_lr1e-3_ep25": (1e-3, 25, 0.99),
        "scratch_lr1e-3_ep35": (1e-3, 35, 0.99),
        "scratch_lr1.5e-3_ep30": (1.5e-3, 30, 0.99),
    }
    # warm best also possible; restrict selection to scratch keys above
    lr_b, ep_b, ema_b = cfg_map[best_key]
    print(f"[select] best recipe = {best_key} lr={lr_b} ep={ep_b} ema={ema_b}", flush=True)

    out = {"cal_all": all_cal, "best_recipe": {"name": best_key, "lr": lr_b, "epochs": ep_b, "ema": ema_b},
           "full_clean_5seeds": {}, "disturbance_5seeds": {}, "bc_init_v3_clean": None, "bc_init_v3_disturbance": None}
    v3_base = json.load(open(BASE + "/data/v3_baseline_eval.json"))
    out["bc_init_v3_clean"] = v3_base["v3_clean"]

    # 5 seeds formal train
    ckpts = []
    for sd in range(5):
        tag = f"formal_s{sd}_r1"
        wn, p, vmse = train_one(tag, None, lr_b, ep_b, 512, ema_b, sd)
        ckpts.append((p, tag, vmse))

    # eval full clean sets
    for p, tag, vmse in ckpts:
        summ = ev(p, "v3", caps=(300, 500, 300), bias=(0, 0), glare=False, noise=0.0, workers=24)
        summ["val_mse"] = vmse
        out["full_clean_5seeds"][tag] = summ
        json.dump(out, open(BASE + "/data/p5_1_formal_results.json", "w"), indent=2)

    # disturbance condition paired on fixed caps (200,300,200)
    dcaps = (200, 300, 200)
    out["bc_init_v3_disturbance"] = ev(BASE + "/ckpts/bc.pt", "v3", caps=dcaps, bias=(0.02, -0.015), glare=True, noise=8.0, workers=24)
    for p, tag, vmse in ckpts:
        summ = ev(p, "v3", caps=dcaps, bias=(0.02, -0.015), glare=True, noise=8.0, workers=24)
        out["disturbance_5seeds"][tag] = summ
        json.dump(out, open(BASE + "/data/p5_1_formal_results.json", "w"), indent=2)

    out["total_wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(BASE + "/data/p5_1_formal_results.json", "w"), indent=2)
    print("FORMAL ALL DONE wall_s=", out["total_wall_s"], flush=True)


if __name__ == "__main__":
    main()
