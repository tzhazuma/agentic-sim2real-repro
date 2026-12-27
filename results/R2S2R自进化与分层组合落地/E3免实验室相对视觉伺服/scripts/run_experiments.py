# -*- coding: utf-8 -*-
"""E3 formal experiments A (global translation calibration error) and B (global scale error).
Real MuJoCo physics + rendering, single process, paired seeds 0..N-1, G1 vs G2.
Run:  python scripts/run_experiments.py [--n 25]
"""
import sys, os, math, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e3_core as core

OFFSETS_A = [0.0, 0.01, 0.02, 0.025, 0.03, 0.035, 0.05]
OFFSETS_A_SPEC = {0.0, 0.01, 0.02, 0.035, 0.05}      # spec grid; 0.025/0.03 = fine scan for 50% point
SCALES_B = [1.0, 1.05, 1.10, 1.15]


def summarise(logs):
    def stats(vals):
        if not vals:
            return None
        a = np.asarray(vals, float)
        return dict(n=int(a.size), mean=round(float(a.mean()), 2), median=round(float(np.median(a)), 2),
                    std=round(float(a.std()), 2), p95=round(float(np.percentile(a, 95)), 2),
                    min=round(float(a.min()), 2), max=round(float(a.max()), 2))
    out = dict(n=len(logs), success_rate=round(float(np.mean([l["success"] for l in logs])), 3),
               n_success=int(sum(l["success"] for l in logs)),
               grasp_align_mm=stats([l["grasp_align_err_mm"] for l in logs]),
               grasp_success_rate=round(float(np.mean([l["grasped"] for l in logs])), 3),
               drop_target_err_mm=stats([l["drop_target_err_mm"] for l in logs]),
               drop_landing_err_mm=stats([l["drop_landing_err_mm"] for l in logs]),
               est_yellow_err_mm=stats([l["est_yellow_err_mm"] for l in logs]),
               est_basket_err_mm=stats([l["est_basket_err_mm"] for l in logs]),
               topcam_nom_err_yellow_mm=stats([l["topcam_nom_err_mm"]["yellow"] for l in logs]),
               topcam_nom_err_basket_mm=stats([l["topcam_nom_err_mm"]["basket"] for l in logs]),
               basket_disp_mm=stats([l["basket_disp_mm"] for l in logs]),
               wall_time_s_mean=round(float(np.mean([l["wall_time_s"] for l in logs])), 2),
               sim_time_s_mean=round(float(np.mean([l["sim_time_s"] for l in logs])), 2))
    if logs and "search_triggered" in logs[0]:
        out["search_triggered_rate"] = round(float(np.mean([l["search_triggered"] for l in logs])), 3)
        out["search_points_mean"] = round(float(np.mean([len(l["search_points"]) for l in logs])), 2)
        out["pick_obs_mean"] = round(float(np.mean([len(l["pick_obs"]) for l in logs])), 2)
        out["pick_aligned_rate"] = round(float(np.mean([l["pick_aligned"] for l in logs])), 3)
        out["basket_obs_mean"] = round(float(np.mean([len(l["basket_obs"]) for l in logs])), 2)
        # basket centre estimation error of the wrist fit (last obs) vs ground truth
        be = []
        for l in logs:
            if l["basket_obs"]:
                c = l["basket_obs"][-1]["center"]
                be.append(1000 * math.hypot(c[0] - l["true_basket"][0], c[1] - l["true_basket"][1]))
        out["wrist_basket_center_err_mm"] = stats(be)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--out", type=str, default="e3_trials.json")
    args = ap.parse_args()
    N = args.n
    sim = core.Sim()
    t0 = time.time()
    all_logs = []
    summary = {"A": {}, "B": {}}
    out_path = os.path.join(core.DATA, args.out)

    def save():
        json.dump(dict(config=dict(n_seeds=N, offsets_A=OFFSETS_A, offsets_A_spec=sorted(OFFSETS_A_SPEC),
                                   scales_B=SCALES_B, scale_offset_m=0.0,
                                   seed_jit=core.SEED_JIT, seed_dir=core.SEED_DIR, jitter_m=core.JITTER_M,
                                   hover_z=core.HOVER_Z, approach_z_g1=core.APPROACH_Z_G1, grasp_z=core.GRASP_Z,
                                   lift_z=core.LIFT_Z, carry_z=core.CARRY_Z, drop_z=core.DROP_Z,
                                   drop_offset_xy=core.DROP_OFFSET, servo_gain=core.SERVO_GAIN,
                                   servo_tol_m=core.SERVO_TOL, servo_max_obs=core.SERVO_MAX_OBS,
                                   rel_meas_bias_tcp_mm=(1000 * core.REL_MEAS_BIAS_TCP).tolist(),
                                   search_candidates=core.search_candidates(),
                                   block_half=core.BLOCK_HALF.tolist(), basket_half_in=core.BASKET_HALF_IN),
                       summary=summary, trials=all_logs,
                       wall_time_s=round(time.time() - t0, 1)),
                  open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def run_block(tag, offset_m, scale_ratio):
        for arch in ("G1", "G2"):
            logs = []
            for seed in range(N):
                logs.append(core.run_trial(sim, arch, seed, offset_m, scale_ratio))
            all_logs.extend(logs)
            s = summarise(logs)
            summary["A" if tag.startswith("A") else "B"].setdefault(f"{tag}_{arch}", s)
            print(f"[{tag} {arch}] n={N} success={s['n_success']}/{N} ({s['success_rate']:.2f}) "
                  f"grasp_align={s['grasp_align_mm']['mean']:.1f}mm grasp_ok={s['grasp_success_rate']:.2f} "
                  f"drop_tgt={s['drop_target_err_mm']['mean']:.1f}mm land={s['drop_landing_err_mm']['mean']:.1f}mm "
                  f"wall={s['wall_time_s_mean']:.2f}s"
                  + (f" search={s['search_triggered_rate']:.2f} obs={s['pick_obs_mean']:.2f} bobs={s['basket_obs_mean']:.2f} "
                     f"basketfit={s['wrist_basket_center_err_mm']['mean']:.1f}mm" if arch == "G2" else ""), flush=True)
            save()

    for off in OFFSETS_A:
        run_block(f"A_off{off:.3f}", off, 1.0)
    for sc in SCALES_B:
        run_block(f"B_scale{sc:.2f}", 0.0, sc)
    save()
    sim.close()
    print("saved", out_path, "wall", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
