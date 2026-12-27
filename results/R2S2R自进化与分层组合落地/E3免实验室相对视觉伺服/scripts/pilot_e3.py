# -*- coding: utf-8 -*-
"""Pilot: G1 vs G2 at a few offsets over 8 seeds; checks timing and behaviour."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e3_core as core

sim = core.Sim()
t0 = time.time()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for off in (0.0, 0.02, 0.035, 0.05):
    for arch in ("G1", "G2"):
        succ = []
        lines = []
        for seed in range(N):
            r = core.run_trial(sim, arch, seed, off, 1.0)
            succ.append(r["success"])
            extra = ""
            if arch == "G2":
                extra = f"search={r.get('search_triggered')} nsp={len(r.get('search_points', []))} obs={len(r.get('pick_obs', []))} bobs={len(r.get('basket_obs', []))} aligned={r.get('pick_aligned')}"
            lines.append(f"  s{seed} succ={int(r['success'])} grasp_align={r['grasp_align_err_mm']:.1f}mm estY_err={r['est_yellow_err_mm']:.1f} "
                         f"drop_tgt_err={r['drop_target_err_mm']:.1f} land={r['drop_landing_err_mm']:.1f} rel={r['final_yellow_rel_basket_mm']} "
                         f"bdisp={r['basket_disp_mm']} grasped={r.get('grasped')} wall={r['wall_time_s']}s {extra}")
        print(f"[off={off:.3f} {arch}] success {sum(succ)}/{len(succ)}", flush=True)
        for l in lines:
            print(l, flush=True)
print("total wall %.1fs" % (time.time() - t0))
sim.close()
