import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco

sys.path.insert(0, r"D:\paper_v2_build")
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import run_symbolic_to_phys as S
import dsl_parser as P

_XS = np.linspace(-0.58, 0.58, 117)
_YS = np.linspace(-0.44, 0.44, 89)
_GL = None
_GR = None

def init_worker(gl, gr):
    global _GL, _GR
    _GL, _GR = gl, gr
    S.build_eval_xml()

def best_arm(xm, ym):
    ix = int(np.clip(round((xm - _XS[0]) / 0.01), 0, len(_XS) - 1))
    iy = int(np.clip(round((ym - _YS[0]) / 0.01), 0, len(_YS) - 1))
    rl, rr = float(_GL[iy, ix]), float(_GR[iy, ix])
    return ("L" if rl <= rr else "R")

def run_item(arg):
    idx, user, gt = arg
    init = S.extract_scene_init(user)
    sim = S.DualIKSim()
    sim.reset_scene(init, seed=idx)
    steps = P.parse_dsl(gt)["steps"]
    cur_obj = None
    cur_pick_arm = "L"
    for st in steps:
        if st[0] == "PICK":
            cur_obj = st[2]
            bp = sim.d.xpos[sim.bodies[cur_obj]]
            cur_pick_arm = best_arm(float(bp[0]), float(bp[1]))
            sim.pick_at(cur_pick_arm, float(bp[0]), float(bp[1]))
        elif st[0] == "HANDOFF":
            continue
        elif st[0] in ("PLACE_IN", "PLACE_AT"):
            if st[0] == "PLACE_IN":
                cx, cy = P.CONTAINER_POS_CM[st[2]]
                tx, ty = cx / 100.0, cy / 100.0
            else:
                tx_cm, ty_cm, _ = P.resolve_target_xy_cm(st[1], st[2], st[3], init)
                tx, ty = tx_cm / 100.0, ty_cm / 100.0
            best_place_arm = best_arm(tx, ty)
            if cur_pick_arm != best_place_arm:
                sim.place_drop(cur_pick_arm, 0.0, -0.06, drop_z=0.042, hover_z=0.20)
                sim.park_arm(cur_pick_arm)
                lpos = sim.d.xpos[sim.bodies[cur_obj]]
                sim.pick_at(best_place_arm, float(lpos[0]), float(lpos[1]))
            if st[0] == "PLACE_IN":
                cx, cy = P.CONTAINER_POS_CM[st[2]]
                slot = P.CONTAINER_ARM_DX_CM[st[2]][best_place_arm]
                sim.place_drop(best_place_arm, (cx + slot) / 100.0, cy / 100.0, drop_z=0.09, hover_z=0.22)
            else:
                sim.place_drop(best_place_arm, tx, ty, drop_z=0.038, hover_z=0.20)
            sim.park_arm(best_place_arm)
            cur_obj = None
    sim.settle(20)
    ok, _, _ = S.score_phys_goals(sim, gt, init)
    return idx, int(ok)

def compute_gt_item(arg):
    idx, user, gt = arg
    init = S.extract_scene_init(user)
    sim = S.DualIKSim()
    sim.reset_scene(init, seed=idx)
    S.execute_dsl(sim, gt, init)
    ok, _, _ = S.score_phys_goals(sim, gt, init)
    return idx, int(ok)

if __name__ == "__main__":
    S.build_eval_xml()
    sim = S.DualIKSim()
    gl = np.zeros((len(_YS), len(_XS)))
    gr = np.zeros((len(_YS), len(_XS)))
    for iy, y in enumerate(_YS):
        for ix, x in enumerate(_XS):
            for s, g in (("L", gl), ("R", gr)):
                q = sim._ik_goal(s, [x, y, 0.06], yaw_deg=0.0, w_rot=0.03, iters=40)
                scr = sim.scr
                qa = sim.qL if s == "L" else sim.qR
                scr.qpos[:] = sim.d.qpos
                scr.qpos[qa] = q
                mujoco.mj_kinematics(sim.m, scr); mujoco.mj_comPos(sim.m, scr)
                g[iy, ix] = float(np.linalg.norm(scr.site_xpos[sim.tcp[s]] - np.array([x, y, 0.06])))
    items = json.loads(Path(r"C:\Users\tzh03\piper_hier_bridge\rsi_results\rsi_sft0_results.json").read_text(encoding="utf-8"))["results"]["ExamA_CompNew"]["preds"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6, initializer=init_worker, initargs=(gl, gr)) as ex:
        rr = dict(ex.map(run_item, [(i, it["user"], it["gt"]) for i, it in enumerate(items)]))
    with ProcessPoolExecutor(max_workers=6) as ex:
        gt = dict(ex.map(compute_gt_item, [(i, it["user"], it["gt"]) for i, it in enumerate(items)]))

    pa_p = Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package\evidence\symbolic_to_phys_analysis.json")
    pa = json.loads(pa_p.read_text(encoding="utf-8"))
    reach = json.loads(Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package\evidence\gt_reachability.json").read_text(encoding="utf-8"))["items"]
    feas = {r["idx"] for r in reach if r["all_units_feasible"]}
    unr = {r["idx"] for r in reach if not r["all_units_feasible"]}
    res = {
        "n": 300,
        "gt_label_sr_pct": round(sum(gt.values()) / 3.0, 2),
        "gt_label_succ": sum(gt.values()),
        "gt_label_feas_pct": round(sum(gt[i] for i in feas) / len(feas) * 100, 2),
        "gt_label_unreach_pct": round(sum(gt[i] for i in unr) / len(unr) * 100, 2),
        "reroute_sr_pct": round(sum(rr.values()) / 3.0, 2),
        "reroute_succ": sum(rr.values()),
        "reroute_feas_pct": round(sum(rr[i] for i in feas) / len(feas) * 100, 2),
        "reroute_unreach_pct": round(sum(rr[i] for i in unr) / len(unr) * 100, 2),
        "wall_s": round(time.time() - t0, 1),
    }
    print("RESULTS:", res)
    (pa_p.parent / "reach_reroute_results.json").write_text(json.dumps({"summary": res}, indent=2), encoding="utf-8")
