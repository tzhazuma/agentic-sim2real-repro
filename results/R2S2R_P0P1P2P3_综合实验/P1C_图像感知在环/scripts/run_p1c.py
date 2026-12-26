# -*- coding: utf-8 -*-
"""P1C main experiment: perception-in-the-loop strategies A / B / C under
clean and disturbed rendering, paired random seeds, real MuJoCo rendering.

Run:  python scripts/run_p1c.py --n 25
"""
import sys, os, math, json, time, argparse, copy
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image
from ik_controller import DualPiperIK
import p1c_env as env
import perception_p1c as perc

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环"
DATA = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "figs")
os.makedirs(DATA, exist_ok=True); os.makedirs(FIG, exist_ok=True)

NOISE_STD = 8.0
PATCH_RANGE = (50, 84)
OFFSET_PX = 32.0
SEED_BASE = 1000
DIST_SEED_BASE = 5000
WRIST_SEED_BASE = 6000


class Runner:
    def __init__(self):
        self.xml = env.build_derived_xml()
        self.m = env.make_model(self.xml)
        self.d = mujoco.MjData(self.m)
        self.ik = DualPiperIK(self.m, self.d)
        self.rp = env.RendererPool(self.m)
        self.cam_pos, self.cam_quat, self.fov = perc.topcam_pose(self.m)
        self.cam_R = np.eye(3)

    def close(self):
        self.rp.close()

    def _estimate_from_topcam(self, det):
        out = {"det": {}}
        for kind, key, zt in (("yellow", "yellow", perc.YELLOW_TOP_Z), ("orange", "orange", perc.ORANGE_TOP_Z)):
            dd = det.get(key)
            if dd is None:
                out[kind] = perc.NOMINAL_BLOCK_XY[kind]
                out["det"][kind] = None
            else:
                pw = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov, dd["u"], dd["v"], zt)
                out[kind] = (float(pw[0]), float(pw[1]))
                out["det"][kind] = dict(u=dd["u"], v=dd["v"], area=dd["area"], mode=dd["mode"])
        bd = det.get("basket")
        if bd is None:
            out["basket"] = (0.0708, 0.0104)
            out["det"]["basket"] = None
        else:
            pw = perc.unproject_pixel(self.cam_pos, self.cam_R, self.fov, bd["bbox_u"], bd["bbox_v"],
                                      perc.BASKET_FLOOR_Z)
            out["basket"] = (float(pw[0]), float(pw[1]))
            out["det"]["basket"] = dict(u=bd["bbox_u"], v=bd["bbox_v"], area=bd["area"])
        return out

    def run_trial(self, group, condition, seed, snapshot=False):
        """group in {'A','B','C'}; condition in {'clean','disturbed'}."""
        t_wall0 = time.time()
        m, d, ik = self.m, self.d, self.ik
        jit_rng = np.random.default_rng(SEED_BASE + seed)
        env.reset_episode(m, d, ik, SEED_BASE + seed, rng=jit_rng)
        true_pos = {k: ik.body_pos(b).copy() for k, b in
                    (("yellow", "yellow_block"), ("orange", "orange_block"), ("basket", "white_basket"))}
        log = dict(group=group, condition=condition, seed=int(seed),
                   true_init=dict(yellow=[float(true_pos["yellow"][0]), float(true_pos["yellow"][1])],
                                  orange=[float(true_pos["orange"][0]), float(true_pos["orange"][1])],
                                  basket=[float(true_pos["basket"][0]), float(true_pos["basket"][1])]),
                   obs_count=0, topcam=None, wrist={}, misses=[])
        # ---------------- initial global perception
        if group in ("B", "C"):
            im0 = self.rp.render(d, "topcam")
            specs = []
            if condition == "disturbed":
                drng = np.random.default_rng(DIST_SEED_BASE + seed)
                specs = perc.topcam_patch_specs(drng, self.cam_pos, self.cam_R, self.fov,
                                                size_range=PATCH_RANGE, offset_px=OFFSET_PX)
                im0 = perc.apply_disturbance(im0, drng, noise_std=NOISE_STD, patch_specs=specs)
            det = perc.detect_topcam(im0, denoise=(condition == "disturbed"))
            est = self._estimate_from_topcam(det)
            log["obs_count"] += 1
            rec = dict(patches=[[round(float(a), 1) for a in sp] for sp in specs])
            for kind in ("yellow", "orange"):
                if det.get(kind) is None:
                    log["misses"].append(f"topcam_{kind}")
                    rec[kind] = None
                else:
                    rec[kind] = dict(det=est["det"][kind], world=list(est[kind]),
                                     err_mm=round(1000 * float(math.hypot(
                                         est[kind][0] - true_pos[kind][0], est[kind][1] - true_pos[kind][1])), 3))
            if det.get("basket") is None:
                log["misses"].append("topcam_basket")
                rec["basket"] = None
            else:
                rec["basket"] = dict(det=est["det"]["basket"], world=list(est["basket"]),
                                     err_mm=round(1000 * float(math.hypot(
                                         est["basket"][0] - true_pos["basket"][0],
                                         est["basket"][1] - true_pos["basket"][1])), 3))
            log["topcam"] = rec
            pick_est = {"yellow": tuple(est["yellow"]), "orange": tuple(est["orange"])}
            place_base = est["basket"]
        elif group == "A":
            pick_est = {"yellow": (float(true_pos["yellow"][0]), float(true_pos["yellow"][1])),
                        "orange": (float(true_pos["orange"][0]), float(true_pos["orange"][1]))}
            place_base = (float(true_pos["basket"][0]), float(true_pos["basket"][1]))
        else:
            raise ValueError(group)

        # ---------------- C hover re-observation callbacks
        wrist_counter = {"i": 0}

        def make_obs_cb(kind, side):
            """Hover re-observation.  Normally one wrist frame at the hover pose.
            If the detected block touches the image border (clipped -> biased
            bbox centre), the arm re-centres over the coarse detection and
            takes a second wrist frame (visual-servo refinement)."""
            def one_obs(cur_prior, prior_xy, it):
                idx = wrist_counter["i"]; wrist_counter["i"] += 1
                cname = f"{side}_wristcam"
                imw = self.rp.render(d, cname)
                spec = []
                if condition == "disturbed":
                    wrng = np.random.default_rng(WRIST_SEED_BASE + seed * 4 + idx)
                    spec = perc.random_patch_specs(wrng, n=2, size_range=PATCH_RANGE)
                    imw = perc.apply_disturbance(imw, wrng, noise_std=NOISE_STD, patch_specs=spec)
                cpos, cR, cfov = env.cam_pose(m, d, cname)
                res = perc.detect_wrist(imw, kind, cpos, cR, cfov, cur_prior, denoise=True,
                                        method="bbox", z_plane=perc.Z_TOP[kind])
                log["obs_count"] += 1
                rec = dict(iter=it, prior=[round(float(v), 4) for v in cur_prior], patches=spec,
                           found=bool(res["found"]))
                if res["found"]:
                    tx, ty = true_pos[kind][0], true_pos[kind][1]
                    x0, y0, x1, y1 = res["bbox"]
                    clipped = bool(x0 <= 1 or y0 <= 1 or x1 >= perc.W - 2 or y1 >= perc.H - 2)
                    rec.update(world=[round(float(v), 4) for v in res["world"]],
                               area=int(res["area"]), clipped=clipped, roi_expanded=bool(res.get("roi_expanded")),
                               err_prior_mm=round(1000 * float(math.hypot(cur_prior[0] - tx, cur_prior[1] - ty)), 3),
                               err_after_mm=round(1000 * float(math.hypot(res["world"][0] - tx, res["world"][1] - ty)), 3))
                else:
                    rec.update(world=None, clipped=False)
                return res, rec

            def cb(_side, prior_xy):
                cur_prior = (float(prior_xy[0]), float(prior_xy[1]))
                res, rec = one_obs(cur_prior, prior_xy, 0)
                recs = [rec]
                out_xy = res["world"] if res["found"] else None
                if res["found"] and rec["clipped"]:
                    # coarse estimate from clipped view: re-centre & observe again
                    ok, err = ik.move_to(side, [res["world"][0], res["world"][1], env.HOVER_Z],
                                         jaw_angle_deg=0.0, grip_open=1.0)
                    cur_prior = (float(res["world"][0]), float(res["world"][1]))
                    res2, rec2 = one_obs(cur_prior, prior_xy, 1)
                    rec2["recenter_ok"] = bool(ok); rec2["recenter_err"] = round(float(err), 4)
                    recs.append(rec2)
                    if res2["found"]:
                        out_xy = res2["world"]
                if out_xy is None:
                    log["misses"].append(f"wrist_{kind}")
                log["wrist"][kind] = recs
                return out_xy
            return cb

        # ---------------- execute both pick-place cycles (L yellow -> R orange)
        motion = {}
        for side, kind in (("L", "yellow"), ("R", "orange")):
            target_pick = pick_est[kind]
            place = (place_base[0] + env.DROP_OFFSET_XY[side][0], place_base[1] + env.DROP_OFFSET_XY[side][1])
            cb = make_obs_cb(kind, side) if group == "C" else None
            info = env.execute_pick_place(ik, side, target_pick, place, observe_cb=cb)
            motion[kind] = info
        ik.settle(20)
        d.time = float(d.time)
        log["motion"] = motion
        log["obs_count"] = int(log["obs_count"])

        # ---------------- evaluate with ground truth (evaluation only)
        final = {k: ik.body_pos(b).copy() for k, b in
                 (("yellow", "yellow_block"), ("orange", "orange_block"), ("basket", "white_basket"))}
        yin = env.in_basket(final["yellow"], final["basket"])
        oin = env.in_basket(final["orange"], final["basket"])
        log["final"] = {k: [round(float(v), 4) for v in p] for k, p in final.items()}
        log["success"] = dict(yellow=bool(yin), orange=bool(oin), both=bool(yin and oin),
                              n_in=int(yin) + int(oin))
        log["basket_disp_mm"] = round(1000 * float(np.hypot(final["basket"][0] - true_pos["basket"][0],
                                                            final["basket"][1] - true_pos["basket"][1])), 2)
        log["sim_time_s"] = round(float(d.time), 2)
        log["wall_time_s"] = round(time.time() - t_wall0, 2)
        log["snapshots"] = {}
        if snapshot:
            for cam in ("topcam", "persp"):
                im = self.rp.render(d, cam)
                fn = os.path.join(FIG, f"final_{group}_{condition}_seed{seed}_{cam}.png")
                Image.fromarray(im).save(fn)
                log["snapshots"][cam] = fn
        return log


def summarize(logs):
    def rate(vals):
        return round(float(np.mean(vals)), 3) if vals else None
    out = dict(n=len(logs),
               both_success_rate=rate([l["success"]["both"] for l in logs]),
               mean_blocks_in=round(float(np.mean([l["success"]["n_in"] for l in logs])), 3),
               yellow_rate=rate([l["success"]["yellow"] for l in logs]),
               orange_rate=rate([l["success"]["orange"] for l in logs]),
               mean_obs=round(float(np.mean([l["obs_count"] for l in logs])), 3),
               mean_sim_time_s=round(float(np.mean([l["sim_time_s"] for l in logs])), 2),
               mean_wall_time_s=round(float(np.mean([l["wall_time_s"] for l in logs])), 2),
               n_trials_with_any_miss=int(sum(1 for l in logs if l["misses"])),
               mean_basket_disp_mm=round(float(np.mean([l["basket_disp_mm"] for l in logs])), 2))
    # perception error summary from logs
    for tag, cond in (("clean", None), ("disturbed", None)):
        pass
    per = {}
    for l in logs:
        key = l["condition"]
        tc = l.get("topcam")
        if tc:
            for kind in ("yellow", "orange", "basket"):
                if tc.get(kind) is not None:
                    per.setdefault(f"topcam_{key}_{kind}", []).append(tc[kind]["err_mm"])
        for kind, wr in l.get("wrist", {}).items():
            for j, r in enumerate(wr if isinstance(wr, list) else [wr]):
                if r.get("found"):
                    per.setdefault(f"wrist_{key}_{kind}_obs{j}_prior", []).append(r["err_prior_mm"])
                    per.setdefault(f"wrist_{key}_{kind}_obs{j}_after", []).append(r["err_after_mm"])
    ps = {}
    for k, vals in per.items():
        a = np.asarray(vals, float)
        ps[k] = dict(n=int(a.size), mean=round(float(a.mean()), 3), median=round(float(np.median(a)), 3),
                     p95=round(float(np.percentile(a, 95)), 3), max=round(float(a.max()), 3))
    out["perception_err_mm_in_trials"] = ps
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--groups", type=str, default="A,B,C")
    ap.add_argument("--conds", type=str, default="clean,disturbed")
    ap.add_argument("--patch-min", type=float, default=50.0)
    ap.add_argument("--patch-max", type=float, default=84.0)
    ap.add_argument("--offset", type=float, default=32.0)
    ap.add_argument("--noise", type=float, default=8.0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    global NOISE_STD, PATCH_RANGE, OFFSET_PX
    NOISE_STD = args.noise; PATCH_RANGE = (args.patch_min, args.patch_max); OFFSET_PX = args.offset
    N = 4 if args.smoke else args.n
    groups = args.groups.split(",")
    conditions = args.conds.split(",")
    runner = Runner()
    all_logs = []
    t0 = time.time()
    for cond in conditions:
        for grp in groups:
            if grp == "A" and cond == "disturbed" and any(l["group"] == "A" and l["condition"] == "clean" for l in all_logs):
                # God-view is perception-free; copy clean A results (identical by construction)
                base = [l for l in all_logs if l["condition"] == "clean" and l["group"] == "A"]
                logs = []
                for l in base:
                    c = copy.deepcopy(l); c["condition"] = "disturbed"; c["note"] = "identical to clean A (no perception)"
                    logs.append(c)
                all_logs += logs
                s = summarize(logs)
                print(f"[{cond:9s} {grp}] n={s['n']} both={s['both_success_rate']} mean_in={s['mean_blocks_in']} "
                      f"y={s['yellow_rate']} o={s['orange_rate']} obs={s['mean_obs']} sim={s['mean_sim_time_s']}s", flush=True)
                continue
            logs = []
            for seed in range(N):
                l = runner.run_trial(grp, cond, seed)
                logs.append(l)
                if args.smoke:
                    print("  trial", l["group"], l["condition"], l["seed"], l["success"], "sim", l["sim_time_s"],
                          "wall", l["wall_time_s"], "miss", l["misses"],
                          "tc_err", {k: (v["err_mm"] if v else None) for k, v in (l.get("topcam") or {}).items() if k in ("yellow", "orange")},
                          "wr", {k: [(v.get("err_prior_mm"), v.get("err_after_mm")) for v in (vv if isinstance(vv, list) else [vv])] for k, vv in l.get("wrist", {}).items()}, flush=True)
            all_logs += logs
            s = summarize(logs)
            print(f"[{cond:9s} {grp}] n={s['n']} both={s['both_success_rate']} mean_in={s['mean_blocks_in']} "
                  f"y={s['yellow_rate']} o={s['orange_rate']} obs={s['mean_obs']} sim={s['mean_sim_time_s']}s", flush=True)
    runner.close()
    # summaries
    summary = {}
    for cond in conditions:
        for grp in groups:
            logs = [l for l in all_logs if l["condition"] == cond and l["group"] == grp]
            summary[f"{cond}/{grp}"] = summarize(logs)
    out = dict(config=dict(n_seeds=N, groups=groups, conditions=conditions,
                           noise_std=NOISE_STD, patch_size_px=list(PATCH_RANGE), patch_offset_px=OFFSET_PX,
                           jitter_m=env.JITTER_M, hover_z=env.HOVER_Z, grasp_z=env.GRASP_Z,
                           lift_z=env.LIFT_Z, drop_z=env.DROP_Z,
                           seed_base=SEED_BASE, dist_seed_base=DIST_SEED_BASE, wrist_seed_base=WRIST_SEED_BASE),
               summary=summary, trials=all_logs, total_wall_time_s=round(time.time() - t0, 1))
    fn = os.path.join(DATA, args.out if args.out else ("p1c_trials_smoke.json" if args.smoke else "p1c_trials.json"))
    json.dump(out, open(fn, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", fn, "wall", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
