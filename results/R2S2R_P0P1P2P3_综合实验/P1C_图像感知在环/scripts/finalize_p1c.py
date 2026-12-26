# -*- coding: utf-8 -*-
"""Finalize P1C: diagnostics, final-state snapshots, charts and p1c_results.json."""
import sys, os, math, json, time
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
_FONT = None
for _fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"):
    if os.path.exists(_fp):
        font_manager.fontManager.addfont(_fp)
        _FONT = font_manager.FontProperties(fname=_fp).get_name()
        break
if _FONT:
    plt.rcParams["font.sans-serif"] = [_FONT, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from ik_controller import DualPiperIK
import p1c_env as env
import perception_p1c as perc
import run_p1c

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环"
DATA = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "figs")


def diagnostics():
    out = {}
    m = env.make_model(env.build_derived_xml()); d = mujoco.MjData(m); ik = DualPiperIK(m, d)
    rp = env.RendererPool(m)
    cam_pos, _, fov = perc.topcam_pose(m); cam_R = np.eye(3)
    # 1) original home pose: arms block blocks
    ik.init_home()
    im_home = rp.render(d, "topcam")
    Image.fromarray(im_home).save(os.path.join(FIG, "diag_home_topcam.png"))
    det_home = perc.detect_topcam(im_home)
    out["home_pose_topcam"] = {k: (None if det_home[k] is None else dict(area=det_home[k]["area"]))
                               for k in ("yellow", "orange", "basket")}
    # 2) reachability of z=0.20 directly above blocks
    reach = {}
    for side, bname in (("L", "yellow_block"), ("R", "orange_block")):
        ik.init_home()
        env.set_park(ik); mujoco.mj_forward(m, d)
        bp = ik.body_pos(bname).copy()
        ok, err = ik.move_to(side, [bp[0], bp[1], 0.20], jaw_angle_deg=0.0, grip_open=1.0)
        reach[side] = dict(target_z=0.20, ok=bool(ok), err_mm=round(float(err) * 1000, 1),
                           tcp=[round(float(v), 4) for v in d.site_xpos[ik.sid[side]]])
    out["hover_z020_reach"] = reach
    # 3) topcam at hover z=0.14 above yellow (arm occludes target)
    m2 = env.make_model(env.build_derived_xml()); d2 = mujoco.MjData(m2); ik2 = DualPiperIK(m2, d2)
    mujoco.mj_resetData(m2, d2); env.set_park(ik2); mujoco.mj_forward(m2, d2)
    yp = ik2.body_pos("yellow_block").copy()
    ok, err = ik2.move_to("L", [yp[0], yp[1], env.HOVER_Z], jaw_angle_deg=0.0, grip_open=1.0)
    rp2 = env.RendererPool(m2)
    im_hov = rp2.render(d2, "topcam")
    Image.fromarray(im_hov).save(os.path.join(FIG, "diag_hover_topcam_occluded.png"))
    det_hov = perc.detect_topcam(im_hov)
    res = None
    if det_hov["yellow"] is not None:
        pw = perc.unproject_pixel(cam_pos, cam_R, fov, det_hov["yellow"]["u"], det_hov["yellow"]["v"], perc.YELLOW_TOP_Z)
        res = dict(area=det_hov["yellow"]["area"], err_mm=round(1000 * float(np.hypot(pw[0] - yp[0], pw[1] - yp[1])), 1))
    out["hover_z014_topcam_yellow"] = dict(found=det_hov["yellow"] is not None, detail=res,
                                          hover_ok=bool(ok), hover_err_mm=round(float(err) * 1000, 1))
    # wrist camera same pose
    cpos, cR, cfov = env.cam_pose(m2, d2, "L_wristcam")
    imw = rp2.render(d2, "L_wristcam")
    resw = perc.detect_wrist(imw, "yellow", cpos, cR, cfov, (float(yp[0]), float(yp[1])), denoise=True)
    out["hover_z014_wristcam_yellow"] = dict(found=bool(resw["found"]), area=int(resw["area"]) if resw["found"] else 0,
                                             err_mm=round(1000 * float(np.hypot(resw["world"][0] - yp[0], resw["world"][1] - yp[1])), 3) if resw["found"] else None)
    rp.close(); rp2.close()
    return out


def snapshots():
    r = run_p1c.Runner()
    picks = [("C", "disturbed", 0), ("B", "disturbed", 6), ("B", "disturbed", 1), ("A", "clean", 0)]
    logs = []
    for grp, cond, seed in picks:
        l = r.run_trial(grp, cond, seed, snapshot=True)
        logs.append({k: l[k] for k in ("group", "condition", "seed", "success", "misses", "topcam", "wrist", "snapshots")})
        print("snapshot", grp, cond, seed, l["success"], l["snapshots"], flush=True)
    r.close()
    return logs


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def charts(trials_doc):
    S = trials_doc["summary"]
    groups = ["A", "B", "C"]
    labels = {"A": "A 上帝视角\n(真值)", "B": "B 单次 topcam\n开环感知", "C": "C topcam+悬停\n腕相机二次观测"}
    colors = {"clean": "#4C72B0", "disturbed": "#DD8452"}
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    x = np.arange(3); w = 0.36
    for j, cond in enumerate(["clean", "disturbed"]):
        vals = [S[f"{cond}/{g}"]["both_success_rate"] * 100 for g in groups]
        ns = [S[f"{cond}/{g}"]["n"] for g in groups]
        cis = [wilson(int(round(S[f"{cond}/{g}"]["both_success_rate"] * n)), n) for g, n in zip(groups, ns)]
        yerr = [[v - ci[0] * 100 for v, ci in zip(vals, cis)], [ci[1] * 100 - v for v, ci in zip(vals, cis)]]
        bars = ax.bar(x + (j - 0.5) * w, vals, w, yerr=yerr, capsize=4, label=("干净渲染" if cond == "clean" else "干扰（反光斑块+噪声）"),
                      color=colors[cond], edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([labels[g] for g in groups], fontsize=9)
    ax.set_ylim(0, 112); ax.set_ylabel("双块入篮成功率 (%)")
    ax.set_title("P1C 图像感知在环：双块入篮成功率（每格 n=30 配对随机种子，误差棒为 Wilson 95% CI）", fontsize=10)
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_success_rates.png")); plt.close(fig)

    # perception error chart (world mm)
    cal = json.load(open(os.path.join(DATA, "calib_perception.json"), encoding="utf-8"))["summary"]
    cats = [("topcam_clean_yellow", "topcam 干净\n黄块"), ("topcam_clean_orange", "topcam 干净\n橙块"),
            ("topcam_dist_yellow", "topcam 干扰\n黄块"), ("topcam_dist_orange", "topcam 干扰\n橙块"),
            ("wrist_clean_yellow", "腕相机 干净\n黄块"), ("wrist_clean_orange", "腕相机 干净\n橙块"),
            ("wrist_dist_yellow", "腕相机 干扰\n黄块"), ("wrist_dist_orange", "腕相机 干扰\n橙块")]
    means = [cal[k]["err_mm"]["mean"] for k, _ in cats]
    p95 = [cal[k]["err_mm"]["p95"] for k, _ in cats]
    fig, ax = plt.subplots(figsize=(9.4, 4.4), dpi=160)
    xx = np.arange(len(cats))
    ax.bar(xx - 0.18, means, 0.36, label="均值", color="#4C72B0")
    ax.bar(xx + 0.18, p95, 0.36, label="95 分位", color="#DD8452")
    for i, (m_, p_) in enumerate(zip(means, p95)):
        ax.text(i - 0.18, m_ + 0.3, f"{m_:.2f}", ha="center", fontsize=7.5)
        ax.text(i + 0.18, p_ + 0.3, f"{p_:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels([c[1] for c in cats], fontsize=8)
    ax.set_ylabel("检测中心世界坐标误差 (mm)"); ax.set_yscale("symlog", linthresh=1.0)
    ax.set_title("感知器实测误差：远距 topcam vs 悬停腕相机近距复观测（像素反投影到块顶面/篮底面）", fontsize=10)
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_perception_error.png")); plt.close(fig)


def main():
    trials_doc = json.load(open(os.path.join(DATA, "p1c_trials.json"), encoding="utf-8"))
    calib = json.load(open(os.path.join(DATA, "calib_perception.json"), encoding="utf-8"))
    selfcheck = json.load(open(os.path.join(DATA, "selfcheck_projection.json"), encoding="utf-8"))
    print("diagnostics...", flush=True)
    diag = diagnostics()
    json.dump(diag, open(os.path.join(DATA, "diagnostics.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(diag, indent=1, ensure_ascii=False))
    print("snapshots...", flush=True)
    snaps = snapshots()
    json.dump(snaps, open(os.path.join(DATA, "snapshots_runs.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    charts(trials_doc)

    # ---- consolidated results
    S = trials_doc["summary"]
    B = [l for l in trials_doc["trials"] if l["group"] == "B" and l["condition"] == "disturbed"]
    C = [l for l in trials_doc["trials"] if l["group"] == "C" and l["condition"] == "disturbed"]
    b_map = {l["seed"]: l for l in B}; c_map = {l["seed"]: l for l in C}
    n_b_fail_c_succ = sum(1 for s in b_map if (not b_map[s]["success"]["both"]) and c_map[s]["success"]["both"])
    n_b_succ_c_fail = sum(1 for s in b_map if b_map[s]["success"]["both"] and (not c_map[s]["success"]["both"]))
    nd = n_b_fail_c_succ + n_b_succ_c_fail
    p_exact = 2.0 * sum(math.comb(nd, j) for j in range(0, min(n_b_fail_c_succ, n_b_succ_c_fail) + 1)) / (2 ** nd) if nd > 0 else 1.0
    stats_test = dict(comparison="disturbed B vs C (paired, McNemar exact two-sided)",
                      b_fail_c_success=n_b_fail_c_succ, b_success_c_fail=n_b_succ_c_fail, discordant=nd,
                      p_value=round(p_exact, 4))
    # compact trials
    comp = []
    for l in trials_doc["trials"]:
        tc = l.get("topcam") or {}
        wr = {}
        for k, recs in (l.get("wrist") or {}).items():
            wr[k] = [dict(iter=r.get("iter"), found=r.get("found"), err_prior_mm=r.get("err_prior_mm"),
                          err_after_mm=r.get("err_after_mm"), clipped=r.get("clipped"),
                          world=r.get("world")) for r in (recs if isinstance(recs, list) else [recs])]
        comp.append(dict(group=l["group"], condition=l["condition"], seed=l["seed"],
                         success=l["success"], obs_count=l["obs_count"], sim_time_s=l["sim_time_s"],
                         wall_time_s=l["wall_time_s"], misses=l["misses"],
                         topcam_err_mm={k: (None if tc.get(k) is None else tc[k]["err_mm"]) for k in ("yellow", "orange", "basket")},
                         wrist=wr,
                         final_block_pos={k: l["final"][k][:2] for k in ("yellow", "orange")},
                         basket_disp_mm=l["basket_disp_mm"]))
    out = dict(
        experiment="P1C 真实渲染图像感知在环策略评测",
        scene=dict(xml_original=r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml",
                   xml_derived_for_wristcam=env.build_derived_xml(),
                   note="原 XML 未修改；派生副本仅在 link6 上各加 1 个腕相机 + 随动微弱补光 LED（悬停复观测用）。topcam 渲染与原场景逐像素一致（最大差 0）。"),
        config=trials_doc["config"],
        initial_state=dict(arms="park pose joints (L,R)=(-90,0,-140,0,0,0) deg (out of topcam FOV)",
                           block_jitter="uniform +-0.02 m on x,y around nominal base; same seed -> same jitter for all groups/conditions",
                           paired=True,
                           note="原 home 姿态双臂遮挡两块积木（见 diagnostics.home_pose_topcam），故所有组统一从收拢观测位出发。"),
        disturbance=dict(type="image-space glare/clutter patches + Gaussian sensor noise",
                         noise_std_dn=trials_doc["config"]["noise_std"],
                         patches="2 个浅色矩形(236,228,200)，topcam 尺寸 50-84 px 且中心落在两块积木标称投影位置附近 ±32 px；腕相机帧随机位置同尺寸 2 个",
                         applied_to="干扰条件下每一帧渲染图（B 的初始 topcam 1 帧；C 的初始 topcam + 2 帧腕相机）",
                         basket_unaffected="篮内腔检测不受影响（误差 0.90 mm 不变）"),
        camera_projection_selfcheck=selfcheck,
        perception_calibration=calib,
        diagnostics=diag,
        results=trials_doc["summary"],
        stats_tests=stats_test,
        snapshot_runs=snaps,
        trials_compact=comp,
        files=dict(scripts="scripts/", figures="figs/", report="P1C图像在环报告.md",
                   raw_trials="data/p1c_trials.json"),
    )
    json.dump(out, open(os.path.join(ROOT, "p1c_results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote p1c_results.json; McNemar:", stats_test)


if __name__ == "__main__":
    main()
