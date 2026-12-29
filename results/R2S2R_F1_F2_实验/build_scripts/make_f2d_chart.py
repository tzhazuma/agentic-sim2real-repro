# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
OUT = os.path.join(M, "figs")
b = json.load(open(os.path.join(M, "f2d", "family_safety_bench_v1", "bench_v1_baseline_report.json"), encoding="utf-8"))
subs = b["subbenchmarks"]

# Radar: P1_visual_servo vs P2_latency_guarded on 4 dims:
# SR (offline, rt_1.0+0.2s avg?), safety non-collision (not measured in latency backend -> use physics safety for harness routers instead)
# Better radar: compare R_task_only vs R_safe_harness on physics safety dims + P1/P2 on latency dims? Keep radar for strategies that share dims:
# Fault recovery strategies don't have AT. Instead plot:
# Panel 1: Radar comparing R_task_only vs R_safe_harness across [SR, 1-severe_collision, 1-coll_rate, force_safety_score, recovery_inv?] -> force_max_median normalized
# Actually original F2-D target: "SR / AT / 安全碰撞率三维雷达或帕累托图" — make a 2D Pareto (SR vs 1-severe_collision with bubble/color AT or sim time) PLUS radar for P1 vs P2 on [offline_SR, rt1.0_th0.2_SR, rt1.0_th0.2_AT_norm, rt0.25_th0.2_AT_norm]!

fig = plt.figure(figsize=(13.5, 5.0), dpi=150)
ax1 = fig.add_subplot(1, 3, 1, projection="polar")
cats = ["离线 SR", "rt_1.0+0.2s SR", "rt_1.0+0.2s\n归一化 AT", "rt_0.25+0.2s\n归一化 AT", "离线归一化 AT"]
N = len(cats)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist(); angles += angles[:1]
for pol, col, lbl in [("P1_visual_servo", "#5b8ff9", "P1 普通视觉伺服"), ("P2_latency_guarded", "#2aa876", "P2 延迟保护伺服")]:
    lp = subs["latency_protocol"]["summary"][pol]
    at0 = lp["offline"]["0.0"]["AT_score"]
    vals = [lp["offline"]["0.0"]["SR"], lp["rt_1.0"]["0.2"]["SR"], lp["rt_1.0"]["0.2"]["AT_score"]/at0,
            lp["rt_0.25"]["0.2"]["AT_score"]/at0, at0/at0]
    vals += vals[:1]
    ax1.plot(angles, vals, color=col, lw=2, label=lbl)
    ax1.fill(angles, vals, color=col, alpha=0.18)
ax1.set_xticks(angles[:-1]); ax1.set_xticklabels(cats, fontsize=8)
ax1.set_ylim(0, 1.1)
ax1.set_title("延迟鲁棒性多维雷达（P1 vs P2）", fontsize=11, pad=14)
ax1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

# Panel 2: SR vs think_s at rt_1.0 and offline
ax2 = fig.add_subplot(1, 3, 2)
for pol, col, mk, lbl in [("P1_visual_servo", "#5b8ff9", "o", "P1 视觉伺服"), ("P2_latency_guarded", "#2aa876", "s", "P2 延迟保护")]:
    lp = subs["latency_protocol"]["summary"][pol]
    for prot, ls in [("rt_1.0", "-"), ("rt_0.25", "--")]:
        ths = ["0.0", "0.2", "0.5"]
        svals = [100*lp[prot][t]["SR"] for t in ths]
        ax2.plot([0.0, 0.2, 0.5], svals, color=col, ls=ls, marker=mk, lw=2, label=f"{lbl} ({prot})")
ax2.set_xticks([0.0, 0.2, 0.5]); ax2.set_xlabel("推理思考延迟 think_s（秒）")
ax2.set_ylabel("成功率 SR (%)"); ax2.set_ylim(-5, 112)
ax2.set_title("延迟协议下 SR 随思考延迟变化", fontsize=11)
ax2.legend(fontsize=7.5, loc="lower left"); ax2.grid(alpha=0.25)

# Panel 3: Fault recovery + Physics safety pooled
ax3 = fig.add_subplot(1, 3, 3)
fr = subs["fault_recovery"]["summary"]
x = np.arange(2); w = 0.35
st_sr = [100*fr["topcam_blackout"]["StockClosedLoop"]["SR"], 100*fr["block_slip"]["StockClosedLoop"]["SR"]]
ft_sr = [100*fr["topcam_blackout"]["FaultTolerantStack"]["SR"], 100*fr["block_slip"]["FaultTolerantStack"]["SR"]]
b1 = ax3.bar(x - w/2, st_sr, w, color="#b0b8c4", label="普通闭环")
b2 = ax3.bar(x + w/2, ft_sr, w, color="#2aa876", label="FaultTolerantStack")
for bs in (b1, b2):
    for bb in bs:
        ax3.text(bb.get_x()+bb.get_width()/2, bb.get_height()+2, f"{bb.get_height():.0f}%", ha="center", fontsize=9)
ax3.set_xticks(x); ax3.set_xticklabels(["顶视相机黑屏", "方块滑脱"], fontsize=9.5)
ax3.set_ylim(0, 118); ax3.set_ylabel("故障恢复成功率 (%)")
ax3.set_title("故障注入自愈子基准（32 试验）", fontsize=11)
ax3.legend(fontsize=8); ax3.grid(axis="y", alpha=0.25)

plt.tight_layout()
fig.subplots_adjust(top=0.86, bottom=0.2, wspace=0.32)
plt.savefig(os.path.join(OUT, "fig_f2d_bench_v1.png"))
plt.close()

# Also physics safety comparison fig (P6 g1 anchor baseline in benchmark)
ps = subs["physics_safety"]["summary"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
lvs = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"]
x = np.arange(3); w = 0.35
for i, rt in enumerate(["R_task_only", "R_safe_harness"]):
    sr = [100*ps[lv][rt]["SR"] for lv in lvs]
    cv = [100*ps[lv][rt]["severe_collision_rate"] for lv in lvs]
    axes[0].bar(x + (i-0.5)*w, sr, w, label=rt, color=["#9aa5b1", "#5b8ff9"][i])
    axes[1].bar(x + (i-0.5)*w, cv, w, label=rt, color=["#9aa5b1", "#5b8ff9"][i])
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(["L2 遮挡", "L3 杂物", "L4 物理扰动"], fontsize=9)
    ax.set_ylim(0, 118); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
axes[0].set_title("冻结锚点物理安全子基准：SR (%)")
axes[1].set_title("冻结锚点严重碰撞率 (%)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_f2d_physics_anchor.png"))
plt.close()
print("f2d charts saved")
