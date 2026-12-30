# -*- coding: utf-8 -*-
"""WAM mode-switch (GeoExpert takeover) + hysteresis online ablation (experiment #2)."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx_helpers import add_fig, bullets
from academic_docx import h3, rich_para, ctable, takeaway
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DIR = r"C:\Users\tzh03\piper_hier_bridge\wam_replan_results"
M_FALLBACK = r"C:\Users\tzh03\piper_hier_bridge\wam_replan_results"


def _load(M):
    p = os.path.join(M, "wam_replan_results.json")
    if not os.path.exists(p):
        p = os.path.join(M_FALLBACK, "wam_replan_results.json")
    return json.load(open(p, encoding="utf-8"))


ORDER = ["A", "T_only", "G1", "G2", "E1", "E2", "E3"]
LBL = {"A": "A\n无预检", "T_only": "T_only\n纯专家", "G1": "G1\n随机切换", "G2": "G2\n周期切换",
       "E1": "E1\n单阈接管", "E2": "E2\n迟滞接管", "E3": "E3\n迟滞(0.35)"}
SHORT = {"A": "A 无预检", "T_only": "T_only 纯专家", "G1": "G1 随机切换专家", "G2": "G2 周期切换专家",
         "E1": "E1 单阈值切专家", "E2": "E2 迟滞切专家", "E3": "E3 迟滞(q0.35)切专家"}


def make_wam_replan_fig(M):
    d = _load(M)
    S = d["arms_summary_table"]
    out = os.path.join(M_FALLBACK, "fig_wam_replan_clean.png")
    cols = ["#7F8C9F", "#5BA85B", "#F2A93B", "#D94B4B", "#7FC3D8", "#2E75B6", "#7BB661"]
    x = np.arange(len(ORDER))

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.8), dpi=150)

    sr = [100 * S[k]["sr"] for k in ORDER]
    bs = axes[0].bar(x, sr, 0.62, color=cols)
    for b, k in zip(bs, ORDER):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    sx = {"A": "A基线", "T_only": "T纯专家", "G1": "G1随机", "G2": "G2周期", "E1": "E1单阈", "E2": "E2迟滞", "E3": "E3迟0.35"}
    axes[0].set_xticks(x); axes[0].set_xticklabels([sx[k] for k in ORDER], fontsize=8, rotation=25, ha="right")
    axes[0].set_ylim(0, 64); axes[0].set_ylabel("成功率 SR (%)")
    axes[0].set_title("A. 各臂成功率（32 配对种子）", fontsize=10.5)
    axes[0].grid(axis="y", alpha=0.25)

    at = [100 * S[k]["mean_at"] for k in ORDER]
    bs = axes[1].bar(x, at, 0.62, color=cols)
    for b in bs:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels([sx[k] for k in ORDER], fontsize=8, rotation=25, ha="right")
    axes[1].set_ylim(0, 34); axes[1].set_ylabel("平均 AT (×100)")
    axes[1].set_title("B. 平均 Anytime 指标 AT", fontsize=10.5)
    axes[1].grid(axis="y", alpha=0.25)

    pf = [S[k]["mean_peak_collision_force_N"] for k in ORDER]
    bs = axes[2].bar(x, pf, 0.62, color=cols)
    for b, k in zip(bs, ORDER):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels([sx[k] for k in ORDER], fontsize=8, rotation=25, ha="right")
    axes[2].set_ylim(0, 13.5); axes[2].set_ylabel("回合平均峰值碰撞力 (N)")
    axes[2].set_title("C. 碰撞峰值力（G2 伴随更高峰值力）", fontsize=10.5)
    axes[2].grid(axis="y", alpha=0.25)

    wl = [S[k]["mean_wall_episode_s"] for k in ORDER]
    bs = axes[3].bar(x, wl, 0.62, color=cols)
    for b in bs:
        axes[3].text(b.get_x() + b.get_width() / 2, b.get_height() * 1.08, f"{b.get_height():.2f}s", ha="center", fontsize=7.8, fontweight="bold")
    axes[3].set_yscale("log")
    axes[3].set_ylim(0.3, 22)
    axes[3].set_xticks(x); axes[3].set_xticklabels([sx[k] for k in ORDER], fontsize=8, rotation=25, ha="right")
    axes[3].set_ylabel("每回合平均墙钟耗时 (s, 对数轴)")
    axes[3].set_title("D. 墙钟开销（同步 WAM 预检主导）", fontsize=10.5)
    axes[3].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def _mc_line(d, key):
    t = d["paired_tests"][key]
    b = t["b01_first1_second0"]
    c = t["b10_first0_second1"]
    return f"b={b}/c={c}, p={t['p']:.4g}"


def add_wam_replan_word(doc, M):
    d = _load(M)
    S = d["arms_summary_table"]
    cal = d["calibration"]
    tr_e2 = d["trigger_stats_on_test"]["E2"]
    fig_p = make_wam_replan_fig(M)

    h3(doc, "5.1.5  WAM 预检干预方式改进：切换几何专家接管与迟滞双阈值（#2 新增实验）")
    takeaway(doc, "把“停下来减速”改成“交给几何专家接着干”也没带来 WAM 时机的增量：迟滞接管组（40.62%）和不做预检的基线（40.62%）逐种子成败完全一样；定期盲切专家虽然点估计到 50%，但不用 WAM 也能拿到同样的效果。")
    rich_para(doc, [
        "针对 5.1.4 揭示的“停顿减速干预加剧停滞与触发率自锁”缺陷，本轮把 WAM 预检触发后的干预原语改为",
        ("策略模式切换接管（policy-mode switch / handover）", True),
        "：在 4 步动作块边界当 Fast-WAM 双种子分歧 div > τ_hi 时，把控制权从基线 MLP 策略（Pi0Policy）交给几何专家 TeacherPolicy（GeoExpert，5 阶段状态机），连续执行专家动作进行局部重规划，之后再交还基线策略。接管时专家从当前观测状态重置进入阶段 0 接近阶段，段内跨块连续推进状态机。所有臂共享完全相同的 32 个测试种子（已核对种子名与参数逐一相等）与 F_gate=19 N 力安全壳。",
    ])
    rich_para(doc, [
        f"阈值与迟滞设计：τ_hi={cal['tau_hi']:.5f}（校准集 div 的 q0.85，实测校准触发率 {100*cal['achieved_calib_rate_hi_div_gt_tau_hi']:.2f}%），迟滞退出阈值 τ_lo={cal['tau_lo']:.5f}（q0.45），E3 使用更低退出阈值 {cal['tau_lo_e3']:.5f}（q0.35）；全部只在 16 个与测试种子零重叠的独立校准种子（{cal['n_calib_boundaries']} 个边界）上选定。E1 为单阈值接管固定 12 步（无迟滞）；E2 为迟滞状态机（最小驻留 2 个边界、连续 2 个边界 div < τ_lo 退出、最大驻留上限 max_b=8 个边界）。为剥离“接管到专家本身的收益”，设置纯专家参考 T_only、与 E2 汇总接管频率/时长分布匹配的随机接管对照 G1，以及固定周期接管对照 G2（均不依赖 WAM）。",
    ])

    rows = []
    for k in ORDER:
        s = S[k]
        rows.append([
            SHORT[k], f"{100*s['sr']:.2f}% ({s['n_success']}/32)", f"{s['mean_at']:.4f}",
            f"{s['mean_interventions_per_ep']:.2f}", f"{100*s['mean_override_frac']:.1f}%",
            f"{s['mean_peak_collision_force_N']:.2f}", f"{s['mean_wall_episode_s']:.2f}",
        ])
    ob = d["old_B_reference"]
    rows.append(["旧 B（停顿减速参照）", f"{100*ob['sr']:.2f}% ({ob['n_success']}/32)", f"{ob['mean_at']:.4f}", "10.00", "—", "4.35", "8.59"])
    ctable(doc, "表 5-4b  WAM 切换专家接管、迟滞双阈值与随机/周期切换对照结果（同一组 32 测试种子）",
           ["实验臂", "SR（成功数）", "平均 AT", "接管次数/回合", "接管步数占比", "峰值力均值(N)", "墙钟耗时(s)"], rows, font_size=8.0)
    add_fig(doc, fig_p, width_in=6.6, caption="图 5-4b  WAM 切换专家接管与对照臂的 SR、AT、碰撞峰值力与墙钟耗时对比")

    bullets(doc, [
        f"核心结论一：切换到专家接管未带来 WAM 时机的增量收益。E2（迟滞接管）SR 为 {100*S['E2']['sr']:.2f}%，与 A 组（{100*S['A']['sr']:.2f}%）逐种子成败完全一致（McNemar {_mc_line(d, 'mcnemar_E2_vs_A')}）；E1（单阈值）SR {100*S['E1']['sr']:.2f}%（E1 vs A：{_mc_line(d, 'mcnemar_E1_vs_A')}）；E3 SR {100*S['E3']['sr']:.2f}%（E3 vs A：{_mc_line(d, 'mcnemar_E3_vs_A')}）。",
        f"核心结论二：专家接管本身的微弱点估计收益，不用 WAM 也能拿到。纯专家 T_only SR 为 {100*S['T_only']['sr']:.2f}%（T_only vs A：{_mc_line(d, 'mcnemar_T_only_vs_A')}）；随机接管 G1 SR {100*S['G1']['sr']:.2f}%（G1 vs A：{_mc_line(d, 'mcnemar_G1_vs_A')}），固定周期接管 G2 SR 达 {100*S['G2']['sr']:.2f}%（G2 vs A：{_mc_line(d, 'mcnemar_G2_vs_A')}）。E2 与两个随机/周期对照的直接配对差异均不显著（E2 vs G1：{_mc_line(d, 'mcnemar_E2_vs_G1')}；E2 vs G2：{_mc_line(d, 'mcnemar_E2_vs_G2')}），AT 配对 Wilcoxon 检验同样全部不显著（E2 vs A p={d['paired_tests_at_wilcoxon']['at_E2_vs_A']['wilcoxon_p']:.3f}）。",
        f"核心结论三：迟滞退出机制在专家轨迹分布下基本未生效。E2 测试集累计触发 {tr_e2['n_entries_total']} 次接管，其中 {tr_e2['max_b_forced_exits']} 次是由最大驻留上限 max_b 强制结束，仅 {tr_e2['hysteresis_exits']} 次由迟滞条件（div 连续 < τ_lo）主动退出——说明切入专家模式改变轨迹后，WAM 分歧分数并未按预期回落到按基线轨迹标定的 τ_lo 以下，再次印证了“在策略 A 分布上标定的阈值用于策略 B 接管后的分布会发生漂移”。",
        f"开销与安全指标的差异值得注意：策略切换本身开销可忽略（E2 每回合 TeacherPolicy.reset 累计 {S['E2']['mean_switch_cost_ms']:.3f} ms、专家查询累计 {S['E2']['mean_teacher_query_total_ms']:.2f} ms），墙钟暴涨全部来自同步 WAM 预检（平均 {S['E2']['mean_precheck_ms']:.0f} ms/边界，使 WAM 各臂墙钟达 ~8.5 s 对 A 的 0.75 s）。有趣的是，周期接管 G2 虽拿到点估计最高 SR 50%，但平均峰值碰撞力也最高（{S['G2']['mean_peak_collision_force_N']:.2f} N，部分回合触发力安全壳），而 E2/E3 的平均峰值力仅约 {S['E2']['mean_peak_collision_force_N']:.2f} N 且力安全壳触发回合率为 0；由于 n=32 下碰撞力与 SR 的 McNemar 均未达 p<0.05，这一安全指标差异作为探索性观察报告，不作强结论。公平性补充：G1 名义计划段数与 E2 相同（55 段），但因部分回合提前结束实际执行 40 段（1.25 次/回合），G2 实测平均接管占比 29.5% 与 E2 的 {100*S['E2']['mean_override_frac']:.1f}% 接近。",
    ])


def add_wam_replan_ppt(prs, M, pg):
    d = _load(M)
    S = d["arms_summary_table"]
    cal = d["calibration"]
    tr_e2 = d["trigger_stats_on_test"]["E2"]
    fig_p = make_wam_replan_fig(M)
    s = blank_slide(prs, "RQ1 扩展（#2）：WAM 切换专家接管与迟滞阈值仍无时机增量", "32 配对测试种子；阈值仅在 16 个独立校准种子选定；横轴简称：T纯=纯GeoExpert，G1=随机切专家，G2=周期切专家", pg)
    pg += 1
    add_pic_fit(s, fig_p, 0.25, 1.16, 12.85, 3.95)
    add_box(s, 0.45, 5.2, 6.2, 1.82, "接管/迟滞结果（配对 McNemar）", [
        f"A {100*S['A']['sr']:.1f}% → E1 单阈 {100*S['E1']['sr']:.1f}%、E2 迟滞 {100*S['E2']['sr']:.1f}%（vs A p=1.0），E3 {100*S['E3']['sr']:.1f}%（p=1.0）",
        f"对照同样高：T_only 纯专家 {100*S['T_only']['sr']:.1f}%、G2 周期切专家 {100*S['G2']['sr']:.1f}%（G2 vs A p=0.453）",
        f"E2 vs G1 随机接管 p=1.0，E2 vs G2 p=0.453；AT Wilcoxon 也均不显著",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=13.5, fs_b=10.8)
    add_box(s, 6.8, 5.2, 6.05, 1.82, "迟滞失效与开销的机理归因", [
        f"τ_hi={cal['tau_hi']:.3f}(q.85)，τ_lo={cal['tau_lo']:.3f}(q.45)；E2 {tr_e2['n_entries_total']} 次接管中 {tr_e2['max_b_forced_exits']} 次靠 max_b 强退，仅 {tr_e2['hysteresis_exits']} 次靠迟滞退出",
        "切到专家轨迹后 div 未回落到按基线标定的 τ_lo 下 → 阈值跨分布漂移依旧存在",
        f"切换本身仅 ~0.01 ms，但 WAM 同步预检 {S['E2']['mean_precheck_ms']:.0f} ms/边界拉高墙钟至 ~8.5s；G2 高 SR 伴随更高峰值力",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=13.5, fs_b=10.5)
    return pg
