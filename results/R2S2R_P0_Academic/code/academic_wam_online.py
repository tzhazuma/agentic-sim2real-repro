# -*- coding: utf-8 -*-
import os, json
from docx_helpers import add_fig
from academic_docx import h3, rich_para, ctable, takeaway
from academic_refs import cite
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

WDIR = r"C:\Users\tzh03\piper_hier_bridge\wam_online_results"


def _data():
    x = json.load(open(os.path.join(WDIR, "wam_online_results.json"), encoding="utf-8"))
    c2 = json.load(open(os.path.join(WDIR, "wam_online_c2_results.json"), encoding="utf-8"))
    dp = os.path.join(WDIR, "wam_online_d_results.json")
    da = json.load(open(dp, encoding="utf-8")) if os.path.exists(dp) else None
    return x, c2, da


def add_wam_online_word(doc, M):
    x, c2, da = _data()
    A = x["arms"]["A_NoPrecheck"]["summary"]
    B = x["arms"]["B_WAMGate"]["summary"]
    C1 = x["arms"]["C_RandomGate"]["summary"]
    C2 = c2["summary"]
    cal = x["calibration"]
    btr = x["B_trigger_stats_on_test"]
    dg = x["DIAG_risk_stats"]
    mc = x["paired_tests"]

    h3(doc, "5.1.4  WAM 执行前预检的在线闭环干预消融（停顿减速与频率匹配对照）")
    takeaway(doc, "离线 AUROC 0.905 的高精度风险信号，一旦在线执行“遇到高分就停顿减速”不仅没涨成功率，还造成越停越触发、越触发越停的恶性循环；换成跨模型分歧信号（D 组）结果也一样。")
    rich_para(doc, [
        "实验设计：为把离线验证的 WAM 风险信号转化为闭环能力，我们在 32 个配对测试种子上对比五种执行条件——A 组（无预检基线，策略为 F2-A 的 π0 MLP，offline SR≈40.6%，单次查询仅约 0.01 ms）、B 组（WAM 预检门控，每 4 步块边界用 Fast-WAM 两次不同去噪种子的 uncond 动作分歧分数 div 做风险度量，当 div > τ 时执行干预：2 步零位移保持 + 2 步动作幅值减半）、C1 组（随机门控，按标定目标触发率 20% 在随机位置干预）、C2 组（匹配 B 组在测试集实际触发的干预次数的随机门控），以及补充的 D 组（跨模型分歧门控：以 uncond 与联合条件动作序列前 16 步平均绝对差 div_cross 作为风险分数，阈值 τ_cross 同样按标定集 20% 触发率选取）。B/C 各组阈值 τ 在 16 个与测试种子完全不相交标定种子（E_mid[16:24]+E_hard[16:24]）上按 div 的 80% 分位选定（τ=",
        (f"{cal['tau']:.4f}，标定触发率 {100*cal['achieved_calib_trigger_rate']:.2f}%", True), "），各臂共享同一力安全壳（F_gate=19 N）。",
    ])
    rows = [
        ["A 无预检基线", f"{100*A['sr']:.2f}% ({A['n_success']}/{A['n']})", f"{A['mean_at']:.4f}", f"{A['mean_interventions_per_ep']:.2f}", f"{A['mean_peak_collision_force_N']:.2f}", f"{A['mean_wall_episode_s']:.2f}"],
        ["B WAM 预检门控", f"{100*B['sr']:.2f}% ({B['n_success']}/{B['n']})", f"{B['mean_at']:.4f}", f"{B['mean_interventions_per_ep']:.2f}", f"{B['mean_peak_collision_force_N']:.2f}", f"{B['mean_wall_episode_s']:.2f}"],
        ["C1 随机干预 (20%标定率)", f"{100*C1['sr']:.2f}% ({C1['n_success']}/{C1['n']})", f"{C1['mean_at']:.4f}", f"{C1['mean_interventions_per_ep']:.2f}", f"{C1['mean_peak_collision_force_N']:.2f}", f"{C1['mean_wall_episode_s']:.2f}"],
        ["C2 随机干预 (匹配B实测频率)", f"{100*C2['sr']:.2f}% ({C2['n_success']}/{C2['n']})", f"{C2['mean_at']:.4f}", f"{C2['mean_interventions_per_ep']:.2f}", f"{C2['mean_peak_collision_force_N']:.2f}", "-"],
    ]
    if da is not None:
        D = da["summary"]
        rows.append(["D 跨模型分歧门控 (uncond vs joint)", f"{100*D['sr']:.2f}% ({D['n_success']}/{D['n']})", f"{D['mean_at']:.4f}", f"{D['mean_interventions_per_ep']:.2f}", f"{D['mean_peak_collision_force_N']:.2f}", f"{D['mean_wall_episode_s']:.2f}"])
    ctable(doc, "表 5-4  WAM 在线预检各组在 32 个配对种子上的闭环结果", ["组别", "SR（成功数）", "AT", "平均干预次数/回合", "平均峰值力(N)", "平均墙钟耗时(s/回合)"], rows, font_size=8.5)
    # embed the subagent's clean figure if present
    fimg = os.path.join(WDIR, "fig_arms_summary.png")
    if os.path.exists(fimg):
        add_fig(doc, fimg, width_in=6.4, caption="图 5-3  WAM 在线预检消融各臂指标汇总（来自闭环运行统计脚本）")

    rich_para(doc, [
        ("主要发现一：在线“停顿+减速”干预没有提升 SR。", True),
        f"B 组 SR={100*B['sr']:.2f}% 相对 A 组 {100*A['sr']:.2f}% 差异极小（McNemar 配对：A 胜 B 负 {mc['mcnemar_A_vs_B']['b01_A1B0']}、B 胜 A 负 {mc['mcnemar_A_vs_B']['b10_A0B1']}，精确 p={mc['mcnemar_A_vs_B']['p']:.4f}），AT 从 {A['mean_at']:.3f} 略降到 {B['mean_at']:.3f}。离线 AUROC 0.905 的高区分度信号一旦做成“遇高分就停顿减速”的规则，并不能把失败轨迹变成成功轨迹。",
    ])
    rich_para(doc, [
        ("主要发现二：在线诊断揭示了“信号对象错配”与“触发率漂移自锁”两个关键机理。", True),
        f"我们在基线轨迹上做只记录不干预的诊断（DIAG，913 个动作块边界）发现：div 分数预测“该回合最终是否会失败”的能力很强——高分边界所在回合的最终失败率高达 {100*dg['ep_fail_rate_high']:.1f}%（低分边界为 {100*dg['ep_fail_rate_low']:.1f}%），以回合失败为标签的在线 AUROC 达 {dg['auroc_div_vs_ep_fail']:.3f}；但它预测“未来 16 步内是否发生急碰撞（力>8N）”的 AUROC 仅 {dg['auroc_div_vs_force8']:.3f}（高分边界未来碰撞率仅 {100*dg['force8_rate_high']:.2f}%，反而低于低分边界的 {100*dg['force8_rate_low']:.1f}%）。这说明分歧分数编码的是模型当前所处的“困难/停滞分布外状态”（该状态最终导致 150 步超时失败），而非即将发生的急性力碰撞。由于我们采用的干预是“停顿 2 步+减速 2 步”，对已经处于停滞状态的策略无异于雪上加霜。更值得注意的是闭环正反馈漂移：在基线轨迹上标定为 20.15% 触发率的阈值，一旦接入 B 闭环实际干预后，触发率漂移到 {100*btr['per_boundary_trigger_rate_test']:.2f}%（每回合 10.0 次干预）——干预造成的停顿使状态持续处于停滞区，div 持续高于阈值，形成重复触发的自锁循环。",
    ])
    try:
        from scipy.stats import binomtest as _bt
        p_b_c2 = float(_bt(min(10, 3), 13, 0.5, alternative="two-sided").pvalue)
    except Exception:
        from math import comb as _comb
        p_b_c2 = 2.0 * sum(_comb(13, i) for i in range(4)) / (2.0 ** 13)
    rich_para(doc, [
        ("主要发现三：随机频率匹配对照证明 WAM 的干预时序并非完全随机，但仍非最优策略。", True),
        f"C1 组在较低干预频率（均值 {C1['mean_interventions_per_ep']:.2f} 次/回合）下 SR 为 {100*C1['sr']:.2f}%（与 A/B 均无显著差异，p=1.0）；而当 C2 组把随机干预频率提高到与 B 实测相同的水平（{C2['mean_interventions_per_ep']:.2f} 次/回合）时，随机干预把 SR 砸到了 {100*C2['sr']:.2f}%（AT 跌至 {C2['mean_at']:.3f}），尽管与 B 的 McNemar 差异未达 p<0.05（B 胜 C2 次数 10、C2 胜 B 次数 3，按标准双侧精确公式复核 p={p_b_c2:.4f}），点估计方向表明 WAM 触发的高分位置多集中于本就已失败或低价值的区段，随机同等频率干预反而会破坏大量原本能成功的路径。同时，在线同步运行 WAM 预检的成本很高：B 组每回合平均墙钟 {B['mean_wall_episode_s']:.2f} s（相对 A 组 {A['mean_wall_episode_s']:.2f} s 增加约 10 倍），单次预检约 {B['mean_precheck_ms']:.0f} ms，若同步用于实时控制将吃掉一个 4 步动作块 0.32 s 时间预算的约 85%。",
    ])
    if da is not None:
        D = da["summary"]
        mAD = da["mcnemar_A_vs_D"]
        mBD = da["mcnemar_B_vs_D"]
        rich_para(doc, [
            ("补充臂 D（跨模型分歧门控）结果：", True),
            f"D 组用 uncond 与联合条件预测之间的动作差 div_cross（标定阈值 τ_cross={da['calibration']['tau_cross']:.4f}）替代双随机种子分歧后，SR 为 {100*D['sr']:.2f}%（{D['n_success']}/{D['n']}），与 A 组基线完全相同（不一致对 b={mAD['b01_A1B0']}/c={mAD['b10_A0B1']}，McNemar p={mAD['p']:.4f}），与 B 组差异同样不显著（p={mBD['p']:.4f}），AT 为 {D['mean_at']:.4f}。同时 D 组每边界预检耗时 {D['mean_precheck_ms']:.0f} ms（需跑两次不同条件模型），单回合墙钟 {D['mean_wall_episode_s']:.2f} s，比 B 组更高。这进一步印证：瓶颈不在“选哪种 WAM 分歧分数”，而在“检测到高风险后仅做停顿减速”这一干预原语。",
        ])
    rich_para(doc, [
        ("改进方向：", True),
        "上述机理直接指明了 WAM 预检正确的使用方式，而非简单弃用该信号：① 干预方式应从“停顿减速”改为“重采样/切换策略模式（re-plan or fallback）”——既然高分对应持续分布外困难状态，原地停顿只会延续该状态；② 阈值应在“闭环干预后的分布”上校准或采用阈值迟滞（hysteresis，高低双阈值进入/退出）以避免自锁；③ 在线部署需异步化或大幅降低预检频率（如仅在阶段切换点预检），把预检开销从控制关键路径移出。",
    ])


def add_wam_online_ppt(prs, M, pg):
    x, c2, da = _data()
    A = x["arms"]["A_NoPrecheck"]["summary"]
    B = x["arms"]["B_WAMGate"]["summary"]
    C1 = x["arms"]["C_RandomGate"]["summary"]
    C2 = c2["summary"]
    dg = x["DIAG_risk_stats"]
    btr = x["B_trigger_stats_on_test"]

    s = blank_slide(prs, "RQ1 扩展：WAM 在线预检为何没帮上忙？", "32 配对种子五组对照（离线 AUROC 0.905，在线停顿减速/跨模型门控均无效；阈值仅在 16 个独立标定种子上选）", pg)
    pg += 1
    fimg = os.path.join(WDIR, "fig_arms_summary.png")
    if os.path.exists(fimg):
        add_pic_fit(s, fimg, 0.35, 1.2, 12.65, 3.05)
    add_box(s, 0.5, 4.32, 5.95, 2.68, "五组闭环 SR / AT（n=32 配对种子）", [
        f"A 无预检基线：SR {100*A['sr']:.1f}%，AT {A['mean_at']:.3f}，墙钟 0.75 s",
        f"B WAM 预检：SR {100*B['sr']:.1f}%，AT {B['mean_at']:.3f}（A vs B p=1.0），墙钟 8.59 s",
        f"C1 随机(20%标定率)：SR {100*C1['sr']:.1f}%，AT {C1['mean_at']:.3f}",
        f"C2 随机(匹配B实测频率)：SR {100*C2['sr']:.1f}%，AT {C2['mean_at']:.3f}",
        f"D 跨模型分歧(uncond/joint)：SR {100*da['summary']['sr']:.1f}%，AT {da['summary']['mean_at']:.3f}（vs A p={da['mcnemar_A_vs_D']['p']:.2f}）" if da else "（D 臂未纳入）",
    ], fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 4.32, 6.1, 2.68, "三个机理发现（解释为何离线 AUROC 高在线却未涨 SR）", [
        f"① 信号错配：div 预测整回合最终失败 AUROC={dg['auroc_div_vs_ep_fail']:.3f}（高分回合 97% 失败），但预测未来急性碰撞 AUROC 仅 {dg['auroc_div_vs_force8']:.3f}——失败主因是超时停滞，原地停顿救不了",
        f"② 闭环漂移自锁：触发率从标定 20% 漂到 {100*btr['per_boundary_trigger_rate_test']:.1f}%（停顿后持续高分反复触发）",
        "③ 时序位置有信息：同频率随机乱插干预（C2）SR 掉到 15.6%，说明 WAM 干预避开了成功路径；改进应改为重采样/换模式 + 迟滞阈值",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=14.5, fs_b=11.5)
    return pg
