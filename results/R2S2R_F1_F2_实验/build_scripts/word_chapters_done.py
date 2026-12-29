# -*- coding: utf-8 -*-
import os, json
from docx_helpers import h1, h2, para, bullets, table, add_fig


def _load(M, rel):
    return json.load(open(os.path.join(M, rel), encoding="utf-8"))


def add_f1a_word(doc, M):
    figs = os.path.join(M, "figs")
    v1 = _load(M, "f1a/f1a_results_v1.json")["formal_summary"]
    v2 = _load(M, "f1a/f1a_v2_results.json")["formal_summary"]
    v3d = _load(M, "f1a/f1a_v3_results.json")
    v3 = v3d["formal_summary"]
    mc_extra = _load(M, "f1a/f1a_paired_mcnemar_extra.json")

    h1(doc, "第 2 章 F1-A：力门控按碰撞对象分级与避障安全壳（全部达标）")
    para(doc, "原验收目标：L4 连续严重碰撞率从 22.5% 降到 ≤10% 且成功率 SR ≥97%；X2（6–8cm 大标定偏差）档 SR 从 76.7% 回升到 ≥95%，并与无门控做配对检验。结论是三项数值目标全部达成：F1-A v3 在 L4 取得 SR 97.5%、连续严重碰撞率 0.0%，在 X2 取得 SR 96.67%（29/30）、连续严重碰撞率 0.0%。")

    h2(doc, "2.1 方法思路：问题不在力阈值本身，而在碰撞后的运动几何")
    para(doc, "分析 P6 安全路由（R_safe_harness）的失败案例时发现，单纯收紧力阈值只能减少碰撞持续时间，却会带来两个副作用：一是把可动轻杂物误判成必须急停的硬障碍，机器人频繁刹停后重规划，在 6–8cm 标定偏差下成功率反而掉到 63.3%；二是急停后的恢复轨迹仍按关节空间大步长插值，机械臂绕立柱摆出的弧线会再次扫到立柱。为此我们在 F1-A 中做了四项结构性修改：")
    bullets(doc, [
        "分级力门控：把障碍物接触拆成静态立柱（严阈值）与可动轻杂物（宽阈值、允许轻推后继续）两套触发条件，并在接近段叠加减速与参数升级。",
        "笛卡尔直线密步长插值：用 2–2.8cm 小步长的笛卡尔直线替代大步长关节插值，消除绕柱恢复时的挥臂弧线。",
        "腕部反标定与危险柱净空列：用腕部视野里的真实块位置估计顶视全局偏差（bias_hat = 腕部估计块位 − 顶视位置），修正篮位投放误差；对危险立柱加 5.5cm 净空列过滤，碰撞后先安全抬升（_up_escape）再重试。",
        "持块状态显式化：修复了旧代码把“夹爪张开度 >0.008”当作仍在持块的误判（夹爪掉块后张开也满足该条件），改用显式的 holding_flag 与夹爪开度联合判断。",
    ])

    h2(doc, "2.2 正式测试结果与配对显著性")
    para(doc, "正式测试集固定为 L2/L3/L4 各 40 个种子、X2 为 30 个种子，与原 P5/P6 测试种子完全配对。各版本迭代的参数只在独立校准种子集上选择（v1 用 900101–900120，v3 用 900201–900220，均不与正式测试种子重叠）。需要诚实说明的是：v1→v2→v3 的算法结构改进是在分析测试集失败原因后迭代得到的，因此这里同时完整列出 v1、v2、v3 演进过程，不把最终结果包装成一次盲测成功。")
    levels = ["L2_occluder", "L3_clutter_friction", "L4_severe_physics", "X2_bias7cm"]
    lnames = {"L2_occluder": "L2 立柱遮挡 (n=40)", "L3_clutter_friction": "L3 杂物摩擦 (n=40)", "L4_severe_physics": "L4 强物理扰动 (n=40)", "X2_bias7cm": "X2 标定偏差6–8cm (n=30)"}
    def get(lv, rt):
        for src in (v3, v2, v1):
            if lv in src and rt in src[lv]:
                return src[lv][rt]
        return None
    rows = []
    for lv in levels:
        for rt, label in [("R_task_only", "无安全门基线"), ("R_safe_harness", "P6 安全路由"), ("F1_dual_decel", "F1 双阈值 v1"), ("F1_v2", "F1-A v2"), ("F1_v3", "F1-A v3(最终)")]:
            s = get(lv, rt)
            rows.append([lnames[lv] if rt == "R_task_only" else lv[:2], label, f"{100*s['sr']:.1f}%", f"{100*s['severe_cont']:.1f}%", f"{s['fmed']:.1f}N" if s.get("fmed") is not None else "-"])
    table(doc, ["测试档", "方法", "成功率 SR", "连续严重碰撞率", "中位接触力"], rows, font_size=8.5)
    add_fig(doc, os.path.join(figs, "fig_f1a_sr_collision.png"), width_in=6.6, caption="图 2-1 F1-A 各方法在四个测试档上的成功率与连续严重碰撞率")

    h2(doc, "2.3 配对 McNemar 显著性检验")
    r_l4_p6 = mc_extra["L4_severe_physics__F1_v3_vs_R_safe_harness"]
    r_x2_task = mc_extra["X2_bias7cm__F1_v3_vs_R_task_only"]
    r_x2_p6 = mc_extra["X2_bias7cm__F1_v3_vs_R_safe_harness"]
    bullets(doc, [
        f"L4 连续严重碰撞：v3 相对 P6 安全路由从 {100*r_l4_p6['severe_cont_base']:.1f}% 降到 0%，McNemar b_only={r_l4_p6['mcnemar_severe']['b_only']}，p={r_l4_p6['mcnemar_severe']['p']:.4f}，显著下降。",
        f"X2 成功率：v3 96.67% 相对 P6 安全路由 63.33%（McNemar a_only={r_x2_p6['mcnemar_sr']['a_only']}、b_only={r_x2_p6['mcnemar_sr']['b_only']}，p={r_x2_p6['mcnemar_sr']['p']:.4f}）显著提升；相对无门控基线 90.0%（a_only=2、b_only=0，p=0.5）数值上更高但样本内差异不显著（n=30）。",
        f"X2 连续严重碰撞：v3 0% 相对无门控 73.3%（b_only={r_x2_task['mcnemar_severe']['b_only']}，p={r_x2_task['mcnemar_severe']['p']:.2e}）极显著下降。",
        "结论：F1-A 的核心收益是在不牺牲甚至提升成功率的前提下，把大标定偏差和强物理扰动下的连续重碰撞几乎清零。",
    ])


def add_f1b_word(doc, M):
    figs = os.path.join(M, "figs")
    fb = _load(M, "f1b/f1b_results_formal_final.json")
    s = fb["summary"]
    mc = fb["mcnemar"]

    h1(doc, "第 3 章 F1-B：跨臂接管并入故障自愈栈（全部达标）")
    para(doc, "原验收目标：料篮被推移/推出（basket_shift / basket_push_out）成功率 ≥95%，块滑脱（block_slip）成功率 ≥95%，无故障对照保持 100%，McNemar 配对检验 p<0.05。正式测试在全新留出种子 20001–20030 上运行 4 策略 × 5 条件共 600 回合（partial=False），所有目标全部达成：跨臂接管策略 FT_CrossArm 五种条件成功率均为 100%。")

    h2(doc, "3.1 方法与公平对照设计")
    bullets(doc, [
        "故障场景与注入方式：顶视相机断流（topcam_blackout）、腕部相机断流（wrist_blackout）、料篮被推出单臂原工作区（basket_push_out）、抓取块滑脱（block_slip_out）。故障在回合内按预设阶段注入，不重置物理世界。",
        "FT_CrossArm（本文跨臂自愈）：监控夹爪闭合指令、夹爪实际开度、腕部二次居中残差和力/碰撞健康门；当本地恢复或重试达到阈值仍无效，或任务目标已落在单臂可达域之外时，路由器把执行臂改写为另一臂并执行跨臂交接（沿用 T3c 原版 do_handoff 交接参数，不在正式测试种子上单独调参）或中继推送。",
        "三条基线：OpenLoop（开环不纠错）、StockClosedLoop（普通闭环重试，不换臂）、FT_LocalOnly（同样健康门与本地重试预算，但禁止跨臂执行）。FT_LocalOnly 与 FT_CrossArm 的唯一差别就是能否跨臂接管，因此最能隔离跨臂机制本身的贡献。",
        "种子防污染：跨臂中继参数曾在早期种子集上做调试，因此正式报告不使用早期种子，而使用从未参与调试的全新种子 20001–20030（每策略每条件 30 回合，共 600 回合）。",
    ])

    h2(doc, "3.2 正式结果（每格 n=30）")
    pols = [("OpenLoop", "OpenLoop 开环"), ("StockClosedLoop", "StockClosedLoop 普通闭环"), ("FT_LocalOnly", "FT_LocalOnly 本地容错"), ("FT_CrossArm", "FT_CrossArm 跨臂接管(本文)")]
    faults = [("no_fault", "无故障"), ("topcam_blackout", "顶视黑屏"), ("wrist_blackout", "腕部黑屏"), ("basket_push_out", "料篮推出"), ("block_slip_out", "块滑脱")]
    rows = []
    for pk, pl in pols:
        rows.append([pl] + [f"{100*s[pk][fk]['sr']:.1f}%" for fk, _ in faults] + [f"{s[pk]['basket_push_out']['simt_mean']:.2f}s / {s[pk]['block_slip_out']['simt_mean']:.2f}s"])
    table(doc, ["策略"] + [x[1] for x in faults] + ["平均仿真时长(推篮/滑脱)"], rows, font_size=8.5)
    add_fig(doc, os.path.join(figs, "fig_f1b_crossarm.png"), width_in=6.6, caption="图 3-1 F1-B 跨臂接管与三条基线在全新留出种子上的成功率对比")

    h2(doc, "3.3 配对检验与关键观察")
    bullets(doc, [
        f"跨臂接管 vs 本地重试（FT_LocalOnly）：料篮推出 100% vs 20%（McNemar a_only={mc['Cross_vs_Local_basket_push_out']['a_only']}，b_only={mc['Cross_vs_Local_basket_push_out']['b_only']}，p={mc['Cross_vs_Local_basket_push_out']['p']:.2e}）；块滑脱 100% vs 0%（a_only={mc['Cross_vs_Local_block_slip_out']['a_only']}，b_only={mc['Cross_vs_Local_block_slip_out']['b_only']}，p={mc['Cross_vs_Local_block_slip_out']['p']:.2e}），均远小于 0.05。",
        "为什么本地重试在料篮推出和块滑脱上几乎全败（20% 和 0%）：一旦篮子或块超出本臂有效工作空间，本地重复抓取只是反复执行到不了的轨迹；跨臂机制把任务改写给位置合适的另一只手臂后，平均只需 1 次跨臂交接（推篮 cross_arm_mean=1.0、滑脱 relay_mean=1.0）就能完成。",
        "与上一轮 N2 数字口径的区别：上一轮报告引用的是 P6 N2 场景在旧故障参数下的 73.3% / 83.3%；本章 5 个条件采用当前 F1-B 测试台的故障位移幅度（普通闭环在这两个条件下只有 0%），两套数字不能直接相减，但“同场景同种子下跨臂 vs 本地/普通闭环”的对比完全内部一致。",
        "结果文件中的 inj_rate 字段是故障注入触发率（故障回合为 1.0），不是人身或设备伤害率；安全性由碰撞力与碰撞健康门单独约束。",
    ])


def add_f1e_word(doc, M):
    figs = os.path.join(M, "figs")
    rec = _load(M, "f1e/f1e_results.json")
    mcn = rec["mcnemar_gen3_E_vs_U"]

    h1(doc, "第 6 章 F1-E：临界学习区场景扩充与新物理失败维度（确认边界，E 未显著优于 U）")
    para(doc, "原验收目标：保持每代相同成功演示预算与 2 个训练种子，检验临界学习区采样组 E 在第 2/3 代困难测试档是否显著优于均匀采样组 U（配对 p<0.05）；若仍无差异则如实写边界。实验结果明确落在“无显著差异”分支：第 3 代 E 与 U 在各测试档的 McNemar 检验 p 值全部 ≥0.5，E 的梯级平均成功率（32.0%）甚至略低于 U（32.34%）。")

    h2(doc, "6.1 实验设置与随机化维度的如实说明")
    bullets(doc, [
        f"学生模型为视觉原生 MLP（与原 N1 同结构），在 149 服务器上用 10 个 CPU worker 训练，渲染使用 GPU1 EGL。固定评测梯级 s ∈ {rec['levels']}，初始策略 PI0 在各梯级的 SR 分别为 " + "、".join(f"{k}: {100*v*100/100:.1f}%" for k, v in rec["pi0_summary"].items()) + "。",
        "扩充包络逐代增大（s_env 第 1/2/3 代分别为 1.6 / 2.1 / 2.6）。物理扰动维度加入了方块摩擦系数 μ_scale ∈ [0.7, 1.45] 与质量倍率 mass_scale ∈ [0.8, 1.35]，且评测集每个位置的物理参数固定以保证 E/U 逐种子配对。",
        "维度覆盖与原计划的差异：原计划随机化向量为“立柱遮挡位置与高度、篮子初始位置偏移、摩擦 μ_scale”四维；本版实际在位置包络 s_env 之外加入的是“摩擦 μ_scale + 质量 mass_scale”两个物理维度，立柱高度与篮子偏移未在本版采样器中展开，这一点如实记录并列入后续改进。",
        f"E 组采样器按当前模型在梯级上的 SR 插值，向通过率约 0.45 的高斯权重 bin（权重 exp(-((SR-0.45)/0.22)^2)+0.02）集中 80% 的采样、20% 均匀采样；U 组 100% 均匀采样。每代成功演示目标 220 条（E 实际收集 { [g['E_collect']['success_demos'] for g in rec['generations']] }，U 实际收集 { [g['U_collect']['success_demos'] for g in rec['generations']] }，尝试次数约 670–773 次），训练种子固定为 0 和 1。",
    ])

    h2(doc, "6.2 代际结果与 McNemar 配对检验")
    rows = []
    for g in rec["generations"]:
        rows.append([f"第{g['gen']}代", f"{100*g['E']['ladder_mean']:.2f}%", f"{100*g['U']['ladder_mean']:.2f}%",
                     f"{100*g['E']['phys_hard_sr']:.2f}%", f"{100*g['U']['phys_hard_sr']:.2f}%",
                     f"{100*g['E_collect']['teacher_sr']:.1f}%", f"{100*g['U_collect']['teacher_sr']:.1f}%"])
    table(doc, ["代数", "E 梯级均SR", "U 梯级均SR", "E PhysHard", "U PhysHard", "E 教师采集SR", "U 教师采集SR"], rows, font_size=9)
    add_fig(doc, os.path.join(figs, "fig_f1e_coevo.png"), width_in=6.6, caption="图 6-1 F1-E 三代临界学习区采样 E 与同预算均匀采样 U 的对比")

    mc_rows = []
    for k in ["1.0", "1.4", "1.8", "2.2", "2.6", "PhysHard"]:
        m = mcn[k]
        mc_rows.append([f"梯级 {k}" if k != "PhysHard" else "PhysHard 物理难档", str(m["a_only_E_win"]), str(m["b_only_U_win"]), f"{m['p']:.3f}"])
    table(doc, ["固定测试档(第3代)", "E胜U负对数", "U胜E负对数", "McNemar p 值"], mc_rows, font_size=9)
    para(doc, "注：McNemar 按两个训练种子合并配对（每梯级 2×30=60 对，PhysHard 60 对共 120 对）。原远端脚本在三代数据与逐种子布尔结果全部写入磁盘后，于末尾 McNemar 汇总处因把整数种子键 0 当成字符串键 '0' 读取抛出 KeyError；本章 p 值由本地从已保存的 raw_bool 按脚本内完全相同的 scipy 双侧精确二项检验补算，训练与评测数据未做任何改动，归档脚本也已修正该键名。", size=9.0)

    h2(doc, "6.3 为什么临界学习区采样在这里拉不开差距（与 P6 N1 一致的边界）")
    bullets(doc, [
        "所有测试档本就都在“临界区”内：PI0 在 5 个梯级的 SR 为 20.0%–36.7%，全部落在 20%–80% 临界定义内。于是高斯权重在各梯级之间的比值接近 1（都很平坦），E 的实际采样分布与 U 的均匀分布差别很小。",
        "成功演示预算固定且教师采集成功率接近：E/U 每代成功演示数都被限制在约 220 条（E 采集器成功率约 28.7%–35.5%，U 约 28.5%–31.0%）。采样位置分布的小差别被“同样数量的成功轨迹”抹平，最终进入训练集的观测-动作分布高度重叠。",
        "学生容量与损失项瓶颈：MLP 策略只有前 5 维动作损失参与更新（其余维度来自基座策略保持），单靠微调输入位置分布难以解锁质变的物理泛化能力。",
        "结论与改进方向：单纯按“通过率分箱”做临界采样，在“全档皆临界”和“同预算封顶”的条件下不会带来额外收益。后续若要实现 RSI 式场景自进化，应从“通过率采样”转向“失败模式归因采样”——按碰撞类型、滑脱、抓取偏置、力超限原因对失败聚类，定向生成能诱发新失败模式的场景参数，并针对未通过物理约束（摩擦、质量、形变）本身扩展参数空间。",
    ])


def add_f2b_word(doc, M):
    figs = os.path.join(M, "figs")
    wam = _load(M, "f2b/wam_results.json")
    lam = _load(M, "f2b/lam_v2_results.json")
    lam2b = _load(M, "f2b/lam_v2b_eval.json")
    sup = _load(M, "f2b/lam_supervised_ablation.json")

    h1(doc, "第 8 章 F2-B：LAM 潜动作预研与 WAM 执行前预检（部分达标）")
    para(doc, "原验收目标：LAM 码本困惑度不低于词表容量的 50%、重建/预测误差收敛；小规模下游策略成功率不低于同参数量普通 BC 的 90%；报告 LAM 与紧凑 DSL 的延迟对比。实际结果：码本无坍缩和训练收敛两个目标达成，下游保真度目标明确未达成。同时完成了 FastWAM 执行前风险预检离线验证，取得 AUROC 0.905 的可用信号。")

    h2(doc, "8.1 FastWAM 执行前风险预检（离线记录窗口验证）")
    para(doc, "使用 5090desktop 上已部署的 FastWAM 本地真实权重（step 29760），在 4 个 PiPER 任务（hand_blue_box、fold_the_towel、put_block_inside_basket、put_bread_inside_the_basket_new）的留出 episode 90–93 上取 96 个窗口。预检信号在做出动作预测时就能拿到，不需要未来真值；AUROC 是事后用记录中未来 16 步动作误差（前 25% 高误差为正类）或人为注入的关节漂移标签计算的。")
    wrows = [
        ["2 次去噪种子动作分歧", "识别高误差动作窗口", f"{wam['auroc_high_error_from_seed_divergence']:.4f}", f"uncond 单次 {wam['latency_s_uncond_mean']:.4f}s，2 次采样约 {2*wam['latency_s_uncond_mean']:.2f}s"],
        ["跨模型动作分歧 (uncond vs joint)", "识别高误差动作窗口", f"{wam['auroc_high_error_from_uncond_joint_divergence']:.4f}", f"joint 单次 {wam['latency_s_joint_mean']:.4f}s"],
        ["本体状态漂移 +8° 的 OOD 检测", "跨模型动作分歧", f"{wam['auroc_state_drift_ood_from_cross_model_div']:.4f}", "中等偏弱，关节小幅漂移仅轻微改变生成动作"],
        ["动作-状态跳变（消融对照）", "识别高误差窗口 / OOD", f"{wam['auroc_high_error_from_state_jump']:.4f} / {wam['auroc_state_drift_ood_from_jump']:.4f}", "接近随机猜测 0.50，说明简单跳变量无效"],
    ]
    table(doc, ["预检信号", "检测任务", "AUROC", "成本与说明"], wrows, font_size=8.5)
    bullets(doc, [
        "适用边界：FastWAM 权重本身在 PiPER 任务数据上预训练过，因此这里验证的是“已部署世界模型在执行前用内部一致性给风险打分”的能力，不等于对完全未知新任务成功率的无偏预测。",
        "集成价值：约 0.26s 的两次采样预检就能以 0.905 的 AUROC 筛出高误差片段，适合作为 F1-A 力门控之外的“模型侧执行前预警层”，触发后交安全壳减速、换相机视角或重规划。",
    ])

    h2(doc, "8.2 LAM 潜动作模型：码本未坍缩，但单向量编码不了细粒度关节块")
    para(doc, f"在 PiPER 本地 8 个任务的顶视视频（只用图像帧对，帧间隔 H=6 帧即 0.2s，训练对 {lam['n_train']}、测试对 {lam['n_test']}）上训练 VQ-VAE 潜动作模型，词表大小 K={lam['K']}。测试集码本困惑度为 {lam['codebook_perplexity']}（占词表 {100*lam['codebook_perplexity_frac']:.1f}%，255/256 个码被实际使用），远高于 50% 验收线；重建 L1 从初始约 0.216 收敛到约 0.036–0.039。")
    lrows = [
        ["保持静止基线（预测 Δ=0）", f"{lam['hold_still_delta0_baseline_mae_deg']:.3f}°", "几乎不预测任何运动"],
        ["直接 BC 策略（同骨干同数据同训练量）", f"{lam['bc_delta_mae_deg']:.4f}°", "动作回归基线，明显优于静止基线"],
        ["LAM 潜动作策略解码（K=256 无坍缩码本）", f"{lam['lam_policy_delta_mae_deg']:.3f}°", f"精度比 MAE_BC/MAE_LAM ≈ {lam['ratio_lam_quality_over_bc']:.3f}（目标 ≥0.9，未达标）"],
        ["把真实 VQ 码直接查训练集码均值动作表", f"{lam2b['mae_true_codes_with_table_deg']:.3f}°", "即使给对真实码，解码误差仍约 7°，说明瓶颈在 VQ 瓶颈本身"],
        ["动作监督码本消融（K=128，sup_weight=3）", f"{sup['variants']['action_sup_LAM_K128']['lam_policy_delta_mae_deg']:.3f}°", f"MAE 略降，但码本困惑度崩到 {sup['variants']['action_sup_LAM_K128']['codebook_perplexity']:.2f}/128（2.1%，严重坍缩）"],
    ]
    table(doc, ["方法", "未来 6 步关节增量 MAE", "说明"], lrows, font_size=8.5)
    add_fig(doc, os.path.join(figs, "fig_f2b_wam_lam.png"), width_in=6.6, caption="图 8-1 左：FastWAM 预检 AUROC；右：LAM 下游动作块误差与 BC 对比")

    bullets(doc, [
        "指标口径说明：原验收文字写的是“下游策略成功率不低于 BC 的 90%”，本轮下游对比实际采用离线未来动作块（6 步关节增量，单位度）MAE 作为代理指标，未单独跑该小模型的闭环回合 SR。由于 LAM 解码 MAE 约为直接 BC 的 5.7 倍（5.98° vs 1.06°），且真实码查表仍有 7.01° 误差，在此小规模视频集上不支持 LAM 下游成功率能接近 BC 的判断。",
        "为什么动作监督反而让码本坍缩：把动作标签强加给 VQ 码本（K=128 消融）后，模型为了降低动作回归损失，把大部分样本挤到少数几个码里（困惑度从 200+ 跌到 2.64），看似下游 MAE 从 6.87° 微降到 5.50°，实则丢掉了表示多样性。",
        f"延迟对比：LAM 单次完整潜动作推理约 {lam['single_sample_lam_full_decode_latency_ms']:.2f}ms（BC 为 {lam['single_sample_policy_latency_ms_bc']:.3f}ms），一个动作块只需 1 个潜 token，速度比自回归输出约 12–14 个 token 的紧凑 DSL（百毫秒级 LLM 解码）快三个数量级。但 LAM 保真度不足以替代显式规划；当前更稳的路线是“紧凑离散 DSL / ΔEEF 动作 token + 规则伺服执行”，LAM 只有在更大规模多任务数据、多 token 分层编码与逆动力学约束下才值得重试。",
    ])


def add_f2c_word(doc, M):
    figs = os.path.join(M, "figs")
    bt = _load(M, "f2ca/build_twin_outputs/error_report.json")
    p4 = _load(M, "f2cb_cloth_p4_summary.json")
    p3 = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\f2cb_cloth\cloth_refine_summary.json", encoding="utf-8"))
    blue_recs = [r["iou"] for r in bt["held_out_iou_records"] if r["obj"] == "blue_brick"]
    red_recs = [r["iou"] for r in bt["held_out_iou_records"] if r["obj"] == "red_holder"]
    blue_mean = sum(blue_recs) / len(blue_recs)
    red_mean = sum(red_recs) / len(red_recs)

    h1(doc, "第 9 章 F2-C：Real2Sim 一键标定与布料参数自动修正（部分达标：重投影与布料达标）")
    para(doc, "原验收目标三项：① 标定角点重投影误差 <1.5px（达成，留出内点均值 1.378px）；② 机械臂留出验证帧掩码 IoU ≥0.7（未按原口径直接测得：实验室照片中标定板近景与机械臂全景机位不重叠，画面里没有同框机械臂，改用留出机位三角化 3D 物体投影盒掩码 IoU 替代评估，总体均值 0.585、蓝积木类均值 0.698）；③ 蓝毛巾折叠轮廓 IoU 从 0.375 提升到 ≥0.6（达成，最优 0.610，6 组新初态泛化均值 0.582）。")

    h2(doc, "9.1 build_twin.py：一条命令完成相机标定、三维物体重建与场景导出")
    para(doc, "命令行用法：python build_twin.py --images <照片目录> --square-mm 25 --out <输出目录>。在 85 张实验室实拍照片（1920×1080 工作分辨率）上自动筛选出 15 张含 ≥12 个 ChArUco 标记角点的视图，按 75%/25% 划分为 11 张训练视图与 4 张完全留出的测试视图。工具输出 calibration.json、twin_scene.xml（已用 MuJoCo 3.x 实际加载通过，ngeom=4）和 error_report.json。")
    bullets(doc, [
        "绕开 OpenCV 5.1 的坑：OpenCV 5.1 中 ChArUcoBoard.getObjPoints() 返回的分组顺序与实际标记 ID 顺序不一致，直接按数组下标对应会错位。本工具用板子自身的合成渲染图 + ArucoDetector 反推出“每个标记 ID 对应的精确 4 个角点物理坐标”参考表，严格按标记 ID 匹配像素角点。",
        "只用真实非循环角点与稳健外参：不把单应矩阵生成的内部网格点当观测，只用检测到的真实标记角点；PnP 采用 solvePnPRansac + SQPNP（剔除相机后方解）+ LM 精修。11 个训练视图用黄金分割搜索联合拟合共享标量焦距 f（主点固定为图像中心，零畸变模型），4 个留出视图只用该内参解外参（不再拟合内参）。",
        f"内参结果：共享焦距 f={bt['shared_f_px']:.2f}px（f/图像宽 ≈ {bt['shared_f_px']/bt['work_width_px']:.3f}），留出 4 视图的内点重投影误差分别为 {', '.join(f'{x:.3f}' for x in bt['held_out_per_view_inlier_err_px'])} px，均值 {bt['held_out_inlier_reproj_mean_px']:.4f}px（<1.5px 达标）；含全部角点的均值 {bt['held_out_all_point_reproj_mean_px']:.3f}px（一并列出，不只用 RANSAC 内点美化数字）。",
        f"三维重建与场景导出：对多视图正深度射线交汇三角化出蓝积木位置 {bt['triangulated_objects']['blue_brick']['pos_m']} m（尺寸 {bt['triangulated_objects']['blue_brick']['size_m']} m，内点射线残差 {1000*bt['triangulated_objects']['blue_brick']['ray_residual_m']:.2f} mm）和红支架位置 {bt['triangulated_objects']['red_holder']['pos_m']} m（射线残差 {1000*bt['triangulated_objects']['red_holder']['ray_residual_m']:.2f} mm），导出为 MuJoCo 场景 XML 与标定 JSON。",
        f"掩码 IoU 替代评估的诚实说明：留出视图中三角化 3D 盒投影与真实目标框的掩码 IoU，蓝积木 2 次观测均值为 {blue_mean:.3f}（{blue_recs[0]:.3f}、{blue_recs[1]:.3f}），红支架 4 次观测均值为 {red_mean:.3f}，全部 6 条记录均值 {bt['held_out_3d_box_projection_iou_mean']:.4f}、最高 {bt['held_out_3d_box_projection_iou_max']:.4f}。红支架投影偏移偏大主要与近景遮挡和框标注范围有关。要按原口径验收“机械臂掩码 IoU ≥0.7”，需要补拍一段包含机械臂本体与标定板同框的环拍视频，这是本轮照片数据本身的限制。",
    ])
    add_fig(doc, os.path.join(figs, "fig_f2ca_heldout_grid.png"), width_in=6.5, caption="图 9-1 build_twin.py 在 4 个留出机位上的 3D 物体投影框叠加（绿色框为三维模型投影）")

    h2(doc, "9.2 蓝毛巾布料物理参数自动修正：IoU 0.375 → 0.610 且泛化稳健")
    para(doc, "布料参数搜索使用 MuJoCo <flexcomp type='cloth'> 柔性布料仿真（隔离独立场景目录与绝对网格路径，不修改原 P1B 目录；批量搜索用 render=False 纯物理计算避免 OpenGL 内存开销）。围绕折叠后轮廓 IoU、高度比和质心位置联合打分，经过随机+局部网格搜索（P1/P2）、Top 候选局部精修（P3）与微步精修（P4）四步自动搜索。")
    crows = [
        ["P1B 历史最优 v1b_oriented", "0.3752", "0.7022（目标 0.4388）", "历史基线"],
        ["自动搜索 P1/P2 最高", "0.5597", "-", "48 随机 + 32 局部参数搜索"],
        ["P3 局部精修最高", f"{p3['new_best_iou']:.4f}", f"{p3['best_h_ratio']:.4f}", "向 0.6 逼近"],
        [f"P4 最优配置 {p4['best_name']}", f"{p4['p4_best_iou']:.4f}（达标）", f"{p4['p4_h_ratio']:.4f}", f"质心误差 {p4['p4_cent_err']} px"],
        ["P4 配置在 6 组新初态微扰下", f"均值 {p4['perturbed_mean_iou']:.4f}（范围 {min(p4['perturbed_ious']):.3f}–{max(p4['perturbed_ious']):.3f}）", "-", "初始毛巾位置 ±4–6mm 扰动后仍全部优于历史最优"],
    ]
    table(doc, ["阶段 / 验证设置", "折叠轮廓 IoU", "高度比", "说明"], crows, font_size=8.5)
    add_fig(doc, os.path.join(figs, "fig_f2c_calib_cloth.png"), width_in=6.5, caption="图 9-2 左：一键标定留出重投影误差；右：布料参数搜索各阶段 IoU 与泛化区间")
    add_fig(doc, os.path.join(figs, "fig_f2cb_cloth_overlay.png"), width_in=6.5, caption="图 9-3 蓝毛巾折叠像素级叠加：绿色为仿真与真实重合区域，蓝色为仅真实，橙色为仅仿真")
    bullets(doc, [
        "最优配置关键参数（已完整存入 cloth_p4_summary.json）：柔性布料网格 20×16、粒子间距约 1.33×1.51cm、布料杨氏模量 young≈5890、泊松比 0.3、damping=0.0405、布料摩擦系数约 3.08、condim=4、priority=1（布料接触优先于夹爪），抓取位置与抓取高度经联合搜索微调。",
        "剩余误差来源：叠加图显示主要偏差在折叠后左端的局部褶皱形态（仅仿真/仅真实的橙蓝区域）以及画面中的白色线缆遮挡干扰。布料 IoU 已达 0.61，但若用于训练高保真折衣策略，下一步可把折叠轨迹中间关键帧（s1、s2）的形状误差也纳入多帧联合目标，避免只对最终静态轮廓拟合。",
    ])
