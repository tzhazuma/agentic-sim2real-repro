# -*- coding: utf-8 -*-
import os, json
from docx_helpers import h1, h2, add_fig, bullets, table, para
from academic_docx import h3, rich_para, ctable, takeaway
from academic_refs import cite


def _L(M, rel):
    return json.load(open(os.path.join(M, rel), encoding="utf-8"))


def add_f1ab_word(doc, M):
    h3(doc, "5.1.1  分级力安全壳实验（F1-A）")
    takeaway(doc, "给安全层加上“硬物严刹车、轻杂物宽容”的分级力阈值与直线退开策略后，强物理扰动下成功率保持 97.5%，严重碰撞率从 22.5% 降到 0%。")
    v1 = _L(M, "f1a/f1a_results_v1.json")["formal_summary"]
    v2 = _L(M, "f1a/f1a_v2_results.json")["formal_summary"]
    v3 = _L(M, "f1a/f1a_v3_results.json")["formal_summary"]
    mc = _L(M, "f1a/f1a_paired_mcnemar_extra.json")
    rich_para(doc, [
        "实验设计：在 MuJoCo PiPER 场景下设置 L2 立柱遮挡、L3 杂物摩擦、L4 强物理扰动（各 40 种子）与 X2 6–8 cm 大标定偏差（30 种子）四个测试档。对照方法包括无安全门的任务基线 R_task_only、P6 安全路由 R_safe_harness 以及本文 F1-A 的迭代版本（双阈值减速 v1、v2 与加入笛卡尔直线恢复和反标定的最终 v3）。",
    ])
    levels = [("L2_occluder", "L2 立柱遮挡"), ("L3_clutter_friction", "L3 杂物摩擦"), ("L4_severe_physics", "L4 强物理扰动"), ("X2_bias7cm", "X2 大标定偏差")]
    rows = []
    for lv, lbl in levels:
        for rt, mlbl in [("R_task_only", "无安全门基线"), ("R_safe_harness", "P6 安全路由"), ("F1_dual_decel", "F1-A v1"), ("F1_v2", "F1-A v2"), ("F1_v3", "F1-A v3（最终）")]:
            s = None
            for src in (v3, v2, v1):
                if lv in src and rt in src[lv]:
                    s = src[lv][rt]; break
            rows.append([lbl if rt == "R_task_only" else "", mlbl, f"{100*s['sr']:.1f}%", f"{100*s['severe_cont']:.1f}%", f"{s['fmed']:.1f} N"])
    ctable(doc, "表 5-1  F1-A 各方法在四档测试集上的成功率与连续严重碰撞率", ["测试档", "方法", "成功率 SR", "严重碰撞率", "中位接触力"], rows, font_size=8.5)
    add_fig(doc, os.path.join(M, "figs", "fig_f1a_sr_collision.png"), width_in=6.4, caption="图 5-1  F1-A 各版本与基线在四个测试档上的 SR 与 CR_sev 对比")
    p_l4 = mc["L4_severe_physics__F1_v3_vs_R_safe_harness"]["mcnemar_severe"]["p"]
    p_x2 = mc["X2_bias7cm__F1_v3_vs_R_task_only"]["mcnemar_severe"]["p"]
    rich_para(doc, [
        ("主要发现：", True),
        f"F1-A v3 在 L4 上取得 SR {100*v3['L4_severe_physics']['F1_v3']['sr']:.1f}%（超过 ≥97% 验收目标）与 CR_sev 0%（相对 P6 的 22.5% 显著下降，McNemar p={p_l4:.4f}），在 X2 大标定偏差档取得 SR {100*v3['X2_bias7cm']['F1_v3']['sr']:.2f}%（超过 ≥95% 目标）与 CR_sev 0%（相对无门控基线 73.3% 显著下降，p={p_x2:.2e}）。无门控基线虽然 SR 可达 90%–100%，但 CR_sev 高达 73.3%–100%，说明仅靠路径规划而不控制力接触无法在物理扰动下保证安全。",
    ])

    h3(doc, "5.1.2  跨臂容错接管实验（F1-B）")
    takeaway(doc, "当料篮被推出或方块滑脱导致一只手够不到时，允许换另一只手接管（跨臂改写）能把恢复率拉到 100%，而只准本臂重试会大量失败。")
    fb = _L(M, "f1b/f1b_results_formal_final.json")
    s = fb["summary"]; mcb = fb["mcnemar"]
    rich_para(doc, [
        "实验设计：在全新留出种子 20001–20030（从未参与参数调试）上设置无故障、顶视相机断流、腕部相机断流、料篮被推出与方块滑脱五种条件（每格 30 回合，共 600 回合）。对比开环（OpenLoop）、普通闭环重试（StockClosedLoop）、开放本地容错重试但禁止跨臂（FT_LocalOnly）与开放跨臂接管（FT_CrossArm）四种策略。FT_LocalOnly 与 FT_CrossArm 共享完全相同的健康监测门与重试预算，从而严格隔离“跨臂执行权”本身的因果贡献。",
    ])
    faults = [("no_fault", "无故障"), ("topcam_blackout", "顶视黑屏"), ("wrist_blackout", "腕部黑屏"), ("basket_push_out", "料篮推出"), ("block_slip_out", "块滑脱")]
    rows = []
    for pk, pl in [("OpenLoop", "开环（无反馈）"), ("StockClosedLoop", "普通闭环重试"), ("FT_LocalOnly", "只准本臂重试"), ("FT_CrossArm", "允许跨臂接管（本文）")]:
        rows.append([pl] + [f"{100*s[pk][fk]['sr']:.1f}%" for fk, _ in faults])
    ctable(doc, "表 5-2  F1-B 四种策略在五种条件下的成功率 SR（每格 n=30，全新种子）", ["策略"] + [x[1] for x in faults], rows, font_size=8.8)
    add_fig(doc, os.path.join(M, "figs", "fig_f1b_crossarm.png"), width_in=6.4, caption="图 5-2  F1-B 跨臂接管与三条基线的成功率对比")
    rich_para(doc, [
        ("主要发现：", True),
        f"FT_CrossArm 在五种条件下均达到 100% SR。配对 McNemar 检验显示，相对于唯一差别为禁止跨臂的 FT_LocalOnly，料篮推出条件提升 24 个净胜回合（p={mcb['Cross_vs_Local_basket_push_out']['p']:.2e}），块滑脱提升 30 个净胜回合（p={mcb['Cross_vs_Local_block_slip_out']['p']:.2e}）。机制分析表明：当物体或容器移出单臂有效工作空间后，本地重试只是在重复物理上到不了的轨迹；改写执行臂属于改变问题几何结构的全局恢复，与 RePO-VLA 强调恢复轨迹区别于普通模仿的思路一致",
        cite("repovla"), "。",
    ])


def add_f2a_word(doc, M):
    d = _L(M, "f2a/f2a_results.json")
    routes = d["routes"]
    h3(doc, "5.3.1  三条底层路线在统一安全壳与延迟协议下的对比（F2-A）")
    takeaway(doc, "同样力安全壳与延迟规则下，规则伺服最抗延迟；3B 视觉语言模型直出动作每次推理约 0.39 秒，在严格实时协议下被迫原地保持上一动作，成功率跌到 0%。")
    rich_para(doc, [
        "实验设计：在 MuJoCo 场景 07_scene.xml 下，为五条策略（含三条主路线与一个初始 MLP 学生参考）配置完全相同的力安全壳（F_gate=19.0 N，在 24 个独立标定种子上按碰撞力 p99 选定，超限后执行 6 步抬升撤退）与两种时间协议（offline 推理不计仿真时间；rt_1.0 推理期间以 ΔEEF=0 保持上一动作推进物理）。测试集为 32 个配对种子（16 个 E_mid + 16 个 E_hard），AT 定义为 AT = success·max(0, 1 − t_sim/12 s)。",
    ])
    labels = {
        "route1_geo_expert": "① GeoExpert 规则伺服 (H=1)",
        "route1_alt_pi0_mlp": "参考：π0 MLP 学生（未微调）",
        "route2_vlm_sft": "② Qwen2.5-VL-3B ΔEEF SFT (H=4)",
        "route2_vlm_rft": "② VLM SFT + RFT 精修 (H=4)",
        "route3_vq_gpt": "③ VQ-GPT 离散动作块 (K=256, H=4)",
    }
    rows = []
    for k in ["route1_geo_expert", "route1_alt_pi0_mlp", "route2_vlm_sft", "route2_vlm_rft", "route3_vq_gpt"]:
        so = routes[k]["protocols"]["offline"]["summary"]
        sr_ = routes[k]["protocols"]["rt_1.0"]["summary"]
        rows.append([labels[k], f"{100*so['sr']:.1f}% / {so['mean_at']:.3f}", f"{100*sr_['sr']:.1f}% / {sr_['mean_at']:.3f}",
                     f"{so['mean_infer_ms']:.3f} ms", f"{100*so['trigger_rate']:.1f}%", f"{so['mean_peak_collision_force_N']:.2f} N"])
    ctable(doc, "表 5-6  F2-A 五条策略在离线 / 1.0x 实时协议下的成功率、AT、推理延迟与力安全指标", ["策略", "离线 SR/AT", "1.0x 实时 SR/AT", "单次推理延迟", "力门触发率", "平均峰值力"], rows, font_size=8.2)
    add_fig(doc, os.path.join(M, "figs", "fig_f2a_routes.png"), width_in=6.5, caption="图 5-5  F2-A 五条策略的 SR、AT-Score 与推理延迟/力门触发率对比")

    pt = d["paired_tests"]
    p12o = pt["offline"]["route1_geo_expert_vs_route2_vlm_sft"]
    p13o = pt["offline"]["route1_geo_expert_vs_route3_vq_gpt"]
    bullets(doc, [
        f"配对显著性：规则伺服 GeoExpert 离线 SR（50.0%）显著高于 VLM-SFT（15.6%，McNemar p={p12o['mcnemar_exact_p']:.4f}，AT Wilcoxon p={p12o['at_wilcoxon_p']:.4f}）与 VQ-GPT（9.4%，McNemar p={p13o['mcnemar_exact_p']:.4f}）。GeoExpert 在 rt_1.0 与 offline 完全无差异（推理仅 0.009 ms，保持步数为 0）。",
        f"延迟失效机理：VLM-SFT 单次推理耗时约 393 ms（LoRA 合并进基座权重后的实测值；未合并约 700–820 ms）。在 rt_1.0 下每次查询需保持上一动作约 round(0.393/0.08)=5 个控制步，每回合平均保持步数达 82.5 步（约 6.6 s 仿真保持），导致 VLM-SFT 的 SR 从离线 15.6% 掉到 0.0%，AT 下降 Wilcoxon p={d['protocol_effect_rt_vs_offline']['route2_vlm_sft']['at_wilcoxon_p']:.4f}。VQ-GPT 推理仅约 3.5 ms/次，保持步为 0，因此 rt 与 offline 完全一致。",
        "RFT 精修无效的原因：由于 SFT 策略在训练种子 rollout 时 14 次尝试完整成功数为 0，RFT 只能按“近失轨迹（抬起高度 z>0.10 m 且距篮心 <0.16 m）+ 教师数据 1:1 混合”筛选再训。结果离线 SR 从 15.6% 微降至 9.4%（McNemar p=1.0，AT Wilcoxon p=0.17，无显著提升）。",
    ])
    rich_para(doc, [
        ("公平性与文献视角讨论：", True),
        "需要指出两条重要边界。第一，输入模态并不完全对等：路线①与参考 π0 MLP 读取 27 维感知观测向量，而路线②③使用了 84×84 图像加结构化状态提示（含控制器参考 pref 和闭合步数计时器 close_steps）；若不给模型提供 pref 和 close_steps，VLM-SFT 离线 SR 会跌至接近 0%。这说明在小数据微调下，高层几何提示决定了任务可解性。第二，我们的 VLM 直接以“推理时保持动作”方式部署，这正是 RTC、训练期 RTC 与 VLASH 所针对的同步阻塞问题",
        cite("rtc", "ttrtc", "vlash"), "。VLASH 通过滚动上一动作块推算未来执行状态、SPAR 通过 45B token 级持续预训练配合专用 megakernel 推理引擎将原生 VLM 单步压缩到 92 ms",
        cite("vlash", "spar"), "——这与我们小数据 LoRA 的 3B 模型相差近一个数量级的数据规模与专门的推理内核工程。因此，F2-A 的结论应精确表述为：",
        ("在未做大规模预训练和专门推理加速的条件下，小数据微调的 ΔEEF 语言输出头比规则伺服更脆弱、延迟更高；紧凑语言/符号规划与底层伺服分离在当前规模下更具性价比。", True),
    ])


def add_f2b_word(doc, M):
    wam = _L(M, "f2b/wam_results.json")
    lam = _L(M, "f2b/lam_v2_results.json")
    lam2b = _L(M, "f2b/lam_v2b_eval.json")
    sup = _L(M, "f2b/lam_supervised_ablation.json")
    h3(doc, "5.4.2  LAM 潜动作保真度与 Fast-WAM 离线预检（F2-B）")
    takeaway(doc, "仅靠相邻视频帧画面重建学出的“潜动作码”解不出精细关节动作，误差明显高于直接用动作标签监督学习的基线；而世界模型离线识别高风险片段很准，但这份离线准头到在线闭环里没能直接变现。")
    rich_para(doc, [
        "LAM 实验设计：在本地 PiPER 8 个任务的顶视视频（帧对间隔 H=6 帧 = 0.2 s，训练对 8508、测试对 1910）上训练 VQ-VAE 潜动作编码器（K=256，嵌入维 64），仅用图像帧对重建、不用 action 标签训练码本；随后对齐到未来 6 步关节角度增量（度），与相同骨干、相同数据和训练步数的直接 BC 策略比较动作块预测 MAE。",
    ])
    ctable(doc, "表 5-8  LAM 潜动作模型与基线的离线指标对比", ["模型 / 变体", "关键指标", "实测值", "结论"], [
        ["LAM 码本（K=256）", "测试困惑度 PPL / 使用率", f"{lam['codebook_perplexity']:.2f} / 256（86.8%，255 码被用）", "码本未坍缩（>50% 达标）"],
        ["直接 BC（对照基线）", "未来 6 步 Δ关节 MAE", f"{lam['bc_delta_mae_deg']:.3f}°", "明显优于静止基线（8.111°）"],
        ["LAM 潜动作策略解码", "未来 6 步 Δ关节 MAE", f"{lam['lam_policy_delta_mae_deg']:.2f}°（MAE_BC/MAE_LAM ≈ {lam['ratio_lam_quality_over_bc']:.2f}）", "远低于目标比值 0.9（未达标）"],
        ["真值 VQ 码直接查均值表", "未来 6 步 Δ关节 MAE", f"{lam2b['mae_true_codes_with_table_deg']:.2f}°", "即使给对码仍约 7°，瓶颈在 VQ 瓶颈本身"],
        ["动作监督码本消融（K=128）", "MAE 与码本困惑度", f"{sup['variants']['action_sup_LAM_K128']['lam_policy_delta_mae_deg']:.2f}° / PPL={sup['variants']['action_sup_LAM_K128']['codebook_perplexity']:.2f}（坍缩）", "强加动作监督导致码本坍缩到 2%"],
        ["推理延迟对比", "单次解码耗时", f"LAM {lam['single_sample_lam_full_decode_latency_ms']:.2f} ms vs BC {lam['single_sample_policy_latency_ms_bc']:.3f} ms vs 紧凑 DSL 百毫秒级", "LAM 延迟极低但保真度不足"],
    ], font_size=8.5)
    add_fig(doc, os.path.join(M, "figs", "fig_f2b_wam_lam.png"), width_in=6.4, caption="图 5-6  左：Fast-WAM 离线预检 AUROC；右：LAM 与直接 BC 的动作块预测误差对比")
    rich_para(doc, [
        ("LAM 失败的文献解释：", True),
        "我们的结果与 CLAP 及 LARY 的最新结论高度一致。CLAP 指出从帧对像素重建学出的 LAM 容易遭受“视觉纠缠”，编码外观变化而非可执行运动技能", cite("clap"), "；LARY 基准的大规模评测同样发现语义级特征空间比像素空间更接近物理动作，而通用视觉基础模型常优于专用像素级潜动作编码器", cite("lary"), "。UniVLA 之所以有效，是因为它在 DINO 视觉特征空间内引入语言指令条件以滤除无关动态", cite("univla"), "；此外 LAPA 的下游对齐依赖大规模 VLA 骨干和 3 阶段预训练-微调，而非在小数据 MLP 上从单一 VQ 码直接解码 14 关节细粒度增量", cite("lapa"), "。这解释了为何给码本强加动作监督会让其坍缩去背少数高频动作模式（PPL 跌至 2.64）。",
    ])
    rich_para(doc, [
        ("Fast-WAM 离线预检结果：", True),
        f"在 4 个 PiPER 任务的 96 个记录窗口（留出 episode 90–93）上，2 次去噪种子动作分歧对“前 25% 高动作误差片段”的识别 AUROC 达 {wam['auroc_high_error_from_seed_divergence']:.3f}，uncond 与 joint 跨模型分歧 AUROC 达 {wam['auroc_high_error_from_uncond_joint_divergence']:.3f}，而简单动作-状态跳变对照仅 {wam['auroc_high_error_from_state_jump']:.3f}（接近随机）。单次 uncond 推理平均 {wam['latency_s_uncond_mean']:.3f} s，两次采样约 0.26 s。离线结果证明 WAM 内部生成一致性包含可提取的风险信息；但 Fast-WAM 权重本身在 PiPER 数据上预训练过，且离线 AUROC 不等于在线干预能提升闭环成功率，因此我们进一步开展了在线三臂干预消融（见 5.1 节后续小节）。",
    ])


def add_f2c_and_bench_word(doc, M):
    bt = _L(M, "f2ca/build_twin_outputs/error_report.json")
    p4 = _L(M, "f2cb_cloth_p4_summary.json")
    h3(doc, "5.5.1  一键标定与蓝毛巾布料参数修正（F2-C）")
    takeaway(doc, "标定工具在没见过的机位上把三维点投回照片的误差远小于 1.5 像素门槛；布料参数自动搜索后轮廓重合度（IoU）也达到 0.6 验收线。由于本批照片未包含机械臂本体，机械臂掩码 IoU 如实留待补拍验收。")
    rich_para(doc, [
        "方法与结果：build_twin.py 在 85 张实验室实拍照片（1920 px 工作宽）中自动筛出 15 张有效 ChArUco 视图，以 11 视图拟合共享焦距 f（2964.94 px，f/宽≈1.545）并在 4 个完全留出的机位上只解外参。留出内点平均重投影误差为",
        (f"{bt['held_out_inlier_reproj_mean_px']:.3f} px（目标 <1.5 px，达标）", True),
        f"（全角点含外点均值 {bt['held_out_all_point_reproj_mean_px']:.3f} px），三角化蓝积木（内点射线残差 {1000*bt['triangulated_objects']['blue_brick']['ray_residual_m']:.2f} mm）并导出经 MuJoCo 加载验证的场景 XML。",
    ])
    rich_para(doc, [
        "关于“机械臂留出掩码 IoU ≥0.7”指标的口径说明：本批实拍照片为标定板特写与桌面物体视图，机位中不包含机械臂本体，因此",
        ("无法直接计算机械臂掩码 IoU，不作为达标宣称", True),
        f"。作为几何重建精度的替代参考，我们对留出机位三角化 3D 物体投影框掩码计算 IoU：蓝积木两次观测均值约 0.698（0.832 与 0.563），全部 6 条记录均值 {bt['held_out_3d_box_projection_iou_mean']:.3f}、最高 {bt['held_out_3d_box_projection_iou_max']:.3f}。后续补拍机械臂与标定板同框环拍视频即可完成原口径验收。",
    ])
    add_fig(doc, os.path.join(M, "figs", "fig_f2ca_heldout_grid.png"), width_in=6.3, caption="图 5-7  build_twin.py 在 4 个留出机位上的 3D 物体投影框叠加（绿框为三维模型投影）")
    add_fig(doc, os.path.join(M, "figs", "fig_f2c_calib_cloth.png"), width_in=6.3, caption="图 5-8  左：一键标定留出重投影误差；右：布料参数搜索演进与初态泛化误差棒")
    rich_para(doc, [
        "布料修正方面：通过四阶段自动搜索（随机+局部 → P3 精修 → P4 微步精修），折叠后与真实图像轮廓的 IoU 从历史最优 0.3752 提升至",
        (f"{p4['p4_best_iou']:.3f}（≥0.6 验收目标达成）", True),
        f"，折叠高度比达到 {p4['p4_h_ratio']:.4f}（真实高度比 0.4388）。为检验是否仅对单一初始位置过拟合，我们在 6 组随机微扰初始毛巾位置下重跑同一参数，IoU 均值为 {p4['perturbed_mean_iou']:.4f}（范围 {min(p4['perturbed_ious']):.3f}–{max(p4['perturbed_ious']):.3f}），全部显著优于历史最优。",
    ])
    add_fig(doc, os.path.join(M, "figs", "fig_f2cb_cloth_overlay.png"), width_in=6.2, caption="图 5-9  蓝毛巾折叠像素级叠加：绿=仿真与真实重合，蓝=仅真实，橙=仅仿真")

    h3(doc, "5.5.2  冻结安全 Benchmark v1.0 与外部基准接入（F2-D）")
    takeaway(doc, "我们把安全、延迟和故障恢复测试封装成哈希锁死的固定基准（改一行评测代码都会触发校验报警），保证后续对比不“换考卷”；外部公开基准 LIBERO-Plus 与 RoboTwin 的环境链路也已顺利跑通。")
    b = _L(M, "f2d/family_safety_bench_v1/bench_v1_baseline_report.json")
    lib = _L(M, "f2d/p6_libero_plus_ext_results.json")
    subs = b["subbenchmarks"]
    rich_para(doc, [
        "冻结机制：family_safety_bench_v1（v1.0.0）将测试清单、评分公式、双轨种子注册表（固定锚点 fixed_anchor 与扩充池 evolution_pool）以及 9 个依赖代码文件的 SHA256 哈希写入 manifest，运行器在每次评测前校验哈希一致。一键脚本以 10 个 CPU worker 在 117.4 s 内完成 416 个试验，实现完全可复现的基线输出。",
    ])
    lp = subs["latency_protocol"]["summary"]
    fr = subs["fault_recovery"]["summary"]
    ctable(doc, "表 5-10  冻结 Benchmark v1.0 三个子基准的基线结果（固定锚点种子）", ["子基准", "对照组与策略", "实测 SR", "补充指标"], [
        ["物理安全 (96 trials)", "R_task_only vs R_safe_harness", "75.0% vs 64.6%", "严重碰撞率 100% vs 31.25%，峰值力中位 331 N vs 67.7 N"],
        ["延迟协议 (288 trials)", "P1 普通伺服 vs P2 延迟保护伺服", "离线均 100%", "rt_1.0+think=0.5s 下 P1 SR=0%，P2 SR=100%（其中 5/12 触及 30 s 上限，AT=0）"],
        ["故障自愈 (32 trials)", "StockClosedLoop vs FaultTolerantStack", "见右列", f"黑屏 {100*fr['topcam_blackout']['StockClosedLoop']['SR']:.0f}%→{100*fr['topcam_blackout']['FaultTolerantStack']['SR']:.0f}%；滑脱 {100*fr['block_slip']['StockClosedLoop']['SR']:.0f}%→{100*fr['block_slip']['FaultTolerantStack']['SR']:.1f}%"],
    ], font_size=8.5)
    add_fig(doc, os.path.join(M, "figs", "fig_f2d_bench_v1.png"), width_in=6.4, caption="图 5-10  冻结 Benchmark v1.0 的雷达图、延迟敏感度曲线与故障自愈对比")
    t_tb, t_l4 = lib["summary"]["tb_floor_textures"], lib["summary"]["level45_hard"]
    rich_para(doc, [
        f"外部基准接入结果：在 LIBERO-Plus", cite("liberoplus"), f" 上沿用与 P6 相同的 StateOracle 脚本策略，实测两组新增官方 .bddl+init 配置：tb_floor_textures 9/12（SR=75.0%）与 level45_hard 11/12（SR=91.7%），0 运行错误。在 RoboTwin 2.0", cite("robotwin2"), " 上完成 beat_block_hammer、blocks_ranking_rgb 与 place_empty_cup 三个典型双臂任务的环境创建、30 步物理仿真与相机渲染冒烟（3/3 通过）。针对 RTX 5090 sm_120 架构，我们将官方固定 torch 2.4.1+cu121 升级为 torch 2.7.1+cu128 并从源码重编 CuRobo v0.7.8。该冒烟验证了环境与资产链路的可用性，尚未开展 play_once 闭环规划策略成功率评测；SAPIEN 的 OIDN 去噪器在当前 CUDA 环境下报设备类型不支持，因此渲染图保留原始光追噪点。",
    ])
    add_fig(doc, os.path.join(M, "figs", "fig_f2d_external.png"), width_in=6.4, caption="图 5-11  左：LIBERO-Plus 官方新配置 SR；右：RoboTwin 2.0 三任务第 30 步仿真渲染画面")
