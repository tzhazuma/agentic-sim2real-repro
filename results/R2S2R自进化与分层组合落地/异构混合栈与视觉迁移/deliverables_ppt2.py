# -*- coding: utf-8 -*-
"""PPT slides 7-12."""
import os
from ppt_helpers import blank_slide, add_bullets, add_box, add_pic_fit, add_table, NAVY, BLUE, DARK, GRAY, ACCENT, LIGHT_BG
from build_deliverables import BR, E1_DIR, E2_DIR, pct


def add_slides_7_12(prs, D, figs):
    # 7. Self-evo protocol
    s = blank_slide(prs, "自进化为什么这轮显著了：先修协议，再谈方法", page_no=7)
    add_table(s, ["设计项", "上一轮做法与问题", "本轮协议"], [
        ["初始检查点", "每轮从头重训 BC：同配方重训掉到 E_hard 74.2%、E_ood 60.7%（比 π0 低 14pp）", "所有种子与两组共享固定 π0（上轮 bc.pt），在其上增量微调"],
        ["数据生成机制", "在策略访问状态上贴专家动作标签（经典 DAgger）：实测把 87.8% 打到 20–70%", "reset-DAgger：定向采样初始条件，由同一专家脚本生成成功轨迹"],
        ["E vs U 差异控制", "探索噪声 PPO 在窄域上把策略打崩", "唯一差异是初始条件分布：E=70% 失败地图定向+30% 均匀，U=纯均匀"],
        ["预算控制", "数据量/轮次不完全对齐", "每轮 200 成功轨迹 / 8000 transition / 6 epochs / 完全相同的优化步数"],
        ["权重平滑与统计", "单次评测、种子方差 ±6–16pp 淹没差异", "EMA(decay=0.9) 输出平滑权重 + 5 个配对种子 + 固定独立测试集"],
    ], x=0.45, y=1.25, w=12.4, h=5.2, col_widths=[2.0, 5.0, 5.4], font_size=12.5, header_fs=13)

    # 8. E1 GT curves
    s = blank_slide(prs, "自进化结果（GT 状态输入）：收益稳定显著，E 前期收敛更快", page_no=8)
    add_pic_fit(s, os.path.join(BR, "figs", "fig_e1_gt_curves.png"), 0.35, 1.05, 12.65, 4.3)
    g = D["e1_gt"]
    r3E = g["rounds"]["3"]["E"]; r3U = g["rounds"]["3"]["U"]; pi0 = g["pi0"]
    add_bullets(s, [
        ("跨种子 std 缩到 0.13–1.39pp（上轮 ±6–16pp），终于能分辨 1pp 量级的差异", 0, True, NAVY),
        (f"第 3 轮 E_hard：U {pct(r3U['E_hard']['mean'])} vs E {pct(r3E['E_hard']['mean'])}（π0 {pct(pi0['E_hard'])}，专家上限 96.8%）；E_ood：U {pct(r3U['E_ood']['mean'])} vs E {pct(r3E['E_ood']['mean'])}（π0 {pct(pi0['E_ood'])}）", 0, False, DARK),
        ("结论：失败定向 E 用更少的轮次到达平台（第 1 轮 +3.16pp / +4.47pp，p=0.0007 / 0.0015）；第 3 轮 U 追平，稳态差异不显著。相对 π0 两组提升均 p<1e-4。", 0, True, ACCENT),
    ], x=0.5, y=5.35, w=12.3, h=1.95, font_size=14)

    # 9. Scene evolution + robustness
    s = blank_slide(prs, "场景难度与失败模式共同演化，朝向鲁棒性增强", page_no=9)
    add_pic_fit(s, os.path.join(E1_DIR, "figs", "fig4_difficulty_ladder.png"), 0.35, 1.2, 6.5, 4.1)
    add_pic_fit(s, os.path.join(E1_DIR, "figs", "fig2_scene_failure_evolution.png"), 6.85, 1.2, 6.15, 4.1)
    rb = D["e1_gt"].get("robustness_5seeds", {}).get("rob_yaw_L3", {})
    add_bullets(s, [
        ("难度阶梯 D(1.0) 处固定 π0 掉到约 85%，自进化后 E / U 保持在 94% 左右（左图）", 0, False, DARK),
        ("E 的失败地图焦点从左侧边缘块位置（失败率 87%→13%）转向高偏航角（平均 |yaw| 24.7°→29.2°）；策略在自选困难批次上的成功率 0.52→0.79→0.85（右图）", 0, False, DARK),
        (f"最高档朝向扰动 L3 下：E 平均 {pct(rb.get('E_mean'))} 显著优于 U 的 {pct(rb.get('U_mean'))}（配对 p={rb.get('E_vs_U_p',0.013):.4f}，π0 为 94.17%）", 0, True, ACCENT),
    ], x=0.5, y=5.4, w=12.3, h=1.9, font_size=14.5)

    # 10. Pure vision transfer + obs noise FT
    s = blank_slide(prs, "纯视觉迁移：自进化收益部分迁移，瓶颈转移到视觉估计误差", page_no=10)
    if figs.get("vision_policy"):
        add_pic_fit(s, figs["vision_policy"], 0.35, 1.05, 12.65, 4.5)
    b = D["bc_vis_full"]; pi0 = D["e1_gt"]["pi0"]
    fvs_p = os.path.join(BR, "final_vision_summary.json")
    evo_line = None
    if os.path.exists(fvs_p):
        import json as _j
        fvs = _j.load(open(fvs_p, encoding="utf-8"))
        eo = fvs.get("E_ood", {})
        eu, uu = eo.get("groups", {}).get("E", {}), eo.get("groups", {}).get("U", {})
        if eu.get("mean") is not None and uu.get("mean") is not None and eo.get("groups", {}).get("E", {}).get("n_seeds") == 5:
            evo_line = f"5种子纯视觉 E_ood：U {pct(uu['mean'])} / E {pct(eu['mean'])}（基线 {pct(eo['bc_init_sr'])}；合并McNemar E p={eu['pooled_mcnemar_vs_bc_init']['p']}，U p={uu['pooled_mcnemar_vs_bc_init']['p']}）"
    lines = [
        (f"同一策略在 GT 状态输入 vs 严格纯视觉输入下：E_mid {pct(pi0.get('E_mid'))}→{pct(b.get('E_mid'),2)}，E_hard {pct(pi0.get('E_hard'))}→{pct(b.get('E_hard'),2)}，E_ood {pct(pi0.get('E_ood'))}→{pct(b.get('E_ood'),2)}", 0, True, ACCENT),
        ("观测噪声微调结论：只在窄分布基础演示上加噪会伤宽分布（如 baseOnly 变体 E_hard 降到 59%）；把噪声微调叠加在含广域数据的自进化权重上才提升 OOD（E_r3+noiseFT 的 OOD 达 61.3%，基线 48.8%，但 n=80 下 McNemar p=0.099 尚未过 0.05）", 0, False, DARK),
        ("机理：限制纯视觉策略的不是零均值白噪声，而是夹持锁定的固定偏移与遮挡帧等系统性误差——下一步应做视觉在环 DAgger", 0, True, NAVY),
    ]
    if evo_line:
        lines.insert(1, (evo_line, 0, True, BLUE))
    add_bullets(s, lines, x=0.5, y=5.45, w=12.3, h=1.95, font_size=13.5)

    # 11. Planner comparison
    s = blank_slide(prs, "分层组合落地 I：顶层规划器选谁？LoRA 与 qwen3-vl 都很强", page_no=11)
    if figs.get("planner_60"):
        add_pic_fit(s, figs["planner_60"], 0.4, 1.15, 7.4, 4.2)
    add_table(s, ["模型", "60任务 语法/语义", "50双臂任务 语义", "token/延迟特点"], [
        ["Llama-3.1-8B LoRA", "100% / 100%", "100%（精确匹配也100%）", "23.5–32 token；批推理 0.23–0.42s/条"],
        ["qwen3-vl-4b 零样本", "100% / 100%", "未测（现有 8000 端点在线）", "HTTP 均值延迟约 5.2s（含并发排队）"],
        ["Llama-3.1-8B 基座", "61.7% / 55%", "14% 语义（28% 语法）", "29–43 token；常乱加步骤/错容器类型"],
    ], x=0.55, y=5.45, w=12.2, h=1.6, col_widths=[2.8, 2.5, 3.0, 4.0], font_size=11.5, header_fs=12)
    add_box(s, 8.0, 1.35, 4.8, 3.85, "推理资源与部署实测", [
        "LoRA 权重 83.9 MB（r=16）",
        "148 GPU0 短时批处理：",
        "• 峰值显存 17.92 GB alloc",
        "  19.16 GB reserved（<20GB）",
        "• 50 条生成共 20.7s，0.415s/条",
        "• 跑完进程退出显存释放",
        "• 不占用原有 vLLM 服务",
    ], fs_t=16, fs_b=13.5)

    # 12. E2 full stack results
    s = blank_slide(prs, "分层组合落地 II：双臂全栈端到端（VLM→DSL→规则→视觉伺服）", page_no=12)
    add_pic_fit(s, os.path.join(E2_DIR, "figs", "fig_success_overall.png"), 0.35, 1.05, 6.4, 3.75)
    add_pic_fit(s, os.path.join(E2_DIR, "figs", "fig_success_by_category.png"), 6.75, 1.05, 6.25, 3.75)
    add_table(s, ["指标", "B1 VLM+开环", "B2 / H_full 闭环", "提升"], [
        ["干净成功率（50 条）", "80%", "100% (50/50)", "+20 pt"],
        ["干扰成功率（50 条）", "66%", "96% (48/50)", "+30 pt"],
        ["跨臂交接（40 次合计）", "0/40", "38/40（95%）", "+95 pt"],
        ["平均单任务仿真时间", "8.40 s", "9.54–9.69 s（观测 1.0→3.6 次）", "+13~15%"],
    ], x=0.55, y=4.85, w=12.2, h=2.2, col_widths=[3.6, 2.8, 3.6, 1.8], font_size=12.5, header_fs=12.5)
