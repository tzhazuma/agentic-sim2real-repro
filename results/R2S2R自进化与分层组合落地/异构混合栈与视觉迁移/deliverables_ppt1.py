# -*- coding: utf-8 -*-
"""PPT slides 1-6."""
import os
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from ppt_helpers import blank_slide, add_bullets, add_box, add_pic_fit, add_table, NAVY, BLUE, DARK, GRAY, WHITE, ACCENT
from build_deliverables import BR, E3_DIR, pct


def add_slides_1_6(prs, D, figs):
    # 1. Cover
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    bar = s.shapes.add_shape(1, Inches(0.8), Inches(2.0), Inches(0.14), Inches(2.2))
    bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0xF3, 0x9C, 0x12); bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(1.15), Inches(1.95), Inches(11.2), Inches(1.6))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "R2S2R 自进化与分层组合落地"
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(44); r.font.bold = True; r.font.color.rgb = WHITE
    p2 = tb.text_frame.add_paragraph(); p2.space_before = Pt(10)
    r2 = p2.add_run(); r2.text = "免实验室物理标定的视觉伺服 · 5 种子低方差自进化 · 异构底层分层组合实测"
    r2.font.name = "Microsoft YaHei"; r2.font.size = Pt(20); r2.font.color.rgb = RGBColor(0xCF, 0xDF, 0xF6)
    tb2 = s.shapes.add_textbox(Inches(1.15), Inches(4.5), Inches(11.0), Inches(1.4))
    tf = tb2.text_frame
    for i, t in enumerate([
        "数据与训练平台：本地 MuJoCo 4.1 真实物理 + 148 / 149 RTX 5090 服务器",
        "全部数字来自真实仿真与真实模型推理；视觉控制回路零真值坐标输入",
        "2026-12-28",
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        rr = p.add_run(); rr.text = t; rr.font.name = "Microsoft YaHei"; rr.font.size = Pt(15); rr.font.color.rgb = RGBColor(0xB9, 0xCC, 0xE8)

    # 2. Goal & lab-free constraint
    s = blank_slide(prs, "本轮目标与约束：不在实验室，也能闭环自进化", page_no=2)
    add_box(s, 0.55, 1.25, 5.95, 2.4, "约束：没法去实验室“量尺子”", [
        "原建议第 1 条是用尺子量 ChArUco 板边长做物理手眼标定。",
        "本轮改走算法替代路线：用固定在机械法兰上的腕部相机做",
        "眼在手上（eye-in-hand）相对视觉伺服，只依赖机械固定外参。",
    ], fs_t=17, fs_b=14)
    add_box(s, 6.85, 1.25, 5.95, 2.4, "两条主线落地并最终合并", [
        "① 自进化继续做：修正上轮种子方差过大问题，5 种子严格配对",
        "   验证失败定向采样 E vs 均匀采样 U，并追踪场景难度演化。",
        "② 分层组合落地：VLM→紧凑 DSL→规则引擎→异构底层技能，",
        "   把自进化训练出的策略作为神经技能接进分层混合栈。",
    ], fs_t=17, fs_b=14)
    add_table(s, ["本轮模块", "验证平台", "核心问题", "规模"], [
        ["E3 免标定相对视觉伺服", "本地 MuJoCo", "全局标定偏差能否不靠现场标定消除？", "550 次配对试验"],
        ["E1 低方差自进化", "149 RTX 5090 + 20 CPU 进程", "同预算失败定向是否更快、收益是否显著？", "5种子×2组×3轮+鲁棒性"],
        ["E2 双臂全栈分层系统", "148 LoRA 推理 + 本地 MuJoCo", "紧凑 DSL 规划接闭环控制端到端多强？", "400 条真实物理 episode"],
        ["异构底层混合栈", "本地 MuJoCo + 严格纯视觉策略", "神经策略与规则伺服如何路由与互备？", "60 任务 × 多策略版本"],
    ], x=0.55, y=3.95, w=12.25, h=2.9, col_widths=[3.0, 3.0, 4.3, 2.2], font_size=12.5)

    # 3. Architecture
    s = blank_slide(prs, "全栈架构：把自进化模型接入分层 Harness，而不是两张皮", page_no=3)
    add_pic_fit(s, os.path.join(BR, "figs", "arch_hybrid_evo.png"), 0.4, 1.0, 12.5, 5.95)

    # 4. E3 principle
    s = blank_slide(prs, "免实验室标定原理：眼在手上相对视觉伺服", "只用机械固定外参 + 编码器 FK，不用顶视相机到桌面的全局标定", page_no=4)
    add_bullets(s, [
        ("测量坐标系从“世界系”换成“夹爪 TCP 局部系”", 0, True, NAVY),
        ("腕部相机与 TCP 同连在法兰上：R_REL=diag(1,-1,-1)、P_REL=[0,0,-2mm]、fy=240px", 1, False, DARK),
        ("反算只依赖内参与机械安装常数，不需要知道桌面或相机在世界里的精确位置", 1, False, DARK),
        ("顶视相机的有偏结果只用于初始悬停粗定位；精对准全靠腕部闭环迭代", 0, True, NAVY),
        ("比例与距离：高度差由本体 FK 已知，像素偏移×深度/焦距直接换算成末端位移修正", 1, False, DARK),
        ("目标超出视野时的找回：局部环绕搜索（半径 4cm / 8cm 共 16 个候选点）", 0, True, NAVY),
        ("离线自检精度：解析往返误差 0.000 mm；真实渲染反算平均误差 0.145 mm（最大 0.245 mm）", 0, True, ACCENT),
        ("注入额外 2 mm 固定安装外参误差后，闭环抓取对准误差仍稳定在约 2.5 mm", 1, False, DARK),
    ], x=0.6, y=1.35, w=12.1, h=5.6, font_size=17.5)

    # 5. E3 results
    s = blank_slide(prs, "免实验室标定结果：全局偏差 5 cm、比例误差 15% 仍全对", page_no=5)
    add_pic_fit(s, os.path.join(E3_DIR, "figs", "fig_success_vs_offset.png"), 0.35, 1.1, 7.8, 5.6)
    e3 = D["e3"]
    rows = []
    if e3:
        for k in sorted(e3["experiment_A"]["G1"].keys(), key=lambda x: float(x)):
            g1, g2 = e3["experiment_A"]["G1"][k], e3["experiment_A"]["G2"][k]
            rows.append([f"{float(k)*100:.1f} cm", f"{g1['n_success']}/{g1['n']}", f"{g2['n_success']}/{g2['n']}", f"{g2['grasp_align_err_mm']['mean']:.2f} mm"])
    add_table(s, ["全局偏差", "G1 开环", "G2 相对伺服", "G2 对准误差"], rows, x=8.1, y=1.3, w=4.85, h=4.1,
              col_widths=[1.2, 1.1, 1.2, 1.5], font_size=11.5, header_fs=11.5)
    add_bullets(s, [
        ("G1 的 50% 临界点：平移 30.6 mm、比例尺 1.125", 0, True, ACCENT),
        ("比例误差 1.15 时 G1 0/25，G2 25/25", 0, True, DARK),
        ("G2 在全部 275 个扫描试验中 275/275 成功", 0, True, ACCENT),
    ], x=8.1, y=5.45, w=4.8, h=1.6, font_size=13.5)

    # 6. E3 demo C keyframes
    s = blank_slide(prs, "找回过程实录：全局偏差 5 cm，块一开始不在腕部视野里", page_no=6)
    add_pic_fit(s, os.path.join(E3_DIR, "figs", "fig_C_keyframes.jpg"), 0.35, 1.05, 12.6, 5.2)
    add_bullets(s, [
        ("流程：腕部局部搜索第 5 个悬停点锁定目标 → 4 次伺服观测残差 24.5→6.8→3.8→3.5 mm → 对准误差 2.78 mm 抓取 → 篮子拟合 → 落点误差 5.6 mm 成功入篮；同一初始偏差的 G1 对准误差 49.3 mm 抓空。", 0, False, DARK),
        ("边界：初始接近仍参考有偏全局估计，可容忍上限约为腕部局部搜索半径（约 9–10 cm），超出该范围先粗扫桌面即可。", 0, False, GRAY),
    ], x=0.55, y=6.2, w=12.2, h=1.15, font_size=13)
