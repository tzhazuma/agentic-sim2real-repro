# -*- coding: utf-8 -*-
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from docx_helpers import h1, h2, bullets, para
from academic_docx import h3, rich_para, ctable
from academic_refs import REFS, cite, ref_line
from ppt_helpers import blank_slide, add_bullets, add_box, add_table
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT


def add_back_word(doc, M, ctx):
    h1(doc, "6  讨论（Discussion）")
    h2(doc, "6.1  核心结论的横向综合：Harness 进化与权重进化各有明确适用域")
    rich_para(doc, [
        "参照 Physical RSI 关于“外部执行框架（harness）更新”与“模型内部权重更新”的分层定义", cite("prsipaper"), "，本文两类实验给出了互补而清晰的证据。一方面，在 Harness 层进行结构化改进（分级力门控、笛卡尔直线避障、跨臂改写接管、延迟保护门控）具有确定性高、推理开销极小、可解释性强的优势：F1-B 在零污染测试种子上以跨臂改写把越界故障从几乎全败恢复到 100%，这正呼应了 AtomHarness 仅通过原子级框架调度就能在不微调冻结模型的情况下提升 48 个百分点的观察", cite("atomharness"), "。",
    ])
    rich_para(doc, ctx.get("stack_discussion", ""))

    h2(doc, "6.2  主要失败模式与负面结果的归因总结")
    ctable(doc, "表 6-1  未达预期实验的归因汇总及文献对应", ["实验 / 指标", "观察到的现象", "归因解释与文献支撑"], ctx["failure_table_rows"] and ctx["failure_table_rows"] or [], font_size=8.6)

    h2(doc, "6.3  有效性威胁（Threats to Validity）")
    rich_para(doc, [
        ("（1）内部有效性：", True),
        "部分子实验样本量较小（F1-D 初始协议部分格子仅 1–2 个种子，OCR 扩展补齐后每格为 n=3 仍属小样本，P0-1 故障自愈每格 8 种子），格子内的 100% 与 50% 差异未必具统计显著性；我们已对所有关键对比明确给出 McNemar 检验 p 值以区分显著变化与噪声。F1-A 的 v1→v3 算法演进参考了测试集失败归因，尽管超参数在独立校准种子上选定，仍可能存在对测试分布的机制层面适配，因此本文同时透明列出了 v1、v2、v3 演进与 P0-1 在新分布上的表现。",
    ])
    rich_para(doc, [
        ("（2）构念有效性：", True),
        "同名指标在不同平台口径不同（三种 AT-Score 定义已在表 4-3 中明确区分；F1-D 各回合因 `--steps` 预算不同导致墙钟 AT 上限 H 存在差异）。F2-A 三条路线的输入模态并非纯像素端到端同条件（规则伺服读取 27 维感知观测向量，VLM 与 VQ 读取图像加状态提示），因此 F2-A 衡量的是整套工程策略形态在当前条件下的表现。规则数值核对后处理属于显式符号逻辑与神经模型的混合系统，我们已将其指标与模型纯输出严格分列。",
    ])
    rich_para(doc, [
        ("（3）外部有效性：", True),
        "本轮全部实验均在仿真环境（MuJoCo 与 Isaac Sim）及仿真数据集内完成，未进行真机物理部署。真实机器人上还存在伺服跟踪延迟、相机标定温漂、物体柔性/表面摩擦各向异性等未建模误差；Fast-WAM 权重本身在 PiPER 数据上预训练过，其预检 AUROC 在跨任务未知分布上能否保持仍需验证。因此本文结论主要适用于分层控制架构设计原则与仿真内 R2S2R 自进化机制，真机上的最终迁移效果需通过后续真机闭环实验检验。",
    ])

    h1(doc, "7  结论与未来工作（Conclusion & Future Work）")
    rich_para(doc, ctx["conclusion_summary"])
    h2(doc, "7.1  下一阶段真机闭环与算法改进路线")
    bullets(doc, [
        "P1-1 真机同框标定与孪生精确拟合：在实验室用机械臂与 ChArUco 标定板同框环拍 20–30 张照片或一段视频，重跑 build_twin.py，按原口径验收机械臂掩码 IoU ≥0.7 并精确拟合双臂基座外参。",
        "P1-2 规划输出层的定点与异步执行融合：本文原子整数坐标编码已在离散规划层验证 100% 干净重载精度与 ≤11 token 压缩，下一步将该原子化思想推广到 ΔEEF 连续轨迹控制块（结合 FAST/BEAST 动作 token 化），并接入训练期 RTC 或 VLASH 式未来状态前推机制，消除推理时的被动保持滞后",
        "P1-3 真机失败驱动闭环：把真机失败轨迹回传数字孪生，由云端视觉语言模型做因果归因（参考 F4R 与 EmbodiRSI 流程），在数字孪生中定向重建失败条件并生成纠错轨迹进行 SFT/RL 后训练；评测严格区分固定锚点集（永不动）与扩充池，采用 RoboRSIBench 式隔离考试协议验证泛化而非记忆。",
        "P2  安全延迟基准扩展：把 FaultTolerantStack、WAM 预检门和不同底层策略统一放进冻结的 family_safety_bench_v1 与 RUABench 更多任务族中，绘制完整的三维（SR–延迟–碰撞安全）Pareto 前沿。",
    ])

    # References
    doc.add_page_break()
    h1(doc, "参考文献（References）")
    rich_para(doc, "以下文献均按正文引用顺序编号，全部已在公开 arXiv 官方页面核对题名、作者与年份，并附可直接访问的开放预印本链接。", size=9.5)
    for i, r in enumerate(REFS, 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.left_indent = docx_in(0.25)
        p.paragraph_format.first_line_indent = docx_in(-0.25)
        from docx_helpers import set_run_font
        run = p.add_run(ref_line(i, r))
        set_run_font(run, size=9.0)


def docx_in(x):
    from docx.shared import Inches
    return Inches(x)


def add_back_ppt(prs, M, pg, ctx):
    s = blank_slide(prs, "讨论（一）：失败归因与机理总结", "未达标与负面结果同样揭示了系统机制的重要规律", pg); pg += 1
    add_table(s, ["实验 / 现象", "归因结论", "对应文献视角"], ctx["ppt_fail_rows"] and ctx["ppt_fail_rows"] or [], x=0.35, y=1.3, w=12.65, h=5.4, col_widths=[2.8, 5.3, 4.55], font_size=10.5, header_fs=12)

    s = blank_slide(prs, "讨论（二）：有效性威胁（Threats to Validity）", "对结论边界保持诚实与清晰，避免过度外推", pg); pg += 1
    add_box(s, 0.55, 1.35, 3.9, 5.2, "内部有效性", [
        "部分子实验样本量小（F1-D 初始 n=1–2、OCR 扩展后每格 n=3、故障自愈 n=8）：已用 McNemar p 值区分噪声与显著差异",
        "F1-A 机制迭代参考过测试失败归因：已公开演进表并在 P0-1 新种子域上独立检验",
        "F1-D 不同策略的 --steps 预算略有差异，影响官方 AT 分母，正文已注明",
    ], fs_t=18, fs_b=14)
    add_box(s, 4.72, 1.35, 3.9, 5.2, "构念有效性", [
        "三种 AT 定义口径不同（已在设置表明确区分，跨平台不直接比 AT）",
        "F2-A 路线①用观测向量而②③用图像+状态提示，非纯像素端到端同条件",
        "规则核对后处理是“神经模型+符号规则”混合系统，指标与模型裸输出严格分列",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=18, fs_b=14)
    add_box(s, 8.88, 1.35, 3.9, 5.2, "外部有效性", [
        "本轮全部在无真机现场的仿真环境验证；真机伺服摩擦与视觉延迟更复杂",
        "Fast-WAM 在 PiPER 数据上预训练过，跨未知任务预检泛化待验证",
        "原子整数坐标编码在小数/厘米级规划上验证有效，扩展到连续关节空间需结合 FAST/BEAST 类动作 token 化进一步研究",
    ], fs_t=18, fs_b=14)

    s = blank_slide(prs, "结论与下一步工作（Conclusion & Future Work）", "以固定锚点双轨评测和确定性安全 Harness 为底座，推进真正的真机 R2S2R 闭环", pg); pg += 1
    add_box(s, 0.55, 1.35, 12.2, 2.2, "核心结论", ctx["ppt_concl_lines"], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=18, fs_b=14)
    add_box(s, 0.55, 3.8, 3.9, 2.95, "P1  真机标定与部署", [
        "机械臂+标定板同框环拍，补齐机械臂 IoU≥0.7 原口径验收",
        "真机部署原子紧凑规划+力安全壳+跨臂容错",
        "采集真机失败轨迹回传仿真",
    ], fs_t=17, fs_b=13)
    add_box(s, 4.72, 3.8, 3.9, 2.95, "P1  抗延迟与轨迹解码", [
        "把原子整数编码推广到 ΔEEF 轨迹 token 化（结合 FAST/BEAST）",
        "接入训练期 RTC 或 VLASH 未来状态前推消除保持滞后",
    ], fs_t=17, fs_b=13)
    add_box(s, 8.88, 3.8, 3.9, 2.95, "P2  失败归因自进化闭环", [
        "云端 VLM 对失败视频做因果归因（参考 F4R/EmbodiRSI）",
        "定向重建失败条件并共训 + RL 后训练",
        "Playground 训练与隔离 Exam 评测分离，防记忆冒充泛化",
    ], fs_t=17, fs_b=13)

    # References slides (2 slides, 15 per slide)
    half = 15
    for part, sub in ((0, "共 29 篇文献，均经 arXiv 官方页面核实，完整链接见 Word 报告"), (1, "文献 [16]–[29]（续）")):
        title_txt = "参考文献（一）：核心文献 [1]–[15]" if part == 0 else "参考文献（二）：文献 [16]–[29]"
        s = blank_slide(prs, title_txt, sub, pg); pg += 1
        start_i = 1 if part == 0 else 16
        items = REFS[(part * half):(part * half + half)]
        cols = 2 if len(items) > 8 else 1
        if cols == 1:
            lines = []
            for k, r in enumerate(items):
                lines.append(f"[{start_i + k}] {r['authors'].split('(')[0][:22]} ({r['year']}). {r['title'][:58]}... {r['venue'].split('/')[0] if '/' in r['venue'] else r['venue']}")
            add_bullets(s, lines, x=0.5, y=1.2, w=12.3, h=5.9, font_size=10.5)
        else:
            for c in range(2):
                chunk = items[c*8:(c+1)*8]
                lines = []
                for k, r in enumerate(chunk):
                    num = start_i + c*8 + k
                    short_title = r["title"] if len(r["title"]) <= 44 else r["title"][:42] + "…"
                    lines.append(f"[{num}] {r['authors'].split(',')[0]} et al. ({r['year']}). {short_title}. {r['venue'].split(' / ')[-1]}")
                add_bullets(s, lines, x=0.4 + c*6.4, y=1.2, w=6.2, h=5.9, font_size=11)
    return pg
