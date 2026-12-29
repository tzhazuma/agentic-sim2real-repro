# -*- coding: utf-8 -*-
import os, sys, json
from docx.enum.text import WD_ALIGN_PARAGRAPH
import docx_helpers as dh
import ppt_helpers as ph
from docx_helpers import h1, h2, para, bullets, table, add_fig
from ppt_helpers import blank_slide, add_bullets, add_box, add_table, LIGHT_BG, BLUE, NAVY, ACCENT

import word_chapters_done as wd
import ppt_slides_done as pd
import word_chapter_f1c as w1c
import word_chapters_tail as wt
import ppt_slides_tail as pt

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
OUT_DOCX = r"C:\Users\tzh03\Downloads\R2S2R_F1_F2实验完成报告.docx"
OUT_PPTX = r"C:\Users\tzh03\Downloads\R2S2R_F1_F2实验汇报.pptx"


def load_acc():
    return json.load(open(os.path.join(M, "acceptance_summary.json"), encoding="utf-8"))


def build_word(acc):
    doc = dh.new_doc()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = dh.Pt(70)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Real2Sim2Real 自进化链路\nF1 / F2 阶段实验完成报告")
    dh.set_run_font(r, size=26, bold=True, color=(0x1B, 0x2A, 0x4A))

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = dh.Pt(16)
    r2 = p2.add_run("覆盖 F1-A ~ F1-E 与 F2-A ~ F2-D 共 9 个工作包的真实实验、对照与改进结论")
    dh.set_run_font(r2, size=13, color=(0x2E, 0x6F, 0xC9))

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p3.paragraph_format.space_before = dh.Pt(30)
    r3 = p3.add_run("2026 年 12 月 29 日\n承接《R2S2R全项目总结与未来规划报告》F1/F2 路线图\n所有指标均由真实仿真与真实权重实验产生，未达标项原样保留")
    dh.set_run_font(r3, size=11, color=(0x5A, 0x66, 0x76))
    doc.add_page_break()

    h1(doc, "第 1 章 项目背景、验收总表与测试纪律")
    h2(doc, "1.1 本阶段在全链路中的位置")
    para(doc, "本项目的长期目标是打通“Real2Sim2Real（R2S2R）+ 自进化”全链路：用户只需用手机扫描家庭环境并在桌面放一块标定板，就能自动在仿真里重建数字孪生（Real2Sim）；在仿真中用参数化场景扩充、力安全壳、跨臂容错和底层策略后训练让模型能力提升（Sim）；最后把规划与执行栈部署回真机，并用真机失败反馈修正场景与模型（Sim2Real 闭环）。")
    para(doc, "此前 P1–P6 阶段已经验证了位置外推场景扩充、紧凑技能 DSL 规划、力门控安全路由与故障自愈原型，同时也留下了明确短板：L4 强物理扰动下严重碰撞仍有 22.5%、X2 大偏差下安全路由成功率掉到 76.7%、料篮推移与块滑脱后本地恢复不足、紧凑 DSL 在新句式上泛化掉点、以及缺少统一延迟与安全评测协议和三条底层路线的同条件对比。F1 与 F2 路线图正是针对这些短板拆出的 9 个工作包（F1-A~F1-E 侧重安全壳与协同进化，F2-A~F2-D 侧重分层底层模型、一键标定与物理参数、Benchmark 与外部基准接入）。本轮因暂无真机现场条件，全部在 MuJoCo、Isaac Sim / RUABench、LIBERO-plus、RoboTwin 以及 PiPER 实拍照片与视频上完成实验验证。")

    h2(doc, "1.2 九个工作包验收对照总表")
    acc_rows = [[x["id"], x["target_short"], x["measured_short"], x["verdict"]] for x in acc["items"]]
    table(doc, ["编号", "原量化验收目标（摘要）", "本轮实测结果（摘要）", "判定"], acc_rows, font_size=8.3)
    para(doc, acc.get("overall_note", ""), size=9.5, bold=True)

    h2(doc, "1.3 贯穿全文的测试与统计纪律")
    bullets(doc, [
        "校准/调参种子与正式测试种子分离：凡涉及超参选择的工作包均在独立校准种子上选参，正式报告主结果在固定测试种子（F1-B 额外采用全新未污染种子 20001–20030）上产生。",
        "严格防数据泄漏：F1-C 新测试集 200 条与 SFT 训练模板、原测试集模板零重叠（脚本核验重叠数为 0）；F1-D、F2-D 使用官方协议与冻结测试清单。",
        "干净重载为准：F1-C 发现过“训练内存中评测 99%、保存重载后仅 78.5%”的不一致现象，因此语言模型类指标一律以落盘后全新权重加载（method B 直接权重加性注入）的评测数字为准，内存态数字仅作对照并明确标注。",
        "配对显著性检验：同种子/同样本比较统一用双侧精确 McNemar 检验（二项分布 p 值）；p 极小时用科学计数法如实写出（如 1.19e-7），不写伪精确或夸大结论。",
        "指标口径透明：任何替代指标（例如 F2-C 因照片无同框机械臂而用 3D 物体投影 IoU 替代机械臂掩码 IoU；F2-B 用离线动作块 MAE 代理评估 LAM 下游）都在正文显著位置说明，不混作原口径达标。",
    ])

    # Main chapters in exact chapter order
    wd.add_f1a_word(doc, M)     # 第 2 章
    wd.add_f1b_word(doc, M)     # 第 3 章
    w1c.add_f1c_word(doc, M)    # 第 4 章

    import word_chapters_rest as wr
    wr.add_f1d_word(doc, M)     # 第 5 章
    wd.add_f1e_word(doc, M)     # 第 6 章
    wr.add_f2a_word(doc, M)     # 第 7 章
    wd.add_f2b_word(doc, M)     # 第 8 章
    wd.add_f2c_word(doc, M)     # 第 9 章
    wr.add_f2d_word(doc, M)     # 第 10 章
    wt.add_tail_word(doc)       # 第 11–13 章

    doc.save(OUT_DOCX)
    return OUT_DOCX


def build_ppt(acc):
    prs = ph.new_prs()
    figs = os.path.join(M, "figs")
    # Slide 1: Cover
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = NAVY
    bar = s.shapes.add_shape(1, 0, ph.Inches(2.05), prs.slide_width, ph.Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = ph.RGBColor(0x2A, 0xA8, 0x76) if hasattr(ph, "RGBColor") else BLUE; bar.line.fill.background()
    tb = s.shapes.add_textbox(ph.Inches(0.8), ph.Inches(2.35), ph.Inches(11.7), ph.Inches(1.7))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "R2S2R 自进化链路：F1 / F2 阶段实验汇报"
    r.font.name = "Microsoft YaHei"; r.font.size = ph.Pt(38); r.font.bold = True; r.font.color.rgb = ph.WHITE
    tb2 = s.shapes.add_textbox(ph.Inches(0.85), ph.Inches(4.05), ph.Inches(11.5), ph.Inches(1.2))
    tf = tb2.text_frame; tf.word_wrap = True
    for i, line in enumerate(["9 个工作包真实实验 · 方法/结果/未达标归因 · 分层架构选型与后续路线图", "2026-12-29  |  承接《R2S2R全项目总结与未来规划报告》F1/F2 部分"]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = ph.Pt(6)
        r = p.add_run(); r.text = line
        r.font.name = "Microsoft YaHei"; r.font.size = ph.Pt(17 if i == 0 else 14); r.font.color.rgb = ph.RGBColor(0xC9, 0xD8, 0xEE)

    # Slide 2: Overview of 9 packages
    pg = 2
    s = blank_slide(prs, "F1 / F2 在 R2S2R 全链路中的位置与九个工作包", "Real（扫描标定） → Sim（数字孪生/场景扩充/容错安全壳） → 模型后训练 → Sim2Real（闭环修正与评测）", pg)
    pg += 1
    add_box(s, 0.55, 1.35, 5.95, 5.25, "F1：安全壳、容错自愈与场景协同进化", [
        "F1-A：力门控按碰撞对象分级 + 笛卡尔避障（达标）",
        "F1-B：跨臂接管并入故障自愈栈（达标）",
        "F1-C：紧凑 DSL 数值精修（SFT + RL 探索）",
        "F1-D：RUABench 官方 4 档时间协议接入",
        "F1-E：临界学习区 + 新物理维度协同进化",
    ], fs_t=18, fs_b=15)
    add_box(s, 6.8, 1.35, 5.95, 5.25, "F2：分层底层选型、一键标定与评测基准", [
        "F2-A：三条底层路线统一安全壳/延迟对比（MLP、ΔEEF VLM、VQ 动作块）",
        "F2-B：LAM 潜动作预研 + FastWAM 执行前预检",
        "F2-C：一键标定 build_twin.py + 蓝毛巾布料参数修正",
        "F2-D：家庭安全与延迟 Benchmark v1.0 冻结 + LIBERO-plus / RoboTwin",
    ], fs_t=18, fs_b=14.5)

    # Slide 3: Acceptance summary table
    s = blank_slide(prs, "验收结果一页速览（逐项对照原路线图量化指标）", acc.get("slide_subtitle", "达标项与未达标项全部如实列出；详细数字与口径说明见后续各页"), pg)
    pg += 1
    rows = [[x["id"], x["target_ppt"], x["measured_ppt"], x["verdict"]] for x in acc["items"]]
    add_table(s, ["编号", "原验收核心指标", "实测结果", "判定"], rows, x=0.35, y=1.3, w=12.65, h=5.7,
              col_widths=[0.85, 3.7, 5.1, 1.6], font_size=10.5, header_fs=11.5)

    # F1 slides
    pg = pd.add_f1a_ppt(prs, M, pg)          # +2
    pg = pd.add_f1b_ppt(prs, M, pg)          # +2
    pg = w1c.add_f1c_ppt(prs, M, pg)         # +1
    import ppt_slides_rest as pr
    pg = pr.add_f1d_ppt(prs, M, pg)
    pg = pd.add_f1e_ppt(prs, M, pg)          # +1
    pg = pr.add_f2a_ppt(prs, M, pg)
    pg = pd.add_f2b_ppt(prs, M, pg)          # +1
    pg = pd.add_f2c_ppt(prs, M, pg)          # +2
    pg = pr.add_f2d_ppt(prs, M, pg)

    pg = pt.add_tail_ppt(prs, M, pg)

    from pptx.util import Inches
    for idx, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            if sh.has_text_frame and sh.left > Inches(12.0) and sh.top > Inches(6.8):
                sh.text_frame.paragraphs[0].runs[0].text = str(idx) if sh.text_frame.paragraphs[0].runs else str(idx)
                if not sh.text_frame.paragraphs[0].runs:
                    sh.text_frame.text = str(idx)

    prs.save(OUT_PPTX)
    return OUT_PPTX, len(prs.slides)


if __name__ == "__main__":
    acc = load_acc()
    dp = build_word(acc)
    pp, ns = build_ppt(acc)
    print("WORD saved:", dp)
    print("PPT saved:", pp, "slides:", ns)
