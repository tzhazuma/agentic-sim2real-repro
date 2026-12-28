# -*- coding: utf-8 -*-
"""Build 16:9 PPT report for P6 to Windows Downloads using ppt_helpers.py."""
import os, sys, json
import numpy as np

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from ppt_helpers import (new_prs, blank_slide, add_bullets, add_box, add_pic_fit, add_table,
                         NAVY, BLUE, DARK, GRAY, LIGHT_BG, WHITE, ACCENT)
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

TEAL = RGBColor(0x1E, 0x9E, 0x8A)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN_BG = RGBColor(0xE8, 0xF6, 0xF2)
ORANGE_BG = RGBColor(0xFD, 0xF6, 0xEC)

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准"
P5ROOT = r"C:\Users\tzh03\Downloads\复现结果"
FIGS = os.path.join(ROOT, "figs")
OUT_PPTX = r"C:\Users\tzh03\Downloads\R2S2R_P6_深化与外部基准实验汇报.pptx"


def fp(name):
    return os.path.join(FIGS, name)


def banner(slide, text, x=0.5, y=6.42, w=12.3, h=0.58, bg=LIGHT_BG, color=NAVY):
    sh = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = BLUE; sh.line.width = Pt(1.0)
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0.14); tf.margin_top = Inches(0.08)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(13.5); r.font.bold = True; r.font.color.rgb = color


def cover(prs):
    s = blank_slide(prs)
    bg_bar = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(2.55))
    bg_bar.fill.solid(); bg_bar.fill.fore_color.rgb = NAVY; bg_bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.55), Inches(12.0), Inches(1.3))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "R2S2R 分层自进化框架：深化实验与无真机新实验"
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = WHITE
    sb = s.shapes.add_textbox(Inches(0.72), Inches(1.75), Inches(12.0), Inches(0.6))
    p2 = sb.text_frame.paragraphs[0]
    r2 = p2.add_run(); r2.text = "安全门控路由 · 紧凑语言约束与流式执行 · 双臂全局恢复 · LIBERO-plus · 协同自进化与故障自愈"
    r2.font.name = "Microsoft YaHei"; r2.font.size = Pt(14); r2.font.color.rgb = RGBColor(0xD8, 0xE4, 0xF8)

    cards = [
        (0.7, "双臂三档 100%", ["干净 / 常规干扰 / 强干扰", "各 50/50（上一轮 severe 76%）", "新增跨臂接管图级恢复"], TEAL, GREEN_BG),
        (4.7, "碰撞降一个量级", ["连续严重碰撞 100%→10.8%均值", "成功率保持 95%–100% 不降", "力硬门控 + 分层参数升级"], BLUE, LIGHT_BG),
        (8.7, "紧凑 DSL 99.5%", ["38 符号词表压缩 2.46×", "文法约束后语法 100%", "慢解码 8× 时 L3 比 L1 快 24%"], ACCENT, ORANGE_BG),
    ]
    for x, title, lines, bc, bgc in cards:
        add_box(s, x, 3.15, 3.95, 2.35, title, lines, fill_rgb=bgc, border_rgb=bc, fs_t=21, fs_b=14)
    tb2 = s.shapes.add_textbox(Inches(0.7), Inches(6.1), Inches(12.0), Inches(0.5))
    p3 = tb2.text_frame.paragraphs[0]
    r3 = p3.add_run(); r3.text = "承接上轮剩余第 2、3、4 项任务 + 两个无真机新实验（模型-场景-评测自进化、运行时故障注入自愈）  |  2026.12"
    r3.font.name = "Microsoft YaHei"; r3.font.size = Pt(13); r3.font.color.rgb = GRAY


def main():
    t2 = json.load(open(os.path.join(ROOT, "T2_安全门控路由", "t2_v3_results.json"), encoding="utf-8"))
    t3a = json.load(open(os.path.join(ROOT, "T3a_文法约束解码", "p6_constrained_results.json"), encoding="utf-8"))
    t3b = json.load(open(os.path.join(ROOT, "T3b_流式预对齐扩展", "t3b_streaming_results.json"), encoding="utf-8"))
    t3c = json.load(open(os.path.join(ROOT, "T3c_交接全局恢复", "data", "t3c_results.json"), encoding="utf-8"))
    lib = json.load(open(os.path.join(ROOT, "T4_外部基准与多扰动", "p6_libero_plus_results.json"), encoding="utf-8"))
    t4b = json.load(open(os.path.join(ROOT, "T4_外部基准与多扰动", "t4b_extreme_results.json"), encoding="utf-8"))
    n2 = json.load(open(os.path.join(ROOT, "N2_故障注入与分层自愈", "n2_fault_results.json"), encoding="utf-8"))
    n1_path = os.path.join(ROOT, "N1_协同自进化闭环", "n1_results.json")
    if not os.path.exists(n1_path):
        raise FileNotFoundError(n1_path)
    n1 = json.load(open(n1_path, encoding="utf-8"))

    prs = new_prs()
    cover(prs)  # slide 1

    # 2. Overview table
    s = blank_slide(prs, "本轮实验全景与起点衔接", "不推倒重来，直接在上一轮真实视觉学生、紧凑语言头和双臂执行栈上做深化与外部检验", 2)
    add_table(s,
              ["模块", "上一轮起点", "本轮结果", "一句话结论"],
              [["碰撞物理安全 L2–L4", "高净空避让但未接安全门控", "SR 97.5/100/95%，连续重碰 7.5/2.5/22.5%", "力门控+路由升级远胜盲重试"],
               ["紧凑 DSL 语言头", "38 词表，语义 98.0%，语法 98.5%", "语义 99.5%，语法 100%", "文法约束放进解码环消灭语法错"],
               ["流式执行", "L1 仅提前预对齐悬停", "L1 / L2 前缀 / L3 token 触发", "慢解码 8× 下 L3 省 1.52s"],
               ["双臂栈 severe", "原版 76%，P5 修复 98%（余 ht_47）", "三档全 50/50（100%）", "局部预算耗尽后再做跨臂接管"],
               ["外部基准 LIBERO-plus", "只跑过少量 smoke", "libero_object 8 组×30 + 随机对照", "GT 状态评测掩盖相机视角脆弱性"],
               ["极限物理扰动 (4b)", "L2–L4 标准扰动范围", "低摩擦高负载 + 6–8cm 大偏差", "严格门控在超大偏差下需分对象"],
               ["新实验 N1 / N2", "组会愿景待验证", "协同自进化 3 代闭环 / 4 类故障注入", "同预算对照检验自进化与自愈机制"]],
              x=0.45, y=1.32, w=12.45, h=5.0, font_size=12.5, header_fs=13,
              col_widths=[2.1, 2.6, 3.7, 3.4])

    # 3. T2 method
    s = blank_slide(prs, "任务 2：碰撞安全硬门控 + 分层路由（方法）", "门控做成挂在执行监控上的独立安全壳，不依赖策略权重自己学会不撞", 3)
    add_box(s, 0.5, 1.35, 6.05, 2.45, "力主导双阈值硬门控规则", [
        "瞬时力 > F_hard：立即中止当前运动段（不等走完）",
        "持续力 > F_sust 累计 ≥ T_sust：中止（间隙 2 倍衰减不清零）",
        "为什么不用纯时长门控？5–7N 轻擦也会触发误杀",
        "校准只在独立 20 种子（900001+）选阈值，测试用 P5 原 40 种子",
    ], fs_t=16, fs_b=13)
    add_box(s, 0.5, 3.98, 6.05, 2.35, "触发刹车后的分层动作（不是原路重放）", [
        "保护性垂直撤退：块还夹着就直接送往篮子安全落点",
        "参数升级：搬运高度 hc 升级 + 夹爪偏航角 0°/+20°/-20°",
        "偏航角改变开爪 footprint 方向，避开侧向 9cm 杂物",
        "安全撤退与重抓期间运动步数与接触力全部如实计入指标",
    ], fs_t=16, fs_b=13)
    add_table(s, ["对比组", "策略含义", "回答什么问题"],
              [["纯任务路由", "标准腕部伺服，无门控", "只追任务成功代价多大"],
               ["仅高净空(无门控)", "P5 highClear，不开力门控", "单靠路径几何避让够不够"],
               ["力门控+盲重试", "刹车→退回→按原轨迹再走", "只刹车不改路线行不行"],
               ["安全门控分层路由", "力门控 + 撤退 + 参数/感知升级", "完整分层安全壳的双指标"]],
              x=6.8, y=1.4, w=6.0, h=4.8, font_size=12.5, header_fs=13, col_widths=[2.0, 2.2, 2.2])

    # 4. T2 main figure
    s = blank_slide(prs, "任务 2 结果：成功率不降，严重碰撞降一个数量级", "4 组 × 3 档扰动 × 40 配对种子 = 480 条正式试验；所有方法在同一初始场景上配对", 4)
    add_pic_fit(s, fp("fig_t2_main.png"), 0.45, 1.3, 12.4, 4.85)
    banner(s, "安全门控分层路由：L2/L3/L4 成功率 97.5% / 100% / 95%，连续严重碰撞率 7.5% / 2.5% / 22.5%；盲重试组成功率崩到 2.5% / 15% / 5%。", y=6.28)

    # 5. T2 stats & calibration
    mc = t2["mcnemar"]
    s = blank_slide(prs, "任务 2 统计检验与对分层框架的启示", "门控阈值经独立校准选定，不在测试集上挑参数", 5)
    add_pic_fit(s, fp("fig_t2_cal.png"), 0.45, 1.35, 5.8, 4.75)
    add_bullets(s, [
        f"严重碰撞：安全路由 vs 纯任务路由净减少 {mc['R_safe_harness_vs_task_only_severe']['b_only']} 例，McNemar p < 1e-30",
        f"成功率：与纯任务路由配对 p = {mc['R_safe_harness_vs_task_only_success']['p']:.2f}（无显著差异）",
        f"比仅高净空更稳：连续严重碰撞进一步降低（p = {mc['harness_vs_highClear_severe']['p']:.4f}）",
        "盲重试证明：静态障碍前原样退回重走只会再撞；重试必须改参数/改路线",
        "残余边界：L4 仍剩 22.5% 连续重碰，需引入“撞前减速/换腕部视角接近”而非只靠事后刹车",
    ], x=6.5, y=1.45, w=6.3, h=4.8, font_size=15.5)
    banner(s, "落地方式：把力门控安全壳做成所有底层策略（伺服 / 视觉学生 / VLA）共用的执行监控层，路由器重试必须携带参数变更。", y=6.38)

    # 6. T3a constrained decoding
    c_u = t3a["summary"]["unconstrained"]; c_c = t3a["summary"]["constrained"]
    s = blank_slide(prs, "任务 3a：紧凑 DSL + 解码期文法约束", "38 个专用符号逐位编码坐标数字；把规则引擎从“事后报错”前移到“逐 token 合法性掩码”", 6)
    add_bullets(s, [
        "做法：用 TokenDecoder 状态机试喂候选符号，非法符号 logits 直接屏蔽；词表只有 38 个符号，掩码极轻量",
        f"语法正确率：98.5% → {c_c['syntax_ok']*100:.1f}%（语法错误清零）",
        f"语义正确率：98.0% → {c_c['semantic_ok']*100:.1f}%（199/200）",
        "唯一剩余语义误差 te5_0194：坐标数值预测 34.4（非语法错，属数值精度问题）",
        f"开销：掩码仅 {c_c['mask_ms_per_item_mean']:.2f} ms/条；token 数 {c_u['tok_mean']:.2f}→{c_c['tok_mean']:.2f}；同循环时延仅 +1.1%",
    ], x=0.5, y=1.4, w=6.3, h=4.7, font_size=15)
    add_pic_fit(s, fp("fig_t3a_constrained.png"), 6.8, 1.4, 6.05, 4.4)
    banner(s, "对“语言头+规则引擎替代 VLA action 头”路线的直接支撑：语法交给状态机硬保证，模型容量只用来学语义与坐标数值（后续 RL 加数值误差奖励）。", y=6.38)

    # 7. T3b method table
    s = blank_slide(prs, "任务 3b：三级流式执行设计——按 token 槽位触发，不等整句", "用真实逐 token 时间戳驱动 MuJoCo 物理仿真（空闲等待也真步进物理）", 7)
    add_table(s, ["级别", "何时开始", "提前做什么", "何时等待/衔接"],
              [["L1 预对齐流式", "对象 token 到 (tau_onset)", "仅预对齐 A：移到块上方 15cm 悬停+腕部对心", "到 t_full 暂停，等整句出来再 B/C"],
               ["L2 前缀技能预执行", "tau_onset", "连续预执行 A→B（预抓、闭合夹爪、抬升）", "t_full 边界暂停后续剩余 B，再进 C"],
               ["L3 token 触发执行", "tau_onset 启动 A→B", "B 抓完立即衔接 C 搬运与放置", "只在目标容器 token 未到 (tau_dst) 时短等，永不整句等"]],
              x=0.5, y=1.4, w=12.3, h=2.7, font_size=13.5, header_fs=14, col_widths=[2.2, 2.5, 3.8, 3.6])
    add_bullets(s, [
        "物理依据：A 和 B 只依赖操作对象（前 3 个 token 已确定），不依赖后面的数字 token；C 只依赖目标容器与感知落点",
        "token 顺序应按执行器需要重排：<ARM> <OBJ> → <PLACE_IN> <CONTAINER> → 最后放不影响当前技能执行的修饰参数",
        "切分粒度应该是“语义槽位 / 技能边界”，而不是单个数字字符——数字没出齐就执行坐标目标容易抓错",
    ], x=0.6, y=4.4, w=12.0, h=1.9, font_size=15)

    # 8. T3b results
    m3 = t3b["summary"]["main"]
    s = blank_slide(prs, "任务 3b 结果：小模型快解码省零点几秒，慢解码/云模型下 L3 优势放大", "主对比 40 任务成功率全部保持 97.5%（39/40），无任何提前执行导致的安全回归", 8)
    add_pic_fit(s, fp("fig_t3b_stream.png"), 0.45, 1.3, 12.4, 4.85)
    banner(s, "正常速度首次运动 0.97s→0.22s（提前 4.4×）；慢解码 8× 时 L3 总耗时 4.72s vs L1 6.24s（快 24%）、抓取完成提前 1.66s；中途改目标 24/24 成功。", y=6.32)

    # 9. T3c root cause
    s = blank_slide(prs, "任务 3c：ht_47 为什么普通重试救不回来（根因分析）", "强干扰下唯一残余失败：不是看不见，而是 L 臂伸进篮底后机械构型下不去", 9)
    steps = [
        (0.5, "1. 交接点正好在白篮正上方", ["交接点 (3, 0)cm，白篮中心 (7, 1)cm", "白篮宽 33cm × 深 39cm × 高 10cm", "交接没抓稳 → 蓝盒直接掉进 10cm 深篮筐"], ORANGE_BG, ACCENT),
        (4.75, "2. L 臂下探 TCP 卡在 z≈6.9cm", ["L 臂跨中线伸到 (5.3, -6.2)cm 篮底", "严格手腕竖直权重 w_rot=0.03 牺牲位置", "IK 让 TCP 停在 6.76cm（盒高仅 5cm）"], LIGHT_BG, BLUE),
        (9.0, "3. 三次闭合夹空，把盒推偏", ["腕部相机一直看得见蓝盒（定位准）", "但闭合后视野里蓝盒只占 0.6%–1.3%", "R 臂换位置优先 w_rot=0.01 可下到 4.0cm"], GREEN_BG, TEAL),
    ]
    for x, t, lines, bgc, bc in steps:
        add_box(s, x, 1.45, 3.85, 3.1, t, lines, fill_rgb=bgc, border_rgb=bc, fs_t=15, fs_b=13)
    add_bullets(s, [
        "普通重试死循环原因：每次交接失败都回到“让 L 臂去篮底重抓再递给 R”同一个子图，L 臂在那个位置物理上就到不了抓取高度",
        "最小改动实验证据：保持坐标不变，仅把 w_rot 从 0.03 换成 0.01，R 臂 TCP 高度从 6.76cm 降到 4.61cm，方块顺利抬到 17cm",
    ], x=0.6, y=4.85, w=12.1, h=1.5, font_size=14.5)

    # 10. T3c flow
    s = blank_slide(prs, "任务 3c 全局恢复方法：图级子图重写 + 双点夹逼腕部定位", "严格作为局部恢复预算耗尽后的兜底分支，不重置物理世界、不读物体真值", 10)
    add_pic_fit(s, fp("fig_t3c_flow.png"), 0.45, 1.28, 12.4, 3.15)
    add_bullets(s, [
        "只在局部预算耗尽后触发：普通重试能救回的任务代码路径与随机流不变",
        "双点夹逼观测（偏置 0 与 +3cm 各测一次取均值）：抵消腕部相机倾角与包围盒截断的视差偏差，精度约 1mm",
        "子图重写：“L 重抓→交接→R 放”改为“R 直接抓→R 放”，位置优先 w_rot=0.01，放置与校验复用原模块",
    ], x=0.6, y=4.62, w=12.1, h=2.1, font_size=14)

    # 11. T3c results
    ts = t3c["summary"]
    s = blank_slide(prs, "任务 3c 结果：双臂栈干净 / 常规干扰 / 强干扰三档全部 50/50", "强干扰下全局恢复仅触发 1 次（精准救回 ht_47），其余 49 条保持原 H_fix 成功路径", 11)
    add_pic_fit(s, fp("fig_t3c_recovery.png"), 0.45, 1.35, 7.6, 4.7)
    add_box(s, 8.3, 1.45, 4.5, 2.15, "配对统计（severe 50 任务）", [
        "对比原版 H_prev (76%)：净救回 12 例、丢失 0 例",
        "McNemar 精确双侧 p = 0.00049",
        "对比 P5 修复版 H_fix (98%)：1 对 0，p = 1.0",
        "ht_47 目标误差 25.91cm → 0.44cm",
    ], fs_t=15, fs_b=12.5)
    add_box(s, 8.3, 3.85, 4.5, 2.2, "通用模式（可直接写进 harness）", [
        "四级递进：局部重试 → 参数/感知升级",
        "→ 跨臂接管 / 子图重写全局恢复",
        "只在物理状态偏离原子图假设时改图",
    ], fill_rgb=GREEN_BG, border_rgb=TEAL, fs_t=15, fs_b=12.5)

    # 12. LIBERO plus
    s = blank_slide(prs, "任务 4a：LIBERO-plus 外部扰动基准与“状态评测盲区”", "libero_object 官方 .bddl 扰动 + 参数明确可核的受控注入；每组 n=30，随机基线 0% 确认任务有效性", 12)
    add_pic_fit(s, fp("fig_libero_plus.png"), 0.45, 1.25, 12.4, 4.35)
    banner(s, "关键发现：相机偏移 25.4mm / 3.28° 时，GT 状态 oracle 成功率不变（80%），但视觉沿用旧标定外参定位平均偏 127.7mm——自建评测必须视觉进、动作出。", y=6.14, h=0.78)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(5.68), Inches(12.3), Inches(0.36))
    p = tb.text_frame.paragraphs[0]; r = p.add_run()
    r.text = "说明：libero_spatial 黑碗外径 9.3cm > 夹爪最大开度 8.0cm，需专门碗沿策略，故用罐装小物体套件评脚本 oracle；本轮未在 LIBERO-plus 上微调 VLA 权重。"
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(10.5); r.font.color.rgb = GRAY

    # 13. T4b extreme physics
    s = blank_slide(prs, "任务 4b：极限物理扰动——低摩擦高负载与 6–8cm 大标定偏差", "各 30 配对种子；扩展物理扰动覆盖维度", 13)
    add_pic_fit(s, fp("fig_t4b_extreme.png"), 0.45, 1.35, 7.8, 4.8)
    add_bullets(s, [
        "X1 低摩擦(0.3–0.5×)+高负载(1.4–2×)：三者成功率均 100%，但纯任务 100% 严重碰撞，安全门控仅 10%（力峰值 115N→31N）",
        "X2 大标定偏差 6–8cm：仅高净空 SR 最高 (96.7%)；安全门控碰撞更低 (23.3%) 但 SR 降到 76.7%",
        "原因与改进：严格单一力阈值在超大初始偏差下会“宁可少动也不硬撞”",
        "下一步：按碰撞对象分级阈值——刚性立柱严、可推动的轻杂物宽",
    ], x=8.35, y=1.45, w=4.5, h=5.0, font_size=13.8)

    # 14. N2 fault figure
    n2s = n2["summary"]
    s = blank_slide(prs, "新实验 N2：运行时传感器/夹持故障注入与分层自愈", "4 类故障 × 30 配对种子 + 无故障对照；策略只用图像与夹爪编码器，不读物体真值", 14)
    add_pic_fit(s, fp("fig_n2_fault.png"), 0.45, 1.3, 12.4, 4.95)
    banner(s, "故障下自愈栈全面碾压普通闭环（p = 6e-8 到 4e-4）：相机断流从 ~30% 拉回 100%，滑脱从 0% 拉回 83.3%，篮子推移从 20% 拉回 73.3%。", y=6.34)

    # 15. N2 mechanism table
    s = blank_slide(prs, "任务 N2：每条自愈规则对应哪类故障、代价是多少", "自愈核心思想：宁可停在安全高度等恢复，也不在黑屏/空爪时盲目下抓", 15)
    add_table(s, ["故障类型", "普通闭环 Stock 为什么会失败", "自愈栈 FaultTolerant 的处理规则", "恢复耗时代价"],
              [["顶视断流 1.3s", "开局拿不到黄块，退回默认猜点", "图像健康监控判黑屏 → 悬停轮询等恢复后重观测", "约 +2.4s 仿真时间"],
               ["腕部断流 1.55s", "拿偏差估计盲降到 GRASP_Z 夹空", "下探前检查腕部帧健康 → 卡住不下探，等流恢复", "约 +2.5s 仿真时间"],
               ["篮子推移 ~20cm", "按缓存旧篮心坐标投放，块落空处", "投放前高悬停复观测篮子 → 中心偏移 >1.5cm 更新落点", "约 +1.1s 仿真时间"],
               ["夹持滑脱落地", "空爪飞到篮子上空“空手投放”", "抬起后查夹爪开度判空爪 → 顶视/腕部环形搜索重抓", "约 +3.9s 仿真时间"]],
              x=0.5, y=1.4, w=12.3, h=3.6, font_size=13, header_fs=13.5, col_widths=[2.2, 3.3, 4.6, 2.0])
    add_bullets(s, [
        "无故障对照下 FT 也达 100%（Stock 93.3%）——多一次腕部对心复观测本身也提升了基准可靠性",
        "残余失败（篮子推移剩 26.7%、滑脱剩 16.7%）：落点靠近单臂可达边界或搜索环覆盖外；下一步接入跨臂接管解决",
    ], x=0.6, y=5.2, w=12.0, h=1.2, font_size=14)

    # 16. N1 method
    s = blank_slide(prs, "新实验 N1：模型—场景—评测协同自进化闭环（实验设计）", "直接检验组会设想：评测找薄弱难度 → 场景定向扩数据 → 模型后训练 → 评测包络同步外扩", 16)
    add_table(s, ["控制项", "E 组：失败定向扩充", "U 组：均匀扩充基线"],
              [["初始权重", "同一 π_0（路线1视觉学生 formal_s0_r1）", "完全相同"],
               ["每代场景包络上限", "第1/2/3代 s≤1.8 / 2.2 / 2.6（同步外扩）", "完全相同"],
               ["初始条件采样", "70% 按当前失败率加权薄弱区间 + 30% 均匀", "100% 在相同 [0.6, s_env] 均匀采样"],
               ["新增专家演示预算", "每代 220 条成功教师演示（GeoExpert）", "完全相同"],
               ["训练与防遗忘", "固定 2万条基础回放 + 累计新演示，12 epoch，lr 2e-4", "完全相同，各跑 2 个独立训练种子"]],
              x=0.5, y=1.38, w=12.3, h=3.85, font_size=13, header_fs=13.5, col_widths=[2.4, 5.0, 4.4])
    p0 = n1["pi0_ladder"]
    lv_str = "  /  ".join(f"s={k}: {p0[k]['sr']*100:.1f}%" for k in [str(float(x)) for x in n1["levels"]])
    add_box(s, 0.6, 5.28, 12.1, 1.4, "起始模型 π_0 在固定评测阶梯上的表现（每档 30 固定条件，从不直接入训练集）", [
        lv_str, "难度从基线平滑延伸到薄弱困难带，为失败定向与均匀扩充留出差异化空间"
    ], fs_t=14, fs_b=12.5)

    # 17. N1 results (computed dynamically)
    levels = n1["levels"]; lkeys = [str(float(l)) for l in levels]
    hard_ks = [str(float(l)) for l in levels if l >= 1.8]
    if len(hard_ks) < 2:
        hard_ks = lkeys[-3:]
    last = n1["generations"][-1]
    eh = float(np.mean([last["E"]["ladder"][sd][k]["sr"] for sd in ("0", "1") for k in hard_ks])) * 100
    uh = float(np.mean([last["U"]["ladder"][sd][k]["sr"] for sd in ("0", "1") for k in hard_ks])) * 100
    e0 = float(np.mean([last["E"]["std"][sd]["E_ood"]["sr"] for sd in ("0", "1")])) * 100
    u0 = float(np.mean([last["U"]["std"][sd]["E_ood"]["sr"] for sd in ("0", "1")])) * 100
    pi0_ood = n1["pi0_std"]["E_ood"]["sr"] * 100
    diff = eh - uh
    if diff >= 2.0:
        takeaway = f"结论：同预算下失败定向 E 在困难档领先均匀 U {diff:.1f} 个百分点（{eh:.1f}% vs {uh:.1f}%），支持失败定向闭环。"
        takeaway2 = "应用建议：组会设想的“评测发现薄弱处→针对性扩场景与数据”成立；注意仍要保留基础回放防止遗忘。"
    elif diff <= -2.0:
        takeaway = f"如实结论：本参数族下失败定向 E 困难档低于均匀 U {abs(diff):.1f} 个百分点（E {eh:.1f}% vs U {uh:.1f}%）。"
        takeaway2 = f"原因与改进：E 所采极难带的教师成功率仅 {last['E_collect']['teacher_sr']*100:.0f}%，筛选后轨迹偏边缘极端；下一步应改采“15%–85% 临界学习区”并扩遮挡/摩擦等新失败维度。"
    else:
        takeaway = f"如实结论：E 与 U 困难档差异很小（{eh:.1f}% vs {uh:.1f}%，差 {abs(diff):.1f} 个点），单纯拉大位置包围盒时均匀扩充已够覆盖。"
        takeaway2 = "下一步：把扩充维度从位置包围盒换成遮挡物位置/容器形状/摩擦等真正产生新失败模式的维度，失败定向才会拉开差距。"
    s = blank_slide(prs, "新实验 N1：协同自进化实验结果与诚实分析", f"第 3 代结束困难档：E {eh:.1f}% vs U {uh:.1f}%（同预算、同初始权重、2 训练种子）", 17)
    add_pic_fit(s, fp("fig_n1_coevo.png"), 0.45, 1.26, 12.4, 3.62)
    add_bullets(s, [
        takeaway,
        takeaway2,
        f"基础 OOD 保持（防遗忘检查）：初始 {pi0_ood:.1f}% → 第3代 E {e0:.1f}%、U {u0:.1f}%",
    ], x=0.6, y=4.95, w=12.1, h=2.0, font_size=12.5)

    # 18. Architecture
    s = blank_slide(prs, "整体收敛：可落地的 R2S2R 分层自进化闭环架构", "所有方框内组件都已在仿真中用真实配对实验验证（非概念草图）", 18)
    add_pic_fit(s, fp("fig_architecture_p6.png"), 0.4, 1.35, 12.5, 5.35)

    # 19. Next steps & LAM
    s = blank_slide(prs, "下一步路线与 LAM 在分层模型中的位置", "LAM（潜在动作模型）：从无标签视频帧对学习“运动变化”的离散潜动作码本，再把潜动作映射到机器人动作", 19)
    add_box(s, 0.5, 1.35, 6.05, 2.5, "LAM 怎么接进我们的分层接口", [
        "语言紧凑 DSL 是显式语义接口：可读、可用文法硬约束",
        "LAM 潜动作 token 是运动基元接口：承接视频/云端模型",
        "   对“怎么动”的蒸馏，经小解码器流式还原动作块",
        "建议双层并存：高层 DSL + 技能内 LAM/离散 tokenizer",
    ], fs_t=15, fs_b=12.5)
    add_box(s, 0.5, 4.0, 6.05, 2.25, "回实验室后真机优先顺序", [
        "1. 手机扫描桌面建 Real2Sim 场景并人工确认",
        "2. 真机先只挂力门控安全壳+撤退（验不误杀、真防撞）",
        "3. 真机复现交接掉块跨臂接管与篮子被碰动恢复",
    ], fill_rgb=GREEN_BG, border_rgb=TEAL, fs_t=15, fs_b=12.5)
    add_box(s, 6.8, 1.35, 6.0, 2.45, "无真机立即可做（1–2 天）", [
        "安全门控按碰撞对象分级阈值（立柱严/轻杂物宽）",
        "跨臂接管合并进故障自愈栈（篮子移远自动换臂）",
        "N1 扩充维度加入遮挡位置/容器形状/摩擦新失败源",
    ], fs_t=15, fs_b=12.8)
    add_box(s, 6.8, 4.0, 6.0, 2.25, "模型层深化（2–4 天，均在 5090 服务器跑）", [
        "用本地 Qwen 大模型做紧凑 DSL 蒸馏与 SFT+RL",
        "（文法奖励 + 坐标数值误差奖励，消掉剩余 0.5%）",
        "在 Piper 真机视频数据集上离线预研小规模 LAM 重建",
    ], fill_rgb=ORANGE_BG, border_rgb=ACCENT, fs_t=15, fs_b=12.8)

    # boundary audit before save
    bad = []
    W = prs.slide_width; H = prs.slide_height
    for si, sl in enumerate(prs.slides, start=1):
        for sh in sl.shapes:
            if sh.top < 0 or sh.left < 0 or sh.top + sh.height > H + Inches(0.03) or sh.left + sh.width > W + Inches(0.03):
                bad.append((si, sh.name, round(sh.top / Inches(1), 3), round(sh.height / Inches(1), 3)))
    prs.save(OUT_PPTX)
    print("SAVED PPTX:", OUT_PPTX, os.path.getsize(OUT_PPTX), "bytes, slides=", len(prs.slides))
    print("BOUNDARY ISSUES:", bad)


if __name__ == "__main__":
    main()
