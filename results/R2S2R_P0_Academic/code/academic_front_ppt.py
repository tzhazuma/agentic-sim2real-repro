# -*- coding: utf-8 -*-
import os
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from ppt_helpers import new_prs, blank_slide, add_bullets, add_box, add_pic_fit, add_table, LIGHT_BG, BLUE, NAVY, DARK, GRAY, WHITE
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT


def formula_box(slide, x, y, w, h, text, fs=16):
    box(slide, x, y, w, h, None, None)


def add_formula_box(slide, x, y, w, h, lines, fs=15):
    sh = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0xF3, 0xF7, 0xFC)
    sh.line.color.rgb = BLUE; sh.line.width = Pt(1.2)
    tf = sh.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(4)
        r = p.add_run(); r.text = ln
        r.font.name = "Cambria Math"; r.font.size = Pt(fs); r.font.bold = True; r.font.color.rgb = NAVY


def build_front_ppt(prs, M, start_pg=2):
    figs = os.path.join(M, "figs")
    pg = start_pg

    # Slide 2: Outline
    s = blank_slide(prs, "汇报提纲（Outline）", "按学术报告逻辑组织：问题与文献 → 方法形式化 → 实验协议 → 结果与消融 → 讨论与结论", pg); pg += 1
    items = [
        ("01  研究背景、动机与核心研究问题（RQ1–RQ4）", "VLA/RUA 实时延迟与安全碰撞痛点；R2S2R 自进化闭环目标"),
        ("02  最新相关工作与本文定位（2024–2026 arXiv 文献）", "RUA 与 Harness、RTC/VLASH 延迟补偿、动作 Token 化、LAM/WAM、Physical RSI"),
        ("03  方法（Methodology）", "分级力安全壳与跨臂接管、原子整数坐标紧凑 DSL、失败定向自进化采样、WAM 预检"),
        ("04  实验设置与统计协议（Experimental Setup）", "多仿真平台、校准/测试种子隔离、指标公式严格区分、McNemar / Wilcoxon 检验"),
        ("05  实验结果与消融分析（Results）", "围绕 RQ1–RQ4 展开主结果、扩展改进实验与显著性检验"),
        ("06  讨论、结论与未来路线（Discussion & Conclusion）", "失败模式归因、有效性威胁（Threats to Validity）、真机闭环计划"),
    ]
    for i, (t, d) in enumerate(items):
        col = i % 2; row = i // 2
        add_box(s, 0.6 + col*6.2, 1.4 + row*1.75, 5.85, 1.5, t, [d], fs_t=16.5, fs_b=12.5)

    # Slide 3: Motivation
    s = blank_slide(prs, "研究背景与动机：为什么需要分层安全容错与 R2S2R 自进化？", "家庭操作场景中，端到端大模型的推理延迟、接触碰撞与场景偏移是三大核心障碍", pg); pg += 1
    add_box(s, 0.55, 1.35, 3.9, 4.6, "痛点 ①  实时延迟失配", [
        "RUABench 指出推理期间冻结仿真会掩盖延迟影响 [4]；模型思考时物理世界仍在演化",
        "我们的 F2-A 预实验直接观察到：3B VLM 输出 ΔEEF 单次推理约 390 ms，在 1.0x 实时协议下每回合被迫保持动作约 6.6 秒，成功率掉到 0%",
    ], fs_t=18, fs_b=14.5)
    add_box(s, 4.72, 1.35, 3.9, 4.6, "痛点 ②  接触碰撞与执行脆弱", [
        "家庭环境存在桌椅腿/立柱遮挡、轻杂物与标定偏差；力阈值一刀切会在轻杂物上过度急停，绕柱关节弧线撤退还会二次撞柱",
        "一旦篮子或块滑出单臂可达域，不换臂的本地重试在几何上无法完成",
    ], fs_t=18, fs_b=14.5)
    add_box(s, 8.88, 1.35, 3.9, 4.6, "痛点 ③  数据昂贵与自进化失效", [
        "真机遥操作采集昂贵；R2S2R 用数字孪生低成本扩充数据 [18,19,24,25]",
        "但自进化不能盲目扩充：我们前期发现按通过率临界采样与均匀采样无差异，需要严格的失败归因与双轨评测",
    ], fs_t=18, fs_b=14.5)
    add_box(s, 0.55, 6.08, 12.2, 0.92, "本文总体路线", [
        "以“分层紧凑规划 + 规则/伺服执行 + 独立力安全与容错 Harness”为主线，通过 R2S2R 数字孪生扩充与受控后训练实现安全、抗延迟的模型自进化。",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=13)

    # Slide 4: RQ & Contributions
    s = blank_slide(prs, "研究问题（RQ）与主要贡献", "全部实验围绕四个可检验的研究问题展开，结果与未达标项均如实报告", pg); pg += 1
    add_table(s, ["研究问题", "问题表述", "验证实验"], [
        ["RQ1", "分级力门控与跨臂容错能否在保持高 SR 的同时显著压低碰撞？WAM 预检在线是否有效？", "F1-A、F1-B、P0-1 整合、WAM 在线三臂"],
        ["RQ2", "紧凑规划 DSL 能否兼顾数值精度、零重叠句式泛化与极低 token 长度？", "F1-C SFT/RL + 原子整数坐标 DSL"],
        ["RQ3", "统一安全壳与延迟下，规则伺服、ΔEEF VLM 与 VQ 动作块哪条更稳？", "F2-A 三路线 32 配对种子对比"],
        ["RQ4", "临界通过率采样与失败定向采样能否优于同预算均匀采样？LAM 能否替代 BC？", "F1-E、TFS 协同进化、F2-B LAM"],
    ], x=0.5, y=1.3, w=12.35, h=2.75, col_widths=[1.1, 6.3, 3.5], font_size=11.5, header_fs=12)
    add_box(s, 0.55, 4.2, 12.2, 2.75, "本报告的核心贡献", [
        "1. 提出并系统验证分级力安全壳与跨臂接管自愈 Harness，在留出种子上取得显著低碰撞与高恢复率收益（对应 AtomHarness 类外部框架进化 [3]）",
        "2. 提出原子整数坐标 Token 化方法：用 1 个原生整数 BPE token 编码 1 个 0.1cm 精度坐标，消除 <DOT> 小数串位，配合纯 LoRA 训练保证重载一致性",
        "3. 以同预算、双种子、配对统计检验严格检验临界采样、失败定向采样、LAM 与 WAM 预检的真实边界，负面结果同样给出文献机理解释",
        "4. 构建冻结防篡改（SHA256）的安全/延迟/故障 Benchmark v1.0 与一键标定 build_twin.py 工具链",
    ], fs_t=16, fs_b=13)

    # Plain-language overview slide (clear Chinese summary of what we did)
    s = blank_slide(prs, "一页看懂：我们做了什么，得出了什么结论？", "把四件事用大白话串起来：安全怎么兜底、计划怎么说短说准、底层怎么动得稳、自进化怎么练才有效", pg); pg += 1
    add_box(s, 0.5, 1.32, 6.05, 2.55, "① 安全兜底：给机器人配独立“安全员”", [
        "做法：硬柱子严刹车、轻杂物宽容，撞后直线退开；一只手够不着就换另一只手接管",
        "结果：强扰动严重碰撞 22.5%→0%；跨臂五种故障恢复全 100%",
        "统一容错栈在留出池 SR 从 58.3% 升到 85.4%（独立选阈值）",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=15.5, fs_b=13)
    add_box(s, 6.8, 1.32, 6.05, 2.55, "② 规划口令：把坐标写成 1 个整数词", [
        "做法：不再逐位念小数点，而是 1 个整数 token 代表 1 个 0.1cm 精度坐标",
        "结果：纯模型语义双集 100%（基线新句式仅 50.5%）",
        "平均 10.37 / 10.80 token（要求 ≤13，全达标）",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=15.5, fs_b=13)
    add_box(s, 0.5, 4.08, 6.05, 2.55, "③ 底层动手：谁抗延迟选谁", [
        "做法：同一力安全壳、同一延迟协议下比三条控制路线",
        "规则伺服推理约 0.01 ms，实时协议不受影响",
        "3B 模型直出动作推理约 390 ms，实时档成功率掉到 0%",
        "结论：当前规模下“紧凑规划 + 伺服”更抗延迟",
    ], fs_t=15.5, fs_b=13)
    add_box(s, 6.8, 4.08, 6.05, 2.55, "④ 自进化试错：用对照实验说真话", [
        "试过的办法：改场景采样分布、WAM 预检干预（停顿减速 / 切专家 / 迟滞）、失败状态重标注",
        "发现：多数无显著增量；失败状态直接重标注动作甚至把策略拉崩（监督冲突）",
        "可用资产：本地 LLM 失败归因准确可用、包裹 OCR 锁定目标后分拣成功率高",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=15.5, fs_b=12.5)

    # Slide 5: Related Work
    s = blank_slide(prs, "相关工作与本文定位（Related Work）", "覆盖 2024–2026 年最新 arXiv 工作（文末完整列出 29 篇参考文献，均开放可获取）", pg); pg += 1
    add_table(s, ["方向", "代表工作（编号见文献页）", "核心思想", "与本文的关系"], [
        ["原生 RUA 与 Harness", "SPAR [1]、Native-RUA [2]、AtomHarness [3]", "VLM 直接输出位姿/原语；按原子动作分层调用解析原语与 LLM 恢复", "AtomHarness 支持本文“规划与容错 Harness 解耦”路线；SPAR 依赖 45B token CPT 与专用引擎"],
        ["实时延迟与协议", "RUABench [4]、RTC [5]、训练期 RTC [6]、VLASH [7]", "四档时间协议绑定墙钟；推理时 inpainting 或未来状态前推抗延迟", "本文在 RUABench 官方协议实测自研视觉伺服，并在 F2-A 中暴露纯保持动作的延迟失效"],
        ["Token 化与 LAM/WAM", "FAST [10]、BEAST [11]、FASTer [12]；LAPA [13]、CLAP [15]、LARY [16]", "DCT/B 样条/神经量化压缩动作；LAM 存在视觉纠缠风险", "本文坐标原子整数 token 化聚焦数值精度；用 CLAP/LARY 解释 LAM 保真不足现象"],
        ["R2S2R 与 Physical RSI", "Real2Worlds2Real [18]、F4R [25]、EmbodiRSI [24]、Physical RSI [23]、RoboRSIBench [26]", "失败诊断→数字孪生重建→定向后训练；L0–L5 分级与 Playground/Exam 隔离评测", "本文支持固定锚点与进化池双轨评测，检验失败定向场景采样的实际增益"],
    ], x=0.35, y=1.35, w=12.65, h=5.3, col_widths=[1.8, 3.0, 3.8, 4.05], font_size=10.5, header_fs=12)

    # Slide 6: Framework
    s = blank_slide(prs, "总体系统框架与方法定位", "上半部分：R2S2R 自进化闭环；下半部分：本轮分层执行、安全容错与预检栈", pg); pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_academic_framework.png"), 0.4, 1.2, 12.5, 5.85)

    # Slide 7: Method I (Force gate + cross-arm)
    s = blank_slide(prs, "方法一：分级力安全壳与跨臂接管自愈", "核心思想：安全依靠独立可控的外部几何与力约束层，而不是寄希望于规划模型自觉避障", pg); pg += 1
    add_box(s, 0.55, 1.35, 6.0, 5.3, "力安全壳 F1-A（碰撞前与碰撞后）", [
        "① 障碍物动静分级：立柱严阈值，可动轻杂物宽阈值允许轻推，减少误急停",
        "② 笛卡尔直线密插值恢复（步长 2–2.8 cm）：替代关节空间插值弧线，消除绕柱二次碰撞",
        "③ 腕部反标定：用腕部真实块位修正顶视全局标定偏差，危险柱加 5.5 cm 净空列",
        "④ 显式持块状态机 holding_flag：修复夹爪张开被误判为持块的逻辑漏洞",
    ], fs_t=18, fs_b=14.5)
    add_box(s, 6.8, 1.35, 5.95, 5.3, "跨臂容错路由 F1-B 与 P0-1 整合", [
        "触发条件：健康门（夹爪指令-开度一致性、腕部居中残差、碰撞力）异常，或目标越出当前臂可达域且本地重试超上限",
        "动作：路由器改写执行臂 L↔R，执行跨臂交接或中继搬运，不重置物理世界",
        "P0-1 整合：将 F1-A v3 安全内核与故障自愈整合为 FaultTolerantStack v2，在冻结 Benchmark 锚点上配对检验",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=18, fs_b=14.5)

    # Slide 8: Method II (Atomic integer DSL)
    s = blank_slide(prs, "方法二：原子整数坐标紧凑 DSL（本轮核心方法）", "用 1 个原生整数 BPE token 表示 1 个坐标：消除小数点串位、把 token 长度压到最低", pg); pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_atomic_dsl_diagram.png"), 0.4, 1.18, 12.5, 4.65)
    add_formula_box(s, 0.55, 5.85, 6.0, 1.1, [
        "编码：u(c) = round(10·c) + 500 ∈ {0,…,999}",
        "解码：ĉ = (u − 500) / 10 → 原版 TokenDecoder / eval_symbols",
    ], fs=13.5)
    add_box(s, 6.8, 5.85, 5.95, 1.1, "纯 LoRA 训练 + 规则核对", [
        "增量预烘焙入基座权重（无运行时 hook），保证重载一致；规则核对另列汇报。",
    ], fs_t=13.5, fs_b=11.5)

    # Slide 9: Method III (Sampling + WAM)
    s = blank_slide(prs, "方法三：自进化采样机制与 WAM 执行前预检", "用同预算、同种子、配对检验严格区分“采样策略本身收益”与“信号真实收益”", pg); pg += 1
    add_box(s, 0.55, 1.35, 6.0, 2.6, "自进化采样对照设计", [
        "临界通过率采样 E（F1-E）：权重向通过率 0.45 集中的高斯型分布，80% 按权重 + 20% 均匀",
        "失败模式定向采样 TFS（本轮新增）：在位置 + 摩擦 μ + 质量 m 联合空间分箱，压低已掌握简单桶，集中预算到教师成功率中等但学生易失败的桶",
        "U 组均匀对照：三组均限每代成功演示预算 N≈220、训练种子 0 与 1",
    ], fs_t=16.5, fs_b=12.5)
    add_formula_box(s, 0.55, 4.15, 6.0, 1.35, [
        "w_E(b) ∝ exp(−((SR̄(b) − 0.45)/0.22)²) + ε",
        "约束：N_demo(E) = N_demo(U)，种子集合完全相同",
    ], fs=13)
    add_box(s, 6.8, 1.35, 5.95, 4.8, "WAM 执行前预检：离线验证 → 在线三臂消融", [
        "信号：Fast-WAM 两次不同去噪种子 uncond 采样的动作分歧（成本约 2×0.132s ≈ 0.26s）",
        "离线：高误差前 25% 片段识别 AUROC = 0.905",
        "在线三臂对照：A 无预检；B 高分触发收缩干预（τ 仅在校准种子选）；C 同频率随机干预",
        "意义：C 组用于排除“只要多停顿/保守就能变好”的混淆因素，单独验证 WAM 信号有效性",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=16.5, fs_b=13)

    # Slide 10: Setup I (platforms + data split)
    s = blank_slide(prs, "实验设置（一）：平台与数据隔离协议", "严格区分调参/校准种子与正式测试种子，测试句式模板零重叠，冻结基准防篡改", pg); pg += 1
    add_table(s, ["实验模块", "校准 / 训练集", "正式测试集", "隔离与防泄漏说明"], [
        ["F1-A 力安全壳", "独立校准种子 900101–900120 / 900201–900220", "L2/L3/L4 各 40、X2 30 种子（与旧基线配对）", "种子不相交；v1→v3 演进透明列出"],
        ["F1-B 跨臂自愈", "早期调参种子（全部剔除）", "全新留出种子 20001–20030（600 回合）", "测试种子从未参与参数调试"],
        ["F1-C / 原子 DSL", "训练集模板 + SFT 池 + 13 组额外 two_step 模板", "原集 orig200 + 零重叠新句式 new200", "instruction/user 与测试重叠均为 0"],
        ["F2-A 三路线", "24 个独立标定种子（定 F_gate=19 N）", "32 配对种子（16 E_mid + 16 E_hard）", "阈值只在标定种子按碰撞力 p99 选"],
        ["WAM 在线预检", "独立校准种子设定阈值 τ", "32 个配对测试种子", "τ 绝不在测试种子上调整"],
        ["Benchmark v1.0", "进化池种子（91xxxx / 92xxxx / 93xxxx）", "固定锚点种子（81xxxx / 82xxxx / 83xxxx）", "manifest 与 9 个代码文件 SHA256 校验"],
    ], x=0.4, y=1.32, w=12.55, h=4.5, col_widths=[2.0, 3.5, 3.5, 3.55], font_size=10.5, header_fs=11.5)
    add_box(s, 0.55, 5.95, 12.2, 1.0, "运行环境", [
        "149 服务器（RTX 5090，MuJoCo / Isaac Sim 5.1 RUABench / LoRA 训练）；5090desktop（RTX 5090，Fast-WAM / VLM / VQ-GPT 训练与评测）。",
    ], fs_t=13.5, fs_b=11.5)

    # Slide 11: Setup II (metrics & statistics)
    s = blank_slide(prs, "实验设置（二）：指标数学定义与统计检验", "严格区分不同平台的 AT-Score 口径，绝不跨定义直接比较同名指标", pg); pg += 1
    add_table(s, ["指标", "数学定义", "适用平台"], [
        ["SR / CR_sev", "SR = 成功回合比例；CR_sev = 连续接触≥0.5s 且峰值力≥50N 的回合比例", "全部 / F1-A"],
        ["官方 Score / 官方 AT", "Score：RUABench 子任务加权百分制；官方 AT = area_wall_s / t_max_wall_s（进度早达成面积积分）", "RUABench"],
        ["任务完成度 AT", "AT = 1[success]·max(0, 1 − t_sim / T_max)，保持与撤退步计入 t_sim", "F2-A (T_max=12s)"],
        ["码本困惑度 PPL", "PPL = exp(−Σ p_k ln p_k)，PPL/K ≥ 0.5 为码本未坍缩判据", "F2-B LAM"],
        ["几何与布料指标", "重投影误差（像素 px）；布料轮廓 IoU = |M_sim∩M_real| / |M_sim∪M_real|", "F2-C 标定/布料"],
    ], x=0.45, y=1.32, w=12.45, h=3.45, col_widths=[2.3, 7.6, 2.55], font_size=11, header_fs=12)
    add_box(s, 0.55, 4.95, 12.2, 1.85, "统计检验方法（显著性水平 α = 0.05）", [
        "• 二值配对比较（SR、碰撞发生率）：双侧精确 McNemar 检验（基于不一致对 n10、n01 的精确二项分布 p 值，不做卡方近似）",
        "• 连续配对比较（AT）：配对 Wilcoxon 符号秩检验；所有语言模型主指标以落盘后干净重载为准，并与基线做逐样本配对检验",
    ], fs_t=15, fs_b=13)

    return pg
