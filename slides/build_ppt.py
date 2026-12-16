# -*- coding: utf-8 -*-
import os, json, math
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from ppt_helpers import (COL, new_prs, add_text, add_rect, add_line, add_base, add_bullets,
                         add_card, add_metric, add_table, add_pill, add_section)

OUT = r'C:\Users\tzh03\Downloads\PPT\Agentic_Sim2Real_论文精读与复现_2026-12-15.pptx'
REPO_URL = 'https://github.com/tzhazuma/agentic-sim2real-repro'
RESULT_DIR = r'C:\Users\tzh03\Downloads\复现结果'

prs = new_prs()
page = 0

def next_page():
    global page
    page += 1
    return page

# ---------------- 1. Cover ----------------
def slide_cover():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = COL['navy']
    # decorative shapes
    add_rect(s, 9.5, -1.2, 5.5, 5.5, fill=COL['navy2'], radius=True)
    add_rect(s, 11.4, 3.6, 3.2, 3.2, fill=RGBColor(0x14, 0x3D, 0x4A), radius=True)
    add_rect(s, 0, 0, 0.20, 7.5, fill=COL['teal'])
    add_text(s, 0.8, 0.9, 8.0, 0.4, '论文精读 · 仿真复现 · 改进实验', size=14, bold=True, color=COL['teal'])
    add_text(s, 0.78, 1.55, 11.0, 1.7, '环境 Scaling 与\nAgentic Sim2Real', size=46, bold=True, color=COL['white'], line_spacing=0.95)
    add_text(s, 0.82, 3.55, 10.5, 0.7, '9 篇前沿论文 + RUABench：实验、复现与实时具身测评', size=18, color=RGBColor(0xD7, 0xE3, 0xF0))
    add_pill(s, 0.82, 4.55, 4.65, 0.42, 'Baseline  RoMA · arXiv:2611.41797', color=COL['teal'], fill=RGBColor(0x12, 0x3A, 0x40), size=11)
    add_pill(s, 5.62, 4.55, 4.5, 0.42, '5090 服务器 · WSL gh · 并行子智能体', color=RGBColor(0xFF, 0xD1, 0xA8), fill=RGBColor(0x3A, 0x2A, 0x22), size=11)
    add_text(s, 0.82, 5.55, 9.5, 0.4, '2026-12-17  ·  数据来源：小红书 8 篇笔记 + arXiv / 项目主页核实', size=11, color=RGBColor(0x9F, 0xB0, 0xC7))
    add_text(s, 0.82, 6.25, 11.5, 0.35, REPO_URL, size=11, color=COL['teal'])


# ---------------- 2. Overview ----------------
def slide_overview():
    s = add_base(prs, '本次工作总览：从论文阅读到可核对结果', '8 篇小红书笔记 → 9 篇核心论文 + RUABench → 9 份中文翻译 → 多条复现线 → 1 套 PPT（37 页）', next_page())
    items = [
        ('01', '论文阅读与核实', '读取 8 篇小红书笔记，定位并核实 9 篇论文 + RUABench 的 arXiv/项目页/开源状态', COL['teal'], COL['teal_l']),
        ('02', '中文全文翻译', '9 篇论文逐节翻译为中文 Markdown，保存到 Downloads\\论文中文翻译（附原始 PDF）', COL['purple'], COL['purple_l']),
        ('03', '仿真复现', 'SPAR 官方评测；RoMA/RoboExpand mini 机制复现；SimEX/R2W2R 与实时具身原型', COL['orange'], COL['orange_l']),
        ('04', '改进尝试 + PPT', '验证器/机制消融、Offline vs RealTime 实测；汇总为 37 页 PPT 与 GitHub 仓库', COL['green'], COL['green_l']),
    ]
    for i, (num, title, body, accent, fillc) in enumerate(items):
        x = 0.55 + (i % 2) * 6.25
        y = 1.55 + (i // 2) * 2.55
        add_rect(s, x, y, 5.95, 2.25, fill=fillc, line=COL['line'], radius=True)
        add_text(s, x + 0.25, y + 0.18, 0.9, 0.55, num, size=30, bold=True, color=accent)
        add_text(s, x + 1.05, y + 0.22, 4.6, 0.42, title, size=17, bold=True, color=COL['navy'])
        add_text(s, x + 0.28, y + 0.85, 5.35, 1.15, body, size=12.5, color=COL['gray'], line_spacing=1.15)
    add_text(s, 0.58, 6.72, 12.2, 0.28, '所有数字来自论文原文/项目页或本次实际运行；无法验证的部分会明确标注“未完成/受限”。',
             size=10.5, color=COL['gray'], italic=True)


# ---------------- 3. Paper map ----------------
def slide_map():
    s = add_base(prs, '从 7 篇笔记到 9 篇论文：Agentic Sim2Real 全景图', '按「环境/数据怎么来 → 策略/控制怎么生成 → 怎么训练与迁移」分类', next_page())
    cols = [
        ('环境 / 世界 / 数据生成', COL['teal'], COL['teal_l'], [
            ('RoMA（Baseline）', 'VLM 编程 Agent 合成 5,000 个可验证 SAPIEN 环境\n环境 Scaling → 零样本迁移'),
            ('Real2Worlds2Real', 'Agent 闭环：真实视频 → 数字孪生/表亲 → 策略生成\n技能库自改进'),
            ('RoboExpand', '1 条真机演示 → 布局/动作/多视角视频扩展\nReal2Sim2Real 数据引擎'),
        ]),
        ('策略 / 代码 / 控制生成', COL['orange'], COL['orange_l'], [
            ('GaP', 'Graph-as-Policy：把任务编译成带类型、可验证的计算图\n自学习 + 真机迁移'),
            ('SimEX', '仿真集成 AutoResearch：开放探索工具箱 + 沙盒引导修复'),
            ('Cléo', 'Robot-Dev Agent：单张图像建仿真 → 教师生成数据 → 学生实时策略'),
        ]),
        ('数据即策略 / 原生 RUA', COL['purple'], COL['purple_l'], [
            ('Dataset as Policy (DaP)', '从 300h 灵巧手遥操数据抽取 211,647 个接触片段并组合\n无需训练'),
            ('SPAR', 'VLM 直出 ΔEEF：CPT → Co-SFT → RL → 5090 实时部署\nVLM 能力不降反升'),
        ]),
        ('工具底座', COL['green'], COL['green_l'], [
            ('RoboSimStudio', '交互式 Real2Sim 工具包：Newton 物理引擎\n求解器/接触模型/物理参数可编辑'),
        ]),
    ]
    for ci, (header, accent, fillc, cards) in enumerate(cols):
        x = 0.55 + ci * 3.13
        add_rect(s, x, 1.42, 2.95, 0.48, fill=accent, radius=True)
        add_text(s, x + 0.08, 1.49, 2.8, 0.32, header, size=11.5, bold=True, color=COL['white'], align=PP_ALIGN.CENTER)
        yy = 2.04
        for name, desc in cards:
            h = 1.28 if ci != 3 else 1.55
            add_rect(s, x, yy, 2.95, h, fill=fillc, line=COL['line'], radius=True)
            add_text(s, x + 0.15, yy + 0.10, 2.65, 0.30, name, size=12, bold=True, color=accent)
            add_text(s, x + 0.15, yy + 0.42, 2.65, h - 0.48, desc, size=9.5, color=COL['black'], line_spacing=1.02)
            yy += h + 0.16
    add_text(s, 0.58, 6.78, 12.2, 0.26, '说明：前 7 篇笔记对应 9 篇核心论文；第 8 篇（于超 THU）对应 Skydive / RUABench 新增章节。',
             size=9.5, color=COL['gray'], italic=True)


# ---------------- 4. Four evolutions ----------------
def slide_evolution():
    s = add_base(prs, 'Sim2Real 的四次演进：为什么现在走向 Agentic Sim2Real', 'Guanya Shi 小红书笔记 + SimEX / Cléo 论文背景', next_page())
    steps = [
        ('1.0', 'MPC', '部署时在线求解最优控制\n依赖精确模型与人工设计的 cost / 约束', COL['gray']),
        ('2.0', 'Sim2Real RL', '训练阶段用近乎无限仿真算力求解\n再 amortize 到神经网络策略', COL['teal']),
        ('3.0', 'Real2Sim2Real', '从真实观测重建/校准仿真\n仿真中训练后再迁回真实', COL['orange']),
        ('4.0', 'Agentic Sim2Real', 'LLM/Agent 自动建仿真、设计课程、写策略、修代码\n搜索计算再 amortize 到策略', COL['purple']),
    ]
    for i, (ver, title, desc, accent) in enumerate(steps):
        x = 0.55 + i * 3.13
        add_rect(s, x, 1.65, 2.95, 2.55, fill=COL['white'], line=COL['line'], radius=True)
        add_rect(s, x, 1.65, 2.95, 0.09, fill=accent)
        add_text(s, x + 0.18, 1.82, 2.6, 0.5, ver, size=28, bold=True, color=accent)
        add_text(s, x + 0.18, 2.38, 2.6, 0.36, title, size=15.5, bold=True, color=COL['navy'])
        add_text(s, x + 0.18, 2.86, 2.6, 1.15, desc, size=10.5, color=COL['gray'], line_spacing=1.1)
        if i < 3:
            add_text(s, x + 2.96, 2.62, 0.22, 0.4, '›', size=26, bold=True, color=COL['line'], align=PP_ALIGN.CENTER)
    add_card(s, 0.55, 4.48, 6.1, 2.1, '两次 Amortization（摊销）', [
        '① LLM 在预训练阶段已经拥有大量机器人相关智能和工具使用能力，无需从头通过 RL/BC 学出。',
        '② Agent 设计控制策略所需的搜索/试错计算，可再次摊销到可实时运行的神经网络策略中。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=11.2)
    add_card(s, 6.78, 4.48, 6.0, 2.1, '对 System 1 与经典控制的启示', [
        'System 1（快系统）仍重要，但可从“自底向上 BC/VLA”转向“自顶向下”学习范式。',
        'MPC 的瓶颈是 cost / terminal value / dynamics / constraints / initial solution 的设计——这正是 Agent 擅长的。',
        'Sim 是 code：模型越强，sim2real gap 越不重要；有真实反馈，仿真问题会被逐步解决。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.6)


# ---------------- 5. RoMA method ----------------
def slide_roma_method():
    s = add_base(prs, 'Baseline｜RoMA：让 VLM 既造练兵场，又亲自当策略', 'RoMA: VLM as Universal Robot Policy via Environment Scaling · arXiv:2611.41797', next_page())
    add_card(s, 0.55, 1.42, 4.1, 5.35, '两个角色，同一个 VLM', [
        {'text': '① Agentic World Model：VLM 编程 Agent 写自包含 SAPIEN 环境程序，自动生成 5,000 个可验证任务。', 'bold': False},
        {'text': '② Robot Policy：RoMA-27B 在生成环境中后训练，直接以像素 + 相机几何 + 机器人状态输出原子动作。', 'bold': False},
        {'text': '零外部机器人数据 / 零人类示范', 'bold': True, 'color': COL['teal']},
        {'text': '训练任务不包含 LIBERO / RoboLab 的任何场景、资产或初始状态。', 'level': 1},
        {'text': '每个任务程序包含 5 部分：build() 场景、3 条改写指令、check() 成功判定、goal() 目标状态、counterexamples() 近失败反例。', 'space_after': 5},
        {'text': '三关验证：起点 check=False、目标 check=True、所有反例 check=False；未通过就根据渲染图与测量报告改代码。', 'space_after': 5},
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=15, body_size=10.8)

    add_card(s, 4.82, 1.42, 4.05, 5.35, '策略如何“算”出动作', [
        '每轮输入：语言指令、前视/腕部 RGB、相机位姿与焦距 K/R/C、机器人状态（指尖位置/朝向/夹爪开度）、上轮结果与笔记。',
        '输出：自由工作区（2D grounding + 坐标计算）、跨轮笔记、最多 4 个原子动作。',
        '动作：基座系厘米级平移、腕部旋转、夹爪开合、朝向预设、home/wait/完成。',
        '核心公式：像素 + 相机内参 → 射线；与桌面/第二视角射线求交 → 3D 目标点。',
        '迭代校准：先移动到目标上方俯视复核残余偏差，再腕部画面精修。',
        '训练：先用编程 Agent 求解轨迹做 SFT，再用同一 check() 作为 RL 奖励。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=15, body_size=10.4)

    add_card(s, 9.04, 1.42, 3.74, 5.35, '关键设计亮点', [
        '相机参数是输入，不是权重：换相机/物理引擎/机械臂时几何程序可迁移。',
        '无需外部检测、分割、深度或抓取规划工具：定位与动作都由 VLM 原生能力完成。',
        '任务分布：on top 40%、articulated 26%、inside 24%、placement 6%、orientation 5%。',
        '两个本体：Franka Panda 75%、AgileX PiPER + Pika 25%。',
        '3,115 个扫描物体、105 个关节类物体（OmniObject3D / YCB / GSO / ArtVIP）。',
        '效率：每个接受环境平均 2.3 次测量报告、1.3 次场景构建、1.2 次预览。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=15, body_size=10.4)


# ---------------- 6. RoMA results ----------------
def slide_roma_results():
    s = add_base(prs, 'Baseline｜RoMA 设计了什么实验、结果如何', '三类零样本迁移实验：MuJoCo (LIBERO-Pro)、Isaac Sim (RoboLab-120)、真机 PiPER+Pika', next_page())
    metrics = [
        ('56.07%', 'LIBERO-Pro 成功率', COL['teal'], '环境 100→5,000；起点 11.07%'),
        ('70.8%', 'LIBERO-Pro Spatial', COL['orange'], '708 / 1,000'),
        ('39.3% / 53.0', 'RoboLab-120 成功率 / Score', COL['purple'], '472 / 1,200'),
        ('76.7%', '真实机器人 30 次试验', COL['green'], '23 / 30，10 个任务'),
    ]
    for i, (v, l, c, sub) in enumerate(metrics):
        add_metric(s, 0.55 + i * 3.13, 1.42, 2.95, 1.32, v, l, c, sub)
    add_card(s, 0.55, 2.95, 4.0, 3.75, '实验设计', [
        'LIBERO-Pro：Object/Goal/Spatial 三套，每套 500 位置扰动 + 500 任务扰动，共 3,000 次 rollout；10 任务 × 50 初始状态。',
        'RoboLab-120：Isaac Sim + 未见过的 Robotiq 夹爪，共 1,200 次评估，报告成功率与 progress score。',
        '真实世界：PiPER + Pika，前视 + 腕部 RGB，10 个高精度任务，30 次试验。',
        '保留能力：7 个多模态/数学基准，验证后训练不损 VLM 推理。',
        '对比基线：PEAR-27B（RL）、DROID 训练的 VLA、π0.5、Isaac Sim RL 模型等。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.2)
    add_card(s, 4.72, 2.95, 4.05, 3.75, '关键结论', [
        '环境 Scaling 是主因：环境池从 100 扩到 5,000，LIBERO-Pro 从 11.07% 提升到 56.07%。',
        'Spatial 达到 70.8%，超过直接在 LIBERO 上 RL 的策略。',
        'RoboLab-120 上 39.3% / 53.0，高于 π0.5 的 28%（小红书笔记口径）与 PEAR-27B。',
        '真机 23/30（76.7%），覆盖紧间隙插入、直立堆叠、多阶段操作。',
        '每轮推理 4.75 s（2×H100），比 PEAR-27B 快 8.9×。',
        '验证器质量：12.9% 的测量报告标记出坏 check，20.1% 环境因此修订；接受时 99.9% 通过三关。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.0)
    add_card(s, 8.96, 2.95, 3.82, 3.75, '局限与启示', [
        '只适合准静态/慢速精细操作，还达不到实时动态控制。',
        'check() 是程序化验证，不是形式化完备证明；仍可能出现判定漏洞。',
        '27B VLM 推理 4.75s/轮，离高频控制有差距。',
        '启示：与其手工造 benchmark，不如让 Agent 生成“可执行 + 可验证”的环境，并把验证器贯穿 SFT 与 RL。',
    ], accent=COL['red'], fill=COL['red_l'], title_size=14, body_size=10.4)


# ---------------- 7. Real2Worlds2Real ----------------
def slide_r2w2r():
    s = add_base(prs, 'Real2Worlds2Real：自改进 Agentic Real2Sim2Real 闭环', 'UC Berkeley × NVIDIA · arXiv:2611.31098 · 代码开源', next_page())
    add_card(s, 0.55, 1.42, 3.94, 5.35, '方法：Real → Worlds → Real', [
        '① Real2Worlds：输入 RGB 视频，Agent 调度视觉/3D/物理工具，检查视觉与物理差异并重生成资产，直到几何/动力学对齐。',
        '② 数字孪生 → 数字表亲：换房间、布局、物体与物理参数，扩展成多样、可物理执行的世界。',
        '③ Worlds2Real：根据仿真 rollout 反馈，在 RL / IL / 交互纠正 / MPC / Code-as-Policy 间选择并改进策略，再迁移真机。',
        '④ 技能库：把验证过的“建世界 + 开发策略”流程沉淀为可复用技能，支持长时序组合。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.3)

    add_metric(s, 4.65, 1.42, 1.92, 1.15, '23.8', '视觉 PSNR ↑', COL['orange'], 'PolaRiS 21.5')
    add_metric(s, 6.68, 1.42, 1.92, 1.15, '0.85', 'SSIM ↑', COL['orange'], 'PolaRiS 0.72')
    add_metric(s, 8.71, 1.42, 1.92, 1.15, '0.63', '物理稳定性 ↑', COL['green'], 'PolaRiS 0.28')
    add_metric(s, 10.74, 1.42, 2.04, 1.15, '82.2%', 'LIBERO-Pro Long', COL['purple'], '技能 0 → 136，52.9% 起')

    add_card(s, 4.65, 2.74, 4.0, 4.03, '实验设计', [
        '真实机器人：Dexmate + Sharpa 灵巧手 + Orbbec RGB-D；8 个高精度任务，每任务 30 次试验。',
        '对比：(a) 世界构建：ACT、Real-World Training、PolaRiS、SimFoundry；(b) 策略开发：ACT、ENPIRE、ASPIRE。',
        '世界质量：PSNR/SSIM/LPIPS、深度、Object F1、位置、表面 F-score、Stability、Penetration、Support recall、Occupancy IoU。',
        '物理校准：7 个参数估计任务，参数误差 4.2%、预测误差 2.6%、约束违反 0%。',
        'Scaling：训练世界数 10 → 1,000（固定 1,000 演示），未见场景成功率 17% → 71%；交互数据增加也会先升后平台，DAgger 可继续提升。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=9.9)

    add_card(s, 8.80, 2.74, 3.98, 4.03, '关键结果', [
        '世界构建：Peg 100%、Cup 100%、Gear 93.3%、Wipe 70.0%、Cap 93.3%（每任务 30 次）。',
        '对比 SimFoundry 的 Gear 40% 等，定位精度决定 RL 改进能否迁移。',
        '策略开发：Lift 100%、PickPlace 90%、Nut 73.3%、Cup 100%，优于 ASPIRE / ENPIRE。',
        '技能库增长使长时程成功率 52.9% → 82.2%；位置扰动 46.8→78.8，任务扰动 59.0→85.6。',
        '消融：w/o agent 与 w/o adaptive refinement 在全部世界质量维度下降。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=9.8)


# ---------------- 8. RoboExpand ----------------
def slide_roboexpand():
    s = add_base(prs, 'RoboExpand：从 1 条真机演示扩展出 N 条训练数据', 'arXiv:2611.36418 · 项目页 roboexpand.github.io · 3 平台 4 任务', next_page())
    add_card(s, 0.55, 1.42, 4.0, 5.35, '三步数据引擎', [
        '① 重建 Agent：标定相机、重建物体几何/材质/布局、添加碰撞与物理参数；在仿真重放动作，比较接触与物体运动差异，迭代修正场景。',
        '② 轨迹泛化 Agent：把参考动作拆成抓取/搬运/放下；采样新布局，保留仍有效的动作段，受影响段用 cuRobo 重新规划。',
        '③ 多视角视频 Transfer：仿真深度保留动作与场景结构；参考图 + 文字描述控制外观；头部与双腕相机跨视角残差同步生成，历史条件续写长轨迹。',
        '输出帧与仿真动作、状态严格对齐，可直接训练 VLA 策略。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.2)
    add_metric(s, 4.74, 1.42, 2.45, 1.18, '93.8%', '轨迹规划成功率', COL['orange'], '720 / 768 种布局，9 个任务')
    add_metric(s, 7.35, 1.42, 2.45, 1.18, '72.5%', 'RoboExpand 生成数据', COL['green'], '微调 π0.5')
    add_metric(s, 9.96, 1.42, 2.82, 1.18, '40.0% → 75.0%', '原始仿真 → 真实示范', COL['purple'], '参照两端')
    add_card(s, 4.74, 2.80, 3.96, 3.97, '实验设计与结果', [
        '平台：Astribot、AgileX、Tienyi 2.0；4 个任务；每任务 80 条训练数据；每任务 10 次真机评估。',
        '默认场景：原始仿真渲染 40.0% → RoboExpand 72.5% → 真实示范 75.0%。',
        '视觉泛化（Astribot 2 任务 × 5 种视觉条件）：默认真机示范 39.0% → 覆盖条件的合成数据 68.0%。',
        '对比基线：原始仿真渲染、真实示范、以及不同视觉条件组合。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.2)
    add_card(s, 8.88, 2.80, 3.90, 3.97, '为什么值得复现', [
        '把“数据扩增”拆成可独立验证的三段：几何/物理重建、轨迹重规划、多视角外观迁移。',
        '不依赖真机即可完成前两段的仿真复现：布局扩展 + 重规划 + 成功判定。',
        '关键 insight：仿真渲染本身不够（40%），外观/视觉多样性才是逼近真机数据的关键。',
        '我们的轻量复现将重点检验：1 条演示 → K 条布局/视觉扩展对默认分布与 OOD 分布的收益。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.2)


# ---------------- 9. SPAR ----------------
def slide_spar():
    s = add_base(prs, 'SPAR：把“机器人控制”当成基座模型的原生任务', 'Scaling Native Robot Control in Foundation Models · 美团 Robotics · 代码/权重/数据开源', next_page())
    add_card(s, 0.55, 1.42, 4.1, 5.35, '全生命周期训练管线', [
        '模型：Qwen3.5-9B（不改 VLM 结构），直接输出 ΔEEF 动作 token；数据引擎含约 500K 真实轨迹。',
        'CPT：16K 上下文、约 45B token 的具身持续预训练，把物理与 3D 信息内化进权重。',
        'Co-SFT：278K 上下文 FSDP2 + Ulysses SP，多源机器人数据（含 MuJoCo 闭环回放验证与卡死轮掩码）。',
        'RL：多轮在线 RL，FDPO + TB-Norm + SCAH（基于 verl）。',
        '部署：单张 RTX 5090D 上 9B 模型 92.0 ms/步（12.26× 加速），继续优化可接近 VLA 速度。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.2)
    add_metric(s, 4.84, 1.42, 2.02, 1.15, '99.55%', 'LIBERO-2000 快速模式', COL['orange'], '0-CoT；思考模式 99.15%')
    add_metric(s, 6.96, 1.42, 2.02, 1.15, '80.25%', 'LIBERO-Pro OOD', COL['purple'], '比 π0.5 高 27.0pt')
    add_metric(s, 9.08, 1.42, 1.85, 1.15, '89.71%', 'LIBERO-Plus', COL['green'], '鲁棒性套件')
    add_metric(s, 11.03, 1.42, 1.75, 1.15, '+5.09', '16 基准 VLM', COL['teal'], 'RL 后提升（pt）')
    add_card(s, 4.84, 2.78, 4.0, 3.99, '实验设计与关键结果', [
        '单臂 LIBERO：LIBERO-2000 快速 99.55%（1,991/2,000）/ 思考 99.15%（1,983/2,000）。',
        'OOD：LIBERO-Plus 89.71%；LIBERO-Pro 80.25%，比 π0.5 高 27.0pt，打破 VLA 44–53% 的天花板。',
        '双臂：RoboDojo-2 87.46%；完整 RoboDojo 24/54 非零任务、平均 12.27%（PEAR-27B 为 4.16%）。',
        'VLM 保持：CPT+SFT+RL 后 16 个 VLM 基准不降反增（+5.09pt），避免“训动作就降智”。',
        'CoT：0 CoT 即精准控制；仅少数极长程任务开 CoT 略优。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=9.9)
    add_card(s, 9.00, 2.78, 3.78, 3.99, '核心 Insight', [
        '具身能力可以作为基座模型的一项子任务被训进去。',
        'PT 已把物理和 3D 信息内化，native RUA 不必依赖“雷霆大思考”。',
        'VLM 任务能力反哺控制 OOD；双臂 RL 可零样本提升单臂，存在跨构型正向迁移。',
        'CPT 与多任务 Co-SFT 都值得继续 Scaling；4B 与 27B 在路线图中。',
        '这也解释了为什么 SPAR 是最适合做“官方代码复现”的一篇：代码、权重、评测与数据均开源。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.2)


# ---------------- 10. DaP ----------------
def slide_dap():
    s = add_base(prs, 'Dataset as Policy (DaP)：把真机数据变成可组合的“策略”', 'Sharpa × NTU MARS Lab · arXiv:2612.14378 · 灵巧手 agentic 新范式', next_page())
    add_card(s, 0.55, 1.42, 4.05, 5.35, '方法：数据即策略', [
        '数据：SharpaDex v1.0，300 小时，28,993 条示范，59 个任务，两只 22-DoF 触觉手。',
        '离线：按指尖力/接触变化切分示范，得到 211,647 个 contact snippet（抓取/操作/释放片段），按手状态兼容性连成图。',
        '在线视觉+触觉适配：立体视觉拟合物体形状，Agent 决定接触放置；每个手指按触觉力缩放闭合量。',
        'Agentic composition：给定新指令，Coding Agent 在图中为每只手规划路径，执行片段并为未覆盖动作（如搅拌）写代码。',
        'Data Engine：验证成功的真机运行转为示范，回流扩充数据集与片段图，也可用于训练 VLA/IL 策略。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.0)
    add_metric(s, 4.78, 1.42, 2.5, 1.18, '80%', 'DaP 总成功率', COL['green'], '50 次真机试验')
    add_metric(s, 7.41, 1.42, 2.5, 1.18, '18%', 'RAX 编码智能体', COL['orange'], '无接触片段')
    add_metric(s, 10.04, 1.42, 2.74, 1.18, '0%', 'π0.5 微调 VLA', COL['red'], '同数据集 59 个任务')
    add_card(s, 4.78, 2.80, 3.96, 3.97, '实验设计与结果', [
        '测试任务：3 个未见瓶子拧盖、闪烁彩光下抓放苹果/积木、数据集中不存在的 8 阶段 salt 任务。',
        'Bottle 1：9/10；Bottle 2（玻璃窄颈）：4/10；Bottle 3：9/10；Pick & Place：10/10；Salt：8/10。',
        '8 阶段 salt 任务中，片段提供舀盐/擦刀等 5 段，Agent 自己编写搅拌、双手分离、归还勺子 3 段。',
        'Data Engine：DaP 完成 10/10 的 50 条验证示范微调 π0.5 后，π0.5 在新任务上达到 9/10。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.0)
    add_card(s, 8.92, 2.80, 3.86, 3.97, '意义与局限', [
        '不训练新策略：在推理时把已有遥操数据改造成新任务的程序。',
        '解决 Coding Agent 从零写 contact-rich 手指动作的难题，同时避免 VLA 每任务重新采集数据。',
        '形成闭环：数据 → 新任务 → 验证数据 → 训练策略/扩充动作库。',
        '局限：高度依赖已有接触片段覆盖与触觉/立体视觉硬件；跨本体迁移仍待验证（作者回复目前都在自己的本体上）。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.0)


# ---------------- 11. SimEX ----------------
def slide_simex():
    s = add_base(prs, 'SimEX：用“自动研究 Agent”把仿真变成机器人能力的训练场', 'SimEX: Simulation-Integrated Robotics AutoResearch · arXiv:2609.38982', next_page())
    add_card(s, 0.55, 1.42, 4.15, 5.35, '两阶段方法', [
        '阶段 1：开放式仿真自动研究。编码 Agent 在无真实分布、无人工指标的情况下，自己生成任务、变化与仿真沙盒，发展可复用的工具箱（toolbox.py + skill.md）。',
        '阶段 2：沙盒引导修复。把有限的真机试错与仿真实验交错：在仿真沙盒中快速验证修复，再把修复后的能力部署到真机。',
        '输入：自然语言任务描述 + 当前工具箱；输出：可执行的机器人程序（code-as-policy）。',
        '目标：让预训练 Agent 的搜索/试错发生在仿真里，降低真机交互成本。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.2)
    add_metric(s, 4.92, 1.42, 2.45, 1.18, '26 / 30', '真实机器人评估试验', COL['green'], '3 个任务族，各 10 次')
    add_metric(s, 7.55, 1.42, 2.45, 1.18, '≤ 3 / 30', '最强基线成功数', COL['red'], 'Direct CaP / ENPIRE / ASPIRE 等')
    add_metric(s, 10.18, 1.42, 2.60, 1.18, '85%', 'Barcode 平均成功率', COL['purple'], '外部基线最高 ≤18%')
    add_card(s, 4.92, 2.80, 3.92, 3.97, '实验设计', [
        '三个操作任务族：盘子入箱（长时程搬运）、毛巾折叠（可变形体）、条码扫描（长时程 + 接触）。',
        '真机：YAM 机器人，每任务 5 次适配试次（约 10 分钟交互），再评估 10 次。',
        '真实结果：Plate 10/10、Towel 8/10、Barcode 8/10；Direct CaP / ENPIRE / ZS Sim2Real / ASPIRE 均远低于此。',
        '受控 Sim-to-Sim：条码/盘子用 MuJoCo 沙盒 + Isaac Sim 评估；毛巾用 FLASH 沙盒 + MJWarp Flex 评估；21 个任务。',
        '消融：no discovery、direct repair、无种群/无能力库回放等。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=9.8)
    add_card(s, 9.02, 2.80, 3.76, 3.97, '关键结论', [
        '仅 5 次真机试错预算下，仿真沙盒引导修复显著放大有限真实反馈。',
        'SimEX 在 21 个 sim-to-sim 任务上达到或超过每个外部基线。',
        '沙盒不是一次性迁移：共享同一阶段 1 工具箱的方法开始时都接近 0，但 1 次部署 + 1 次修复后快速提升。',
        '启示：Agentic Sim2Real 的核心不是“一次 zero-shot”，而是“仿真中低成本试错 + 真实反馈纠偏”。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.2)


# ---------------- 12. Cleo ----------------
def slide_cleo():
    s = add_base(prs, 'Cléo：从 Robot-Use 到 Robot-Dev Agent', 'Cléo: From Robot-Use To Robot-Dev Agents · arXiv:2612.07934', next_page())
    add_card(s, 0.55, 1.42, 4.2, 5.35, '方法：Agent 负责“开发”，策略负责“实时控制”', [
        '① Agentic Real2Sim：从真实场景的单张图像出发，Agent 在仿真中重建场景；可读取特权状态、暂停并大量试错。',
        '② 自动生成数据：根据任务写控制器或跑 RL；失败时检查仿真器状态、修改方法并重试。',
        '③ 训练学生：π0.5 或 Qwen3.6-35B-A3B（NAT 动作 token），只从机器人观测学习，输出关节动作。',
        '④ 迭代回路：仿真中做 DAgger 式教师接管；真实 rollout 暴露出仿真遗漏（如杯子滚出范围）就修仿真。',
        '⑤ 部署：Agent 退出控制回路，实时策略控制机器人；决策模型异步挑选技能。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=9.9)
    add_metric(s, 4.96, 1.42, 2.45, 1.18, '65.7% → 100%', 'Astra 仿真抓取成功率', COL['orange'], '使用特权状态后')
    add_metric(s, 7.59, 1.42, 2.45, 1.18, '84.3%', 'Qwen3.6-35B-A3B + NAT', COL['green'], 'V4 仿真抓取，高于 Astra 65.7%')
    add_metric(s, 10.22, 1.42, 2.56, 1.18, '45 / 83 / 140 ms', 'RTX 5090 推理延迟', COL['purple'], 'π0.5 / Qwen NAT / 决策模型')
    add_card(s, 4.96, 2.80, 3.92, 3.97, '实验内容', [
        '任务覆盖：抓取-放置、反应式技能（空中曲棍球、乒乓球颠球）、精密操作（工具头插入等）。',
        '真实机器人结果（论文图 5–11）：包含多类任务的成功率、迭代版本 V1–V6 的提升轨迹。',
        '对比：直接使用 Robot-Use Agent（Astra）vs Agent 建仿真后训练的学生策略。',
        '关键观察：仿真中的特权状态让 Agent 强得多；但最终学生策略只依赖真实可得的相机与机器人状态。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.0)
    add_card(s, 9.02, 2.80, 3.76, 3.97, '意义：System 2 → System 1 的分工', [
        'Agent 不直接实时控制：它把推理/搜索花在“开发阶段”，最终把能力 amortize 进实时策略。',
        '这正对应 Guanya 笔记中的观点：Agentic Sim2Real 的两次 amortization。',
        '与 SimEX 的区别：SimEX 保留 code-as-policy 工具箱；Cléo 蒸馏成实时神经策略。',
        '局限：需要可靠的仿真器与特权状态；真实世界长尾失败仍需人类介入或额外真实数据。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.0)


# ---------------- 13. GaP + RoboSimStudio ----------------
def slide_gap_rss():
    s = add_base(prs, 'GaP 与 RoboSimStudio：计算图策略 + 可编辑 Real2Sim 底座', 'GaP arXiv:2607.05369 · RoboSimStudio arXiv:2610.18835', next_page())
    add_card(s, 0.50, 1.42, 6.10, 5.40, 'GaP：Graph-as-Policy（策略就是一张图）', [
        '任务定义：Variational Automation（VA）——机器人需要在大量变化实例上持续、可靠地完成任务。',
        '方法：LLM 把自然语言任务编译成带类型、可验证的模块化技能计算图；在仿真中自学习/递归改进图的成功率、节拍与初始状态覆盖。',
        '实验规模：表 1 每个单元格 100 个任务实例，总计 5,500 次仿真试验；8 个基准，涵盖 LIBERO、LIBERO-Pro、杂货订单履行、杂货包装、爆米花、洗筐等。',
        '仿真结果：在更大的物体位置方差（X-Y 20×20 cm²）、篮子交换、物品置换、混合扰动下保持高鲁棒成功率（0.93–0.99）。',
        '真机结果：Fulfill Grocery Orders 25/25（100%）vs TipTop 8/25；Pack Grocery 28/30 vs 10/30；Make Popcorn 18/20 vs 0/20。',
        '其他真机：USB-C 插入 121/130；Wash Crates 成功率 0.953 vs 人工 0.987；周期时间最多缩短 57%。',
        '消融：去掉图结构直接用单个 LLM 生成 Python 脚本，成功率坍塌至 0。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=9.8)
    add_card(s, 6.78, 1.42, 6.02, 5.40, 'RoboSimStudio：让 Real2Sim 的物理选择可编辑', [
        '问题：接触力学、耦合接触动力学、形变、刚度、摩擦难以建模；现有仿真器把求解器/接触模型/参数藏起来。',
        '方法：交互式工具包，把 solver、contact model、物理参数的选择显式化、可编辑，让人类和编码 Agent 都能基于观察到的物理行为快速创建并迭代仿真。',
        '实现：基于开放物理仿真系统 Newton；同时支持刚体、铰接体、可变形体等多物理耦合。',
        '三个案例研究：(1) 视觉评估；(2) 力反馈；(3) 智能体化 Real2Sim2Real：手机视频约 1 小时搭出双臂海绵擦拭多物理仿真，GaP 14 轮把擦拭面积 0%→100% 并部署真机。',
        '意义：为 RoMA / Real2Worlds2Real / GaP 这类“Agent 自动建仿真”的工作提供更可控的物理底座。',
        '局限：仍需人类在环引导，自动化程度与物理保真度依赖具体任务与求解器。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=9.9)


# ---------------- 14. Comparison table ----------------
def slide_compare():
    s = add_base(prs, '9 篇论文横向对比：贡献、关键实验与代表结果', '数字均来自论文正文/表格/项目页（详见中文翻译与论文分析报告）', next_page())
    headers = ['论文', '核心贡献', '关键实验', '代表结果']
    rows = [
        ['RoMA（Baseline）', 'Agent 造 5,000 个可验证环境；VLM 原生几何策略', 'LIBERO-Pro 3,000 rollouts；RoboLab-120 1,200；真机 30 次', '11.07→56.07%；RoboLab 39.3%；真机 76.7%'],
        ['Real2Worlds2Real', '自改进 Agentic Real2Sim2Real + 技能库', '8 个真机任务×30；世界质量 11 指标；世界多样性 10→1,000', 'Peg/Cup 100%；技能库 52.9→82.2%'],
        ['RoboExpand', '1 条演示→布局/动作/多视角视频扩展', '3 平台 4 任务×80 数据；2 个视觉泛化任务', '40.0→72.5% vs 真实 75.0%；OOD 39→68%'],
        ['SPAR', 'VLM 直出 ΔEEF 的 CPT→Co-SFT→RL→部署', 'LIBERO-2000/Plus/Pro；RoboDojo；16 个 VLM 基准', '99.55%；LIBERO-Pro 80.25%；VLM +5.09pt'],
        ['DaP', '遥操接触片段图 + Coding Agent 组合', '50 次真机试验；3 未见瓶；8 阶段 salt 任务', '80% vs RAX 18% vs VLA 0%；salt 8/10'],
        ['SimEX', '仿真集成 AutoResearch + 沙盒引导修复', '3 任务族 30 次真机；21 个 sim-to-sim 任务', '26/30 vs 最强基线 3/30'],
        ['Cléo', 'Robot-Dev Agent：建仿真→生成数据→训实时策略', '抓取、反应式、精密操作；仿真/真机；V1–V6', 'Astra 65.7→100%；NAT V4 84.3%；45 ms 推理'],
        ['GaP', 'Graph-as-Policy：可验证计算图 + 自学习', '5,500 次仿真；真机杂货/爆米花/洗筐', '订单 25/25 vs 8/25；消融 0%'],
        ['RoboSimStudio', '可编辑求解器/接触模型/物理参数的 Real2Sim 工具包', '3 个案例：视觉、力反馈、Agentic Real2Sim2Real', '提供交互式 Real2Sim 与多物理耦合能力'],
    ]
    add_table(s, 0.42, 1.42, 12.5, 5.3, headers, rows, col_widths=[1.55, 3.05, 3.45, 4.0], font_size=8.6, row_height=0.52)


# ---------------- 15. Feasibility ----------------
def slide_feasibility():
    s = add_base(prs, '仿真复现可行性评估：我们选择复现什么', '判断标准：是否开源（代码/权重/数据）、是否依赖真机/闭源 VLM API、5090 单卡能否完成', next_page())
    headers = ['论文', '开源情况', '仿真复现可行性', '本次选择']
    rows = [
        ['RoMA', '代码/权重/100 环境开放（vlm-as-policy/RoMA、HF h-siyuan/roma）；依赖 GPT-6 Astra 与 27B 模型', '中：全量训练需 160 GPU；评测与核心机制可复现', '✔ RoMA-mini 机制复现'],
        ['Real2Worlds2Real', 'GitHub 代码开源（部分任务级代码未放）；依赖 Omniverse + Astra', '中低：依赖多工具/API、资产重建与真机验证，周期长', '✖ 仅方法分析，思想融入 mini 基准'],
        ['RoboExpand', 'Apache-2.0 仓库含资产/演示；视频生成需 5B 模型与大规模数据', '中：布局扩展+重规划可轻量复现；视频生成模型较重', '✔ 扩展机制并入 mini 复现'],
        ['SPAR', '代码、权重、SFT 回放数据、CPT/SFT/RL 权重全部开源', '高：官方 LIBERO 评测 + 9B 权重可在 5090 上尝试', '✔ 官方代码/权重最小真实评测'],
        ['DaP', '代码未开源，仅数据集公开（SharpaDex 300h 真机数据）', '低：依赖 22-DoF 触觉灵巧手与真机', '✖ 方法分析'],
        ['SimEX', '论文与项目页开放，未见代码；依赖付费前沿 agent 与真机/多仿真器', '中：可部分复现仿真 AutoResearch 流程，但需 API + 仿真栈', '✖ 方法分析'],
        ['Cléo', '未核实到完整代码/数据；以真机演示为主', '低–中：需多模态模型 + 仿真环境 + 真机部署', '✖ 方法分析'],
        ['GaP', 'GitHub 开源（graph-robots/graph-as-policy）；需 LLM API key + HF token', '中：仿真 quickstart 需 4090 + 外部 API + gated 模型', '✖ 方法分析'],
        ['RoboSimStudio', '工具链全开源（robosimstudio/robosimstudio），基于 Newton + Viser', '高：单任务可跑，无需闭源模型；agentic 部分需 API', '✖ 本次未展开（时间优先给 SPAR/mini）'],
    ]
    add_table(s, 0.42, 1.42, 12.5, 5.15, headers, rows, col_widths=[1.5, 4.0, 4.4, 2.6], font_size=8.8, row_height=0.52)


# ---------------- 20. Literature ----------------
def slide_literature():
    s = add_base(prs, '相关文献脉络：Sim2Real、Agentic 数据合成与仿真 Scaling', '详细综述见 Downloads\\相关文献调研；共 33 篇（9 核心 + 24 相关代表工作），22 篇可确认开源', next_page())
    cols = [
        ('A. Sim-to-Real / Real2Sim2Real', COL['teal'], COL['teal_l'], [
            '经典路线：域随机化、系统辨识、Real2Sim2Real 校正',
            '代表：DISCOVERSE、EmbodieDreamer、SPI-Active、RoboTwin 2.0、SIM1',
            'Agentic Real2Sim：Agentic Real2Sim、Real2Gym、RoboExpand、Real2Worlds2Real',
            '趋势：从“手工建 sim”走向“Agent 闭环建 sim + 真实反馈校准”',
        ]),
        ('B. Agentic 数据合成 / 自动研究', COL['orange'], COL['orange_l'], [
            '代码生成环境：SimWorld Studio、Gym-Anything、EmbodiedGen V2、Agent-World',
            '数据/能力自改进：EmbodiedSmith、AgenticTask、AURA、Controlled Study',
            '闭环 Agent：SimEX、Cléo、GaP、RoMA、Real2Worlds2Real',
            '组合式数据→程序：DaP、OWMM-Agent',
            '趋势：Agent 不做实时底层控制，而是把搜索摊销进策略/计算图',
        ]),
        ('C. 仿真 Scaling / 机器人基础模型', COL['purple'], COL['purple_l'], [
            '评测规模化：LIBERO / Plus / Pro、RoboLab-120、RoboDojo-2',
            '代表基础模型：OpenVLA、π0.5、PEAR、SPAR、GraspVLA',
            '合成数据：InternData-A1、RoboTwin 2.0、Gym-Anything',
            '关键变量：环境数量、任务多样性、物理保真度、视觉多样性',
            '趋势：环境/数据 Scaling 与基座 VLM 结合，追求跨本体零样本迁移',
        ]),
    ]
    for i, (title, accent, fillc, bullets) in enumerate(cols):
        x = 0.55 + i * 4.15
        add_rect(s, x, 1.45, 3.95, 5.3, fill=fillc, line=COL['line'], radius=True)
        add_rect(s, x, 1.45, 3.95, 0.52, fill=accent, radius=True)
        add_text(s, x + 0.12, 1.53, 3.7, 0.36, title, size=12.5, bold=True, color=COL['white'], align=PP_ALIGN.CENTER)
        add_bullets(s, x + 0.18, 2.12, 3.6, 4.45, bullets, size=10.6, space_after=8, color=COL['black'])
    add_text(s, 0.58, 6.85, 12.2, 0.22, '注：33 篇文献的完整表格（含 arXiv 编号、机构、开源状态、URL）见 papers.csv。',
             size=9, color=COL['gray'], italic=True)


# ---------------- 21. Conclusion ----------------
def slide_conclusion():
    s = add_base(prs, '结论与下一步：Agentic Sim2Real 的共识与待解问题', '', next_page())
    add_card(s, 0.55, 1.42, 6.05, 5.35, '五个共识', [
        '① 环境/数据 Scaling 是第一步：RoMA 100→5,000、Real2Worlds2Real 世界 10→1,000、SPAR 全生命周期 Scaling 都指向同一结论。',
        '② 验证器是核心基础设施：程序化 check() 同时用于筛环境、筛 SFT 轨迹和 RL 奖励；坏 check 会污染全部下游。',
        '③ Agent 的价值在“开发阶段”：建仿真、写代码、设计课程、修复失败，再把搜索摊销到实时策略或计算图。',
        '④ 视觉/物理保真度决定迁移：RoboExpand 的 40%→72.5% 与 Real2Worlds2Real 的世界质量消融都说明“能跑”不等于“像真实”。',
        '⑤ 原生 VLM 路线成立：SPAR 证明具身可作为基座子任务训练且不损 VLM；RoMA 证明原生 grounding + 几何算术可跨本体。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=15, body_size=10.8)
    add_card(s, 6.78, 1.42, 6.02, 2.55, '仍待解决的问题', [
        '实时性：RoMA 4.75 s/轮、SPAR 100–200 ms/步，距高频动态控制仍有差距。',
        '验证完备性：程序化 check 不是形式化证明，长尾反例如何系统生成？',
        '真机依赖：DaP / SimEX / Cléo 等最终仍需要真机数据或反馈；仿真上限在哪里？',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.2)
    add_card(s, 6.78, 4.18, 6.02, 2.59, '我们下一步可以做什么', [
        '把 mini 基准扩展到真实操作仿真（MuJoCo / SAPIEN / LIBERO）并接入开源 VLM。',
        '尝试 SPAR-9B 完整 LIBERO-Pro / RoboDojo 评测（需要更大磁盘与下载时间）。',
        '把 Real2Worlds2Real 的“差异驱动世界修订”与 SimEX 的“沙盒引导修复”加入 benchmark。',
        '复现更多 Agentic 论文并统一协议，形成可复用的 Agentic Sim2Real 测试平台。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.0)


# ---------------- 22. Deliverables ----------------
def slide_deliverables():
    s = add_base(prs, '交付物清单与链接', '所有文件均在 C:\\Users\\tzh03\\Downloads 下（除特别说明）', next_page())
    add_card(s, 0.55, 1.42, 6.1, 5.35, '本地交付物', [
        '论文中文翻译：`论文中文翻译\\01_RoMA_中文翻译.md` … `09_RoboSimStudio_中文翻译.md`，以及原始 PDF、打包 zip',
        '论文分析：`论文分析\\论文实验与内容分析.md`、`paper_analysis.json`',
        '相关文献：`相关文献调研\\Sim2Real_AgenticDataSynthesis_SimScaling_文献综述.md`、`papers.csv`',
        '复现结果：`SPAR(_extended)\\`、`RoMA_mini(v1/v2)\\`、`Mini_SimEX_R2W2R\\`、`RoMA_27B(_vllm)\\`、`RoboSimStudio(_deep)\\`、`GaP_vllm\\`、`VLM_Mini_MuJoCo\\`、`Skydive_RUABench_like\\` 等',
        'PPT：`PPT\\Agentic_Sim2Real_论文精读与复现_2026-12-15.pptx`',
        '源码：`repro\\agentic-sim2real-repro\\`',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.4)
    add_card(s, 6.82, 1.42, 5.98, 2.7, 'GitHub 仓库（WSL gh 创建）', [
        REPO_URL,
        '包含：mini 仿真代码、复现脚本/结果、论文分析、翻译索引与 PPT 源文件',
        '创建方式：WSL 内 `gh repo create tzhazuma/agentic-sim2real-repro --public`',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.4)
    add_card(s, 6.82, 4.26, 5.98, 2.51, '数据来源与致谢', [
        '小红书笔记：牛码、Panda师兄的AI笔记、Guanya、上大学、macarich、momo、丨J丨、于超 THU',
        '论文作者与开源团队：RoMA、Real2Worlds2Real、RoboExpand、SPAR、DaP、SimEX、Cléo、GaP、RoboSimStudio',
        '计算资源：5090 服务器 10.19.138.148 / 10.19.138.149（GPU3 空闲卡等）',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.2)


def read_json(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def add_repro_placeholder():
    """Placeholder if final metrics files are not yet present."""
    s = add_base(prs, '复现结果（生成中）', '等待 SPAR 官方评测与 RoMA/RoboExpand mini 复现子智能体返回真实指标', next_page())
    add_text(s, 0.7, 2.7, 11.8, 1.2, '本页将在子智能体完成后由 build_ppt.py 自动替换为真实复现数据。', size=22, bold=True,
             color=COL['navy'], align=PP_ALIGN.CENTER)
    add_text(s, 0.7, 3.7, 11.8, 0.8, '见 C:\\Users\\tzh03\\Downloads\\复现结果\\SPAR 与 RoMA_RoboExpand_mini 下的 report.md', size=13,
             color=COL['gray'], align=PP_ALIGN.CENTER)


# Build static slides
slide_cover()
slide_overview()
slide_map()
slide_evolution()
slide_roma_method()
slide_roma_results()
slide_r2w2r()
slide_roboexpand()
slide_spar()
slide_dap()
slide_simex()
slide_cleo()
slide_gap_rss()
slide_compare()
slide_feasibility()

# Repro slides inserted later via separate module if present
try:
    from repro_slides import build_repro_slides
    build_repro_slides(prs, next_page)
except Exception as e:
    print('repro_slides not available yet:', e)
    add_repro_placeholder()
    add_repro_placeholder()
    add_repro_placeholder()
    add_repro_placeholder()

slide_literature()
slide_conclusion()
slide_deliverables()

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print('saved', OUT, 'slides', len(prs.slides))
