# -*- coding: utf-8 -*-
"""Build FULL-project 16:9 PPT (Dec 15 -> Dec 29 all 7 stages + future 12-week plan) to Downloads."""
import os, sys, json
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from ppt_helpers import (new_prs, blank_slide, add_bullets, add_box, add_pic_fit, add_table,
                         NAVY, BLUE, DARK, GRAY, LIGHT_BG, WHITE, ACCENT)
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

TEAL = RGBColor(0x1E, 0x9E, 0x8A)
RED = RGBColor(0xC0, 0x39, 0x2B)
PURPLE = RGBColor(0x7D, 0x3C, 0x98)
GREEN_BG = RGBColor(0xE8, 0xF6, 0xF2)
ORANGE_BG = RGBColor(0xFD, 0xF6, 0xEC)
RED_BG = RGBColor(0xFD, 0xED, 0xEC)

FIGDIR = r"C:\Users\tzh03\Downloads\复现结果\全项目总结_图表"
OUT_PPTX = r"C:\Users\tzh03\Downloads\R2S2R全项目总结与未来规划汇报.pptx"

ROOT6 = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准"
T2 = json.load(open(os.path.join(ROOT6, "T2_安全门控路由", "t2_v3_results.json"), encoding="utf-8"))
T3A = json.load(open(os.path.join(ROOT6, "T3a_文法约束解码", "p6_constrained_results.json"), encoding="utf-8"))
LIB = json.load(open(os.path.join(ROOT6, "T4_外部基准与多扰动", "p6_libero_plus_results.json"), encoding="utf-8"))


def fp(name):
    return os.path.join(FIGDIR, name)


def banner(slide, text, x=0.5, y=6.38, w=12.3, h=0.58, bg=LIGHT_BG, color=NAVY, fs=13):
    sh = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = BLUE; sh.line.width = Pt(1.0)
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0.14); tf.margin_top = Inches(0.07)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(fs); r.font.bold = True; r.font.color.rgb = color


def cover(prs):
    s = blank_slide(prs)
    bar = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(2.7))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(12.0), Inches(1.2))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "Real2Sim2Real（R2S2R）全项目总结与未来规划"
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = WHITE
    sb = s.shapes.add_textbox(Inches(0.72), Inches(1.55), Inches(12.0), Inches(0.95))
    p = sb.text_frame.paragraphs[0]
    r2 = p.add_run(); r2.text = "从文献复现到分层自进化具身框架：七个阶段的全链路实测记录与真机落地路线\n2026.12.15 – 2026.12.29  |  所有数字均来自真实物理仿真与真实模型训练/推理"
    r2.font.name = "Microsoft YaHei"; r2.font.size = Pt(14); r2.font.color.rgb = RGBColor(0xD8, 0xE4, 0xF8)

    cards = [
        (0.7, "双臂三档 100%", ["干净 / 干扰 / 强干扰各 50/50", "上一轮强干扰仅 76%", "跨臂接管图级全局恢复"], TEAL, GREEN_BG),
        (4.7, "连续重碰降一个量级", ["纯任务路由 100% 撞柱", "安全路由均值降到 10.8%", "成功率保持 95–100%"], BLUE, LIGHT_BG),
        (8.7, "紧凑语言 99.5%", ["38 符号词表压缩 2.47×", "文法约束后语法 100%", "慢解码 8× 时 L3 快 24%"], ACCENT, ORANGE_BG),
        (0.7, "5cm 偏差照样抓", ["眼在手上相对视觉伺服", "全局偏差 5cm 下 275/275", "开环同偏差掉到 0/25"], NAVY, LIGHT_BG),
    ]
    # 4 cards in one row at bottom of hero area
    for i, (_, t, lines, bc, bgc) in enumerate(cards):
        add_box(s, 0.55 + i * 3.14, 3.25, 2.95, 2.15, t, lines, fill_rgb=bgc, border_rgb=bc, fs_t=17, fs_b=12.5)
    tb2 = s.shapes.add_textbox(Inches(0.7), Inches(6.0), Inches(12.0), Inches(0.5))
    r3 = tb2.text_frame.paragraphs[0].add_run()
    r3.text = "边界声明：当前闭环、训练与自进化指标均在仿真 + 真实模型推理/训练下取得；真机闭环执行属于下一阶段 F3 计划"
    r3.font.name = "Microsoft YaHei"; r3.font.size = Pt(13); r3.font.color.rgb = RED


def main():
    prs = new_prs()
    cover(prs)  # 1

    # 2. One page overview
    s = blank_slide(prs, "一页看懂项目：我们到底在做什么、做成了什么", "面向家庭安全场景（桌面/厨房收纳、归位、避障）的 Real2Sim2Real 自进化闭环", 2)
    add_box(s, 0.5, 1.35, 5.6, 4.75, "项目的核心想法与分工", [
        "1. 用户扫描环境 → Agent 重建并扩充仿真场景",
        "2. 云端教师/专家产数据 → 本地模型后训练",
        "3. 分层执行：语言规划 + 规则引擎 + 快伺服/技能",
        "4. 安全护栏与四级恢复保证不撞不乱来",
        "5. 真机失败回流仿真，场景/模型/评测一起进化",
        "贯穿全程的方法原则：语义给模型、几何给工具",
    ], fs_t=17, fs_b=13.5)
    add_table(s, ["模块", "当前实测最好结果", "验证环境"],
              [["场景重建", "101 帧 100% 识别、20+ XML 场景", "实拍 + MuJoCo"],
               ["规划与解码", "语法 100% / 语义 99.5%（紧凑 token）", "LoRA/词表训练"],
               ["纯视觉技能", "E_hard 92.2% / E_ood 89.9%", "149 GPU 训练"],
               ["双臂端到端", "三档 100%，交接误差 0.44cm", "MuJoCo 配对"],
               ["力安全门控", "连续重碰 100%→10.8% 均值", "480 配对试验"],
               ["故障自愈", "4 类故障下 73.3%–100%（原 0–37%）", "450 配对试验"]],
              x=6.35, y=1.4, w=6.45, h=4.6, font_size=12.5, header_fs=13, col_widths=[2.0, 3.2, 1.8])
    banner(s, "一句话：仿真里的分层、自进化、安全与紧凑语言模块已基本闭环验证；下一步重点是模型表征深化与真机闭环回流。", y=6.32)

    # 3. Timeline
    s = blank_slide(prs, "全项目七个演进阶段时间线（12.15 – 12.29）", "每个阶段解决上一阶段暴露出的最核心瓶颈", 3)
    add_pic_fit(s, fp("syn_timeline.png"), 0.35, 1.32, 12.65, 5.7)

    # 4. Mapping original ideas -> done
    s = blank_slide(prs, "源头设想与今天完成情况的对应", "对照 12-22 手写三方向与 12-23 组会“三维自进化”总蓝图", 4)
    add_table(s, ["当初设想", "已完成（实测）", "留给未来阶段的部分"],
              [["手写① 真机 Skydive 三接口（按钮/连续轨迹/目标位置）对比", "仿真里做完 4 种 VLM 输出粒度对照（JSON/DSL/关节角/token）+ RUABench 延迟协议", "真机三接口 n≥20 对比（F3 阶段 R2）"],
               ["手写② 仿真自动闭环：视频→写环境→沙盒修正→GPU→扩充+延迟评测→回流", "r2s2r 最小闭环包 + 20+ 实拍 XML 场景 + 沙盒修订 + 布局扩充 + RoboSimStudio 验证", "真机失败回灌场景修正（F3 阶段 R3）"],
               ["手写③ 运行时策略：大模型图+4B VLM+解析几何+动作 VLM+快慢异步", "GaP 图跑通、异步双系统 20%→90%、全栈 VLM→DSL→规则→伺服与混合路由", "自有场景训 SPAR 式 ΔEEF 动作 VLM（F2）"],
               ["组会：紧凑语言+规则引擎替代 action 头、流式与 tokenizer", "LoRA 规划蒸馏 100%、VQ 20 token、38 词表文法约束、三级流式 token 触发", "RL 精修数值误差到 100%（F1）"],
               ["组会：场景/模型/评测自进化、LAM/WAM、LIBERO-plus/RoboTwin 接入", "E1 低方差自进化、N1 三代同预算对照、N2 故障注入、LIBERO-plus 接入、LAM 调研", "LAM 离线训练与 RoboTwin/DOMINO 接入（F2）"]],
              x=0.45, y=1.3, w=12.45, h=5.55, font_size=11.8, header_fs=12.5, col_widths=[4.0, 4.8, 3.5])

    # 5. Literature I (upper 4)
    s = blank_slide(prs, "阶段 I 论文复现全景（上）：四大基线复现", "RoMA / SPAR / GaP / RoboSimStudio；不把机制复现数字冒充原论文数字", 5)
    add_table(s, ["对象与思路", "复现方式", "真实实测结果", "借鉴点"],
              [["RoMA（baseline）\nVLM 编程合成可验证仿真环境 Scaling", "官方 27B 权重（56GB）\n149 vLLM TP=2 + LIBERO-Pro", "修复 4 个损坏权重分片后服务正常；LIBERO-Pro 小规模 3/6 成功、动作轮 141/141 (100%) 合法，单轮 LLM 均值 22.5s", "“生成-验证-重试”闭环作为场景合成母版"],
               ["SPAR\nVLM 原生输出 ΔEEF token + CPT/SFT/RL + FP4 加速", "官方代码闭环评 LIBERO（148）\n官方 megakernel 编译实测（149）", "官方评测 24/24，spatial 全 10 任务 50/50 成功、JSON 100% 合法；megakernel 均值 336.6ms 比同机 BF16 (1096.5ms) 快 3.3×（官方 92ms 因非 5090D 栈未复现）", "原生 RUA 可行；端侧 FP4 kernel 融合方向"],
               ["GaP\nGraph-as-Policy 类型化计算图", "官方 quickstart 全链路\n（DINO+VLM+SAM3+cuRobo）", "libero_quickstart 一次跑通 reward=1.0、140.5s、630 步（掩码分 0.98）；更大图失败精确定位在 cuRobo 可达性（8 候选不可达）", "计算图节点级失败归因适合 harness"],
               ["RoboSimStudio\n交互式 Real2Sim 与 GPU 批量世界", "官方示例 + 自建 CPU/GPU\n深度对照", "GPU 渲染快 CPU 168–405×；W=256 达 89,399 世界步/秒；小单场景物理 CPU 更快；曾发现 restitution 参数写入不影响轨迹", "批量采样用 GPU 多世界，单调试走 CPU"]],
              x=0.45, y=1.3, w=12.45, h=5.55, font_size=11.3, header_fs=12.5, col_widths=[2.9, 2.6, 4.8, 2.4])

    # 6. Literature II + env engineering
    s = blank_slide(prs, "阶段 I 论文复现全景（下）与工程底座攻关", "RoboExpand / SimEX / R2W2R / SuperServo + CUDA 版本移植", 6)
    add_table(s, ["对象", "实测核心数字", "结论与边界"],
              [["RoboExpand\n1 条演示扩 N 条（官方仓仅占位 README）", "机制复现：布局重采样 OOD SR 18.3%→51.3%；几何反投影策略 OOD 40.7% vs 像素 5.7%；多尺度验证器 100% 抓出宽松坏验证器", "布局多样性比堆颜色/相机随机化更关键；原论文完整引擎未开源"],
               ["SimEX / Real2Worlds2Real\n差异修订+沙盒、世界过滤与技能库", "沙盒验证把坏标签率 13.3%→0%；N=100 世界过滤 SR 19.3% vs 未过滤 12.3%（N=400 优势消失）；失败加权技能库 17.0% vs 均衡 14.0%", "沙盒保标签质量；过滤收益随规模变化需实测"],
               ["SuperServo\n一次规划 + 500Hz CTC+NDO", "一次计划 5.80s vs JOG 82.88s；10N 侧推 RMSE 2.070→0.055mm（降 97.4%）；10N 下 1mm 窄口仅 CTC+NDO 通过", "LLM 规划航点 + 底层高频抗扰控制可行（机制级）"],
               ["DaP / Cléo", "完成精读与中文翻译，官方未放遥操数据集/任务目录", "如实记录未做端到端复现，不编造指标"]],
              x=0.45, y=1.3, w=12.45, h=3.7, font_size=11.5, header_fs=12.5, col_widths=[3.0, 5.8, 3.7])
    add_box(s, 0.5, 5.15, 12.3, 1.45, "为跨 CUDA 13 环境 / 12.8 驱动所做的工程攻关（均已实测跑通）", [
        "RoboSimStudio warp-lang 官方 cu12 wheel 解决驱动 12.8 无法加载 CUDA 13 编译库；Qwen3.5 vLLM cu130 受限时改用本地 transformers 推理",
        "Isaac Sim 5.1 + RUABench 10.9GB 资产独立环境跑通；GaP 缺失 curobo setuptools 修复并用 ModelScope 哈希一致镜像解决 gated SAM3 权重",
    ], fs_t=14, fs_b=12)

    # 7. Real-time latency
    s = blank_slide(prs, "阶段 II 实时具身差距：思考时世界暂停，掩盖了 0% 的真实现实", "RUABench 思想 + Skydive 改进：同一模型、同一任务，只改时间协议", 7)
    add_pic_fit(s, fp("s1_skydive_latency.png"), 0.45, 1.35, 5.5, 4.4)
    add_bullets(s, [
        "基础实测：Qwen3-VL-4B（单步动作延迟 ~0.9s）在冻结协议 90%（9/10），真实时间协议 0%（0/10）；非周期轨迹排除周期偶然命中",
        "改进① 异构异步快慢双系统：1.0x 实时 SR 20%→90%（AT 17.83→42.67）；2.4x 高速目标 37.5%→100%（传送带 0%→100%）",
        "改进② TemporalGuard 任务校验：准入 10/10、反例 2/2 拒绝；难度与 SR/AT 负相关（ρ≈-0.78/-0.81）",
        "改进③ <5ms Pre-Gate：快慢模型串联延迟 P50 从 1.76s 降到 0.18s（9.8×），实时 SR 17.2%→45.3%",
    ], x=6.1, y=1.4, w=6.7, h=4.5, font_size=14.5)
    banner(s, "官方 RUABench 同步验证：Isaac Sim 5.1 + 10.9GB 资产跑通 C-TR-01 完整 episode（valid=true），自研异步策略推理均值 9.54ms、RTF 0.974。", y=6.08, h=0.72)

    # 8. Phase 0 minimal loop
    s = blank_slide(prs, "阶段 II 最小 R2S2R 闭环框架（Phase 0 / v2，12-23）", "按手写方向②搭建可换后端的最小闭环包 `r2s2r`，本地与 149 服务器双端复跑一致", 8)
    add_table(s, ["闭环五步（端到端 ~38s）", "实测数字"],
              [["① 视频→文字/JSON（SceneSpec）→ 写 MJCF", "4 物体场景文字+结构化 JSON 自动生成；接口可直接换成真实视频目录"],
               ["② Verifier + 沙盒差异修订", "图像残差 2.66→1.04px、质心残差 1.91→0.25px；单目单帧仍有 ~15mm 相机-布局耦合歧义"],
               ["③ 布局重采样扩充 (N=16)", "布局重采样有效环境率 55.2%（关系锚点一致率 0.74）；叠加相机抖动后有效率 76.2%"],
               ["④ 延迟档位评测（移动圆盘目标）", "offline 在 0.05/0.3/0.9/3.0s 思考延迟下 SR 恒 1.00；rt_1.0 下 SR 为 1.00 / 0.17 / 0.00 / 0.00"],
               ["⑤ RSI 前沿难度阶梯", "5 代 SR = 1.00 / 0.00 / 1.00 / 0.50 / 0.17（边界震荡）→ 定位为难例挖掘器，固定集另作稳定测试"]],
              x=0.45, y=1.35, w=12.45, h=3.95, font_size=12.2, header_fs=13, col_widths=[3.6, 8.8])
    banner(s, "方法学要点：残差必须含“质心 + 表观尺寸（√面积）”，只算质心时反投影再正投影天然自洽，无法诊断相机标定误差。", y=5.6, h=0.65)

    # 9. Multi-model bench
    s = blank_slide(prs, "阶段 II 多模型场景前端横向对比：VLM 给坐标 vs 解析几何", "3 个合成场景 + 1 个真实视频场景；测试了本地/服务器与云端多类模型（Image+Text 模式）", 9)
    add_table(s, ["前端模型", "Schema 首答合法", "布局误差均值 (mm)", "仿真残差 (px)", "热延迟 (s)"],
              [["规则脚本 ingest+revise（对照）", "3/3", "15.4", "1.01", "毫秒级解析"],
               ["deepseek-v4.1-flash（云端推理）", "4/4", "12.0", "1.93", "174.8"],
               ["Gemini Helium Medium / Low", "4/4", "14.2 / 15.5", "1.80 / 2.48", "36.0 / 18.7"],
               ["muse-ember-1.1（云端）", "3/4", "25.1", "4.72", "17.8"],
               ["Muse-Glimmer-1.5-30B（149 本地）", "4/4", "24.7", "5.96", "5.9"],
               ["Mistral-5-Nano（149 本地）", "4/4", "41.0", "12.81", "10.6"],
               ["Qwen4-35B-A3B（149 basalt 本地）", "4/4", "54.9", "16.00", "3.7"],
               ["Qwen3-VL-4B（148 vLLM）", "4/4", "69.7（纯文本 110.8）", "19.77", "7.1"]],
              x=0.45, y=1.3, w=8.1, h=5.1, font_size=11.5, header_fs=12, col_widths=[3.2, 1.4, 2.1, 1.3, 1.3])
    add_bullets(s, [
        "模型心算坐标误差大（24–70mm+）",
        "云端推理模型虽准（12mm），延迟 18–175s，放不进控制环",
        "结论：大模型只给物体清单、语义与目标；坐标由掩码反投影+最小二乘拟合算",
    ], x=8.75, y=1.4, w=4.05, h=4.9, font_size=14)

    # 10. PiPER dataset modeling
    s = blank_slide(prs, "阶段 III PiPER 官方数据集建模与交叉验证（12.24–25）", "8 个双臂任务 ×100 演示 ×3 相机；注意 state 夹爪 0–100 与 action 0–1 的接口区别", 10)
    add_table(s, ["定位方法（13 个跨任务物体）", "平均 IoU", "中心误差均值 (px)", "备注"],
              [["DINO + SAM3（像素参照基准）", "1.000（基准）", "0", "掩码贴合人工核验轮廓"],
               ["Gemini Helium medium（agy）", "0.960", "3.8（中位 1.7）", "IoU≥0.5 占 100%，8/8 终态语义全对"],
               ["Gemini Helium low", "0.961", "4.0", "精度持平，单次略快（18.5s vs 20.0s）"],
               ["Qwen3-VL-4B（本地 4B VLM）", "0.908", "4.4", "中心准、部分框偏宽；4B 选型可用"],
               ["传统颜色阈值分割", "0.786", "9.7", "小积木/面包只框到反光局部（IoU~0.3）"]],
              x=0.45, y=1.35, w=7.3, h=3.8, font_size=12, header_fs=12.5, col_widths=[3.0, 1.4, 1.5, 2.8])
    add_box(s, 8.0, 1.35, 4.8, 4.75, "视觉 + 关节轨迹互相印证协作语义", [
        "蓝盒手递手：L 闭爪 30%–57%，R 闭爪 57%–88%，交接在 57% L 松手",
        "扶篮放面包：黄篮只动 14px（~1.4cm）；搬篮任务同篮动 288px（20 倍差）",
        "开盒放块：颜色跟踪曾把被拿走的盒盖误当盒身（-214px 假位移）→ 必须开放词汇/大模型识别角色",
        "导出 8 个三维场景 XML 并附通用脚本 model_new_media.py",
    ], fs_t=15, fs_b=12.5)
    banner(s, "感知选型原则确立：大模型（Kimi/Gemini 级）给清单、角色与框 → 把框作为 prompt 喂 SAM3 取精确掩码（避免 DINO 盲猜文本贴错标签）。", y=6.3)

    # 11. E1-E4 cards
    s = blank_slide(prs, "阶段 III 四组物理实验：为什么必须闭环与几何标定", "在重建场景里用位置伺服+摩擦垫真实抓取完成，未做物体瞬移作弊", 11)
    add_box(s, 0.5, 1.35, 6.0, 2.4, "E1 感知噪声与二次观测", [
        "无噪声基线 90%；噪声升到约 2.4cm 时开环跌到 20%",
        "加一次悬停二次观测救回 75%，代价仅 +0.95s 仿真时间",
        "→ 近距视觉伺服不是锦上添花，而是必需",
    ], fs_t=16, fs_b=13)
    add_box(s, 6.8, 1.35, 6.0, 2.4, "E3 手递手交接与基座间距", [
        "左臂单臂硬搬到右桌：受可达半径限制 0% 成功",
        "基座间距 0.80m 时空中交接 10/10（100%）",
        "间距拉到 1.10m 后掉到 0% → 双臂几何标定决定成败",
    ], fs_t=16, fs_b=13)
    add_box(s, 0.5, 3.95, 6.0, 2.3, "E2 面包初始改进", [
        "固定沿 X 夹：投影宽 11.6cm > 夹爪开口，20 次全败（0%）",
        "对齐短轴并放大开口后升到 50%（后续 P1A 做到 100%）",
        "→ 抓取参数必须按物体真实几何定制",
    ], fs_t=16, fs_b=13)
    add_box(s, 6.8, 3.95, 6.0, 2.3, "E4 纯开环真机关节轨迹回放", [
        "关节角跟踪误差仅 0.69°–0.85°（动作复现极准）",
        "但物体几乎不动：蓝盒真机动 206px，仿真仅 -2px",
        "→ 没有标定与视觉闭环，轨迹回放 ≠ 任务复现",
    ], fill_rgb=RED_BG, border_rgb=RED, fs_t=16, fs_b=13)

    # 12. Lab real-shot reconstruction
    s = blank_slide(prs, "阶段 III 实验室实拍重建与 ChArUco 精确标定（12.25–26）", "85 张 4K 照片 + 4 段视频：识别出 4 台 PiPER、ChArUco 板与桌面物体群", 12)
    add_pic_fit(s, fp("s2_twin_compare.png"), 0.4, 1.3, 6.6, 4.85)
    add_bullets(s, [
        "交叉验证：Kimi 与 Gemini 共同物体 IoU 0.89–0.95，桌面物理位置差均值仅 0.28cm；三方均认出 4 台机械臂",
        "ChArUco 标定（格距 25mm 经 A4 纸与积木印证）：单应重投影 0.95–1.38px，PnP 0.99–1.43px",
        "三机位三角测量蓝积木高 2.44cm（理论 ~2.5cm），射线交汇误差仅 3.5–5.4mm",
        "同视角渲染 p110 质心差 7.8px；跨视角偏差经独立 2D 单应证实是两次拍摄间物体被人手拨动",
        "批量建模：101 帧 Gemini 识别 101/101 (100%) 成功、565 物体；聚成 13 簇，按视角自适应生成 20 个 MuJoCo XML 全部加载通过",
    ], x=7.15, y=1.32, w=5.65, h=5.0, font_size=13.5)

    # 13. P0-2 boundary + P1A
    s = blank_slide(prs, "阶段 III 标定的诚实边界与 P1A 物理参数标定成效", "无物理尺度时单目自标定有极限；几何+摩擦标定立竿见影", 13)
    add_box(s, 0.5, 1.35, 5.6, 4.85, "P0-2 纯视觉自标定边界（不冒称成功）", [
        "帧级同步核对无误（784/539/411/475 行）",
        "修正批量 FK 旋转笔误（与 MuJoCo 差 <1e-7m）",
        "200 条刚体轨迹 BA 得内参 f≈900–1050px，排除 32 种关节符号反相",
        "但无尺度锚点时基座平移与比例尺耦合，留出帧整臂掩码 IoU 仅 ~0.17（<0.7）",
        "物理补齐法：桌面已有 ChArUco 板，尺量 1 格边长毫米数+底座坐标即可 5 分钟 PnP 解决",
    ], fs_t=15, fs_b=12.2)
    add_table(s, ["P1A 面包入篮组 (n=30)", "参数", "σ=0", "11.5mm 噪声"],
              [["G1 长方体基线", "原摩擦", "56.7%", "43.3%"],
               ["G2 真实轮廓", "7 椭球链 (RMS 0.72mm)", "96.7%", "66.7%"],
               ["G3 +标定摩擦", "μ*=2.0 + 抓高修正", "100.0%", "86.7%"],
               ["G4 +左臂硬扶篮", "多一辅助动作", "76.7%↓", "80.0%"]],
              x=6.35, y=1.4, w=6.45, h=3.4, font_size=12, header_fs=12.5, col_widths=[2.0, 2.2, 1.2, 1.4])
    add_bullets(s, [
        "夹持实测 μ≤1.2 全滑脱（0/32），μ≥2.0 全保持（32/32）",
        "G3 相对 G1 McNemar p=0.00024；G4 扶篮夹垫伸入篮内干扰落点（负结果 p=0.016）",
        "P1B 布料如实记录：35 组 flexcomp 最优 IoU 0.375（未达 0.6），列入未来专项",
    ], x=6.4, y=4.9, w=6.35, h=1.4, font_size=12)

    # 14. P1C + E3
    s = blank_slide(prs, "阶段 IV 图像感知在环与免标定相对视觉伺服（P1C / E3）", "腕部相机近距复观测解决随机遮挡误差；TCP 局部系伺服解决固定标定偏差", 14)
    add_table(s, ["P1C（n=30/格，双块入篮）", "干净", "眩光斑块+噪声干扰"],
              [["上帝视角 GT（上界）", "100%", "100%"],
               ["顶视单次感知开环", "100%", "80.0%（漏检多、误差最大 38.4mm）"],
               ["顶视 + 悬停腕部二次观测", "100%", "100%（误差压回 0.34–0.43mm，p=0.031）"]],
              x=0.5, y=1.4, w=5.95, h=2.6, font_size=12, header_fs=12.5, col_widths=[2.4, 1.1, 3.4])
    add_table(s, ["全局平移偏差", "E3 开环 G1", "E3 相对伺服 G2"],
              [["0 cm", "25/25", "25/25"],
               ["2.5 cm", "23/25", "25/25"],
               ["3.5 cm", "9/25", "25/25"],
               ["5.0 cm（比例 1.15 同理）", "0/25", "25/25"]],
              x=6.8, y=1.4, w=6.0, h=2.8, font_size=12, header_fs=12.5)
    add_box(s, 0.5, 4.35, 12.3, 1.85, "E3 的核心价值：用户不在实验室也能消除大部分标定误差", [
        "原理：测量放在夹爪 TCP 局部系，腕部相机与 TCP 同法兰固定外参 + 本体 FK 即可闭环，不需要知道相机在世界的精确位置",
        "275 个偏差/比例扫描试验 275/275 全成功（对准误差 ~2.5mm）；超视野（>9–10cm）用半径 4/8cm 环绕搜索找回",
    ], fill_rgb=GREEN_BG, border_rgb=TEAL, fs_t=14.5, fs_b=12.5)

    # 15. P1D DSL
    s = blank_slide(prs, "阶段 IV P1D：紧凑 DSL vs 长 JSON vs 直接关节角", "真实调用 qwen3-vl-4b 流式推理 84 次（28 任务×3），全部 MuJoCo 物理执行", 15)
    add_table(s, ["输出格式", "端到端成功率", "平均 tokens", "首条可执行延迟 TTFE", "总生成耗时"],
              [["A 长 JSON 计划（含解释理由）", "78.6% (22/28)", "436.2", "145.05 s", "145.06 s"],
               ["B 紧凑单行 DSL（规则引擎解码）", "85.7% (24/28)", "6.2", "3.09 s", "9.20 s"],
               ["C 直接输出 14 维关节角", "3.6%（有效 0/28）", "269.5", "76.23 s", "76.23 s"]],
              x=0.45, y=1.38, w=12.45, h=2.2, font_size=14, header_fs=14, col_widths=[3.6, 2.4, 1.7, 2.4, 2.3])
    add_bullets(s, [
        "B 相对 A：字符 -92%、token -98.6%，首条命令可执行快 46.9×（第一行 PICK 换行即可执行，JSON 必须等整段闭合）",
        "相对空间约束 12 题：A 仅 6/12（模型心算积木半宽/半高反复漏加减），B 达 12/12（几何交给规则引擎）",
        "B 剩余 4 错是把给了绝对坐标 (x,y) 的题误用成相对原语——可用“有显式坐标强制 PLACE_XY”规则拦截",
        "C 唯一“成功”是初始位置本就满足目标的原地不动 → 明确否定“零训练让 VLM 直接吐关节角”",
    ], x=0.6, y=3.85, w=12.1, h=2.7, font_size=14.5)

    # 16. P2 BC/PPO and Tokenizer
    s = blank_slide(prs, "阶段 IV P2 策略训练与动作 Tokenizer 对比（5090 真实训练）", "数据审计先行：发现原专家文件只有悬停前段（夹爪恒开、回放 0/63），重建 620 条完整专家轨迹", 16)
    add_box(s, 0.5, 1.35, 4.4, 4.95, "模仿与强化学习（148 GPU2）", [
        "BC（8 万参数 MLP）：训练 59s，",
        "标准/困难 100%，压力 96.7%",
        "纯 PPO 从零 8.2 万步：0%（只学会靠近）",
        "BC + PPO 噪声 σ=0.3：100%→52%（窄容差夹持域被大噪声破坏）",
        "启发：RL 只做小步残差/结果奖励精修",
    ], fs_t=15, fs_b=12.8)
    add_table(s, ["解码方法（149 GPU1，263 测试条件）", "tokens", "延迟 ms", "物理成功率"],
              [["BC-MLP 一次性回归", "80×7", "0.83", "100.0%"],
               ["Diffusion DDIM 20 步", "—", "111.4", "97.3%"],
               ["Diffusion DDIM 4 步", "—", "23.1", "36.5%"],
               ["AR 逐维分箱 B=16", "560", "876.5", "100.0%"],
               ["AR VQ chunk=1 K=256", "80", "126.9", "97.7%"],
               ["AR VQ chunk=4 K=256（推荐）", "20", "31.8", "98.9%"],
               ["AR VQ chunk=4 K=64（码本小）", "20", "31.8", "74.1%"]],
              x=5.15, y=1.38, w=7.65, h=4.9, font_size=11.5, header_fs=12, col_widths=[3.5, 1.0, 1.2, 1.7])

    # 17. E1 self-evolution
    s = blank_slide(prs, "阶段 IV 自进化方法论迭代：先修实验协议，再谈自进化收益", "首轮自进化失败教训：从头重训 BC 方差 ±6–16pp 完全淹没方法差异", 17)
    add_table(s, ["设计项", "上轮坑（12-26）", "E1 低方差协议（12-28，149 GPU2）"],
              [["权重起点", "每轮从头重训 BC（同配方重训掉 14pp）", "共享固定 π0，增量微调 lr=5e-5 + EMA(0.9)"],
               ["数据标签", "在策略访问状态贴专家相位标签（打崩 87.8%→20–50%）", "reset-DAgger：采初始条件由同一专家完整跑出成功轨迹"],
               ["预算配对", "数据与训练步数不完全一致", "每轮严格 200 成功轨迹/8000 转移/6 epochs/同优化步数"],
               ["统计功效", "单种子波动 ±6–16pp", "5 配对种子 + 公共随机数部分共享 → 方差降到 0.1–1.4pp"]],
              x=0.45, y=1.32, w=12.45, h=3.3, font_size=11.5, header_fs=12, col_widths=[1.8, 4.6, 6.0])
    add_pic_fit(s, fp("s3_evo_rounds.png"), 0.45, 4.65, 6.3, 2.35)
    add_bullets(s, [
        "round 1 E_hard：E 94.48% vs U 91.32%（+3.16pp，p=0.0007，5/5 种子 E 胜）",
        "round 2：E 95.52% vs U 93.76%（p=0.0029）；第 3 轮逼近上限（96.8%）两者趋同",
        "失败地图焦点从左下位置（失败率 87%）演化到高偏航角，场景与模型确实共同进化",
    ], x=6.95, y=4.65, w=5.85, h=2.4, font_size=12.5)

    # 18. LoRA + P3
    s = blank_slide(prs, "阶段 IV 规划蒸馏 LoRA 与 P3 分级评测基准", "蒸馏 SFT 让本地模型输出紧凑语言；分级评测量化标定与延迟临界值", 18)
    add_table(s, ["Llama-3.1-8B 规划蒸馏（200 条模板零重叠留出）", "基座", "LoRA 后"],
              [["DSL 语法合法率", "30%", "100%"],
               ["规划语义正确率", "19%", "100%"],
               ["MuJoCo 30 条端到端物理成功率", "16.7% (5/30)", "100% (30/30)"]],
              x=0.45, y=1.38, w=5.95, h=2.7, font_size=12, header_fs=12.5, col_widths=[3.4, 1.2, 1.4])
    add_bullets(s, [
        "148 GPU3 训练仅 15.1 分钟（LoRA 0.52% 参数，峰值 22.1GB）",
        "选 Llama-3.1-8B 是因本地 Qwen3.5 缺线性注意力快速内核（torch 降级每步慢 3 倍）",
    ], x=0.5, y=4.2, w=5.9, h=1.8, font_size=13)
    add_box(s, 6.6, 1.35, 6.2, 4.9, "P3 评测基准核心数字（MuJoCo 分级协议）", [
        "L0→L3 双块入篮：开环 100/70/40/10%，悬停复观测 100/73.3/46.7/30%（L3 +20pp）",
        "固定系统标定偏差 50% 临界仅 1.75–1.86cm（最坏方向 1.5cm），顶视复观测消不掉固定偏差",
        "0.06m/s 移动目标：慢开环延迟临界 0.43s → 慢上层+33Hz 底层伺服 1.41s（容忍度 +3.3×）",
        "公开基准：LIBERO-PRO / LIBERO-Plus 在 149 跑通（脚本 oracle 10/10，随机 0/10；明确非 VLA 权重评测）",
    ], fs_t=15, fs_b=13)

    # 19. P4 full stack
    s = blank_slide(prs, "阶段 V（P4）双臂全栈分层落地：VLM → DSL → 规则 → 伺服", "50 条新措辞随机位置任务 × 4 配置 × 2 条件 = 400 条真实物理 episode", 19)
    add_table(s, ["配置（每格 n=50）", "干净成功率", "干扰成功率", "跨臂交接（累计）"],
              [["B1 LoRA VLM + 开环", "80%", "66%", "0/40"],
               ["Oracle DSL + 开环", "80%", "66%", "规划已 100% 正确"],
               ["H_full 完整分层", "100%（50/50）", "96%（48/50）", "38/40（开环 0）"]],
              x=0.45, y=1.38, w=7.6, h=2.7, font_size=12.5, header_fs=13, col_widths=[2.7, 1.5, 1.5, 1.9])
    add_pic_fit(s, fp("s3_stack_success.png"), 8.25, 1.35, 4.55, 2.85)
    add_bullets(s, [
        "LoRA 在新措辞集上语法/语义/精确匹配全 100%（基座模型仅 28% 语法/14% 语义；基座接进后端全栈掉到 ~50%）",
        "异构混合栈（神经策略 + 规则伺服路由互备）：纯策略 26.7% → 混合 88.3%；路由比无脑先试策略省 36% 时间",
        "换自进化底层权重：纯策略入篮从 53.3% → 73.3%（p=0.031）/ 80%（p=0.0078）；剩余问题留给 P5 深化",
    ], x=0.6, y=4.35, w=12.1, h=2.2, font_size=14)

    # 20. P5 route 1 vision native
    s = blank_slide(prs, "阶段 VI（P5）路线 1：视觉在环原生训练，纯视觉反超 GT 基线", "诊断：纯视觉掉分大头来自自写观测前端三处物理错误，不只是网络权重", 20)
    add_table(s, ["V1 前端错误", "实测误差", "V3 修正（零物体真值）"],
              [["残块亮度像素质心（被夹爪挡一侧）", "偏 16–22mm", "640×480 外接框中心+ROI（0.14–0.17mm）"],
               ["只看闭合命令满 8 拍 → 空夹假锁定", "相对 X 误差 32.8mm", "夹爪开度编码器 >8mm 连续 3 拍才锁定"],
               ["锁定后朝向硬写成 0", "朝向误差 14.7°", "锁定朝向 + 腕部 yaw_ref 本体增量"]],
              x=0.45, y=1.32, w=6.4, h=2.5, font_size=11, header_fs=11.5, col_widths=[2.6, 1.4, 2.5])
    add_pic_fit(s, fp("s4_vis_student.png"), 6.95, 1.32, 5.95, 3.4)
    add_bullets(s, [
        "只换 V3 前端不改权重：bc.pt E_mid 82.3%→92.7%",
        "视觉教师 GeoExpert 采 2215 条成功轨迹（13.3 万转移，104s 采完），校准集选从头原生训练",
        "5 种子纯视觉学生：E_mid 96.8% / E_hard 92.24% / E_ood 89.87%（p<1e-50），反超 GT 输入 bc.pt 的 87.8/75.7%",
        "进混合栈后策略入篮阶段 53.3%→86.7%，兜底次数 14→4 次",
    ], x=0.6, y=4.05, w=6.2, h=2.6, font_size=12.5)
    add_bullets(s, [
        "E_hard 总提升 +26.8pp：前端修正贡献 ~5.4pp，视觉原生训练贡献 +21.4pp",
        "跨未训练前端测试：在 V1 / V2 上 E_hard 仍达 89.0% / 92.8%——学到的是抗视觉误差闭环能力",
    ], x=7.05, y=4.85, w=5.75, h=1.8, font_size=12)

    # 21. P5 route 2 stack fix
    s = blank_slide(prs, "阶段 VI（P5）路线 2：五个独立开关修复双臂栈残余失败", "H_prev 与 E2 归档 100 条核对 0 不一致；新增 severe 档逼出重试价值", 21)
    add_table(s, ["条件 (n=50)", "H_prev 原闭环", "H_fix 全开关", "McNemar p"],
              [["干净", "100%", "100%", "1.0"],
               ["原干扰 disturbed", "96%", "100%", "0.5（净胜 2 例）"],
               ["强干扰 severe", "76%（38/50）", "98%（49/50）", "0.00098（11 胜 0 负）"]],
              x=0.45, y=1.35, w=6.7, h=2.5, font_size=12.5, header_fs=12.5, col_widths=[2.1, 1.6, 1.7, 1.6])
    add_pic_fit(s, fp("s4_stack_fix.png"), 7.35, 1.32, 5.5, 3.4)
    add_bullets(s, [
        "五开关：① 腕部拟合篮腔内腔中心 ② 自参照刷新 ③ 多帧鲁棒选优 ④ 交接整段重试(≤2) ⑤ 投放失败重定位重抓",
        "ht_32：相对落点误差 3.02cm → 0.44cm（免重试）；ht_43：31.2cm 失败 → 交接重试 1 次后 0.79cm",
        "severe 重试触发 4 回合救回 3 回合（75%）；前置拟合在重试前消掉更多偏差",
        "代价 +1.7~2.6s 仿真时间；剩 ht_47 原地重试无效，引出 P6 全局恢复",
    ], x=0.5, y=4.0, w=6.7, h=2.6, font_size=12.5)

    # 22. P5 3a compact tokens
    s = blank_slide(prs, "阶段 VI（P5）路线 3a：38 专用紧凑 token 与流式预对齐", "数字逐位编码无精度损失；用真实逐 token 时间戳驱动物理时钟", 22)
    add_table(s, ["模型编码", "token 均值", "整句 t_full", "语法 / 语义 (n=200)"],
              [["原 BPE 字符串 DSL LoRA", "30.34", "1.385 s", "100% / 100%"],
               ["38 符号紧凑 token LoRA", "12.305（2.47× 压缩）", "0.601 s（2.31× 加速）", "98.5% / 98.0%"]],
              x=0.5, y=1.38, w=12.3, h=1.7, font_size=13, header_fs=13, col_widths=[3.5, 3.0, 3.2, 2.6])
    add_pic_fit(s, fp("s4_stream_gantt.png"), 0.5, 3.2, 7.6, 3.5)
    add_bullets(s, [
        "TTFT 略升 0.077→0.095s（prompt 加了词表说明，前缀长 170 token）",
        "L1 流式预对齐在第 3 token（对象确定）时刻就启动悬停",
        "首次运动从 BPE 非流式 0.969s 提前到 0.221s（4.39×）",
        "总耗时 5.323→4.588s（-13.8%），成功率 97.5% 不变；重叠物理时长上限 ~0.3s",
    ], x=8.35, y=3.3, w=4.45, h=3.4, font_size=13)

    # 23. P5 3b physical occlusion
    s = blank_slide(prs, "阶段 VI（P5）路线 3b：97.5% 成功却在撞柱——家居安全警钟", "从像素斑块升级到真实 3D 刚体立柱、可动杂物、摩擦与质量扰动（5 档×40 种子×3 方法）", 23)
    add_pic_fit(s, fp("s4_occlusion_keyframes.png"), 0.4, 1.3, 7.0, 4.85)
    add_table(s, ["方法 (L2 立柱遮挡)", "入篮 SR", "释放前接触步数", "峰值力中位", "严重碰撞率"],
              [["标准腕部伺服 std", "97.5%", "4768 步 (100% 撞)", "约 126N", "100%"],
               ["高净空 highClear", "100%", "183 步 (-26×)", "约 26N", "5%（L3 亦 5%）"]],
              x=7.55, y=1.4, w=5.3, h=2.4, font_size=11.5, header_fs=11.5, col_widths=[1.6, 0.9, 1.3, 1.0, 1.1])
    add_box(s, 7.55, 4.0, 5.3, 2.2, "为什么 97.5% 成功不等于家居安全？", [
        "柔顺手腕允许手臂边推柱子边塞块进篮",
        "单看入篮率是优等生，在家会推掉水杯",
        "→ 必须在路由器挂力硬门控（引出 P6 任务 2）",
    ], fill_rgb=RED_BG, border_rgb=RED, fs_t=14.5, fs_b=12.5)

    # 24. P6 T2 gate
    s = blank_slide(prs, "阶段 VII（P6）任务 2：力门控 + 分层参数升级路由", "480 条正式配对试验；门控阈值只在独立 20 校准种子上选定，不在测试集调参", 24)
    add_pic_fit(s, fp("p6_fig_t2_main.png"), 0.4, 1.28, 12.5, 4.95)
    banner(s, f"安全门控路由连续严重碰撞从 100% 降到 7.5/2.5/22.5%，成功率不降（McNemar p={T2['mcnemar']['R_safe_harness_vs_task_only_success']['p']:.1f}）；仅盲重试成功率崩到 2.5–15%。", y=6.32)

    # 25. P6 3a grammar
    s = blank_slide(prs, "阶段 VII（P6）任务 3a：文法约束放进解码环", "规则引擎不只事后报错，而是逐 token 用状态机屏蔽非法符号（词表仅 38 个，开销极小）", 25)
    cu = T3A["summary"]["unconstrained"]; cc = T3A["summary"]["constrained"]
    add_bullets(s, [
        f"语法正确率：98.5% → {cc['syntax_ok']*100:.1f}%（语法错误清零）",
        f"语义正确率：98.0% → {cc['semantic_ok']*100:.1f}%（199/200）",
        "唯一剩例 te5_0194：坐标数值偏差 ABS(34.4,-9.9)，非语法错",
        f"掩码仅 {cc['mask_ms_per_item_mean']:.2f}ms/条；token 数 {cu['tok_mean']:.2f}→{cc['tok_mean']:.2f}；同循环总耗时仅 +1.1%",
    ], x=0.5, y=1.45, w=5.7, h=4.7, font_size=15)
    add_pic_fit(s, fp("p6_fig_t3a_constrained.png"), 6.25, 1.45, 6.6, 4.4)
    banner(s, "结论：语法交给状态机硬保证、数值精度交给 SFT+RL；这是“VLM 语言头 + 规则引擎”替代 VLA 固定 action 头的关键拼图。", y=6.35)

    # 26. P6 3b streaming
    s = blank_slide(prs, "阶段 VII（P6）任务 3b：三级流式与 token 触发执行", "L1 只预对齐 → L2 预执行 A+B → L3 对象 token 到即发 A→B、目标容器 token 到即发搬运 C", 26)
    add_pic_fit(s, fp("p6_fig_t3b_stream.png"), 0.4, 1.28, 12.5, 4.95)
    banner(s, "快解码小模型下差距小；慢解码 8×（云模型）下 L3 比 L1 总耗时少 1.52s（快 24%）、完成抓取早 1.66s；中途改目标 24/24 成功且 L3 最快。", y=6.32, fs=12.5)

    # 27. P6 3c method
    s = blank_slide(prs, "阶段 VII（P6）任务 3c：ht_47 根因与图级全局恢复方法", "交接点悬在 10cm 高白篮上方 → 盒落篮底 → L 臂严格竖直 IK TCP 只能降到 ~6.9cm 三次夹空", 27)
    add_pic_fit(s, fp("p6_fig_t3c_flow.png"), 0.4, 1.3, 12.5, 3.3)
    add_bullets(s, [
        "只在局部恢复预算耗尽后触发：普通重试能救的任务与 H_fix 代码及随机流完全一致，不抢局部恢复功劳",
        "双点夹逼腕部观测（偏置 0 与 +3cm 两次测量平均）：抵消相机倾角与包围盒截断视差偏差，精度 ~1mm",
        "位置优先 IK w_rot=0.01 让 R 臂实际下探到 4.0cm 夹稳抬升，再正常闭环放置",
    ], x=0.6, y=4.8, w=12.1, h=1.8, font_size=14)

    # 28. P6 3c result
    s = blank_slide(prs, "阶段 VII（P6）任务 3c 结果：双臂三档全部 50/50", "局部重试 → 参数升级 → 跨臂接管子图重写的递进恢复范式成立", 28)
    add_pic_fit(s, fp("p6_fig_t3c_recovery.png"), 0.4, 1.35, 7.6, 4.8)
    add_box(s, 8.2, 1.45, 4.6, 2.2, "配对统计（severe 50 条）", [
        "相对原版 H_prev (76%)：12 救回 0 丢失",
        "McNemar 精确 p = 0.00049",
        "相对 H_fix (98%)：1 对 0，p = 1.0",
    ], fs_t=15, fs_b=13)
    add_box(s, 8.2, 3.85, 4.6, 2.25, "对框架的通用价值", [
        "不重置物理世界、不读物体真值",
        "只在物理状态偏离原子图假设时换子图/换臂",
        "ht_47 落点误差 25.91cm → 0.44cm",
    ], fill_rgb=GREEN_BG, border_rgb=TEAL, fs_t=15, fs_b=13)

    # 29. LIBERO-plus
    s = blank_slide(prs, "阶段 VII（P6）任务 4a：LIBERO-plus 外部基准与状态评测盲区", "libero_object 官方 .bddl 4 组 + 参数明确受控注入 2 组 + Base（各 n=30）+ 随机对照（n=20）", 29)
    add_pic_fit(s, fp("p6_fig_libero_plus.png"), 0.4, 1.26, 12.5, 4.45)
    banner(s, f"相机偏移 25.4mm/3.28°：GT oracle 仍 {LIB['summary']['CameraView_Controlled']['sr']*100:.0f}%，视觉沿用旧外参定位平均偏 {LIB['summary']['CameraView_Controlled']['proj_err_nom_mm_mean']:.1f}mm——自建评测必须视觉进动作出。", y=6.1, h=0.72, fs=12.5)

    # 30. 4b extreme
    s = blank_slide(prs, "阶段 VII（P6）任务 4b：极限摩擦/负载与大标定偏差", "各 30 配对种子；为下一轮改进找到明确边界", 30)
    add_pic_fit(s, fp("p6_fig_t4b_extreme.png"), 0.4, 1.35, 7.8, 4.8)
    add_bullets(s, [
        "低摩擦高负载：成功率都 100%，但安全门控连续重碰 10% vs 纯任务 100%",
        "6–8cm 大偏差：安全门控重碰更低（23.3%），但因频繁刹停成功率降到 76.7%",
        "下一步改进：按碰撞对象分级阈值——刚性立柱严、可动轻杂物宽",
    ], x=8.35, y=1.5, w=4.45, h=4.7, font_size=14)

    # 31. N1
    s = blank_slide(prs, "新实验 N1：模型-场景-评测协同自进化（同预算检验）", "同 π_0 起点、同每代 220 成功演示预算、同扩展包络、同回放与训练超参（2 训练种子）", 31)
    add_pic_fit(s, fp("p6_fig_n1_coevo.png"), 0.4, 1.28, 12.5, 4.05)
    add_bullets(s, [
        "诚实负结果：E 失败定向与 U 均匀最终困难档都是 61.7%（位置包围盒外推场景下均匀已够覆盖，极难带教师成功率也掉到 34.6%）",
        "积极收获：两组在标准 E_ood 上均从 90% 提升到 94.2% / 95.0%（泛化提升、无遗忘）",
        "下一步修正方向：扩遮挡/摩擦/容器形状等新失败机理维度，并优先采通过率 20%–80% 的临界学习区",
    ], x=0.6, y=5.4, w=12.1, h=1.5, font_size=12.5)

    # 32. N2
    s = blank_slide(prs, "新实验 N2：运行时传感器/夹持故障注入与分层自愈", "相机健康监控（安全悬停等恢复）+ 投放前复观测篮子 + 夹爪开度判滑脱重定位", 32)
    add_pic_fit(s, fp("p6_fig_n2_fault.png"), 0.4, 1.28, 12.5, 4.95)
    banner(s, "4 类故障下自愈栈全部显著优于普通闭环（McNemar p 从 6e-8 到 4e-4），代价是多花 1.1–3.9s 仿真时间——安全家居值得这个交换。", y=6.32)

    # 33. Progression synthesis
    s = blank_slide(prs, "全项目关键指标总演进：三条主线一起往上走", "双臂成功率 → 纯视觉策略 → 语言 token 压缩", 33)
    add_pic_fit(s, fp("syn_progression.png"), 0.4, 1.32, 12.5, 5.3)

    # 34. 10 principles
    s = blank_slide(prs, "全项目方法论沉淀：十条被反复验证的原则", "这些是我们做后续实验和论文设计的“公理”", 34)
    add_box(s, 0.45, 1.32, 6.1, 5.45, "架构与控制（1–5）", [
        "1. 语义/清单/顺序给 VLM，坐标/几何/IK 给解析工具",
        "2. 输出紧凑语言/token，不让 VLM 直吐关节角",
        "3. 文法约束放进解码环，语法不靠事后重采样",
        "4. 几何与摩擦标定优先于盲目堆训练步数",
        "5. 固定偏差靠眼在手上相对伺服，不靠顶视重复观测",
    ], fs_t=15, fs_b=12.5)
    add_box(s, 6.75, 1.32, 6.1, 5.45, "自进化、安全与评测（6–10）", [
        "6. 慢规划在高层、快伺服在底层、按语义槽位流式触发",
        "7. 自进化控方差：固定基座+EMA+多种子+reset-DAgger",
        "8. 扩充重布局与新失败机理、过验证器过滤",
        "9. 安全壳独立于策略权重；恢复按四级递进不盲重试",
        "10. 评测报延迟 AT-Score + 端到端视觉 + 碰撞力安全",
    ], fs_t=15, fs_b=12.5)

    # 35. Negative results
    s = blank_slide(prs, "项目里实测出来的七个“坑”（组会最有价值的一页）", "每个负结果都有真实实验出处，避免了后面重复踩", 35)
    add_table(s, ["坑 / 负结果", "实测现象", "正确做法"],
              [["VLM 直出 14 维关节角", "有效成功 0/28（1 个假阳性原地不动）", "紧凑 DSL / VQ 动作块 + 规则/解码器"],
               ["窄容差域纯 PPO 或大噪声微调", "纯 PPO 8.2 万步 0%；BC 加噪 100%→52%", "小步残差 / 结果与数值奖励精修"],
               ["每轮从头重训 BC 比自进化", "种子方差 ±6–16pp 淹没 3pp 收益", "固定 π0 增量微调 + EMA + ≥5 种子"],
               ["经典相位错位 DAgger 标签", "把 87.8% 策略打到 20%–50%", "reset-DAgger 完整专家成功轨迹"],
               ["原路盲重试 / 辅助动作盲目叠加", "盲重试 100%→2.5–15%；硬扶篮 100%→76.7%", "改参数/改子图重试；一切配对消融"],
               ["单看入篮成功率判断家居安全", "97.5% 入篮却 100% 磨柱（126N）", "连续碰撞率 + 峰值力 + 力门控硬约束"],
               ["无尺度单目硬标定 / 用 RSI 阶梯当固定 benchmark", "基座 IoU 0.17；RSI 阶梯 SR 在 0–1 震荡", "ChArUco 锚点或多视角；固定集评测+池子扩训"]],
              x=0.45, y=1.28, w=12.45, h=5.65, font_size=11.5, header_fs=12.5, col_widths=[3.4, 4.6, 4.2])

    # 36. Honest scope
    s = blank_slide(prs, "当前完成度评估与诚实边界", "区分“已经有硬数据支撑的能力”和“还没做过的事”", 36)
    add_box(s, 0.45, 1.35, 6.1, 5.2, "已在仿真 + 真实模型推理/训练中验证", [
        "视频/照片 → 场景建模与多视角标定（20+ XML）",
        "紧凑 DSL 蒸馏、文法约束解码与 token 触发",
        "腕部视觉伺服与视觉原生学生（纯视觉 ~90%）",
        "双臂栈三档 100%、四级恢复、力门控安全壳",
        "故障注入自愈、LIBERO-plus 环境/oracle 评测",
        "RUABench Isaac Sim 环境与 C-TR-01 真实 episode",
    ], fill_rgb=GREEN_BG, border_rgb=TEAL, fs_t=16, fs_b=13)
    add_box(s, 6.75, 1.35, 6.1, 5.2, "尚未验证 / 尚未完成（不冒称已做）", [
        "真机机械臂上的端到端策略执行与真机失败回流",
        "Skydive 真机三输出粒度对比（仅仿真做了等价对照）",
        "开源大 VLA（π0/OpenVLA）在自有任务微调对比",
        "SPAR 式在自有任务训练的 ΔEEF 动作大模型",
        "LAM 实际训练（只完成调研）与 WAM 接入",
        "LIBERO-plus 上微调评测我们自己的 VLA 权重；RoboTwin / DOMINO 正式适配；布料精确折叠（IoU 0.375）",
    ], fill_rgb=ORANGE_BG, border_rgb=ACCENT, fs_t=16, fs_b=12.5)

    # 37. Full target arch
    s = blank_slide(prs, "未来目标架构：把已验证模块串成完整闭环", "上层视频前端 → 场景扩充 → 教师蒸馏 → 分层执行安全壳 → 延迟安全评测 → 真机回流", 37)
    add_pic_fit(s, fp("syn_full_arch.png"), 0.35, 1.28, 12.65, 5.8)

    # 38. Roadmap figure
    s = blank_slide(prs, "未来 12 周实施路线图（四条工作泳道）", "阶段 F1 无真机收口（W1–2） → 阶段 F2 模型与基准深化（W3–6） → 阶段 F3 真机闭环（W7–12）", 38)
    add_pic_fit(s, fp("syn_roadmap.png"), 0.4, 1.3, 12.5, 5.6)

    # 39. F1 table
    s = blank_slide(prs, "阶段 F1（第 1–2 周）无真机收口：任务与量化验收", "所有任务都有明确平台与可检验数字目标", 39)
    add_table(s, ["任务", "实验内容（平台）", "验收指标"],
              [["F1-A 力门控分级阈值", "静态立柱严、可动轻杂物宽 + 撞前减速（149）", "L4 连续重碰 ≤10% 且 SR ≥97%；X2 大偏差 SR 76.7%→≥95%"],
               ["F1-B 跨臂并入故障自愈", "篮子移远/块滑到另一臂区域时跨臂接管（149）", "篮子推移 73.3%→≥95%、滑脱 83.3%→≥95%，无故障保持 100%"],
               ["F1-C DSL 数值 RL 精修", "紧凑 token 难例 SFT + 坐标结果奖励 GRPO（文法开启）", "200 原测试+200 新句式：语法 100%，语义冲 100%，token ≤13"],
               ["F1-D RUABench 全量接入", "封装官方 PolicySpec，跑 65 任务四档时间协议（149 Isaac）", "报告官方 SR / Score / AT-Score 与实时合规率"],
               ["F1-E N1 扩充机制修正", "加入遮挡位置/高度、容器偏移、摩擦维度；采 20–80% 临界学习区", "同预算检验 E 在困难测试档是否显著优于 U（p<0.05）"]],
              x=0.45, y=1.32, w=12.45, h=5.45, font_size=12.2, header_fs=13, col_widths=[2.8, 4.9, 4.75])

    # 40. F2 table
    s = blank_slide(prs, "阶段 F2（第 3–6 周）模型自增强、LAM 与家庭安全基准", "回答“语言头+规则 vs 原生动作 VLA vs 潜动作”以及标准化评测的问题", 40)
    add_table(s, ["方向", "实验设计", "验收指标"],
              [["F2-A 教师蒸馏与底层路线对比", "云端 Qwen/Gemini 教师产规划与纠错轨迹蒸馏本地模型；统一力安全壳+延迟协议下对比：① 视觉学生+规则 ② SPAR 式 ΔEEF 动作 VLM（LoRA SFT+RL）③ VQ token AR", "统一输出成功率、AT-Score、碰撞安全率三表，明确分层路线选型依据"],
               ["F2-B LAM 预训练与 WAM 预检", "LAPA 思路：在 PiPER 8 任务无标签视频帧对上学 VQ-VAE 潜动作码本，少量带标签轨迹对齐到 ΔEEF/技能；调研 WAM 预测下一帧做执行前碰撞预检", "码本困惑度 >50% 词表（无坍缩）；下游潜动作解码策略成功率 ≥ 同参数 BC 基线 90%；形成与紧凑 DSL 延迟对比"],
               ["F2-C 一键标定与布料参数修正", "封装 ChArUco PnP + 多视角三角化 + 底座拟合工具 build_twin.py；自动搜索布料摩擦/柔性参数", "重投影 <1.5px、臂掩码留出 IoU ≥0.7；毛巾折叠 IoU 从 0.375 提到 ≥0.6"],
               ["F2-D 家庭安全基准 v1.0", "统一 SimBackend：视觉端到端 + 延迟 AT + L0–L4 物理 + 故障注入 + 力安全；双轨（固定校准锚点测试集 vs 自进化扩充池）；接入 LIBERO-plus 与 RoboTwin 适配器", "冻结可一键复现的测试集与脚本；RoboTwin 至少 3 个双臂任务跑通冒烟"]],
              x=0.45, y=1.32, w=12.45, h=5.5, font_size=11.5, header_fs=12.5, col_widths=[2.5, 5.7, 4.25])

    # 41. F3 real machine
    s = blank_slide(prs, "阶段 F3（第 7–12 周）回实验室真机三步走", "原则：安全壳先行、慢速验证、逐级放权，前一步不达标不进下一步", 41)
    add_box(s, 0.5, 1.38, 4.0, 5.1, "R1（W7–8）标定与安全壳", [
        "5 分钟物理测量：量 ChArUco 格距毫米数+两臂底座相对板坐标",
        "离线核对腕部法兰外参",
        "低速（0.3–0.5×）单臂测试力门控与撤退",
        "验收：平面重投影 <5mm；正常抓取误触发 <5%；遇软障能按阈值安全撤退",
    ], fs_t=15.5, fs_b=12.5)
    add_box(s, 4.75, 1.38, 4.0, 5.1, "R2（W8–10）真机三接口对比", [
        "落地手写方向①：在同一标定画面与力安全壳下对比：",
        "① 离散按钮/原语（Skydive）",
        "② 目标位置 / 紧凑 DSL",
        "③ 连续轨迹 token / VQ 块",
        "3 任务（入篮/相对摆/交接）× n≥20",
        "记录 SR、到位 mm、安全停次数、时间与 AT",
    ], fs_t=15.5, fs_b=12.5)
    add_box(s, 9.0, 1.38, 3.85, 5.1, "R3（W10–12）真机闭环", [
        "采 20–30 条真机遥操演示 + 完整失败轨迹",
        "回灌仿真修场景参数与失败地图",
        "仿真后训练/微调视觉学生与规划 LoRA",
        "部署回真机测第 2 轮",
        "验收：同固定真机集成功率提升 ≥10pp（或报置信区间），仿真提升方向与真机一致",
    ], fill_rgb=GREEN_BG, border_rgb=TEAL, fs_t=15.5, fs_b=12.2)

    # 42. Risks & needed inputs
    s = blank_slide(prs, "风险备选方案与需要实验室配合的输入", "把工程风险前置写清，回实验室后能直接开干", 42)
    add_table(s, ["风险", "备选与预防"],
              [["共享 GPU 占用 / CUDA 12.8 驱动限制 / SSH 抖动", "cu12 wheel 或 torch cu128、独立 venv 隔离依赖；不碰 GPU0 常驻 vLLM；训练断点续跑"],
               ["真机误碰损坏物品", "软质道具+慢速倍率+物理急停与力门控双保险；R1 安全未达标不跑自主策略"],
               ["LAM 不可解释/坍缩", "只作可选对照，主干始终保留紧凑 DSL + 文法 + 规则引擎"],
               ["Sim2Real 域差距", "ChArUco 实测几何 + 摩擦标定 + 视觉域随机化 + 腕部相对伺服与力门控兜底"]],
              x=0.45, y=1.32, w=7.5, h=4.9, font_size=12, header_fs=12.5, col_widths=[2.7, 4.8])
    add_box(s, 8.2, 1.35, 4.65, 4.85, "回实验室需要你配合/确认的最小清单", [
        "1. 桌面 ChArUco 板格距毫米数（或尺子量一下）",
        "2. 允许近距拍摄标定板 10–15 个角度 + 机械臂底座相对位置",
        "3. 真机遥操作录制权限与 20–30 条演示采集时段（避开他人用机高峰）",
        "4. 安全道具确认（轻质积木/软物）与现场急停位置确认",
    ], fill_rgb=ORANGE_BG, border_rgb=ACCENT, fs_t=15, fs_b=12.8)

    # 43. Closing
    s = blank_slide(prs, "总结：两周我们把 R2S2R 从想法推到了全链路仿真验证", "接下来把已经验证的模块接上真机，形成真正闭环的自进化系统", 43)
    add_box(s, 0.6, 1.45, 12.1, 2.5, "三句话总结整个项目", [
        "1. 架构选型有硬证据：VLM 管语义规划 + 紧凑语言/文法约束 + 规则引擎几何 + 腕部视觉伺服，比端到端直吐动作更稳更快。",
        "2. 自进化与安全必须有科学协议：控方差（固定基座+EMA+reset-DAgger）、力门控硬否决与分层全局恢复、故障自愈缺一不可。",
        "3. 评测不能被指标骗：入篮率掩盖撞柱、GT oracle 掩盖相机外参漂移、冻结协议掩盖延迟——新基准必须三维一起考。",
    ], fs_t=16, fs_b=13.5)
    add_table(s, ["交付物", "位置"],
              [["本报告与 PPT", "Windows 下载目录：`R2S2R全项目总结与未来规划报告.docx` / `.pptx`"],
               ["GitHub 仓库", "https://github.com/tzhazuma/agentic-sim2real-repro"],
               ["各阶段原始结果与图", "C:\\Users\\tzh03\\Downloads\\复现结果\\ 及各阶段报告；汇总图在 `全项目总结_图表\\`"]],
              x=0.6, y=4.25, w=12.1, h=2.2, font_size=13, header_fs=13, col_widths=[3.0, 9.1])

    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame:
                for para in sh.text_frame.paragraphs:
                    for run in para.runs:
                        if "`" in run.text:
                            run.text = run.text.replace("`", "")
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        for para in cell.text_frame.paragraphs:
                            for run in para.runs:
                                if "`" in run.text:
                                    run.text = run.text.replace("`", "")
    bad = []
    W = prs.slide_width; H = prs.slide_height
    for si, sl in enumerate(prs.slides, start=1):
        for sh in sl.shapes:
            if sh.top < 0 or sh.left < 0 or sh.top + sh.height > H + Inches(0.03) or sh.left + sh.width > W + Inches(0.03):
                bad.append((si, sh.name, round(sh.top / Inches(1), 3), round(sh.height / Inches(1), 3)))
    prs.save(OUT_PPTX)
    print("SAVED FULL PPTX:", OUT_PPTX, os.path.getsize(OUT_PPTX), "slides=", len(prs.slides))
    print("BOUNDARY ISSUES:", bad)


if __name__ == "__main__":
    main()
