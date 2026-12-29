# -*- coding: utf-8 -*-
from ppt_helpers import blank_slide, add_bullets, add_box, add_table, LIGHT_BG, BLUE, NAVY, ACCENT
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG


def add_tail_ppt(prs, M, pg):
    s = blank_slide(prs, "跨实验综合结论：分层架构各层选型建议", "以真实实验证据决定每一层用什么，而不是追求单一模型端到端包打天下", pg)
    pg += 1
    add_table(s, ["层级", "建议选型", "本轮关键实证", "边界 / 待补"], [
        ["高层规划", "紧凑 DSL（或 ΔEEF 技能序列）", "12–14 token 表达多步交接任务；SFT 新句式泛化大幅改善", "坐标改定点整数 + 文法约束"],
        ["力安全壳", "分级力门控 + 笛卡尔直线避障 (F1-A v3)", "L4 严重碰撞 0%（原 22.5%），SR 97.5%", "需标定轻/重杂物力阈值"],
        ["故障自愈", "FaultTolerantStack + 跨臂接管 (F1-B)", "推篮/滑脱 20%/0% → 100%（p<1e-6）", "需双臂交接工作区重叠"],
        ["执行前预检", "WAM 动作分歧风险打分 (F2-B)", "AUROC 0.905，双采样约 0.26s/窗口对", "作为预警门，不单独规划"],
        ["潜动作 LAM", "暂不进主链路，长期预研", "1 token/块延迟仅 0.19ms，但 MAE 5.98° 远逊 BC 1.06°", "需更大规模+逆动力学约束"],
    ], x=0.45, y=1.3, w=12.45, h=4.7, col_widths=[1.4, 3.1, 4.6, 3.0], font_size=13, header_fs=14)
    add_box(s, 0.55, 6.1, 12.2, 0.9, "一句话结论", [
        "当前规模下“语言/紧凑技能头 + 规则伺服执行 + 独立力安全与跨臂容错层”在成功率、延迟与可解释修复上最稳。",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=15, fs_b=14)

    s = blank_slide(prs, "对 R2S2R 自进化机制的修正：从“通过率采样”转向“失败归因驱动”", "F1-E 与 P6 N1 一致证明：同预算 + 全档已处临界区时，临界通过率采样没有额外收益", pg)
    pg += 1
    add_box(s, 0.55, 1.35, 3.9, 4.9, "① 失败结构化归因", [
        "云端 VLM / 大模型读取失败轨迹视频与力-关节曲线",
        "分到具体失败桶：遮挡、标定偏差、摩擦滑脱、质量失配、交接错位、数值抄写错",
        "F1-A 人工版归因已验证有效（抓出关节弧线绕柱问题后碰撞归零）",
    ], fs_t=18, fs_b=14.5)
    add_box(s, 4.7, 1.35, 3.9, 4.9, "② 定向数字孪生扩充", [
        "不再只在位置标量 s_env 上按通过率撒点",
        "针对失败率最高的物理/感知桶定向生成参数化场景（调摩擦、遮挡高度、容器位置、软体形变）",
        "蒸馏云端教师纠错轨迹做定向 SFT / GRPO 后训练",
    ], fs_t=18, fs_b=14.5)
    add_box(s, 8.85, 1.35, 3.9, 4.9, "③ 双轨评测防震荡", [
        "固定校准锚点测试集永不动：用于诚实验收与 McNemar 配对比较",
        "自进化扩充池随失败难度增长",
        "已融入 F2-D 家庭安全 Benchmark v1.0 设计",
    ], fs_t=18, fs_b=14.5)

    s = blank_slide(prs, "下一步路线图：P0 无真机可先做 → P1 真机闭环 → P2 Benchmark", "目标：把仿真里验证有效的安全壳、容错栈与紧凑 DSL 链路完整跑到真机上并形成闭环证据", pg)
    pg += 1
    add_box(s, 0.55, 1.35, 4.0, 5.3, "P0（1–2 周，不依赖真机）", [
        "P0-1：合并 F1-A 力门控 + F1-B 跨臂接管为 FaultTolerantStack v2，接入 WAM 预检做消融",
        "P0-2：紧凑 DSL 改定点整数坐标 + 文法约束解码，冲击双集语义≥99.5% 且 token≤13",
        "P0-3：在 F2-D Benchmark v1.0 上统一评测所有底层路线，画 SR-延迟-安全 Pareto",
    ], fs_t=17, fs_b=13.5)
    add_box(s, 4.68, 1.35, 4.0, 5.3, "P1（真机到场 2–4 周）", [
        "P1-1：拍机械臂+标定板同框环拍视频，补做机械臂掩码 IoU≥0.7 验收并拟合双臂基座",
        "P1-2：真机部署紧凑 DSL + 力安全壳 + 跨臂容错；真机失败视频回传仿真",
        "P1-2 续：云端大模型归因 → 定向场景扩充与后训练 → 固定真机锚点集对比前后提升",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=17, fs_b=13.5)
    add_box(s, 8.82, 1.35, 3.95, 5.3, "P2（1–2 个月，沉淀输出）", [
        "把家庭安全场景（易倒容器、杂物遮挡、柔性布料、安全停障）整理成公开 Benchmark 扩展",
        "统一报告 SR、AT-Score 延迟敏感度与力安全碰撞率三维指标",
        "形成论文级“R2S2R + 自进化评测”核心实验证据链",
    ], fill_rgb=LIGHT_BG, border_rgb=BLUE, fs_t=17, fs_b=13.5)

    s = blank_slide(prs, "复现资产与 GitHub 索引", "所有结果均可由归档脚本与 JSON 复核；正式测试种子与调参种子分离，未达标项如实保留", pg)
    pg += 1
    add_bullets(s, [
        "GitHub 仓库：tzhazuma/agentic-sim2real-repro → results/R2S2R_F1_F2_实验/（脚本、结果 JSON、全部图表与本报告/PPT 副本，远端 main SHA 已核对一致）。",
        "按模块分目录：f1a（分级力门控 v1–v3）、f1b（跨臂接管 600 回合正式测试）、f1c（紧凑 DSL SFT/RL/SFT2 干净重载）、f1d（RUABench 官方时间协议）、f1e（临界学习区 3 代协同进化）、f2a（三路线统一对比）、f2b（LAM 与 FastWAM 预检）、f2ca（build_twin.py 一键标定）、f2cb（布料参数搜索）、f2d（家庭安全 Benchmark 与外部适配）。",
        "测试与统计纪律：正式测试种子与参数校准种子分离；new200 与 SFT 模板零重叠；F1-C 指标以保存后干净重载为准；所有配对比较用双侧精确 McNemar 检验。",
        "文档渲染验证：Word 与 PPT 均通过本机 Microsoft Office COM 实际导出 PDF 与逐页 PNG 检查版式。",
    ], x=0.6, y=1.4, w=12.1, h=5.3, font_size=17)
    return pg
