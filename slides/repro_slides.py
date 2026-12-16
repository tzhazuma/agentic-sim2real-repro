# -*- coding: utf-8 -*-
import os, json, re
from pptx.util import Inches
from pptx.enum.text import PP_ALIGN
from ppt_helpers import (COL, add_base, add_text, add_rect, add_card, add_metric,
                         add_table, add_bullets, add_pill)

MINI_DIR = r'C:\Users\tzh03\Downloads\复现结果\RoMA_RoboExpand_mini'
MINI_V2_DIR = r'C:\Users\tzh03\Downloads\复现结果\RoMA_RoboExpand_mini_v2'
SPAR_DIR = r'C:\Users\tzh03\Downloads\复现结果\SPAR'
RSS_DIR = r'C:\Users\tzh03\Downloads\复现结果\RoboSimStudio'
OTHERS_DIR = r'C:\Users\tzh03\Downloads\复现结果\Official_Others'
ROMA27_DIR = r'C:\Users\tzh03\Downloads\复现结果\RoMA_27B'
RESULT_ROOT = r'C:\Users\tzh03\Downloads\复现结果'
NEW_SUMMARY_SLIDES = [
    ('RoMA_27B_vllm', '复现 6｜RoMA-27B：vLLM BF16 三卡推理',
     '官方 56GB 权重 · 149 服务器 3×RTX 5090 张量并行 · 对比此前 bitsandbytes 退化', 'teal'),
    ('RoboSimStudio_deep', '复现 7｜RoboSimStudio GPU/CPU 深化',
     '官方示例、场景规模扩展、吞吐与物理参数扫描 · CUDA 12.8 兼容修复后的 GPU 实测', 'teal'),
    ('GaP_vllm', '复现 8｜GaP quickstart 与本地 vLLM',
     '修复 nvidia-curobo/setuptools 构建问题 · 148 本地 vLLM 端点驱动 GaP 端到端仿真', 'purple'),
    ('SPAR_extended', '复现 9｜SPAR 扩展评测与推理栈调研',
     '149 GPU3 复用官方环境 · LIBERO-Spatial 扩展评测 · 官方 5090D megakernel 调研', 'orange'),
    ('Mini_SimEX_R2W2R', '复现 10｜SimEX / Real2Worlds2Real 机制',
     'mini 2.5D 基准上的差异驱动修订、沙盒验证、世界质量/多样性与技能库 scaling', 'green'),
    ('VLM_Mini_MuJoCo', '复现 11｜MuJoCo 真图 + 小型 VLM',
     '真实 RGB 图像 2D grounding · Qwen3-VL-4B 本地端点 · Qwen3.5-4B / Qwen4 对照', 'orange'),
    ('Skydive_RUABench_like', '新增｜Skydive / RUABench 式实时测评',
     'Offline 暂停 vs Real-Time 连续运行 · CUA 键鼠动作接口 · 本地 VLM 与延迟扫描', 'red'),
    ('GaP_SAM3', '复现 12｜GaP + 非 gated SAM3 端到端',
     '公开镜像权重 + 本地加载补丁 · quickstart 首跑 reward=1.0 · graph_planner 感知通过', 'purple'),
    ('RUABench_IsaacSim', '复现 13｜RUABench Isaac Sim 实跑',
     '149 CUDA 13 环境安装 Isaac Sim 5.1 + Isaac Lab v2.3.2 · 任务运行与资产核查', 'teal'),
    ('SPAR_5090D', '复现 14｜SPAR 官方 5090D 推理栈',
     '149 CUDA 13 安装 vLLM 依赖 · megakernel checkpoint 来源/导出与真实延迟', 'orange'),
    ('RoMA_LIBEROPro', '复现 15｜RoMA-27B × LIBERO-Pro',
     '149 安装 LIBERO-Pro 6-cell 环境与任务数据 · 真实评估结果', 'green'),
]


def _pct(x, nd=1):
    return f'{100.0 * x:.{nd}f}%'


def _load(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def slide_spar(prs, next_page):
    """SPAR official eval slide. Reads optional spar_summary.json written by the repro agent."""
    summary = _load(os.path.join(SPAR_DIR, 'slides_summary.json')) or {}
    s = add_base(prs, '复现 1｜SPAR 官方代码与权重：5090 最小真实评测',
                 '官方仓库 manyuan97/spar · 9B 权重 · LIBERO 仿真环境 · 5090 服务器', next_page())
    status = summary.get('status', 'partial')
    headline = summary.get('headline', '')
    # left: what we did
    steps = summary.get('steps') or [
        '克隆官方仓库并阅读 GETTING_STARTED / eval_libero 脚本。',
        '下载 SPAR-9B-RL-LIBERO-Fast 权重（18.8GB，服务器 /dev/shm 临时目录）。',
        '安装 LIBERO / robosuite / MuJoCo 评测依赖，准备最小闭环评测。',
        '在 148 号服务器空闲 GPU3 上运行官方推理/评测。',
    ]
    add_card(s, 0.55, 1.42, 6.05, 5.35, '我们实际做了什么', steps + (summary.get('notes') or []),
             accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.3)
    # right: metrics / results
    metrics = summary.get('metrics') or []
    if metrics:
        for i, (val, label, color, sub) in enumerate(metrics[:4]):
            col = COL.get(color, COL['teal']) if isinstance(color, str) else color
            add_metric(s, 6.80 + (i % 2) * 2.98, 1.42 + (i // 2) * 1.35, 2.82, 1.20,
                       val, label, col, sub)
        result_lines = summary.get('result_lines') or []
        add_card(s, 6.80, 4.25, 5.98, 2.52, '结果与结论', result_lines,
                 accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.2)
    else:
        add_card(s, 6.80, 1.42, 5.98, 5.35, '当前结果', [
            headline or 'SPAR 官方评测子智能体正在运行 / 已完成报告见 复现结果\\SPAR\\report.md。',
            '状态：' + status,
            '关键原则：只报告实际跑出的数字；若模型下载、依赖或显存受限，会明确记录阻塞点与已完成的部分验证。',
        ], accent=COL['orange'], fill=COL['orange_l'], title_size=14, body_size=10.5)
    return s


def slide_mini_setup(prs, next_page, m):
    s = add_base(prs, '复现 2｜RoMA-mini：验证器 + 环境 Scaling（轻量机制复现）',
                 '自包含 2.5D 桌面操作仿真 · RTX 5090 · 3 seeds · 100 个 held-out 任务', next_page())
    ver = m['verification']
    sc = m['scaling']
    # left setup card
    add_card(s, 0.55, 1.42, 4.45, 5.35, '实验设置（不是全量论文复现）', [
        '5 类关系：on_top / inside / stacking / orientation / placement；4 个物体 + 相机针孔模型。',
        '环境程序 = 场景 + 成功判定 check() + 3 个 near-miss 反例；随机注入 40% 坏 check（6 类 bug）。',
        '验证器三关：起点 False、目标 True、所有反例 False；不知道真实 checker，只能运行程序。',
        'GeomPolicy：83 维观测（检测 + 相机内参/外参 + 机器人状态）→ 锚点注意力 → 解析射线求交 → 残差 Δxy / yaw。',
        '训练：行为克隆 220 epochs，3 seeds；评测 100 个 held-out 任务（每类 20 个）+ OOD 相机/光照/噪声。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=13.5, body_size=9.4)
    # metric cards
    add_metric(s, 5.15, 1.42, 1.88, 1.20, _pct(ver['overall_pass_rate']), '验证器总体通过率', COL['teal'], f"{ver['verifier_passed']} / {ver['pool_size']}")
    add_metric(s, 7.13, 1.42, 1.88, 1.20, '100%', '干净环境通过率', COL['green'], '无误杀')
    add_metric(s, 9.11, 1.42, 1.88, 1.20, _pct(ver['buggy_caught_rate']), '坏 check 捕获率', COL['orange'], '结构性 bug 全捕获')
    add_metric(s, 11.09, 1.42, 1.70, 1.20, '~3%', '假阴性残留标签错', COL['red'], 'loose_mild 漏网')
    # scaling table
    headers = ['环境数 N', '默认成功率', 'OOD 成功率', 'anchor 准确率', '训练耗时']
    rows = []
    for n in ['20', '100', '400']:
        v = sc[n]
        rows.append([n, f"{_pct(v['success_mean'])} ± {_pct(v['success_std'])}",
                     f"{_pct(v['success_ood_mean'])} ± {_pct(v['success_ood_std'])}",
                     _pct(v['anchor_acc_mean']), f"{v['train_time_s_mean']:.1f}s"])
    add_table(s, 5.15, 2.82, 7.64, 2.20, headers, rows, col_widths=[1.1, 2.0, 2.0, 1.3, 1.0],
              font_size=9.4, row_height=0.42)
    # scaling plot image
    img = os.path.join(MINI_DIR, 'plots', 'scaling.png')
    if os.path.exists(img):
        s.shapes.add_picture(img, Inches(5.15), Inches(4.98), width=Inches(5.85))
    add_text(s, 11.15, 5.12, 1.62, 1.65,
             '环境数 20 → 100 → 400：\n默认 12.7% → 17.7% → 45.0%\nOOD 12.3% → 18.3% → 40.7%\n单调上升，3 seeds 稳定。',
             size=8.8, color=COL['navy'], bold=True, line_spacing=1.05)
    return s


def slide_mini_ablation(prs, next_page, m):
    s = add_base(prs, '改进尝试｜验证器过滤、相机几何动作、RoboExpand 式扩展',
                 '每个设置 3 seeds；所有数字来自实际运行 metrics.json', next_page())
    ab = m['ablations']
    ex = m['expansion']
    # ablation table
    headers = ['消融设置', 'N', '数据量', '标签错误率', '默认', 'OOD']
    rows = [
        ['不过滤（含坏 check）', '100', '100', _pct(ab['unfiltered_1demo_N100']['corrupt_rate_mean']),
         _pct(ab['unfiltered_1demo_N100']['success_mean']), _pct(ab['unfiltered_1demo_N100']['success_ood_mean'])],
        ['验证器过滤', '100', '100', _pct(ab['filtered_1demo_N100']['corrupt_rate_mean']),
         _pct(ab['filtered_1demo_N100']['success_mean']), _pct(ab['filtered_1demo_N100']['success_ood_mean'])],
        ['验证器过滤（样本量对齐）', '100', '70', _pct(ab['filtered_matched_N100']['corrupt_rate_mean']),
         _pct(ab['filtered_matched_N100']['success_mean']), _pct(ab['filtered_matched_N100']['success_ood_mean'])],
        ['纯像素策略（无相机几何）', '100', '100', _pct(ab['pixel_1demo_N100']['corrupt_rate_mean']),
         _pct(ab['pixel_1demo_N100']['success_mean']), _pct(ab['pixel_1demo_N100']['success_ood_mean'])],
        ['不过滤（含坏 check）', '400', '400', _pct(ab['unfiltered_1demo_N400']['corrupt_rate_mean']),
         _pct(ab['unfiltered_1demo_N400']['success_mean']), _pct(ab['unfiltered_1demo_N400']['success_ood_mean'])],
        ['验证器过滤', '400', '400', _pct(ab['geom_1demo_N400']['corrupt_rate_mean']),
         _pct(ab['geom_1demo_N400']['success_mean']), _pct(ab['geom_1demo_N400']['success_ood_mean'])],
        ['纯像素策略（无相机几何）', '400', '400', _pct(ab['pixel_1demo_N400']['corrupt_rate_mean']),
         _pct(ab['pixel_1demo_N400']['success_mean']), _pct(ab['pixel_1demo_N400']['success_ood_mean'])],
    ]
    add_text(s, 0.55, 1.35, 6.2, 0.3, 'A. 消融：验证器过滤 vs 不过滤；相机几何 vs 纯像素', size=12.5, bold=True, color=COL['navy'])
    add_table(s, 0.55, 1.72, 6.15, 3.35, headers, rows, col_widths=[2.25, 0.55, 0.65, 1.0, 0.85, 0.85],
              font_size=8.7, row_height=0.41)

    # expansion table
    headers2 = ['扩展设置（N=100, K=8）', '数据量', '默认', 'OOD']
    rows2 = []
    labels = [('1demo', '1-demo 基线'), ('repeat8', '重复 8× 控制组'),
              ('layout_only', '仅布局扩展 + 重规划'), ('layout_cam', '布局 + 相机扰动'),
              ('layout_visual', '布局 + 视觉/光照扰动'), ('full', '布局 + 相机 + 视觉（完整）')]
    for k, lab in labels:
        v = ex[k]
        rows2.append([lab, str(v['n_samples']), _pct(v['success_mean']), _pct(v['success_ood_mean'])])
    add_text(s, 6.95, 1.35, 5.9, 0.3, 'B. RoboExpand 式单演示扩展（N=100）', size=12.5, bold=True, color=COL['navy'])
    add_table(s, 6.95, 1.72, 5.85, 3.35, headers2, rows2, col_widths=[2.75, 0.8, 0.9, 0.9],
              font_size=8.9, row_height=0.41)

    # findings cards
    add_card(s, 0.55, 5.20, 6.15, 1.62, '改进结论', [
        '验证器把标签错误率从 ~21% 降到 ~2–5%，但 N=100 成功率提升不显著（被方差/数据量抵消）；N=400 才出现同向差距 → 部分支持。',
        '相机几何在 OOD 下极关键：N=400 OOD 40.7% vs 像素 5.7%；N=100 OOD 18.3% vs 1.7% → 强支持 RoMA 的 ray-math 设计。',
    ], accent=COL['green'], fill=COL['green_l'], title_size=12.5, body_size=9.4)
    add_card(s, 6.95, 5.20, 5.85, 1.62, '扩展结论（含“失败”改进）', [
        '布局扩展是主要收益：OOD 18.3% → 51.3%；repeat×8 仅 18.7%，证明不是数据量/步数而是多样性。',
        '叠加相机/视觉扰动未带来额外增益（完整组 OOD 48.7% < 仅布局 51.3%），相机随机化在本仿真冗余 → 记录为负结果。',
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=12.5, body_size=9.4)
    return s


def slide_mini_conclusion(prs, next_page, m):
    s = add_base(prs, '复现结论：论文声称 vs 我们的轻量验证',
                 '轻量机制复现支持 RoMA/RoboExpand 的核心叙事，但也暴露了验证器与扩展的边界', next_page())
    add_card(s, 0.55, 1.42, 6.05, 2.52, '被支持 / 强支持', [
        '环境 Scaling：N=20→100→400，默认 12.7%→17.7%→45.0%，OOD 12.3%→18.3%→40.7%；anchor 准确率 27.3%→84.0%。',
        '相机几何动作参数化：OOD 下 GeomPolicy 40.7% vs PixelPolicy 5.7%（N=400），证明“像素→射线→3D”在相机变化时更稳。',
        'RoboExpand 式扩展：1-demo OOD 18.3% → 布局扩展 51.3%；repeat×8 18.7% 证明多样性而非样本量。',
    ], accent=COL['green'], fill=COL['green_l'], title_size=14, body_size=10.2)
    add_card(s, 6.78, 1.42, 6.02, 2.52, '部分支持 / 负结果', [
        '验证器过滤：把标签错误率从 ~21% 降到 ~2–5%，但 N=100 时成功率未提升（样本量对齐后反而略降），只有 N=400 方向一致 → 验证器必须配合反例难度设计。',
        '固定距离 near-miss 会漏掉 loose_mild（1.2× 容差）：通过者中仍有 ~3% 标签错误 → 反例要跨尺度/可搜索。',
        '相机/视觉扰动叠加没有额外增益（完整扩展 OOD 48.7% < 仅布局 51.3%）→ OOD 主要由相机几何处理，视觉增强需更有针对性的分布。',
    ], accent=COL['red'], fill=COL['red_l'], title_size=14, body_size=9.8)
    add_card(s, 0.55, 4.15, 6.05, 2.62, '与论文的对应关系', [
        'RoMA：验证了“环境数量是 Scaling 轴”与“相机几何让策略跨相机/本体迁移”的机制；未复现 27B VLM、SAPIEN、LIBERO-Pro 与真机。',
        'RoboExpand：验证了“1 条演示 + 布局重规划可扩出大量有效数据”；未复现视觉生成模型、真实机器人与 π0.5 微调。',
        '仿真绝对成功率远低于论文（单步 2.5D 点放置 vs 多步操作），只应比较趋势与机制差异。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.0)
    add_card(s, 6.78, 4.15, 6.02, 2.62, '下一步可以怎么做', [
        '把基准换到 MuJoCo/LIBERO 或 SAPIEN，接入真实图像与多步抓取策略（真正的闭环）。',
        '接入小型开源 VLM（如 Qwen2.5-VL-7B）做 2D grounding，替代程序化检测特征。',
        '将 Real2Worlds2Real 的差异驱动场景修订、SimEX 的沙盒引导修复加入对照。',
        '在 5090 上尝试 RoMA 官方 100 环境 / RoboExpand 代码的评测 smoke test。',
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.0)
    return s


def slide_mini_v2(prs, next_page):
    m2 = _load(os.path.join(MINI_V2_DIR, 'metrics.json'))
    if not m2:
        return None
    s = add_base(prs, '深入改进｜mini v2：多尺度反例验证器 + 扩展到 N=800',
                 '在 v1 基础上修复验证器假阴性，并继续拉长环境 Scaling 曲线（3 seeds，RTX 5090）', next_page())
    vfix = m2['verification']['fixed']
    vmul = m2['verification']['multiscale']
    sc = m2['scaling_multiscale']
    add_card(s, 0.55, 1.42, 4.35, 5.35, '改进方法：多尺度 + 随机反例搜索', [
        'v1 只检查 3 个固定 near-miss（1.5×tol），漏掉还差 1.2×tol 的 loose_mild 坏 check（通过者标签错误率 31.9%）。',
        'v2 新增 multiscale_false：位置径向扫描 9 个尺度（1.02–2.8×tol）×8 方向 + yaw 扫描 + 12 个随机目标扰动，共 84+ 探针。',
        '所有探针半径 ≥1.02×true tol，正确 checker 必然拒绝 → 零误杀。',
        '验证器仍只运行环境自带 check()，不接触真实 spec。',
        '额外增加 N=800 的 Scaling 点，检查趋势是否饱和。',
    ], accent=COL['teal'], fill=COL['teal_l'], title_size=13.5, body_size=9.5)

    add_metric(s, 5.15, 1.42, 1.88, 1.20, '100%', '坏 check 捕获率', COL['green'], f"v1 {_pct(vfix['buggy_caught_rate'])} → v2 100%")
    add_metric(s, 7.13, 1.42, 1.88, 1.20, '0 → 100%', 'loose_mild 捕获', COL['orange'], '119 个假阴性全部捕获')
    add_metric(s, 9.11, 1.42, 1.88, 1.20, '100%', '干净环境通过率', COL['teal'], '零误杀')
    add_metric(s, 11.09, 1.42, 1.70, 1.20, '0.0%', '训练标签错误率', COL['purple'], 'v1 1.7–4.7%')

    headers = ['验证器', 'N', '默认', 'OOD', 'anchor', '标签错']
    rows = [
        ['v1 fixed', '100', '17.7% ± 1.2%', '18.3% ± 1.2%', '38.0%', '1.7%'],
        ['v2 multi', '100', '17.7% ± 1.2%', '17.3% ± 0.5%', '36.7%', '0.0%'],
        ['v1 fixed', '400', '45.0% ± 1.6%', '40.7% ± 2.6%', '84.0%', '4.7%'],
        ['v2 multi', '400', '45.3% ± 5.4%', '41.0% ± 3.3%', '88.0%', '0.0%'],
        ['v1 fixed', '800', '—', '—', '—', '—'],
        ['v2 multi', '800', '56.0% ± 4.1%', '51.7% ± 4.9%', '94.3%', '0.0%'],
    ]
    add_text(s, 5.15, 2.80, 7.6, 0.3, 'Scaling 结果对比（v1 fixed vs v2 multi-scale）', size=12.5, bold=True, color=COL['navy'])
    add_table(s, 5.15, 3.18, 7.64, 2.55, headers, rows, col_widths=[1.25, 0.65, 1.45, 1.45, 0.9, 0.95],
              font_size=9.3, row_height=0.36)

    add_card(s, 5.15, 5.88, 3.75, 0.95, None, [
        {'text': '结论：验证器性质大幅提升（坏 check 71.2%→100%、标签错→0%），但 N=100/400 成功率差异在 seed 方差内 → 负结果；N=400→800 仍持续上升到 56.0%/51.7%。', 'size': 9.2},
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=10, body_size=9.2)
    add_card(s, 9.04, 5.88, 3.75, 0.95, None, [
        {'text': '下一步：补充更细粒度语义 bug 的定向探针；把多尺度验证器用于真实生成环境；将 mini 基准迁到 MuJoCo/LIBERO。', 'size': 9.2},
    ], accent=COL['purple'], fill=COL['purple_l'], title_size=10, body_size=9.2)
    return s


def _slide_from_summary(prs, next_page, title, kicker, summary_path, accent_key='teal'):
    data = _load(summary_path)
    if not data:
        return None
    s = add_base(prs, title, kicker, next_page())
    add_card(s, 0.55, 1.42, 5.65, 5.35, '实际执行步骤与说明',
             (data.get('steps') or [])[:6] + (data.get('notes') or [])[:3],
             accent=COL[accent_key], fill=COL[accent_key + '_l'] if (accent_key + '_l') in COL else COL['teal_l'],
             title_size=14, body_size=9.2)
    metrics = data.get('metrics') or []
    for i, item in enumerate(metrics[:4]):
        val, label, color, sub = (item + [''] * 4)[:4]
        col = COL.get(color, COL[accent_key]) if isinstance(color, str) else color
        add_metric(s, 6.42 + (i % 2) * 3.12, 1.42 + (i // 2) * 1.34, 2.98, 1.18,
                   val, label, col, sub)
    lines = data.get('result_lines') or []
    add_card(s, 6.42, 4.24, 6.10, 2.53, '结果与结论', lines,
             accent=COL['orange' if accent_key != 'orange' else 'purple'],
             fill=COL['orange_l' if accent_key != 'orange' else 'purple_l'],
             title_size=14, body_size=10.2)
    return s


def slide_rss(prs, next_page):
    return _slide_from_summary(
        prs, next_page,
        '复现 3｜RoboSimStudio 官方冒烟（CPU + GPU）',
        '官方仓库 RoboSimStudio · 用 warp-lang 1.18.0+cu12 修复 CUDA 12.8 驱动兼容 · 148 服务器 RTX 5090',
        os.path.join(RSS_DIR, 'slides_summary.json'), 'teal')


def slide_others(prs, next_page):
    data = _load(os.path.join(OTHERS_DIR, 'slides_summary.json'))
    if not data:
        return None
    s = add_base(prs, '复现 4｜其余官方仓库：GaP / RoboExpand / Real2Worlds2Real 核查',
                 '真实 clone + 能跑的命令都跑过；缺代码/凭据/Blender/Isaac 的部分明确记录阻塞', next_page())
    headers = ['仓库', '状态', '真实运行结果', '主要阻塞']
    rows = []
    for r in data.get('repos', []):
        name = r.get('name', '').replace(' (graph-as-policy)', '')
        status = r.get('status', '')
        facts = '；'.join((r.get('key_facts') or [])[:3])
        blockers = '；'.join((r.get('blockers') or [])[:2])
        rows.append([name, status, facts, blockers])
    add_table(s, 0.45, 1.42, 12.45, 4.75, headers, rows, col_widths=[1.45, 1.35, 5.15, 4.5],
              font_size=8.6, row_height=1.15)
    add_card(s, 0.45, 6.25, 12.45, 0.72, None, [
        {'text': data.get('summary', ''), 'size': 9.8, 'bold': True},
    ], accent=COL['orange'], fill=COL['orange_l'], title_size=10, body_size=9.8)
    return s


def slide_roma27b(prs, next_page):
    data = _load(os.path.join(ROMA27_DIR, 'slides_summary.json'))
    if not data:
        return None
    s = add_base(prs, '复现 5｜RoMA-27B：量化加载成功，生成退化（部分完成）',
                 '官方仓库 + 56GB 权重 + 4/8-bit bitsandbytes serving 已跑通；官方 client HTTP 200 但输出乱码/重复，功能 smoke 未通过', next_page())
    add_card(s, 0.55, 1.42, 5.9, 5.35, '已完成 / 为何暂停',
             data.get('steps', []) + data.get('notes', []),
             accent=COL['teal'], fill=COL['teal_l'], title_size=14, body_size=10.1)
    metrics = data.get('metrics') or []
    for i, item in enumerate(metrics[:4]):
        val, label, color, sub = (item + [''] * 4)[:4]
        col = COL.get(color, COL['teal']) if isinstance(color, str) else color
        add_metric(s, 6.68 + (i % 2) * 3.0, 1.42 + (i // 2) * 1.34, 2.86, 1.18,
                   val, label, col, sub)
    add_card(s, 6.68, 4.24, 5.86, 2.53, '结论与下一步', data.get('result_lines', []),
             accent=COL['purple'], fill=COL['purple_l'], title_size=14, body_size=10.2)
    return s


def build_new_repro_slides(prs, next_page):
    for dirname, title, kicker, accent in NEW_SUMMARY_SLIDES:
        summary_path = os.path.join(RESULT_ROOT, dirname, 'slides_summary.json')
        if os.path.exists(summary_path):
            another = 'teal' if accent != 'teal' else 'orange'
            _slide_from_summary(prs, next_page, title, kicker, summary_path, another)


def build_repro_slides(prs, next_page):
    m = _load(os.path.join(MINI_DIR, 'metrics.json'))
    if not m:
        raise RuntimeError('mini metrics.json not found')
    slide_spar(prs, next_page)
    slide_mini_setup(prs, next_page, m)
    slide_mini_ablation(prs, next_page, m)
    slide_mini_conclusion(prs, next_page, m)
    slide_mini_v2(prs, next_page)
    slide_rss(prs, next_page)
    slide_others(prs, next_page)
    slide_roma27b(prs, next_page)
    build_new_repro_slides(prs, next_page)
