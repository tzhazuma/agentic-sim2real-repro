# -*- coding: utf-8 -*-
import os, json
from ppt_helpers import blank_slide, add_bullets, add_box, add_pic_fit, add_table
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT


def slide_f1a(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "RQ1 结果（一）：分级力安全壳 F1-A", "L4 严重碰撞 0% 且 SR 97.5%，X2 大偏差 SR 96.67%，全部超过原验收阈值", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f1a_sr_collision.png"), 0.4, 1.2, 8.5, 5.8)
    add_box(s, 9.05, 1.4, 3.8, 5.2, "关键统计结论", [
        "L4 CR_sev：P6 安全路由 22.5% → 0%，McNemar p=0.0039",
        "X2 CR_sev：无门控 73.3% → 0%，p=4.77e-7",
        "X2 SR vs P6：63.3% → 96.7%，p=0.00195",
        "思路核心：分级阈值减少误刹停，笛卡尔直线恢复消除绕柱二次碰撞，腕部反标定修正投放偏差",
        "注：v1→v3 演进参考了测试失败归因，已在文中透明说明",
    ], fs_t=17, fs_b=13.5)
    return pg + 1


def slide_f1b(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "RQ1 结果（二）：跨臂容错接管 F1-B", "全新留出种子 20001–20030（600 回合）上五条件跨臂接管全部 100%", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f1b_crossarm.png"), 0.4, 1.2, 8.5, 5.7)
    add_box(s, 9.05, 1.4, 3.8, 5.2, "控制变量设计", [
        "FT_LocalOnly 与 FT_CrossArm 共享健康门与重试预算，唯一差别是“是否允许跨臂”",
        "本地重试推篮 20%、滑脱 0%：目标越出单臂工作区后物理上不可达",
        "跨臂推篮 vs 本地：p=1.19e-7；滑脱 p=1.86e-9（极显著）",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=17, fs_b=13.5)
    return pg + 1


def slide_f2a_res(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "RQ3 结果：三条底层路线在统一力壳与延迟协议下的对比", "统一 F_gate=19 N（独立标定种子 p99）、32 配对种子；SR / AT / 碰撞三表齐全", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f2a_routes.png"), 0.35, 1.2, 12.65, 4.05)
    add_box(s, 0.55, 5.3, 6.05, 1.7, "配对显著性（McNemar / Wilcoxon）", [
        "规则伺服 50% vs VLM-SFT 15.6%：SR p=0.0068；vs VQ-GPT 9.4%：p=0.0005",
        "VLM-SFT 在 rt_1.0 掉到 0%：AT 下降 Wilcoxon p=0.043（保持步均值 82.5 步）",
    ], fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.3, 6.05, 1.7, "直接回答选型问题", [
        "当前规模下“紧凑语言/符号规划 + 规则伺服 + 外部力壳”比直接 VLM 动作头更稳更省延迟",
        "VQ 离散动作 token 推理快（3.5 ms）但小数据保真差；RFT 因 0 完整成功样本而未带来提升",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)
    return pg + 1


def slide_f2a_disc(prs, M, pg):
    s = blank_slide(prs, "RQ3 讨论：为什么我们的 VLM 路线慢，以及文献给出的出路", "客观界定公平性边界：不把小数据 LoRA 的结果过度外推为“大模型不可行”", pg)
    add_table(s, ["对比维度", "本文小数据路线（F2-A）", "最新文献对应方案"], [
        ["延迟根源", "推理时机械臂保持上一动作（同步阻塞）", "RTC [5] 推理时冻结已执行前缀并 inpaint 剩余动作块；训练期 RTC [6] 在训练中模拟延迟"],
        ["时间错位", "预测区间与执行区间不一致（保持步 82.5）", "VLASH [7] 按上一动作块滚动未来机器人状态，报告反应延迟降低最多 11.8 倍"],
        ["模型与推理开销", "3B 模型小数据 LoRA（2392 教师步），合并后 ~393 ms/次", "SPAR [1] 45B 级机器人 token CPT + 多轮 RL + 专用 megakernel 引擎，零 CoT 达 92 ms/步"],
        ["输入模态差异", "路线①读 27 维观测向量；路线②③用图像+pref/计时器提示", "Native-RUA [2] 结合 2D 定位与标定相机几何生成 Python 子目标并靠回执修正"],
    ], x=0.4, y=1.35, w=12.55, h=4.5, col_widths=[2.0, 4.6, 5.95], font_size=11.5, header_fs=12)
    add_box(s, 0.55, 5.95, 12.2, 0.95, "结论边界", [
        "本文证明的是“在当前数据规模与同步保持部署方式下紧凑规划+规则伺服更稳”，而非否定经大规模预训练和 RTC/VLASH 加速后的 VLA 路线。",
    ], fs_t=13, fs_b=11.5)
    return pg + 1


def slide_f2b(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "RQ4 支撑结果：LAM 潜动作保真度与 WAM 离线预检", "LAM 码本未坍缩但下游动作保真差；WAM 动作分歧预检离线 AUROC 达 0.905", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f2b_wam_lam.png"), 0.35, 1.2, 12.65, 4.0)
    add_box(s, 0.55, 5.28, 6.05, 1.72, "WAM 预检（正面信号）", [
        "双采样动作分歧 AUROC=0.905、跨模型分歧 0.906（跳变对照仅 0.410）",
        "成本约 0.26s/窗口对；权重在 PiPER 预训练过，验证的是已部署模型的内部一致性预警",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.28, 6.05, 1.72, "LAM 未达标与文献印证", [
        "K=256 困惑度 86.8%（达标），但 MAE 5.98° vs BC 1.06°；给真实码查表仍 7.0°",
        "CLAP [15] 指出 LAM“视觉纠缠”（编码外观而非动作），LARY [16] 证明语义特征优于像素重建——解释了我们的负面结果",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=14.5, fs_b=11.5)
    return pg + 1


def slide_f2ca(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "支撑实验（一）：一键标定 build_twin.py", "一条命令从照片目录生成 calibration.json、MuJoCo 场景 XML 与留出误差报告", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f2ca_heldout_grid.png"), 0.35, 1.2, 8.0, 5.7)
    add_box(s, 8.45, 1.35, 4.4, 5.35, "方法要点与指标", [
        "用 ChArUco 板合成渲染反推“标记 ID→物理角点”表，按 ID 匹配真实角点（规避 OpenCV 5.1 顺序错位）",
        "11 训练视图黄金搜索共享焦距 f=2965 px，4 留出视图只解外参",
        "留出内点重投影均值 1.378 px < 1.5 px（达标）；全点含外点 2.30 px",
        "机械臂掩码 IoU 未直接测得：本批照片机位无同框机械臂（用 3D 物体投影 IoU 替代参考，蓝积木均值 0.698），待补同框环拍复核",
    ], fs_t=15.5, fs_b=12.5)
    return pg + 1


def slide_f2cb(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "支撑实验（二）：布料物理参数自动修正", "纯 MuJoCo <flexcomp> 物理搜索，IoU 0.375→0.610 达标且新初态泛化稳健", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f2c_calib_cloth.png"), 0.4, 1.2, 12.5, 3.4)
    add_pic_fit(s, os.path.join(figs, "fig_f2cb_cloth_overlay.png"), 0.4, 4.55, 8.7, 2.45)
    add_box(s, 9.25, 4.6, 3.6, 2.4, "结果要点", [
        "IoU = 0.610（目标≥0.6 ✓）",
        "高度比 0.4386（真实 0.4388）",
        "6 组新初态均值 0.582（范围 0.564–0.616）",
        "关键参数：布料摩擦≈3.08、condim=4、priority=1、young≈5890",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14, fs_b=12)
    return pg + 1


def slide_f2d(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "支撑实验（三）：冻结 Benchmark v1.0 与外部基准接入", "manifest SHA256 自校验冻结、双轨种子池、一键 117s 评测 416 个试验", pg)
    add_pic_fit(s, os.path.join(figs, "fig_f2d_bench_v1.png"), 0.35, 1.18, 12.65, 3.75)
    add_box(s, 0.55, 5.0, 6.05, 2.0, "Benchmark v1.0 固定锚点基线", [
        "物理安全：未过滤难布局下 P6 安全门将峰值力中位 331N→68N、严重碰撞 100%→31%，但 SR 75%→64.6%",
        "延迟：rt_1.0+think=0.5s 下 P1 普通伺服 SR 100%→0%，P2 延迟保护伺服保持 SR 100%",
        "故障：FaultTolerantStack 黑屏恢复 25%→100%、滑脱 0%→87.5%",
    ], fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.0, 6.05, 2.0, "外部基准接入", [
        "LIBERO-Plus [8]：官方 tb_floor_textures 9/12 (75.0%)、level45_hard 11/12 (91.7%)",
        "RoboTwin 2.0 [9]：3 个双臂任务环境加载+30 步仿真+渲染冒烟 3/3 通过（升 torch 2.7.1+cu128 重编 CuRobo 适配 sm_120）",
        "边界：冒烟未跑 play_once 闭环规划策略；渲染保留无 OIDN 去噪光追噪点",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)
    return pg + 1


def build_f12_results_ppt(prs, M, pg):
    for fn in (slide_f1a, slide_f1b, slide_f2a_res, slide_f2a_disc, slide_f2b, slide_f2ca, slide_f2cb, slide_f2d):
        pg = fn(prs, M, pg)
    return pg
