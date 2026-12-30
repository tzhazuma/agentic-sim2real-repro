# -*- coding: utf-8 -*-
import os, json
from docx_helpers import add_fig, bullets
from academic_docx import h3, rich_para, ctable
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

R = r"C:\Users\tzh03\piper_hier_bridge\p01_results"


def add_p01_word(doc, M):
    jc = json.load(open(os.path.join(R, "joint_cal_results.json"), encoding="utf-8"))
    cm = json.load(open(os.path.join(R, "cont_fix_mcnemar.json"), encoding="utf-8"))
    cf = json.load(open(os.path.join(R, "cont_fix_results.json"), encoding="utf-8"))

    h3(doc, "5.1.3  P0-1：统一安全容错栈在冻结 Benchmark 上的跨分布检验与机理修正")
    rich_para(doc, [
        "实验动机与设计：前一阶段 F1-A v3 在其原测试集上取得了极高成功率与零严重碰撞，但能否直接迁移到哈希冻结的家庭安全 Benchmark v1.0 的未筛选随机布局上？本实验在独立目录中实现可插拔的 StackV2Physics（直接继承 F1-A v3 的 DualGateSkillV3，实现保真校验：抽样试次与原函数逐字段完全一致），并在冻结锚点种子（810001–810016，n=48）与独立进化池种子（910001–910016，n=48）上分别测试两种参数口径——StackV2_p3（只改机制、沿用冻结基准 g1(75,25,0.18) 阈值广播）与 StackV2_v3（F1-A v3 的 V3a 阈值 (60,20,0.12,140,45,0.25)），与冻结报告中的 R_task_only 及 R_safe_harness 逐种子配对计算 McNemar。原 Benchmark 目录文件未被修改（SHA256 校验通过）。",
    ])
    ctable(doc, "表 5-3  FaultTolerantStack v2 物理安全内核在冻结锚点与留出进化池上的结果演进", ["方法（参数口径）", "冻结锚点 SR / CR_sev", "锚点相对 P6 的 McNemar p", "进化留出池 SR / CR_sev", "进化池相对 P6 的 McNemar p"], [
        ["R_task_only（无安全门）", "75.0% / 100.0%", "基线对照", "56.3% / 100.0%", "基线对照"],
        ["R_safe_harness（P6 安全路由）", "64.6% / 31.3%", "—", "58.3% / 41.7%", "—"],
        ["直接移植 StackV2_p3（密插值）", "52.1% / 47.9%", "SR p=0.210 / CR p=0.134", "62.5% / 31.3%", "SR p=0.754 / CR p=0.302"],
        ["直接移植 StackV2_v3（密插值）", "33.3% / 52.1%", f"SR p=0.000275 / CR p=0.041", "58.3% / 27.1%", "SR p=1.0 / CR p=0.144"],
        ["连续无停顿插值 Cont_v3", f"{100*cf['anchor_summary']['Cont_v3']['sr']:.1f}% / {100*cf['anchor_summary']['Cont_v3']['severe_cont']:.1f}%",
         f"SR p={cm['Cont_v3']['anchor_vs_harness']['mcnemar_sr']['p']:.3f}", f"{100*cf['anchor_summary']['Cont_v3_evo']['sr']:.1f}% / {100*cf['anchor_summary']['Cont_v3_evo']['severe_cont']:.1f}%",
         f"SR p={cm['Cont_v3']['evo_vs_harness']['mcnemar_sr']['p']:.3f}"],
        [f"机理修正 JointCal {tuple(jc['selected_params'])}", f"{100*jc['anchor_summary']['sr']:.1f}% / {100*jc['anchor_summary']['severe_cont']:.1f}%",
         f"SR p={jc['mcnemar_anchor_vs_R_safe_harness']['mcnemar_sr']['p']:.3f} / CR p<0.001", f"{100*jc['evo_summary']['sr']:.1f}% / {100*jc['evo_summary']['severe_cont']:.1f}%",
         f"SR p={jc['mcnemar_evo_vs_R_safe_harness']['mcnemar_sr']['p']:.4f} / CR p={jc['mcnemar_evo_vs_R_safe_harness']['mcnemar_sev']['p']:.2f}"],
    ], font_size=7.8)
    add_fig(doc, os.path.join(M, "figs", "fig_p0_stackv2_full.png"), width_in=6.6, caption="图 5-4  FaultTolerantStack v2 在冻结锚点、留出进化池与故障自愈子基准上的完整演进对比")

    bullets(doc, [
        "（a）跨分布负迁移现象（负面结果如实报告）：把 F1-A v3 原样搬进冻结 Benchmark 的未过滤锚点布局后，StackV2_v3 的 SR 只有 33.3%，显著低于 P6 安全路由的 64.6%（McNemar p=0.000275），CR_sev 反而从 31.3% 升到 52.1%（p=0.0414），平均仿真时长从 12.15 s 膨胀到 66.4 s。这说明在一个场景分布上调好的 harness 参数与几何假设不能不加验证地直接跨分布套用。",
        "（b）受控消融定位根因（关键科学发现）：组件消融显示，关闭笛卡尔逐路点密插值（退回端点关节空间平滑插值，cart_line=False）后，同样参数下 SR 从 33.3% 跃升到 81.25%（McNemar p=2.38e-7）。诊断日志表明失败回合的触发源几乎全部是静态柱持续接触计时（sust_static，22–53 N 持续 0.12 s 以上）：在柱子与目标块间距仅约 9.5 cm 的紧贴布局下，逐路点独立求 _fast_ik 既引入关节分支跳变，又在每个路点执行至少 5 tick 的停顿循环，贴着柱壁反复触发持续接触计时，继而进入 5 次重试的“中止–抬升–再撞”死循环。",
        f"（c）连续插值与校准再选参验证：我们随后测试了“整条线一次连续关节插值（无逐路点停顿）”的 Cont 变体（仿真时间从 66 s 降至约 20.6 s，消除了死循环，但独立逐点 IK 分支跳变仍使 CR_sev 偏高至 56.3%）。最终采用端点平滑关节插值（避免逐路点独立 IK 跳变）并在独立校准种子 900001–900020 上按预设准则 max(SR − 0.5·CR_sev) 从 5 个候选阈值中选出的 JointCal 配置 C3={tuple(jc['selected_params'])}：",
    ])
    rich_para(doc, [
        "在从未参与选参的留出进化池上，JointCal 同时取得",
        (f"最高 SR {100*jc['evo_summary']['sr']:.1f}%（vs P6 58.3%，McNemar p={jc['mcnemar_evo_vs_R_safe_harness']['mcnemar_sr']['p']:.4f}；vs 无安全门 p={jc['mcnemar_evo_vs_R_task_only']['mcnemar_sr']['p']:.4f}）", True),
        f"和较低严重碰撞率（CR_sev {100*jc['evo_summary']['severe_cont']:.1f}%，与 P6 的 41.7% 无显著差异 p=1.0，相对无安全门 100% 显著降低 p={jc['mcnemar_evo_vs_R_task_only']['mcnemar_sev']['p']:.2e}）——在留出域实现了成功率与安全性的双赢。但我们也必须诚实指出其在冻结锚点种子上的局限：锚点上 SR 为 {100*jc['anchor_summary']['sr']:.1f}%（相对 P6 提升 12.5 个百分点但 p=0.238 未显著），CR_sev 达 {100*jc['anchor_summary']['severe_cont']:.1f}%（高于 P6 的 31.3%，因选中阈值的静态持续阈值 T_ss=0.18 s 在该批紧贴立柱几何下偏宽松）。两组结论合并看：端点平滑插值是正确方向，而力阈值元组需要按目标几何做自适应或分档学习，而不能固定为一组全局常数。",
    ])
    rich_para(doc, [
        "故障自愈整合结果：StackV2_Fault 把 F1-A v3 的密插值移动与腕部-俯视反标定并入 P6 FaultTolerantStack。在冻结故障锚点（n=8/故障）上，顶视黑屏恢复率 25%（Stock）→100%（StackV2_Fault，vs Stock McNemar p=0.03125），块滑脱恢复率 0%（Stock）→87.5%（P6 FT）→",
        (f"100%（StackV2_Fault）", True),
        "（相对 Stock p=0.0078，相对 P6 FT 仅改善 1 个种子故 p=1.0；n=8 下与 P6 FT 的差异尚不构成显著结论，但所有试验 0 碰撞、0 不安全硬停）。",
    ])


def add_p01_ppt(prs, M, pg):
    s = blank_slide(prs, "RQ1 扩展（P0-1）：StackV2 在冻结基准上的负迁移、消融与机理修正", "完整呈现“发现跨分布失败 → 受控消融定位根因 → 校准选参改进 → 留出验证”的科学闭环", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs(M), "fig_p0_stackv2_full.png"), 0.25, 1.18, 12.85, 4.05)
    add_box(s, 0.45, 5.25, 6.15, 1.8, "负迁移与根因（诚实报告）", [
        "直接移植 v3：锚点 SR 33.3% vs P6 64.6%（p=0.000275）",
        "消融：关闭逐点密插值 SR 升至 81.25%（p=2.38e-7）",
        "根因：柱旁逐点 IK 跳变+停顿反复触发持续接触计时",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.25, 6.1, 1.8, "机理修正 + 独立校准选参结果", [
        "端点平滑关节插值 + 独立种子（900001–900020）校准阈值",
        "留出池双赢：SR 85.4% vs 58.3%（p=0.0044），CR 39.6% vs 41.7%",
        "边界：锚点 CR 72.9% 仍偏高；故障自愈黑屏/滑脱恢复均 100%",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)
    return pg


def figs(M):
    return os.path.join(M, "figs")
