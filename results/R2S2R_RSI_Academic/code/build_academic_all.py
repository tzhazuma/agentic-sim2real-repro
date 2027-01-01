# -*- coding: utf-8 -*-
"""Assemble full academic Word report and PPT deck for R2S2R project (F1/F2 + P0)."""
import os
import re
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from docx.shared import Inches as DocxInches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

from docx_helpers import new_doc, h1, h2, para, bullets, add_fig, set_run_font
from academic_docx import rich_para
from ppt_helpers import new_prs, blank_slide

import academic_front_word as fw
import academic_front_ppt as fp
import academic_results_f12_word as rw
import academic_results_f12_ppt as rp
import academic_p01_section as p01
import academic_wam_online as wo
import academic_wam_replan as wrp
import academic_atomic as ac
import academic_tfs as tfs
import academic_f1d_base as f1db
import academic_ocr_section as ocr
import academic_corr_section as csec
import academic_rsi_section as rsec
import academic_back as bk
import academic_serve_app_section as ssec

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"
OUT_DOCX = r"C:\Users\tzh03\Downloads\R2S2R_学术汇报报告_完整版含RSI.docx"
OUT_PPTX = r"C:\Users\tzh03\Downloads\R2S2R_学术汇报PPT_完整版含RSI.pptx"


def build_ctx(M):
    atomic_p = os.path.join(M, "atomic_dsl_results.json")
    if os.path.exists(atomic_p):
        ad = json.load(open(atomic_p, encoding="utf-8"))
        ro = ad["reload_clean"]["orig200"]["model_only"]
        rn = ad["reload_clean"]["new200"]["model_only"]
        b_n = ad["baseline_init_clean_reload"]["new200"]["summary"]
        atomic_line = (
            f"提出原子整数坐标紧凑 DSL：坐标编码为单个原生整数 BPE token，纯 LoRA 干净重载下 orig/new 纯模型语义均达 "
            f"{100*ro['semantic']:.1f}%/{100*rn['semantic']:.1f}%（基线新句式 {100*b_n['semantic']:.1f}%），平均长度 {ro['tok_mean']:.2f}/{rn['tok_mean']:.2f} token"
        )
    else:
        atomic_line = "提出原子整数坐标紧凑 DSL：1 个原生整数 token 表示 1 个坐标，消除小数点串位并压缩输出长度"

    failure_table_rows = [
        ["F1-C 十进制 SFT2 内存态与重载落差", "内存态 100%/94% → 干净重载 84%/71.5%", "运行时 hook 在 logits 上加增量与权重行直接相加的 bfloat16 舍入路径不同；模型汤仅部分缓解 [10,12]"],
        ["P0-1 StackV2 直接移植冻结锚点", "StackV2_v3 SR 33.33%（无安全基线 75%），CR_sev 52.08%", "紧贴立柱布局下逐路点独立 IK 跳变 + 每路点停顿反复触发持续接触计时；改为端点平滑关节插值后 SR 显著回升"],
        ["P0-1 joint_cal 锚点集 CR_sev 偏高", "留出进化池 SR/CR 双赢，但冻结锚点 CR_sev 72.92% 高于基线", "静态持续阈值偏松（校准目标 SR−0.5·CR 对慢速接触惩罚不足）；锚点布局与校准池难度分布存在偏移"],
        ["WAM 在线预检 B 与 D 臂", "SR 37.5% / 40.62% vs 基线 40.62%（p=1.0），墙钟增加约 10–24 倍", "分歧分数预测整回合失败 AUROC 0.760，但预测未来急碰撞 AUROC 仅 0.263；以停顿减速干预停滞状态导致触发率自锁 [17]"],
        ["WAM 切换专家与迟滞接管（#2）", "E2 迟滞接管 SR 40.62% 与 A 逐种子完全相同；G2 周期盲切 SR 也达 50%（均 p>0.05）", "接管专家本身有微弱非显著收益但不依赖 WAM 时机；切入专家轨迹后 div 未回落到 τ_lo 以下，36/55 次靠 max_b 强退，阈值跨分布漂移仍在 [3,17]"],
        ["自进化采样 F1-E 与 TFS", "临界采样与多维失败定向 TFS 对比均匀 U 均无显著差异（合并 p=1.0）", "固定成功演示预算与固定 MLP 容量下，输入参数空间采样频率重分配收益饱和；需转向纠错轨迹重写与教师多样性 [23,24]"],
        ["LAM 潜动作路线（F2-B）", "潜动作建模在下游控制与物理保真上存在局限（详见 5.4.2）", "潜动作易与背景外观/相机运动纠缠，未解耦的视觉变化污染动作表示 [13,15,16]"],
        ["3B ΔEEF VLM 实时协议（F2-A）", "1.0x 实时协议下成功率跌至 0%，每回合被迫保持动作约 6.6s", "单次模型推理约 390 ms 远超块执行窗口，推理期间物理世界持续演化 [4,5,7]"],
    ]
    ppt_fail_rows = [
        ["十进制 SFT 重载掉点", "内存 100%/94%→重载 84%/71.5%：hook 与权重烘焙精度路径不同", "原子整数+预烘焙 [10,12]"],
        ["StackV2 直移植掉 SR", "逐点 IK 跳变+停顿误触发持续接触；端点平滑插值后留出池双赢", "Harness 结构进化 [3]"],
        ["WAM 在线预检未涨 SR", "预测回合失败 AUROC 0.76 但急碰撞仅 0.26；停顿导致停滞自锁", "信号≠干预原语 [17]"],
        ["E / TFS 采样 ≈ U", "固定演示预算与 MLP 容量下采样重分配收益饱和（合并 p=1.0）", "转向纠错轨迹 [23,24]"],
        ["3B ΔEEF VLM 实时 0%", "推理 390 ms 引发动作保持滞后；紧凑 DSL+伺服抗延迟更优", "RTC/VLASH 补偿 [4,5,7]"],
    ]
    ctx = dict(
        failure_table_rows=failure_table_rows,
        ppt_fail_rows=ppt_fail_rows,
        stack_discussion=(
            "对统一 FaultTolerantStack v2 在冻结 Benchmark v1.0 上的结果需要作机理层面的解读。将 v3 力安全参数直接叠加到锚点集上并未带来收益，反而出现显著负迁移（SR 33.33%，McNemar p<0.001），其根因不是“力阈值本身太严”，而是安全门触发的“逐路点密插值笛卡尔轨迹 + 每路点至少停顿若干控制周期”与紧贴立柱几何布局产生了不良耦合：每次路点重规划独立 IK 解之间的关节跳变引发大幅姿态调整，而路点间停顿使机械臂长时间处于接触状态从而触发持续接触（sustained static contact）惩罚。当我们把轨迹生成改为“起止点平滑关节插值（端点间连续无停顿）”并在与测试种子完全不相交的独立校准种子（900001–900020）上按预设效用 max(SR − 0.5·CR_sev) 重新选取阈值后，StackV2 在留出进化池（910001–910016）上实现了成功率与严重碰撞率的同步改善（SR 85.42% 对 58.33%，p=0.0044；CR_sev 39.58% 对 41.67%）。然而同一组阈值在冻结锚点集上的 CR_sev 仍偏高（72.92%），说明以单一静态持续时间门控兼顾“绝不停顿撞击硬障碍”与“允许短暂擦碰轻障碍”存在构念局限，后续应引入接触法向速度、接触力持续时间导数与目标障碍类别联合判断，并坚持阈值校准与锚点测试严格分离。"
        ),
        conclusion_summary=(
            f"本报告围绕“如何让机器人在家庭场景中以可验证、抗延迟、低碰撞的方式持续自进化”这一总目标，系统完成了 F1/F2 基础能力与 P0 扩展改进两阶段共十余组受控实验。核心结论为：第一，在分层架构下，独立于基础模型的力安全壳与跨臂容错 Harness 能够以极低开销换取显著的安全性、故障恢复能力与跨分布稳定性，其收益在冻结基准留出池上得到配对统计验证。第二，{atomic_line}；该表示层创新消除了十进制逐符号编码的 <DOT> 串位缺陷，配合纯 LoRA 与权重预烘焙保证了训练后落盘重载的一致性，有力支持了“高层语言规划 + 确定性符号/伺服解码”的分层控制路线。第三，紧凑规划加规则/伺服在当前任务规模下显著优于小数据微调的 3B ΔEEF VLM 与 VQ 动作块路线。第四，我们也得到了两条清晰的负面边界：WAM 离线高分歧信号不等于在线干预收益（关键在干预原语与闭环阈值校准），而固定预算下单纯调整场景采样位置分布（无论按临界通过率还是失败类型加权）都不足以突破固定容量学生的性能上限。面向真机 R2S2R 闭环，下一阶段应把自进化重点转向基于失败因果归因的纠错轨迹生成、抗延迟动作块前推执行以及锚点隔离的自进化评测协议。"
        ),
        ppt_concl_lines=[
            "分层紧凑规划 + 独立力安全/跨臂容错 Harness 可在不微调大模型下显著提升安全性与故障恢复",
            atomic_line,
            "WAM 预检无论停顿减速还是切专家/迟滞接管均无显著在线增量；采样位置再分配亦非自进化充分条件",
            "未来主线：原子化动作块 + RTC/VLASH 抗延迟前推 + 失败归因纠错式真机 R2S2R 闭环与隔离评测",
        ],
    )
    ctx["conclusion_summary"] = ctx["conclusion_summary"] + (
        "在 #3 自进化专项实验中也得到了清晰的边界结论：本地 LLM 对失败轨迹做结构化归因可行（30/30 JSON 合规，能区分滑脱与释放错误等细粒度原因），但在底层连续动作模型上用学生失败状态直接做教师动作 MSE 重标注会因标签严重冲突把策略拉崩；自进化的收益点更宜放在高层离散规划序列纠错与外部 Harness 规则进化上。"
    )
    return ctx


def renumber_captions(doc):
    chap = None
    counters = {}
    re_head = re.compile(r"^\s*(\d+)\s+\S")
    re_cap = re.compile(r"^\s*(图|表)\s*\d+[-–—.]\S*\s*(.*)$")
    for p in doc.paragraphs:
        txt = p.text.strip()
        if not txt or not p.runs:
            continue
        m_h = re_head.match(txt)
        if m_h and len(txt) > 4 and txt[0].isdigit() and p.runs[0].font.size and p.runs[0].font.size.pt >= 13:
            chap = int(m_h.group(1))
            continue
        m_c = re_cap.match(txt)
        if m_c and chap is not None:
            kind, rest = m_c.group(1), m_c.group(2)
            sz = p.runs[0].font.size.pt if p.runs[0].font.size else None
            is_fig = kind == "图" and sz is not None and abs(sz - 9.0) < 0.2
            is_tab = kind == "表" and sz is not None and abs(sz - 9.5) < 0.2 and bool(p.runs[0].bold)
            if is_fig or is_tab:
                key = (chap, kind)
                counters[key] = counters.get(key, 0) + 1
                new_txt = f"{kind} {chap}-{counters[key]}  {rest}" if rest else f"{kind} {chap}-{counters[key]}"
                p.runs[0].text = new_txt
                for r in p.runs[1:]:
                    r.text = ""


def add_cover_ppt(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = RGBColor(0x16, 0x24, 0x3D)
    bg.line.fill.background()
    bar = s.shapes.add_shape(1, Inches(0.85), Inches(2.05), Inches(1.5), Inches(0.07))
    bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0x4C, 0xD9, 0xA4)
    bar.line.fill.background()

    def tb(y, h, text, size, color, bold=False):
        box = s.shapes.add_textbox(Inches(0.85), Inches(y), Inches(11.7), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = "Microsoft YaHei"
        return box

    tb(1.15, 0.6, "学术研究报告  |  ACADEMIC RESEARCH REPORT", 16, RGBColor(0x4C, 0xD9, 0xA4), True)
    tb(2.35, 1.8, "面向家庭操作的分层容错机器人系统\n与 Real2Sim2Real 自进化机制研究", 34, RGBColor(0xFF, 0xFF, 0xFF), True)
    tb(4.35, 0.7, "F1/F2 基础能力、P0 扩展改进与 RSI 递归自进化专项实验", 18, RGBColor(0xC9, 0xD6, 0xEA))
    tb(5.55, 1.2, "汇报日期：2027 年 1 月 1 日（含仿真内 RSI 自进化与实时抗延迟专项修订版）\n实验平台：MuJoCo PiPER · Isaac Sim 5.1 (RUABench) · LIBERO-Plus · RoboTwin 2.0 · RTX 5090 集群\n统计规范：固定锚点与校准种子分离 · 配对 McNemar 精确检验 · 干净重载与规则核对分列", 12.5, RGBColor(0x9F, 0xB2, 0xD0))
    return s


def fix_ppt_page_numbers(prs):
    for idx, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if sh.has_text_frame and sh.left is not None and sh.top is not None:
                if sh.left > Inches(12.0) and sh.top > Inches(6.8):
                    sh.text_frame.paragraphs[0].text = str(idx)


def main():
    import subprocess, sys
    here_dir = os.path.dirname(os.path.abspath(__file__))
    for fig_script in ("make_rsi_figs.py", "make_backbone_fig.py", "make_matrix_fig.py", "make_pareto_scatter.py", "make_backbone_rule_fig.py", "make_digpro_fig.py", "make_soup_fig.py", "make_cf_sens_fig.py", "posthoc_bimodal_rule.py", "make_serve_app_figs.py"):
        fpath = os.path.join(here_dir, fig_script)
        if os.path.exists(fpath):
            try:
                subprocess.run([sys.executable, fpath], cwd=here_dir, timeout=180, check=False, capture_output=True)
            except Exception:
                pass
    ctx = build_ctx(M)
    ctx["conclusion_summary"] = ctx["conclusion_summary"] + rsec.build_rsi_conclusion_append() + ssec.build_serve_app_conclusion_append()
    ctx["ppt_concl_lines"] = list(ctx["ppt_concl_lines"])
    if len(ctx["ppt_concl_lines"]) >= 4:
        ctx["ppt_concl_lines"][3] = "未来主线：权重学新语义 + 跨家族共享规则契约稳旧 + 真机标定下观测前推与因果纠错闭环"
        try:
            import json as _json
            _br = _json.load(open(os.path.join(here_dir, "rsi_results", "backbone_rule_transfer.json"), encoding="utf-8"))
            _nds = _br.get("non_degenerate_summary", {})
            if _nds.get("total_l", 1) == 0 and _nds.get("n_cells", 0) >= 10:
                ctx["ppt_concl_lines"].append(f"RSI 闭环：Llama 进化的规则契约跨模型家族零重搜迁移，{_nds['n_cells']} 格累计净胜 {_nds['total_w']} 题且零正确样本回退")
            else:
                ctx["ppt_concl_lines"].append("RSI 闭环：冻结权重 Harness 契约进化隔离考题 Exam A 从 52.3% 升至 99.7%，且跨权重正交迁移")
        except Exception:
            ctx["ppt_concl_lines"].append("RSI 闭环：冻结权重 Harness 契约进化隔离考题 Exam A 从 52.3% 升至 99.7%，且跨权重正交迁移")
    ctx["rsi_discussion"] = rsec.build_rsi_discussion()
    ctx["failure_table_rows"] = list(ctx["failure_table_rows"]) + [
        ["RSI 第 1 轮纯 CPD-DPO 与朴素纠错 SFT", "纯 DPO 训练偏好准确率 97% 但考题 100% 输出 L-L 自交接退化；CorrSFT 新技能 0→69.5% 但旧交接 100→0%", "坐标整数负梯度漂移与相似交接符号干扰；NLL 锚定可修复语法但需结合坐标锚定负样本保护旧技能条件分布 [30,37,38]"],
    ]

    # ---- Word ----
    doc = new_doc()
    fw.add_abstract_and_intro(doc, M)
    fw.add_related_work(doc, M)
    fw.add_methodology(doc, M)
    fw.add_experimental_setup(doc, M)

    h1(doc, "5  实验结果与分析（Results）")
    rich_para(doc, [
        "本章用四条主线把实验讲清楚：5.1 看安全怎么兜底与预检为什么在线不灵；5.2 看规划指令怎么做到又短又准；5.3 看底层控制哪条路线最抗延迟；5.4 看仿真自进化采样与纠错训练哪些有效、哪些帮倒忙；5.5 再汇总场景标定、物理修正、公开基准与包裹编号识别等支撑实验。每节开头都有浅蓝底的“一句话结论”，方便快速通读。所有数字均来自真实仿真与落盘干净重载结果，“纯模型输出”与“加规则核对”严格分列，关键配对比较都给出精确 McNemar 检验 p 值。"
    ])

    h2(doc, "5.1  RQ1：力安全、跨臂容错与执行前预检")
    rw.add_f1ab_word(doc, M)
    p01.add_p01_word(doc, M)
    wo.add_wam_online_word(doc, M)
    wrp.add_wam_replan_word(doc, M)

    ac.add_atomic_word(doc, M)

    h2(doc, "5.3  RQ3：底层控制路线横向选型")
    rw.add_f2a_word(doc, M)

    h2(doc, "5.4  RQ4：自进化场景采样与潜动作边界")
    tfs.add_tfs_word(doc, M)
    rw.add_f2b_word(doc, M)
    csec.add_corr_word(doc, M)

    h2(doc, "5.5  数字孪生标定、物理修正与公开基准验证")
    rw.add_f2c_and_bench_word(doc, M)
    f1db.add_f1d_base_word(doc, M)
    ocr.add_ocr_word(doc, M)

    rsec.add_rsi_word(doc, M)

    ssec.add_serve_app_word(doc, M)

    bk.add_back_word(doc, M, ctx)

    doc.add_page_break()
    h1(doc, "附录 A  复现资产、实验协议明细与可复现说明")
    rich_para(doc, [
        "本报告既有 F1/F2 与 P0 实验资产归档于 GitHub 仓库 tzhazuma/agentic-sim2real-repro 的 results/R2S2R_P0_Academic/ 目录；新增第 5.6 节 RSI 自进化、抗延迟与卸载专项的全部脚本与 JSON 结果归档于同仓库 results/R2S2R_RSI_Academic/ 目录，并在本地工作目录 C:\\Users\\tzh03\\piper_hier_bridge\\ 保留完整工程文件。服务器实验产物位于 149 服务器 /data/tangzh/atomic_dsl_work/、/data/tangzh/f_tfs/、/data/tangzh/f1d_ruabench_v2/ 以及 5090desktop 服务器 /home/fourdvlab/tzh_wam_online/。"
    ])
    bullets(doc, [
        "原子整数坐标紧凑 DSL（P0-2a）：训练脚本 atomic_sft.py（763 步纯 LoRA SFT，lr=4e-5，数值 token 损失权重 2.0，训练 6100 条样本，与测试集 instruction/user 重叠均为 0）；模型工件 ckpt_atomic；干净重载独立评测脚本 atomic_eval_only.py。编码映射为 u = round(10·v_cm) + 500 到 Llama-3.1 词表内单个多位整数 BPE token（偏移 500 覆盖正负厘米坐标），结构符号复用 25 个原符号 token；推理采用文法状态机约束解码（run_cb_atomic）。",
        "统一 FaultTolerantStack v2（P0-1）：冻结 Benchmark v1.0 锚点种子 810001–810016（每组 n=48），阈值校准仅用独立种子 900001–900020，留出进化池种子 910001–910016；对照包含无安全门 R_task_only、固定力门 R_safe_harness、P6 分级力门控、StackV2 不同变体（cart_line 开关、阈值组）以及故障自愈 StackV2_Fault。",
        "WAM 在线预检：32 个测试配对种子 + 16 个独立标定种子；A（无预检）、B（同模型双去噪种子分歧门控）、C1（标定 20% 触发率随机门控）、C2（匹配 B 实测频率的随机门控）、D（uncond vs joint 跨模型分歧门控）与 DIAG（只记录不干预诊断）。",
        "失败定向采样 TFS：2 个训练随机种子 × 3 代迭代；每桶 10 次探针回合估计学生 EMA 通过率与主导失败类型（no_lift、lifted_not_delivered、in_basket_unsettled、oob），教师可行性带 [0.2,0.8]，max/min 桶权重比约束在 [3,12]（第 1 代实测约 7.5），另保留 15% 均匀探索份额；E 与 U 均采集 3×300 次教师尝试预算。",
        "F1-D OCR 扩展（P0-2b）：C-TR-01 任务在 offline、low、medium、realtime 四种官方协议下按种子 42、43、44 复测 ocr_servo 策略（steps=5000），v1 servo 基线在同一 4×3 网格补齐缺失种子；包裹数字标签采用模板相关系数阈值 0.55 与传送带世界坐标范围双重门控。",
        "干净重载可复现说明：原子整数 DSL 全部报告指标均出自独立评测进程从磁盘加载保存的 LoRA 权重与预烘焙符号增量的基座模型，无运行时 hook 参与，模型纯输出语义正确率（100%/100%）与内存态一致且可重复。",
    ])

    renumber_captions(doc)
    # validate all body table/figure cross-references point to an existing caption number
    cap_nums = set()
    for p in doc.paragraphs:
        t = p.text.strip()
        m = re.match(r"^(图|表)\s*\d+-\d+\s", t)
        if m and p.runs:
            sz = p.runs[0].font.size.pt if p.runs[0].font.size else 0
            if abs(sz - 9.0) < 0.2 or abs(sz - 9.5) < 0.2:
                cap_nums.add(t.split()[0] + " " + t.split()[1])
    for p in doc.paragraphs:
        t = p.text.strip()
        if re.match(r"^(图|表)\s*\d+-\d+", t):
            continue
        for m in re.finditer(r"(表|图)\s*(\d+-\d+)", t):
            lbl = f"{m.group(1)} {m.group(2)}"
            if int(m.group(2).split("-")[0]) != 0:
                assert lbl in cap_nums, f"Dangling cross-reference {lbl} in: {t[:90]}"
    doc.save(OUT_DOCX)
    print("SAVED DOCX:", OUT_DOCX)

    # ---- PPT ----
    prs = new_prs()
    add_cover_ppt(prs)
    pg = fp.build_front_ppt(prs, M, 2)

    pg = rp.slide_f1a(prs, M, pg)
    pg = rp.slide_f1b(prs, M, pg)
    pg = p01.add_p01_ppt(prs, M, pg)
    pg = wo.add_wam_online_ppt(prs, M, pg)
    pg = wrp.add_wam_replan_ppt(prs, M, pg)

    pg = ac.add_atomic_ppt(prs, M, pg)

    pg = rp.slide_f2a_res(prs, M, pg)
    pg = rp.slide_f2a_disc(prs, M, pg)

    pg = tfs.add_tfs_ppt(prs, M, pg)
    pg = rp.slide_f2b(prs, M, pg)
    pg = csec.add_corr_ppt(prs, M, pg)

    pg = rp.slide_f2ca(prs, M, pg)
    pg = rp.slide_f2cb(prs, M, pg)
    pg = rp.slide_f2d(prs, M, pg)
    pg = f1db.add_f1d_base_ppt(prs, M, pg)
    pg = ocr.add_ocr_ppt(prs, M, pg)

    pg = rsec.add_rsi_ppt(prs, M, pg)

    pg = ssec.add_serve_app_ppt(prs, M, pg)

    pg = bk.add_back_ppt(prs, M, pg, ctx)
    fix_ppt_page_numbers(prs)
    prs.save(OUT_PPTX)
    print("SAVED PPTX:", OUT_PPTX, "slides=", len(prs.slides))


if __name__ == "__main__":
    main()
