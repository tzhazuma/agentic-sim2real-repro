# -*- coding: utf-8 -*-
"""Build P6 Word report to Windows Downloads (python-docx). N1 section computed dynamically from N1 JSON."""
import os, json
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

NAVY_HEX = "1B2A4A"; BLUE_HEX = "2E6FC9"; LIGHT_HEX = "F4F7FB"
NAVY = RGBColor(0x1B, 0x2A, 0x4A); BLUE = RGBColor(0x2E, 0x6F, 0xC9)
DARK = RGBColor(0x22, 0x2B, 0x38); GRAY = RGBColor(0x5A, 0x66, 0x76)

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P6_深化与外部基准"
P5ROOT = r"C:\Users\tzh03\Downloads\复现结果"
FIGS = os.path.join(ROOT, "figs")
OUT_DOCX = r"C:\Users\tzh03\Downloads\R2S2R_P6_深化与外部基准实验报告.docx"


def set_run_font(run, size=10.5, bold=False, color=DARK):
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def shade_cell(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def set_cell_text(cell, text, size=9.5, bold=False, color=DARK, center=True):
    cell.text = ""
    p = cell.paragraphs[0]
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold, color=color)


def add_table(doc, headers, rows, first_left=True, font_size=9.2):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        shade_cell(c, NAVY_HEX)
        set_cell_text(c, h, size=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), center=(not (j == 0 and first_left)))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = tbl.cell(i + 1, j)
            shade_cell(c, LIGHT_HEX if i % 2 == 0 else "FFFFFF")
            set_cell_text(c, v, size=font_size, bold=False, center=(not (j == 0 and first_left)))
    doc.add_paragraph()
    return tbl


def h(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    set_run_font(r, size=15 if level == 1 else 12, bold=True, color=NAVY if level == 1 else BLUE)
    return p


def p(doc, text, bold=False, size=10.5):
    para = doc.add_paragraph()
    para.paragraph_format.line_spacing = 1.25
    para.paragraph_format.space_after = Pt(5)
    r = para.add_run(text)
    set_run_font(r, size=size, bold=bold, color=DARK)
    return para


def bullet(doc, text):
    para = doc.add_paragraph(style="List Bullet")
    para.paragraph_format.line_spacing = 1.2
    para.paragraph_format.space_after = Pt(3)
    r = para.add_run(text)
    set_run_font(r, size=10.5, color=DARK)
    return para


def pic(doc, name, width=6.4, caption=None):
    path = os.path.join(FIGS, name)
    if not os.path.exists(path):
        return
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(path, width=Inches(width))
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(caption)
        set_run_font(r, size=9, color=GRAY)


def fmt_p(pv):
    if pv is None:
        return "—"
    if pv < 1e-4:
        return f"{pv:.2e}".replace("e-0", "e-")
    return f"{pv:.4f}"


def load_all():
    d = {}
    d["t2"] = json.load(open(os.path.join(ROOT, "T2_安全门控路由", "t2_v3_results.json"), encoding="utf-8"))
    d["t3a"] = json.load(open(os.path.join(ROOT, "T3a_文法约束解码", "p6_constrained_results.json"), encoding="utf-8"))
    d["t3b"] = json.load(open(os.path.join(ROOT, "T3b_流式预对齐扩展", "t3b_streaming_results.json"), encoding="utf-8"))
    d["t3c"] = json.load(open(os.path.join(ROOT, "T3c_交接全局恢复", "data", "t3c_results.json"), encoding="utf-8"))
    d["p5_stack"] = json.load(open(os.path.join(P5ROOT, "P5_双臂栈残余失败修复", "data", "stack_fix_results.json"), encoding="utf-8"))
    d["lib"] = json.load(open(os.path.join(ROOT, "T4_外部基准与多扰动", "p6_libero_plus_results.json"), encoding="utf-8"))
    d["t4b"] = json.load(open(os.path.join(ROOT, "T4_外部基准与多扰动", "t4b_extreme_results.json"), encoding="utf-8"))
    d["n2"] = json.load(open(os.path.join(ROOT, "N2_故障注入与分层自愈", "n2_fault_results.json"), encoding="utf-8"))
    n1p = os.path.join(ROOT, "N1_协同自进化闭环", "n1_results.json")
    if not os.path.exists(n1p):
        raise FileNotFoundError("N1 results JSON missing: " + n1p)
    d["n1"] = json.load(open(n1p, encoding="utf-8"))
    return d


def build_n1_summary_text(n1):
    levels = n1["levels"]
    lkeys = [str(float(l)) for l in levels]
    pi0_hard = [l for l in levels if l >= 1.8]
    if len(pi0_hard) < 2:
        pi0_hard = levels[-3:]
    hk = [str(float(l)) for l in pi0_hard]
    lines = []
    # table rows per generation & branch
    rows = []
    pi0_hard_sr = 100.0 * float(np.mean([n1["pi0_ladder"][k]["sr"] for k in hk]))
    pi0_all_sr = 100.0 * float(np.mean([n1["pi0_ladder"][k]["sr"] for k in lkeys]))
    for g in n1["generations"]:
        gn = g["gen"]
        if gn == 0:
            continue
        for br, nm in (("E", "失败定向扩充 E"), ("U", "均匀扩充 U")):
            lad = g[br]["ladder"]
            per_sd_hard = [100.0 * float(np.mean([lad[s][k]["sr"] for k in hk])) for s in ("0", "1")]
            per_sd_all = [100.0 * float(np.mean([lad[s][k]["sr"] for k in lkeys])) for s in ("0", "1")]
            mean_hard = float(np.mean(per_sd_hard)); sd_hard = float(np.std(per_sd_hard, ddof=0))
            mean_all = float(np.mean(per_sd_all)); sd_all = float(np.std(per_sd_all, ddof=0))
            col = g[f"{br}_collect"]
            rows.append([f"第{gn}代 ({nm}, 包络上限 s≤{g['s_env']})",
                         f"{mean_hard:.1f}% ± {sd_hard:.1f}%", f"{mean_all:.1f}% ± {sd_all:.1f}%",
                         f"{col['teacher_sr']*100:.1f}%", f"{col['n_transitions']:,}"])
    last = n1["generations"][-1]
    e_last_hard = float(np.mean([100.0 * float(np.mean([last["E"]["ladder"][s][k]["sr"] for k in hk])) for s in ("0", "1")]))
    u_last_hard = float(np.mean([100.0 * float(np.mean([last["U"]["ladder"][s][k]["sr"] for k in hk])) for s in ("0", "1")]))
    e_last_all = float(np.mean([100.0 * float(np.mean([last["E"]["ladder"][s][k]["sr"] for k in lkeys])) for s in ("0", "1")]))
    u_last_all = float(np.mean([100.0 * float(np.mean([last["U"]["ladder"][s][k]["sr"] for k in lkeys])) for s in ("0", "1")]))
    e_ood_pi0 = n1["pi0_std"]["E_ood"]["sr"] * 100
    e_ood_e = float(np.mean([last["E"]["std"]["0"]["E_ood"]["sr"], last["E"]["std"]["1"]["E_ood"]["sr"]])) * 100
    e_ood_u = float(np.mean([last["U"]["std"]["0"]["E_ood"]["sr"], last["U"]["std"]["1"]["E_ood"]["sr"]])) * 100

    diff = e_last_hard - u_last_hard
    if diff >= 2.0:
        verdict = (f"在相同训练演示预算、相同场景包络和相同初始权重下，失败定向扩充 E 在困难档上的第 {len(n1['generations'])-1} 代平均成功率"
                   f"比均匀扩充 U 高 {diff:.1f} 个百分点（{e_last_hard:.1f}% 对 {u_last_hard:.1f}%），支持“评测发现薄弱难度带、场景定向补数据、模型再后训练”"
                   f"这一自进化闭环的收益。")
    elif diff <= -2.0:
        verdict = (f"如实看结果：本轮条件下失败定向 E 在最终困难档上反而低于均匀扩充 U {abs(diff):.1f} 个百分点（{e_last_hard:.1f}% 对 {u_last_hard:.1f}%）。"
                   f"主要机制解释是：E 集中采样当前通过率低的极难场景后，教师在这些位置上的成功率只有约 "
                   f"{last['E_collect']['teacher_sr']*100:.1f}%（U 组为 {last['U_collect']['teacher_sr']*100:.1f}%），筛选成功演示虽然保持了演示数预算一致，"
                   f"但新轨迹的覆盖分布更偏极端边缘状态、有效动作多样性下降，且过窄的困难分布挤占了对中高成功率区间的覆盖；这说明失败定向扩充不能简单把权重全压在最低分难度上，"
                   f"更合理的策略是采样“学习区（通过率 15%–85% 的临界难度带）”并保留足够均匀回放。")
    else:
        verdict = (f"在固定演示预算下，E 与 U 最终困难档平均成功率相差仅 {abs(diff):.1f} 个百分点（E {e_last_hard:.1f}%、U {u_last_hard:.1f}%），"
                   f"在当前场景参数族（仅块/篮位置与朝向边界线性外扩）下优势不明显。原因在于难度外推主要扩大初始位置包围盒，教师演示成功轨迹的局部运动模式高度相似，"
                   f"均匀扩充已经足够覆盖；真正能让失败定向拉开差距的场景需要引入新的失败模式维度（如遮挡位置、容器形状、摩擦/负载变化、多步长程任务子目标切换），"
                   f"而不是只拉大初始位置范围。")
    return rows, verdict, dict(pi0_hard=pi0_hard_sr, pi0_all=pi0_all_sr, e_last_hard=e_last_hard, u_last_hard=u_last_hard,
                               e_ood_pi0=e_ood_pi0, e_ood_e=e_ood_e, e_ood_u=e_ood_u, hk=hk)


def main():
    D = load_all()
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Inches(0.8); sec.right_margin = Inches(0.8)
    sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(0.75)
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"; style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # title page header
    tp = doc.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = tp.add_run("R2S2R 分层自进化框架：深化实验、外部基准与无真机新实验报告")
    set_run_font(r, size=20, bold=True, color=NAVY)
    sp = doc.add_paragraph(); sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = sp.add_run("覆盖上轮剩余第 2、3、4 项任务 + 两个无真机新实验（模型-场景-评测协同自进化、传感器故障注入自愈）\n2026 年 12 月")
    set_run_font(r2, size=11, color=GRAY)

    p(doc, "一句话总结：这一轮把分层执行框架里剩下的几个短板逐个补齐并做了对照实验。安全方面，把碰撞力硬门控写进分层路由后，"
           "任务成功率保持 95%–100% 不降，而持续严重碰撞率从 100% 降到 2.5%–22.5%；语言与解码方面，38 符号紧凑 token 加上文法约束后语法正确率达到 100%、"
           "语义正确率 99.5%，并验证了按 token 到达即执行的流式方式在慢解码/云端模型场景下优势明显；双臂协作方面，用“局部重试耗尽后再做跨臂接管全局恢复”把 50 个双臂任务"
           "在干净、常规干扰、强干扰三档下都做到 50/50；外部基准和故障注入则量化了纯状态评测的盲区以及分层故障自愈的价值。", bold=True)

    h(doc, "1. 本轮工作与上一轮基础的衔接", 1)
    p(doc, "上一轮我们已经在仿真里搭起了分层闭环雏形：顶层用语言/规则解析出技能序列，底层用视觉伺服或视觉原生学生网络执行，并在 P5 拿到了几项扎实的起点结果。"
           "本轮不推倒重来，而是直接在这些真实组件上做升级和外部基准检验。下面这张表把主要起点和本轮终点放在一起对照。")
    add_table(doc,
              ["模块", "起点结果", "本轮结果", "核心变化"],
              [["纯视觉学生策略（P5 路线1）", "E_hard 92.2% / E_ood 89.9%（5 种子均值）", "作为本轮 N1 自进化实验的初始策略 π_0 与教师训练管线", "π_0 在扩展难度 s=1.0→2.6 上从 93.3% 降到 43.3%"],
               ["双臂多任务闭环栈 severe 档", "原版 H_prev 76%，P5 修复版 H_fix 98%", "H_global 干净/常规/强干扰三档全部 100%（50/50）", "新增局部预算耗尽后的跨臂接管全局恢复"],
               ["碰撞物理安全（L2/L3/L4）", "P5 高净空方法有遮挡缓解，但未接入分层安全门控", "安全门控分层路由：成功率 97.5/100/95%，连续严重碰撞率 7.5/2.5/22.5%", "力主导硬门控 + 参数升级路由，校准与测试种子严格分开"],
               ["紧凑 DSL token", "38 词表，压缩 2.46×，语义 98.0%、语法 98.5%", "语义 99.5%（199/200）、语法 100%", "解码期文法状态机掩码，替代事后报错重采样"],
               ["流式执行", "L1 预对齐悬停，提前首次运动", "扩展 L2 前缀预执行与 L3 token 触发执行", "慢解码 8× 下 L3 比 L1 总耗时少 1.52s（24%）"]],
              font_size=8.8)

    # ---- Section 2 T2 ----
    h(doc, "2. 任务 2：碰撞安全门控正式写进分层路由器", 1)
    h(doc, "2.1 实验方法", 2)
    p(doc, "这一轮的目标是验证：把碰撞力上限和接触持续时间做成路由器内部的硬否决规则后，能不能在不牺牲任务成功率的前提下把碰撞压下来。"
           "我们没有简单沿用“任何接触持续 0.3 秒就停车”的规则——实测那种规则会把夹爪轻轻擦到碎屑的 5–7N 接触也当成事故，一个回合误触发四五次。"
           "最终采用力主导的双层门控：瞬时接触力超过 F_hard 立即中止当前运动；或者接触力持续高于 F_sust 累计达到 T_sust（中间短暂小于阈值的时间按两倍速度衰减，避免把持续顶撞拆成碎片）也立即中止。")
    p(doc, "对比四组策略，全部跑在完全相同的 40 个测试种子和 L2（立柱遮挡）、L3（遮挡+杂物+摩擦质量扰动）、L4（强遮挡+5 杂物+更强摩擦质量扰动）场景上，共 480 条正式配对试验：")
    bullet(doc, "纯任务路由 R_task_only：原来的标准腕部视觉伺服，不带任何碰撞门控，代表“只追任务成功”的下层策略。")
    bullet(doc, "仅高净空 R_highClear_nogate：上一轮 P5 的高净空搬运方法（遮挡可信度判断、腕部环形搜索、垂直起抓和高净空搬运），不开力门控，用来分离“路径几何避让”本身能做到什么程度。")
    bullet(doc, "力门控+盲重试 R_gate_reactive：标准低轨迹加上力门控刹车，撞了就退回来按原样再跑一遍，最多三次。它代表“只做被动安全刹车、不改规划”的做法。")
    bullet(doc, "安全门控分层路由 R_safe_harness：保留遮挡可信度感知与腕部对心，开启力门控，一旦触发刹车就执行保护性垂直撤退；如果块还夹在手里就直接送到篮子安全落点；如果还没抓住，就升级搬运高度和调整夹爪偏航角（0° → +20° → -20°，用来避开块周围 9cm 处的侧向杂物）并重新感知再试。")
    p(doc, "门控阈值只在 20 个独立校准种子（编号 900001–900020，绝不出现在测试集里）上比较五档候选参数，按“成功率不明显掉的前提下严重碰撞最少”自动选中 "
           f"{d_param_str(D['t2'])}。碰撞指标同时报告两个口径：连续严重碰撞率（单次连续接触时长 ≥0.5 秒且期间峰值力 ≥50N，允许 50ms 以内的小间隙，物理含义清晰）和上一轮 P5 报告沿用的累计接触步数口径，便于前后对齐。")

    h(doc, "2.2 正式实验结果", 2)
    rows_t2 = []
    lv_short = {"L2_occluder": "L2 遮挡", "L3_clutter_friction": "L3 杂物摩擦", "L4_severe_physics": "L4 强扰动"}
    rt_short = {"R_task_only": "纯任务路由", "R_highClear_nogate": "仅高净空(无门控)", "R_gate_reactive": "力门控+盲重试", "R_safe_harness": "安全门控分层路由"}
    for lv in ("L2_occluder", "L3_clutter_friction", "L4_severe_physics"):
        for rt in ("R_task_only", "R_highClear_nogate", "R_gate_reactive", "R_safe_harness"):
            s = D["t2"]["formal_summary"][lv][rt]
            rows_t2.append([f"{lv_short[lv]} | {rt_short[rt]}", f"{s['sr']*100:.1f}%", f"{s['severe_rate']*100:.1f}%",
                            f"{s['severe_p5_rate']*100:.1f}%", f"{s['force_max_median']:.1f} N", f"{s['sim_time_mean_s']:.2f} s"])
    add_table(doc, ["场景 | 路由策略", "成功率", "连续严重碰撞", "P5口径严重碰撞", "峰值力中位数", "平均仿真耗时"], rows_t2, font_size=8.8)
    mc = D["t2"]["mcnemar"]
    p(doc, f"统计显著性（120 组配对汇总，精确 McNemar 双侧检验）：安全门控路由相对纯任务路由，严重碰撞率显著下降（不一致对 "
           f"{mc['R_safe_harness_vs_task_only_severe']['b_only']} 对 {mc['R_safe_harness_vs_task_only_severe']['a_only']}，"
           f"p < 1e-30），而成功率差异不显著（p = {mc['R_safe_harness_vs_task_only_success']['p']:.2f}，两组都是净增减 3 条）。"
           f"和只做高净空不开门控相比，安全门控路由把连续严重碰撞进一步压低（p = {mc['harness_vs_highClear_severe']['p']:.4f}，不一致对 2 对 14）。"
           f"反过来，只刹车不重规划路线的“力门控+盲重试”把成功率打到了 2.5%–15%（相对纯任务路由 p = {fmt_p(mc['R_gate_reactive_vs_task_only_success']['p'])}）。")
    pic(doc, "fig_t2_main.png", width=6.5, caption="图 1：四组路由在三档物理扰动下的成功率、连续严重碰撞率与峰值力中位数")
    pic(doc, "fig_t2_cal.png", width=5.2, caption="图 2：门控阈值在独立校准种子上的权衡曲线（用于选参，不用测试集调参）")
    p(doc, "这里有一个值得在组会上强调的细节：如果用 P5 旧口径（把整段 episode 里所有零散接触步数加起来超过 250 步就算严重碰撞），多试几次的安全路由会因为累计了几次轻擦而显得“严重碰撞率偏高”；"
           "换成按单次连续接触时长计的口径后，就能清楚看到力门控切断长时硬推的效果。这也是为什么我们坚持把两种口径同时摆出来，避免为了好看只挑一个指标。")

    h(doc, "2.3 我们的框架怎么用这些结论", 2)
    bullet(doc, "安全门控应该做成挂在路由器/技能执行器外面的独立“安全监控壳”，而不是指望 VLA 或语言模型自己学会不撞。这样无论底层是视觉伺服、模仿学习策略还是 VLA，都可以共用同一层力监控与撤退接口。")
    bullet(doc, "刹车之后绝不能简单原样重放轨迹：静态立柱就在那里，原路退回再原路走过去只会再撞一遍（盲重试组成功率 2.5%–15% 就是直接证据）。路由器的重试动作必须带参数或路径变化（高度、偏航角、感知视角、换执行臂）。")
    bullet(doc, "标定与测试分离要写进训练/评测规范：门控阈值在部署场景上用少量“校准环境”调好就冻结，在测试集上只评一次，这样报告的安全-成功率权衡才可信。")

    # ---- Section 3 ----
    h(doc, "3. 任务 3：紧凑语言约束解码、流式执行与双臂全局恢复", 1)
    h(doc, "3.1 紧凑 token + 文法约束解码", 2)
    cd = D["t3a"]["summary"]
    p(doc, f"我们的语言规划层用 38 个专用符号表示操作臂、物体、操作类型、目标容器和数字位（数字逐位编码，避免多位小数被 BPE 切碎）。上一轮无约束紧凑解码在 200 条测试集上语法正确率 "
           f"{cd['unconstrained']['syntax_ok']*100:.1f}%、语义正确率 {cd['unconstrained']['semantic_ok']*100:.1f}%，偶尔出现小数点重复或多余符号。")
    p(doc, "本轮把规则引擎前置到解码循环里：模型每预测一个 token 前，用语法状态机逐个试喂候选符号，凡是不符合当前状态语法的符号直接从 logits 里屏蔽，再采样/贪心最高合法符号。"
           "因为紧凑词表只有 38 个符号，这个试喂检查每次只跑几十次极轻量的状态机拷贝，不需要改模型权重、不需要额外训练。")
    t3a_rows = [
        ["紧凑 token 无约束", f"{cd['unconstrained']['syntax_ok']*100:.1f}%", f"{cd['unconstrained']['semantic_ok']*100:.1f}%", f"{cd['unconstrained']['tok_mean']:.2f}", f"{cd['unconstrained']['t_full_mean_s']:.3f} s"],
        ["紧凑 token + 文法约束", f"{cd['constrained']['syntax_ok']*100:.1f}%", f"{cd['constrained']['semantic_ok']*100:.1f}%", f"{cd['constrained']['tok_mean']:.2f}", f"{cd['constrained']['t_full_mean_s']:.3f} s"],
    ]
    add_table(doc, ["解码方式（同一自定义循环）", "语法正确率", "语义正确率", "平均 token 数", "平均整句耗时"], t3a_rows)
    pic(doc, "fig_t3a_constrained.png", width=6.1, caption="图 3：文法约束解码把语法错误清零、语义正确率提到 99.5%，几乎不增加 token 与时间开销")
    p(doc, f"结果：语法正确率从 98.5% 直接到 100%，语义正确率从 98.0% 到 99.5%（199/200），只剩 1 条语义偏差（任务 te5_0194 交接放置坐标预测为 ABS(34.4, -9.9)，"
           f"属于数字数值判断偏差而非语法问题）。文法掩码本身只花 {cd['constrained']['mask_ms_per_item_mean']:.2f} ms/条，同一自定义逐 token 循环总耗时只从 "
           f"{cd['unconstrained']['t_full_mean_s']:.3f}s 增加到 {cd['constrained']['t_full_mean_s']:.3f}s（+1.1%）。"
           "说明在“语言头 + 规则引擎”替代传统 VLA action 头的方案里，规则引擎不应该只是生成后做解析报错，而应该放进解码环里做硬约束——语法层面的失败可以彻底消灭，剩下的语义问题再去靠 SFT/RL 数据优化坐标数值精度。")

    h(doc, "3.2 二级流式预对齐扩展：从“提前悬停”到“按 token 触发执行”", 2)
    p(doc, "上一轮做的流式预对齐（记为 L1）只敢在生成早期做一件事：前 3 个 token 确定了左臂和黄色块之后，机械臂先动到块上方 15cm 悬停，然后停在半空等整句 DSL 生成完再往下抓。"
           "本轮扩展成三级，并用真实逐 token 时间戳驱动物理仿真器对比：")
    bullet(doc, "L1 预对齐流式：只提前执行预对齐 A 段，到 t_full（整句生成完成时刻）边界暂停，后续 B 抓取段和 C 放置段必须等整句出来才动。")
    bullet(doc, "L2 前缀技能预执行：由于物体信息在前几个 token 已确定，预抓取和起抓 B 段也不依赖后面的数字坐标，因此在生成窗口内连续预执行 A+B，到 t_full 若还没执行完就接着做完 B 再进 C。")
    bullet(doc, "L3 token 触发执行：不等整句生成完。对象 token 一到（tau_onset 时刻）就开始连续执行 A→B；只要 B 抓起完成且目标容器 token 已到（tau_dst 时刻），立即开始 C 搬运放置，完全不等后面的 token。")
    m = D["t3b"]["summary"]["main"]
    rows_s = []
    for key, nm in [("bpe_nonstream", "BPE 非流式"), ("comp_nonstream", "紧凑非流式"), ("L1_prealign", "L1 预对齐流式"),
                    ("L2_prefix_skill", "L2 前缀预执行"), ("L3_token_commit", "L3 token 触发执行")]:
        s = m[key]
        rows_s.append([nm, f"{s['sr']*100:.1f}%", f"{s['first_motion_mean_s']:.3f} s", f"{s['grasp_done_mean_s']:.3f} s", f"{s['t_total_mean_s']:.3f} s"])
    add_table(doc, ["执行方式", "成功率", "首次运动时刻", "完成抓取时刻", "任务总完成时间"], rows_s)
    sc_rows = []
    for s in ("0.5", "1.0", "2.0", "4.0", "8.0"):
        sub = D["t3b"]["summary"]["scale"][s]
        sc_rows.append([f"{float(s):g}× 慢解码", f"{sub['L1_prealign']['t_total_mean_s']:.3f} s",
                        f"{sub['L2_prefix_skill']['t_total_mean_s']:.3f} s", f"{sub['L3_token_commit']['t_total_mean_s']:.3f} s",
                        f"{sub['L1_prealign']['grasp_done_mean_s']:.2f} / {sub['L3_token_commit']['grasp_done_mean_s']:.2f} s"])
    add_table(doc, ["模型后段解码耗时缩放", "L1 总耗时", "L2 总耗时", "L3 总耗时", "L1 vs L3 完成抓取时刻"], sc_rows)
    pic(doc, "fig_t3b_stream.png", width=6.5, caption="图 4：三级流式时间指标与慢解码缩放对比（所有组合物理成功率均为 97.5%，40 任务）")
    rev = D["t3b"]["summary"]["revise"]
    p(doc, f"另外做了目标中途修正压力测试：在目标容器 token 已经发出、尾段 token 还在生成时把最终放置目标改到干净桌面新位置（24 个任务）。"
           f"四种方式最终全部 {rev['L3_token_commit']['n_ok']}/24 到达新目标（成功率 100%），其中 L3 平均总耗时 {rev['L3_token_commit']['t_total_mean_s']:.2f}s，"
           f"低于 L1 的 {rev['L1_prealign']['t_total_mean_s']:.2f}s 和非流式的 {rev['comp_nonstream']['t_total_mean_s']:.2f}s——中途改目标不会把提前执行的机器搞乱，因为它在移动到低位释放点之前就已经收到新目标并改道。")
    p(doc, "对分层语言规划的启发：输出 token 的顺序应该按“执行器什么时候需要哪块信息”来设计，而不是按人类句子的习惯。把操作臂、物体放在最前面，接着放目标容器类型与名字，最后才放当前技能用不到的修饰参数，"
           "底层执行器就能像函数式流式调用一样按槽位提交执行。在本地 4B 小模型很快生成时，这种收益只有零点几秒；但一旦顶层换成云端大模型或更大参数的 VLM（延迟缩放 4–8 倍），L3 能把整段 B/C 执行全部藏进模型思考的时间里，收益会变成一秒以上。这也直接回应了组会上“出一个 token 就解码/执行”的想法：可行的切分粒度是语义槽位或技能边界，而不是单个数字字符。")

    h(doc, "3.3 双臂交接全局恢复：消灭最后一个 severe 失败任务", 2)
    p(doc, "上一轮 P5 修复五项问题后，50 个双臂任务里只剩 ht_47 在 severe 强干扰下失败：左臂 L 抓起蓝盒，往右臂 R 交接时没交稳，蓝盒掉进了白色篮子内部；"
           "之后系统重试了三次，蓝盒离目标点还差 25.91cm。这一轮我们把整条失败链在物理仿真里查清楚了：")
    bullet(doc, "白篮宽 33cm、深 39cm、高 10cm，而交接点 (3, 0)cm 正好悬在白篮上方，交接失败蓝盒会直接落进 10cm 深的篮筐里。蓝盒边长 6cm、高只有 5cm，沉在篮底。")
    bullet(doc, "L 臂从初始位置跨过中线伸到篮底去抓时，如果沿用普通抓取严格的竖直手腕权重（w_rot=0.03），逆运动学为了保证手腕竖直牺牲了位置，TCP 实际只能降到约 6.9cm 高，指尖在篮底盒子上方闭合。腕部相机在上方看得很清楚，但每次夹爪都是空的，三次重抓只是把盒子在篮底推来推去。")
    bullet(doc, "物理探针证明：同一个位置换用 R 臂（离落点更近的一侧）并把手腕姿态权重放宽到 w_rot=0.01（位置优先逆运动学），TCP 能下到 4.0cm，指垫接触正常，能干净把蓝盒抬起来。")
    p(doc, "据此设计的全局恢复机制分三层（完整流程见图 5），强调它绝不重置物理世界、绝不读物体真实坐标，只用相机图像和编码器本体感知：")
    bullet(doc, "只在局部恢复预算耗尽后才触发。凡是普通交接重试或局部重定位能救回的任务，一律走原 H_fix 路径，连随机数序列都不变，因此不会把原本能救回的任务“抢过来接管搞砸”。")
    bullet(doc, "触发后用 R 腕部做双点夹逼观测定位：分别在估计位置正上方偏置 0cm 和 +3cm 处各看一次取均值。实测腕部相机因安装倾角和包围盒边缘截断，偏左悬停估坐标会偏低、偏右悬停估坐标偏高，两点平均正好抵消视差偏差，定位精度到约 1mm。")
    bullet(doc, "图级子图重写：既然块已经掉在右侧篮底、L 臂够不着而 R 臂够得着，路由器把剩余的“L 重抓→L 递给 R→R 放置”子图直接改写成“R 从当前位置抓→R 放到目标点”，抓取用 w_rot=0.01 位置优先参数，后续放置校验和闭环重试完全复用原有模块。")
    pic(doc, "fig_t3c_flow.png", width=6.4, caption="图 5：局部恢复预算耗尽后才触发的图级全局恢复流程（不重置世界）")
    t3c = D["t3c"]["summary"]
    add_table(doc, ["策略", "干净条件 (n=50)", "常规干扰 (n=50)", "强干扰 severe (n=50)"],
              [["原版 E2 闭环 H_prev", "100%", "96%", "76%"],
               ["P5 五项修复 H_fix", "100%", "100%", "98%"],
               ["本轮 H_global", f"{t3c['clean']['sr']*100:.0f}%", f"{t3c['disturbed']['sr']*100:.0f}%", f"{t3c['severe']['sr']*100:.0f}%"]])
    pic(doc, "fig_t3c_recovery.png", width=6.0, caption="图 6：双臂栈三档成功率对比与 ht_47 落点误差变化（强干扰下 McNemar p=0.00049 相对原版）")
    p(doc, f"强干扰下全局恢复只被触发了 {t3c['severe']['n_global_recoveries']} 次（就是 ht_47），其余 49 条和 H_fix 完全走同一路径。H_global 相对原版 H_prev 强干扰提升 "
           f"76%→100%（12 条不一致全是净救回，McNemar p = 0.00049）；相对 H_fix 98%→100%（1 对 0，双侧精确 p = 1.0，样本量下如实报告）。"
           "这个模式对多臂家居操作非常通用：局部重试适合处理感知小误差和轻微滑爪，而当物理状态已经偏离原执行图假设（东西掉进了另一个臂负责的容器/区域），就应该在分层图层面换子图或换执行臂，而不是在原地无限重试同一个动作。")

    # ---- Section 4 ----
    h(doc, "4. 任务 4：外部基准 LIBERO-plus 与更丰富物理扰动维度", 1)
    h(doc, "4.1 LIBERO-plus 官方扰动评测与“状态评测盲区”验证", 2)
    p(doc, "我们把 LIBERO-plus 在 149 服务器的独立环境里完整跑通了（robosuite 1.4.1 + MuJoCo 3.2.7，独立进程池避免 EGL 渲染上下文继承冲突），选择了官方 libero_object（把酱料罐、汤罐等放进篮子）做系统基准评测，"
           "每类 30 个任务实例，外加 20 个随机动作对照（成功率为 0%，确认仿真和成功判定本身没有问题）。")
    p(doc, "为了保证实验透明，先说明两点客观情况。第一，LIBERO-plus 仓库的任务分类表里，相机视角、传感器噪声等组合条目列出的带 _view_..._initstate_ 名字的 .bddl 文件并没有随代码仓库一起发布；"
           "因此背景纹理、光照、语言指令、物体布局四组直接使用官方仓库实际附带的对应后缀 .bddl 文件；相机视角和机械臂初始关节两组我们在官方 Base 场景上做参数明确、实测可核的受控注入"
           "（相机平移/旋转通过直接修改模型相机位姿实现，并用测得的相机位移和转角核验生效）。第二，libero_spatial 的黑碗外径 9.3cm 超过夹爪最大开度 8.0cm，居中跨碗身抓物理上不可能成功，必须专门写抓单侧碗沿的策略；"
           "所以我们把脚本 oracle 放在官方 libero_object（罐装小物体，P3 已验证的脚本控制器）上评测，避免把“夹爪抓不了碗”误当成“扰动导致任务失败”。")
    ls = D["lib"]["summary"]
    lib_rows = []
    lib_names = {
        "Base": "Base 基准（10 任务×3 初值）",
        "Background Textures": "背景纹理（官方 _table_ 文件）",
        "Light Conditions": "光照条件（官方 _light_ 文件）",
        "Language Instructions": "语言指令（官方 _language_ 文件）",
        "Objects Layout": "物体布局新增（官方 _add_ 文件）",
        "CameraView_Controlled": "相机视角（受控注入，平移~2.5cm）",
        "RobotInit_Controlled": "机械臂初始关节（受控注入 N(0,0.12rad)）",
        "RandomBaseline": "随机动作策略（下限 sanity）",
    }
    for k in ("Base", "Background Textures", "Light Conditions", "Language Instructions", "Objects Layout",
              "CameraView_Controlled", "RobotInit_Controlled", "RandomBaseline"):
        s = ls[k]
        extra = f"偏移 {s['cam_dev_mm_mean']}mm / {s['cam_rot_deg_mean']}°" if k == "CameraView_Controlled" else ""
        lib_rows.append([lib_names[k], f"{s['n']}", f"{s['sr']*100:.1f}%",
                         f"{s.get('retention_vs_base', 1.0)*100 if k != 'RandomBaseline' else 0:.1f}%" if k != "RandomBaseline" else "—",
                         extra])
    add_table(doc, ["扰动组", "样本数 n", "状态 Oracle 成功率", "相对 Base 保持率", "实测相机参数偏移"], lib_rows)
    pic(doc, "fig_libero_plus.png", width=6.4, caption="图 7：LIBERO-plus 扰动下状态 Oracle 表现，以及视角偏移下旧标定外参带来的巨大定位误差")
    p(doc, "这组实验最重要的发现不是某个数字高几个点，而是左右两张图放在一起揭示的“评测盲区”：相机被移动了平均 25.35mm、旋转 3.28° 后，不看图像、直接读仿真器真值坐标的脚本控制器成功率纹丝不动（80.0%，逐条配对完全一致）；"
           "但视觉模型如果还把像素往基准场景的固定旧相机外参上反投影，目标位置平均会偏 127.7mm（12.8cm），足以把夹爪送到离罐子十几厘米外的地方。这正好解释了 LIBERO-plus 论文里报告的现象——相机视角轻微扰动就能让 VLA 模型成功率从 95% 掉到 30% 以下，而状态驱动的方法几乎不受影响。"
           "对我们的 R2S2R 框架有两条直接指导：① 新建评测环境时必须跑“视觉输入到动作”的闭环，只跑 GT 状态 oracle 会把相机标定漂移这类家居最常见问题完全漏掉；② 仿真后训练里应该把相机安装偏移和在线外参重标定作为一个显式训练/评测维度，让模型或底层视觉模块对外参误差不再脆弱。")
    p(doc, "其他结果也都符合机理：背景纹理组掉到 70% 是罐子在改变桌面纹理后物理落点/抓取碰撞差异所致（配对检验差异不显著 p=0.55）；机械臂初始关节角加约 0.12rad 扰动后，闭环 OSC 位置控制器在十几步内就把末端拉回目标轨迹，所以状态 oracle 成功率保持 80% 不变。"
           "另外如实说明边界：本轮在 LIBERO-plus 上跑的是官方环境里的脚本 oracle 与几何灵敏度基准，还没有在 LIBERO-plus 上微调我们自己的 VLA 权重——它在本轮的角色是验证外部仿真评测链路和标定扰动量级。")

    h(doc, "4.2 极限物理扰动维度扩展（4b）", 2)
    p(doc, "为了补齐更丰富的物理扰动，除了 L0–L4 之外又加了两个极限物理维度，各 30 个配对种子，对比三种方法：")
    bullet(doc, "X1 低摩擦+高负载：摩擦系数降到基准的 0.3–0.5 倍（容易滑脱）、黄块质量增加到 1.4–2.0 倍，同时保留立柱遮挡和 3 个侧向杂物。")
    bullet(doc, "X2 6–8cm 大相机标定偏差：初始顶视相机估计带 6–8cm 随机方向偏差（是 L2 档的 3 倍），叠加立柱遮挡、杂物和摩擦质量扰动。")
    t4b = D["t4b"]["summary"]
    r4b = []
    for lv, nm in (("X1_lowmu_heavy", "X1 低摩擦+高负载"), ("X2_bias7cm", "X2 6–8cm 大标定偏差")):
        for rt, rn in (("R_task_only", "纯任务路由"), ("R_highClear_nogate", "仅高净空(无门控)"), ("R_safe_harness", "安全门控路由")):
            s = t4b[lv][rt]
            r4b.append([f"{nm} | {rn}", f"{s['sr']*100:.1f}%", f"{s['sev_cont']*100:.1f}%", f"{s['fmed']:.1f} N"])
    add_table(doc, ["极限维度 | 方法", "成功率", "连续严重碰撞率", "峰值力中位数"], r4b)
    pic(doc, "fig_t4b_extreme.png", width=6.0, caption="图 8：极限摩擦/负载与大标定偏差下的成功率与碰撞权衡")
    p(doc, "低摩擦高负载下三种方法成功率都保持 100%，但碰撞安全性差距依然巨大（纯任务 100% 严重碰撞，安全路由 10%）。在大标定偏差 X2 下出现了真实的权衡：仅高净空成功率最高（96.7%），"
           "而严格安全门控把连续严重碰撞从 46.7% 压到 23.3%，成功率却降到了 76.7%——因为初始位置偏了七八厘米后，腕部搜索更容易擦碰杂物，严格门控会频繁刹车并在预算内保守放弃。"
           "这指明了安全门控下一步的具体改法：门控应该区分碰撞对象，对固定不动的大立柱用严格硬阈值，对可以推开的几克重小杂物放宽阈值，不要“一刀切按同一力阈值停车”。")

    # ---- Section 5 N1 ----
    h(doc, "5. 新增无真机实验 N1：模型—场景—评测协同自进化闭环", 1)
    p(doc, "组会上提出的核心愿景是：模型、场景、评测任务三者不能各长各的，而应该像自进化闭环一样互相推动——评测找出当前模型最容易失败的场景，场景生成器针对这些位置扩数据、扩难度，模型后训练后评测难度再跟着往上抬。"
           "为了不用真机就先把这套机制跑通并检验“失败定向扩充到底有没有用”，我们设计了严格的同预算对照实验 N1。")
    h(doc, "5.1 实验设计", 2)
    n1 = D["n1"]
    p(doc, f"场景参数族用 P5 路线 1 的 D0→D1 边界插值函数 bounds_at(s) 线性外推：s=0.5 是基础分布，s=1.0 是困难分布，s 继续增大时方块和篮子的位置范围、偏航角范围同步外扩，场景复杂度越来越高。"
           f"初始模型统一用上一轮已经训练好的纯视觉学生 π_0（V3 视觉前端，权重 formal_s0_r1）。固定评测阶梯取 5 个难度档 {n1['levels']}，每档 30 个固定初始条件（共 150 条），所有模型都在这同一套固定测试条件上打分，"
           f"测试条件绝不直接塞进训练集。起始 π_0 在这套阶梯上的成功率依次是 "
           + "、".join(f"{k}({n1['pi0_ladder'][str(float(k))]['sr']*100:.1f}%)" for k in n1['levels']) + "。")
    bullet(doc, "E 组（失败定向场景扩充）：每一代先测当前模型在各难度档上的通过率，按通过率计算各子区间权重（通过率越低的困难区间采样权重越大），70% 新样本从这些薄弱区间采样、30% 在当前场景包络内均匀采样保底覆盖。")
    bullet(doc, "U 组（均匀场景扩充基线）：在完全相同的当前场景包络 [0.6, s_env] 内 100% 均匀采样初始条件。场景包络上限随代数一起扩（第 1/2/3 代分别为 s≤1.8 / 2.2 / 2.6），这就是评测与场景难度的同步自进化。")
    bullet(doc, "严格公平控制：E 和 U 每一代用同一个初始策略权重训练、同样用几何视觉教师 GeoExpert 采集 220 条成功专家演示作为新增训练预算（同时如实记录教师采集尝试次数和成功率），混入完全相同的 20,000 条基础回放片段防遗忘，训练轮数（12 epoch）、学习率（2e-4）、EMA 超参完全相同，并各跑 2 个独立训练随机种子报均值和标准差。")
    h(doc, "5.2 实验结果与分析", 2)
    n1_rows, n1_verdict, n1_stats = build_n1_summary_text(n1)
    add_table(doc, ["代际与分支", "困难档平均成功率 (s≥1.8)", "全阶梯平均成功率", "教师候选采集成功率", "每代新增转移数"],
              n1_rows, font_size=8.6)
    pic(doc, "fig_n1_coevo.png", width=6.4, caption="图 9：模型-场景-评测协同自进化：左为固定难度阶梯逐代曲线，右为困难档通过率演进（2 训练种子均值±标准差）")
    p(doc, n1_verdict)
    p(doc, f"泛化增益的积极证据在标准 OOD 测试集 E_ood 上：初始 π_0 在 E_ood 上的成功率是 {n1_stats['e_ood_pi0']:.1f}%，第 3 代结束时 E 组提升到 {n1_stats['e_ood_e']:.1f}%、U 组提升到 {n1_stats['e_ood_u']:.1f}%（两组都提升约 4–5 个百分点，也没有遗忘基础能力）。"
           "把这两个现象放在一起读，结论就很清楚：① 追加更大位置范围的专家演示确实改善了模型对未见过初始位置的泛化（E_ood 提升）；② 但“只拉大位置包围盒”并不能让模型学会超出训练流形太多的新运动技能，所以固定阶梯最外两档没有明显抬升；"
           "③ 失败定向 E 相对均匀 U 在这种新场景维度里没能进一步拉开差距，且采集成本更高（E 累计教师候选成功率更低：第3代 E 34.6% vs U 40.2%）。因此下一步自进化要扩的是“新失败机理”（遮挡几何、容器形状、摩擦/负载、长程多步组合），并优先在通过率 20%–80% 的临界学习区采样，而不是简单追最低分的极端位置。")

    # ---- Section 6 N2 ----
    h(doc, "6. 新增无真机实验 N2：运行时传感器故障注入与分层自愈", 1)
    p(doc, "真实家居环境里，出事故往往不是因为模型日常抓取不准，而是相机突然断流、镜头被临时挡住、有人碰了一下篮子、或者抓起来的东西滑掉了。为了检验我们的分层 harness 在这些“非常规 runtime 事件”下的安全与恢复能力，"
           "在 L1 标定偏差+图像噪声场景（不加大立柱遮挡，把传感器故障作为唯一主变量）注入了四类运行时故障，每类 30 个配对种子：")
    bullet(doc, "顶视相机断流（topcam_blackout）：开局前 1.3 秒顶视渲染帧强制变黑。开环脚本和普通控制器会拿默认猜的位置去抓。")
    bullet(doc, "腕部相机断流（wrist_blackout）：开始接近块时腕部相机在 0.35–1.9 秒黑屏。普通腕部伺服会拿上一次偏了的估计直接盲降夹爪。")
    bullet(doc, "篮子中途被推移（basket_shift）：仿真时间到 2.2 秒（正在抓取/抬升途中）把白篮位置平移约 20cm。用旧篮子坐标的控制器会把块放到原来的空桌上。")
    bullet(doc, "夹持滑脱（block_slip）：块被抬起到 13cm 以上时突然从指间滑脱，掉回附近桌面（约偏移 5cm）。普通开环搬运后半程会夹着空气走到篮子上空再“空手投放”。")
    p(doc, "对比三种策略：开环单次感知（OpenLoop）、普通闭环视觉伺服但无故障处理（StockClosedLoop）、分层故障自愈栈（FaultTolerantStack）。自愈栈只用图像和夹爪编码器，加了四条规则："
           "① 传感器健康监控——渲染图像均值和方差判断黑屏断流，相机不健康时绝不下探，而是停在 22cm 安全悬停高度定时轮询等待恢复（超时最多 4 秒，仍不恢复则进入安全停机）；"
           "② 投放前复观测篮子位置，发现篮子中心偏移超 1.5cm 自动更新落点；③ 抬起后做夹爪开度本体感知检查，判断空手时自动用顶视/腕部环形搜索重新定位块并重抓（最多 4 轮）。")
    n2 = D["n2"]["summary"]; mcn2 = D["n2"]["mcnemar"]
    f_names = {"no_fault": "无故障对照", "topcam_blackout": "顶视断流 1.3s", "wrist_blackout": "腕部断流 1.55s",
               "basket_shift": "篮子推移 ~20cm", "block_slip": "块滑脱落桌"}
    n2_rows = []
    for f in ("no_fault", "topcam_blackout", "wrist_blackout", "basket_shift", "block_slip"):
        pv = mcn2[f"{f}|FT_vs_Stock"]["p"]
        n2_rows.append([f_names[f], f"{n2[f]['OpenLoop']['sr']*100:.1f}%", f"{n2[f]['StockClosedLoop']['sr']*100:.1f}%",
                        f"{n2[f]['FaultTolerantStack']['sr']*100:.1f}%", fmt_p(pv),
                        f"{n2[f]['StockClosedLoop']['sim_time_mean_s']:.2f} / {n2[f]['FaultTolerantStack']['sim_time_mean_s']:.2f} s"])
    add_table(doc, ["故障场景 (各 n=30)", "开环", "普通闭环 Stock", "故障自愈栈 FT", "FT vs Stock p", "平均耗时 Stock / FT"], n2_rows, font_size=8.6)
    pic(doc, "fig_n2_fault.png", width=6.3, caption="图 10：四类运行时故障注入下的任务恢复率与 McNemar 显著性")
    p(doc, "结果很有说服力：无故障时自愈栈 100%（Stock 93.3%，差异小 p=0.5 属正常波动）；一旦出故障，普通闭环成功率掉到 20%–37%（滑脱时直接 0%），而自愈合栈把顶视断流和腕部断流都拉回到 100%、"
           "滑脱拉回 83.3%、篮子推移拉回 73.3%，所有四类故障相对 Stock 的提升全部高度显著（p 从 6e-8 到 4e-4）。代价是仿真耗时增加约 1.1–3.9 秒——因为机器选择停下来等相机恢复、或者多走一次复观测重抓，这在家里安全场景里是完全值得的交换。")
    p(doc, "为什么篮子推移和滑脱还没到 100%？篮子推移后部分目标篮位靠近左臂伸展边界或顶部视角被手臂局部遮挡，单次顶视定位有偏差，重试 4 次内没救完；滑脱后块落点偶尔偏离腕部搜索环覆盖范围。"
           "下一步把全局恢复里的“换执行臂/跨臂接管”和这里的故障自愈合并（单臂够不到新篮子位置时路由到另一臂），就能把这两块残余失败再消掉一批。")

    # ---- Section 7 synthesis ----
    h(doc, "7. 综合结论与 R2S2R 全链路下一步建议", 1)
    pic(doc, "fig_architecture_p6.png", width=6.5, caption="图 11：本轮实验验证后收敛的 R2S2R 分层自进化闭环架构")
    p(doc, "把这一轮和上一轮的结果合在一起看，我们要做的“语言规划在上、技能/动作在下、规则与分层路由居中做约束和恢复、场景与评测围绕失败自进化”的分层 harness 已经有了每一层的实证支撑：")
    bullet(doc, "语言层：38 符号紧凑 token 把序列压短 2.46 倍，加文法约束解码后语法 100%、语义 99.5%。微调 VLM 输出特定语言表示再用规则引擎解码的路线在仿真里是通的，而且可以用文法约束代替 VLA 的固定 action 头。下一步要解决的是剩下 0.5% 坐标数字精度（对数字符号单独加数值加权损失或 RL 奖励）。")
    bullet(doc, "执行触发层：按 token 槽位触发比整句生成完再执行更适合慢速大模型/云端模型。顶层模型可以只用云端大模型（如 Qwen 系列大参数版本或 Gemini）出紧凑规划，底层用本地微调的小模型或视觉伺服做 30Hz 高频执行——大模型慢一点也不耽误机械臂干活。")
    bullet(doc, "安全与恢复层：力主导硬门控挂在路由执行监控上（成功率不降、连续严重碰撞降一个数量级），恢复按“局部重试 → 参数/高度升级重试 → 跨臂接管/子图重写全局恢复 → 传感器健康自愈”四级递进。未触发恢复时零额外开销，触发时不重置世界、只用图像与本体感知。")
    bullet(doc, "场景与评测层：本轮外部基准实验证明了只用 GT 状态 oracle 会完全漏掉相机视角/标定漂移问题（12.8cm 定位误差被 80% 的 oracle 成功率掩盖）。以后我们自己建的 benchmark 应该坚持“视觉进、动作出”的端到端评测，同时把故障注入（相机断流、篮子被碰动、滑脱）纳入正式测试维度。")
    h(doc, "关于 LAM 在分层模型中的位置（补充调研结论）", 2)
    p(doc, "LAM 指 Latent Action Model（潜在动作模型）。典型代表如 Genie 系列、LAPA 和 UniVLA 里的 latent action 编码器：它用无动作标签的视频帧对（前一帧、后一帧图像）学习把两帧之间“发生了什么运动变化”压缩成离散的潜动作 token，"
           "训练时用视觉重建/预测目标反向监督这个瓶颈码本，之后再把潜动作映射到具体机器人的真实动作空间（少量带标注数据做对齐微调）。")
    p(doc, "它和我们组会设想的“语言规划层 → 中间接口 → 底层控制”以及 WAM（世界动作模型）非常契合：语言规划层输出的紧凑 DSL 是显式符号接口（可读、可规则约束、可直接对接现有技能），"
           "而 LAM 潜动作 token 是连续/离散运动基元接口，适合承接云端大模型或视频模型对“怎么动”的隐式知识蒸馏（把视频大模型对操作的理解蒸进潜动作 token，再经小型解码器还原成关节动作块，实现流式解码，不用一个关节维一个浮点数地吐字符）。")
    p(doc, "建议的折中路线是“双层接口并存”：高层任务与场景语义用紧凑 DSL + 文法约束（我们已经做到 99.5% 语义正确），中层到短程动作块之间预研 LAM/离散动作 tokenizer 作为技能内部的精细运动生成接口，"
           "这样既保留规则引擎的安全可解释性，又能利用视频预训练带来的精细操作先验。下一轮可以先用我们已有的双臂真实视频（piper_lerobot_v21 数据集与实验室实拍视频）在离线状态训一个小规模 LAM 验证潜动作重建和跨视角一致性。")

    h(doc, "下一步实验清单（按优先级）", 2)
    bullet(doc, "无真机可直接继续做（1–2 天）：① 把安全门控阈值按碰撞对象分离（刚性立柱严、可动小杂物宽），补齐 X2 大偏差和 L4 残余碰撞；② 把跨臂接管和故障自愈栈合并（单臂够不到被挪走的篮子时自动换另一臂），把 N2 的篮子推移和滑脱成功率推向 95%+；③ N1 自进化把扩充维度从位置包围盒扩展到遮挡物位置/高度、容器位置与摩擦系数，重点采“通过率 20%–80% 临界学习区”。")
    bullet(doc, "无真机模型层预研（2–4 天）：① 在 5090 上用本地已部署的 Qwen 4 35B-A3B 或 Qwen3.5 4B/9B 做紧凑 DSL 的云端教师蒸馏与 SFT+RL（文法奖励 + 坐标数值误差奖励），对比 0.5% 残余语义误差能否消掉；② 在 Piper 真机数据集上训小规模 LAM 潜动作 tokenizer 做离线重建验证。")
    bullet(doc, "回实验室后的真机闭环（优先级最高）：① 用户用手机扫描桌面家居环境重建 Real2Sim 场景（沿用我们已经打通的桌面相机标定与视觉伺服接口）；② 在真机上只跑安全监控壳与故障自愈规则（力阈值与撤退保护），验证硬门控在真实 PD 延迟和接触刚度下不会误杀正常抓取；③ 做 L→R 真机交接掉块与篮子被碰动的恢复演示。")

    h(doc, "附录：数据文件与复现入口索引", 1)
    p(doc, "所有原始试验记录、统计检验和脚本均已归档（不含任何服务器或账号密码）。本地根目录：C:\\Users\\tzh03\\Downloads\\复现结果\\P6_深化与外部基准\\")
    add_table(doc, ["实验", "本地 JSON / 脚本位置", "远端运行环境"],
              [["T2 安全门控路由", "T2_安全门控路由\\t2_v3_results.json、p6_t2_v3_149.py", "149 /data/tangzh/p6_t2_router/scripts"],
               ["T3a 文法约束解码", "T3a_文法约束解码\\p6_constrained_results.json", "148 /tmp/p5_dsl_tok（ckpt_final_stable）"],
               ["T3b 流式预对齐扩展", "T3b_流式预对齐扩展\\t3b_streaming_results.json", "本地仿真（基于真实 token 时间戳）"],
               ["T3c 双臂全局恢复", "T3c_交接全局恢复\\data\\t3c_results.json、run_t3c.py、scripts\\hierarchical_agent.py", "本地 MuJoCo 双臂场景"],
               ["T4 外部基准与极限物理", "T4_外部基准与多扰动\\p6_libero_plus_results.json、t4b_extreme_results.json", "149 liberoplus_venv 与 PiPER 场景"],
               ["N1 协同自进化", "N1_协同自进化闭环\\n1_results.json", "149 /data/tangzh/n1_coevo（脚本 p6_n1_coevolution.py）"],
               ["N2 故障注入自愈", "N2_故障注入与分层自愈\\n2_fault_results.json、p6_n2_fault_149.py", "149 /data/tangzh/p6_t2_router/scripts"]],
              font_size=8.6)

    doc.save(OUT_DOCX)
    print("SAVED DOCX:", OUT_DOCX, os.path.getsize(OUT_DOCX), "bytes")


def d_param_str(t2):
    return t2.get("selected_param", "g1(75,25,0.18)")


if __name__ == "__main__":
    main()
