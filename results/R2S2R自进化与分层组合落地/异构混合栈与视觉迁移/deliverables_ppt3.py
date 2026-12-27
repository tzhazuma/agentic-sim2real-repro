# -*- coding: utf-8 -*-
"""PPT slides 13-17 and entry."""
import os
from pptx.util import Pt
from ppt_helpers import new_prs, blank_slide, add_bullets, add_box, add_pic_fit, add_table, NAVY, BLUE, DARK, GRAY, ACCENT
from deliverables_ppt1 import add_slides_1_6
from deliverables_ppt2 import add_slides_7_12
from build_deliverables import BR, E2_DIR, pct


def add_slides_13_end(prs, D, figs):
    # 13. E2 keyframe & residual errors
    s = blank_slide(prs, "分层组合落地 III：开环 vs 闭环现场对比与剩余瓶颈", page_no=13)
    add_pic_fit(s, os.path.join(E2_DIR, "figs", "compare_handoff_disturbed.png"), 0.4, 1.1, 12.5, 4.5)
    add_bullets(s, [
        ("干扰下交接 ht_44：开环固定交接位使蓝盒留在篮里失败；闭环本体感知+接触探测交接成功并放到右桌目标 0.7 cm 内", 0, False, DARK),
        ("闭环 48/50 剩余 2 个失败的直接原因：ht_32 参照容器白篮坐标仍来自有偏顶视（未做腕部复观测）导致相对落点偏到 3.02 cm（阈值 3.00 cm）；ht_43 交接未夹稳且交接分支未做整段重试", 0, False, DARK),
        ("改进直接对应：投放前用腕部拟合篮腔/篮壁中心（E3 已验证篮拟合误差 6.7–9mm 不随全局偏差增长）+ 交接失败整段重试", 0, True, ACCENT),
    ], x=0.5, y=5.55, w=12.3, h=1.75, font_size=14)

    # 14. Heterogeneous hybrid stack
    s = blank_slide(prs, "分层组合落地 IV：把自进化神经策略接进异构混合栈", page_no=14)
    if figs.get("hybrid_compare"):
        add_pic_fit(s, figs["hybrid_compare"], 0.35, 1.0, 12.65, 4.35)
    if "bc_init" in D["hyb"]:
        hb = D["hyb"]["bc_init"]["summary"]
        c0 = hb["oracle|clean"]; c1 = hb["oracle|bias2cm_glare"]
        bl = hb.get("base_llama|clean", {})
        bl_rt = pct(bl.get("H_router_hybrid", {}).get("success_rate")) if bl else "50%"
        add_bullets(s, [
            ("纯策略（bc_init 纯视觉）26.7%（入篮 16/30、没训练过的桌面放置 0/30）；闭环视觉伺服 IK 干净 88.3%、干扰 90.0%", 0, False, DARK),
            ("路由+监控+IK 兜底在干净下 88.3%（14 次兜底救回 11 次）；无路由全策略先试虽 90% 但平均耗时 13.69s vs 路由 8.76s（慢 56%）", 0, True, NAVY),
            (f"监控器在干净下精确率/召回率 100%/100%；干扰下个别擦边入篮被判到位的假阳性让少量失败未触发兜底——这是后续视觉复检改进点", 0, False, DARK),
            ("换入进化/微调底层权重后纯策略入篮技能显著提升：E_r3 73.3%（p=0.031）、E_r3+噪声微调 80%（p=0.0078，均对比初始53.3%，0负场）；混合栈因兜底天花板提升小，但兜底次数从14降到6、耗时8.76s→7.97s", 0, True, BLUE),
            (f"同一底层换基座 Llama 的真实 DSL 后端到端掉到 {bl_rt}（语法错误拦截或错误目标）——规划错了底层再强也没用", 0, True, ACCENT),
        ], x=0.5, y=5.25, w=12.3, h=2.05, font_size=13.2)
    # policy weight comparison mini table if available
    if "E_r3" in D["hyb"] or "U_r3" in D["hyb"]:
        rows = []
        for pk, pn in (("bc_init", "初始 bc"), ("U_r3", "U r3"), ("E_r3", "E r3"), ("obsft", "噪声微调")):
            if pk in D["hyb"]:
                s2 = D["hyb"][pk]["summary"]
                rows.append([pn, pct(s2["oracle|clean"]["P_policy_only"]["success_rate"], 0),
                             pct(s2["oracle|clean"]["H_router_hybrid"]["success_rate"], 0),
                             pct(s2["oracle|bias2cm_glare"]["H_router_hybrid"]["success_rate"], 0)])
        # small table overlay bottom right? keep readable: put compact note box on right of figure if space; instead add as concise line
        txt = "  |  ".join(f"{r[0]}: 纯策略{r[1]}→混合{r[2]}" for r in rows)
        tb = s.shapes.add_textbox(0.5, 4.85, 12.3, 0.35)
        p = tb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = "同一栈换底层权重：" + txt
        r.font.name = "Microsoft YaHei"; r.font.size = Pt(12.5); r.font.bold = True; r.font.color.rgb = NAVY

    # 15. Bottleneck map
    s = blank_slide(prs, "综合瓶颈诊断：误差在哪一层产生，就在哪一层修", page_no=15)
    add_table(s, ["层级", "已验证的有效手段（数字）", "当前剩余瓶颈", "下一步对症改进"], [
        ["顶层语义规划", "LoRA / qwen3-vl 紧凑 DSL 100% 正确（基座仅 14–55%）", "更长多步与未知物体指令仍可能错", "扩词表微调 + 严格规则校验拦截"],
        ["全局几何定位", "腕部相对视觉伺服在 5cm 偏差下 275/275（G1 0%）", "初始偏超约 10cm 超出腕部视野", "桌面粗扫一圈初始化 + 局部搜索"],
        ["容器参照定位", "闭环复观测目标块使抓取亚毫米对准", "参照容器坐标仍来自顶视（E2 ht_32）", "容器上方腕部拟合内腔/外壁修正"],
        ["纯视觉神经策略", "自进化提升 OOD；噪声微调有正向趋势", "纯视觉 E_hard 65% vs GT 88%（锁定偏移敏感）", "视觉在环 DAgger + 历史帧滤波观测"],
        ["混合路由与监控", "策略+IK 互备；路由比盲试省 36% 仿真时间", "干扰下监控假阳性漏救（精确率 ~94%）", "侧移避遮挡多角度复检 + 置信度门限"],
    ], x=0.4, y=1.25, w=12.5, h=5.4, col_widths=[2.0, 3.8, 3.4, 3.3], font_size=12.5, header_fs=13)

    # 16. Paper ideas & LAM
    s = blank_slide(prs, "如何把这些论文与文献思路用到我们的家庭 R2S2R 框架", page_no=16)
    add_box(s, 0.5, 1.2, 6.1, 2.7, "1. 紧凑动作语言与流式解码（省 token、降延迟）", [
        "已验证：VLM 出 2–6 行 DSL，几何交给规则引擎。",
        "下一步：把 DSL 量化成 16–64 个专用离散 token（技能+槽位），",
        "微调替换长 JSON / BPE；做一个 token 出一个槽位就触发",
        "几何预计算与预对齐，压首动作延迟。",
    ], fs_t=15.5, fs_b=13.2)
    add_box(s, 6.85, 1.2, 6.0, 2.7, "2. LAM（潜在动作模型）接入分层结构", [
        "定位：放在视频输入与策略/规划之间的动作表示层。",
        "用法：海量无标注家庭视频预训练 LAM 编码/解码器，",
        "再用少量遥操作数据把 latent action 对齐到紧凑 DSL",
        "或底层技能调用；借鉴 LAM 让视频分支直接给策略提供",
        "动作嵌入特征（我们后续可在视频建模块上对比接入）。",
    ], fs_t=15.5, fs_b=13.2)
    add_box(s, 0.5, 4.1, 6.1, 2.65, "3. 免现场大标定的 R2S2R 闭环", [
        "扫描照片/视频 → 批量建模生成 MuJoCo 场景（已跑通 20 个）",
        "→ 腕部相对伺服消掉场景几何偏差（5cm 内 100%）",
        "→ 仿真中自进化 + 分层评测 → 真机只需 20–30 条演示微调",
        "→ 真机失败回流仿真扩充。",
    ], fs_t=15.5, fs_b=13.2)
    add_box(s, 6.85, 4.1, 6.0, 2.65, "4. 模型—场景—评测自进化与安全护栏", [
        "难度阶梯 D(s) 随通过率自动上调，任务池同步扩容；",
        "失败地图聚焦当前最易失败位姿与物体姿态；",
        "分层路由器兼任安全护栏：超工作空间/力包络动作",
        "直接交给规则控制器或拒绝执行（家庭安全优先）。",
    ], fs_t=15.5, fs_b=13.2)

    # 17. Next steps & files
    s = blank_slide(prs, "下一步执行路线与交付索引", page_no=17)
    add_table(s, ["优先级", "不需要去实验室即可做", "验收目标"], [
        ["P0", "视觉在环 DAgger：用我们的视觉前端直接产训练观测（含系统性偏移）", "纯视觉 E_hard 65% → ≥90%"],
        ["P0", "补容器腕部拟合与交接整段重试，重跑 E2 干扰 400 条", "干扰端到端 96% → ≥98%"],
        ["P1", "混合栈视觉监控器升级：侧移避遮挡多角度复检 + 置信度门限", "干扰下监控精确率/召回率均 ≥98%"],
        ["P1", "物理 3D 遮挡、摩擦/质量随机化 + 接入 LIBERO-Plus 扰动维度", "新增物理扰动基准结果与分级评测表"],
        ["P2", "DSL 离散 token 化与流式预对齐对比实验", "token 数降一个量级，首动作延迟下降"],
    ], x=0.45, y=1.15, w=12.4, h=3.4, col_widths=[1.0, 8.2, 3.2], font_size=12.5, header_fs=13)
    add_bullets(s, [
        ("回实验室最小清单：离线标一次腕部法兰外参（标准件）→ 拍桌面建模 → 采 20–30 条遥操作 → 跑“真机失败→仿真扩充→微调→真机”闭环", 0, False, DARK),
        ("结果与报告：C:\\Users\\tzh03\\Downloads\\复现结果\\（E1/E2/E3 各自完整子目录 + 综合报告）；代码与权重同步至 GitHub 仓库 tzhazuma/agentic-sim2real-repro", 0, True, NAVY),
    ], x=0.5, y=4.75, w=12.3, h=2.2, font_size=14.5)


def build_full_ppt(D, figs, out_path):
    prs = new_prs()
    add_slides_1_6(prs, D, figs)
    add_slides_7_12(prs, D, figs)
    add_slides_13_end(prs, D, figs)
    prs.save(out_path)
    return len(prs.slides)
