# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx_helpers import h1, h2, para, bullets, table, add_fig
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROUTE_ORDER = ["route1_geo_expert", "route1_alt_pi0_mlp", "route2_vlm_sft", "route2_vlm_rft", "route3_vq_gpt"]
ROUTE_LABELS = {
    "route1_geo_expert": "①GeoExpert\n规则伺服",
    "route1_alt_pi0_mlp": "π0 MLP 参考\n(未微调)",
    "route2_vlm_sft": "②VLM SFT\n(3B, H=4)",
    "route2_vlm_rft": "②VLM RFT\n精修(H=4)",
    "route3_vq_gpt": "③VQ-GPT\n(K=256, H=4)",
}


def make_f2a_fig(M):
    d = json.load(open(os.path.join(M, "f2a", "f2a_results.json"), encoding="utf-8"))
    out = os.path.join(M, "figs", "fig_f2a_routes.png")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150)
    x = np.arange(len(ROUTE_ORDER)); w = 0.35
    sro = [100*d["routes"][k]["protocols"]["offline"]["summary"]["sr"] for k in ROUTE_ORDER]
    srr = [100*d["routes"][k]["protocols"]["rt_1.0"]["summary"]["sr"] for k in ROUTE_ORDER]
    b1 = axes[0].bar(x - w/2, sro, w, color="#5b8ff9", label="offline（推理不计仿真时间）")
    b2 = axes[0].bar(x + w/2, srr, w, color="#2aa876", label="rt_1.0（推理期间保持上一动作推进物理）")
    for bs in (b1, b2):
        for b in bs:
            ax_h = b.get_height()
            axes[0].text(b.get_x()+b.get_width()/2, ax_h+1.0, f"{ax_h:.0f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(ROUTE_LABELS.values(), fontsize=8)
    axes[0].set_ylim(0, 63); axes[0].set_ylabel("成功率 SR (%)")
    axes[0].set_title("① 任务成功率对比（32 配对种子）\n仅 VLM 路线在实时协议下显著受损（15.6%→0%）", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper right"); axes[0].grid(axis="y", alpha=0.25)

    ato = [d["routes"][k]["protocols"]["offline"]["summary"]["mean_at"] for k in ROUTE_ORDER]
    atr = [d["routes"][k]["protocols"]["rt_1.0"]["summary"]["mean_at"] for k in ROUTE_ORDER]
    axes[1].bar(x - w/2, ato, w, color="#5b8ff9", label="offline AT")
    axes[1].bar(x + w/2, atr, w, color="#2aa876", label="rt_1.0 AT")
    for i, v in enumerate(ato):
        axes[1].text(i - w/2, v+0.004, f"{v:.2f}", ha="center", fontsize=7.5)
    for i, v in enumerate(atr):
        axes[1].text(i + w/2, v+0.004, f"{v:.2f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(ROUTE_LABELS.values(), fontsize=8)
    axes[1].set_ylim(0, 0.33); axes[1].set_ylabel("平均 AT-Score")
    axes[1].set_title("② AT-Score 延迟敏感度\nAT = success × max(0, 1 − sim_t / 12s)", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25)

    inf = [d["routes"][k]["protocols"]["offline"]["summary"]["mean_infer_ms"] for k in ROUTE_ORDER]
    trig = [100*d["routes"][k]["protocols"]["offline"]["summary"]["trigger_rate"] for k in ROUTE_ORDER]
    ax_l = axes[2]
    bars = ax_l.bar(x, inf, color="#7262fd", width=0.5, label="单次推理延迟 ms（对数轴）")
    ax_l.set_yscale("log"); ax_l.set_ylim(0.003, 3000)
    ax_l.set_xticks(x); ax_l.set_xticklabels(ROUTE_LABELS.values(), fontsize=8)
    ax_l.set_ylabel("单次查询推理耗时 (ms，log 刻度)")
    ax_l.set_title("③ 推理延迟与力安全壳触发率（离线）\n柱=推理 ms（对数），红点=安全壳触发率(%)", fontsize=10)
    for b, v in zip(bars, inf):
        ax_l.text(b.get_x()+b.get_width()/2, v*1.18, f"{v:.3f}" if v < 0.1 else f"{v:.1f}", ha="center", fontsize=8.5, color="#4b3fb5")
    ax2 = ax_l.twinx()
    ax2.plot(x, trig, "ro--", lw=1.5, markersize=5, label="力门控触发率 (%)")
    ax2.set_ylim(0, 30); ax2.set_ylabel("触发撤退力门控的回合比例 (%)", color="#c02020")
    ax2.tick_params(axis="y", colors="#c02020")
    ax_l.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    return out


def add_f2a_word(doc, M):
    fig_path = make_f2a_fig(M)
    d = json.load(open(os.path.join(M, "f2a", "f2a_results.json"), encoding="utf-8"))
    routes = d["routes"]
    shell = d["force_safety_shell"]

    h1(doc, "第 7 章 F2-A：三条底层路线在统一力安全壳与延迟协议下的对比（达成对比交付目标）")
    para(doc, "原验收目标：在统一场景、统一力门控安全壳和统一延迟协议下对比三条底层路线——① 视觉/观测 MLP 学生 + 规则伺服（含未微调 π₀ MLP 参考），② SPAR 式 ΔEEF 动作 VLM（开源 VLM 做 LoRA SFT + RFT/RL），③ VQ 离散动作块自回归解码；输出统一三表（成功率 / AT-Score 延迟敏感度 / 力安全碰撞率），明确回答“在我们的任务规模下，语言头+规则引擎是否比原生动作 VLA 更稳更省延迟”。该对比目标已完成：五条策略在 32 个配对测试场景上跑完 offline 与 rt_1.0 两协议全量评测，输出了三张统一表和 McNemar / Wilcoxon 配对检验，并给出了明确选型答案。")

    h2(doc, "7.1 统一评测协议：力安全壳、延迟模型、AT 公式与公平边界")
    bullets(doc, [
        f"统一力安全壳：把涉及左臂 link 的非目标接触（排除指尖-方块抓取、物体落地/入篮、指尖自接触）定义为碰撞。在 24 个独立标定种子（seed 77001，与正式测试种子完全分离）上统计教师碰撞力 p99 = {shell['collision_contact_force_N']['p99']:.2f}N（正常抓取接触力 p99 仅 {shell['normal_contact_force_N']['p99']:.2f}N），取力门控阈值 F_gate = {shell['F_gate_N']}N；超过门控立即中止当前动作块并执行 6 步固定上升撤退（保持夹爪状态）再恢复策略。",
        f"统一延迟协议：控制周期 dt=0.08s（MuJoCo dt=0.002s×40 子步），MAX_STEPS=150（T_max=12s）。offline 协议推理时世界时钟冻结，只记录推理耗时；rt_1.0 实时协议下，每次推理耗时 wall_infer_s 期间仿真按 round(wall_infer_s / 0.08s) 步推进物理，且机械臂重复执行保持动作（ΔEEF=0，夹爪保持原状态），这些保持步全部计入 sim_time 与 AT 惩罚。",
        f"统一 AT 公式：{d['at_formula']}。",
        "测试集与教师数据：32 个配对测试场景（16 个 E_mid + 16 个 E_hard，来自 geo_expert_149.build_sets）。教师数据收集在 80 个训练种子上尝试、40 个成功（教师闭环 SR 50%），共 2392 条有效动作步与 84×84 顶视 RGB 图像。",
        "输入模态差异的诚实说明（读表必看）：路线① GeoExpert 读取 27 维感知观测向量（VisionPolicyRunnerV3 输出的观测 obs）与控制器参考 env.p_ref，不经过大模型；参考策略 π₀ MLP（27→256→256→6）也是读取观测向量的未微调学生网络。路线② VLM 与路线③ VQ-GPT 虽然用了 84×84 顶视 RGB 图像（VLM 走视觉编码器；VQ-GPT 用 CNN 特征作为 2 个前缀 token），但提示词/状态条件里同时包含了文本状态量、控制器参考 pref 和闭合步数计时器 close_steps——也就是说路线②并非纯像素端到端 VLA，而是“图像+结构化状态提示”的 ΔEEF 模型。三条路线共享同一场景与安全壳，但感知与特征输入并不完全相同，所以本对比衡量的是“这套底层策略形态在本系统条件下的工程表现”，而不是纯粹算法架构的无条件优劣。",
    ])

    h2(doc, "7.2 三张统一结果表")
    labels = {
        "route1_geo_expert": "① GeoExpert 规则伺服 (H=1)",
        "route1_alt_pi0_mlp": "①参考 π0 MLP 学生 (未微调, H=1)",
        "route2_vlm_sft": "② Qwen2.5-VL-3B ΔEEF SFT (H=4)",
        "route2_vlm_rft": "② VLM SFT + RFT 精修 (H=4)",
        "route3_vq_gpt": "③ VQ-GPT 离散动作块 (K=256, H=4)",
    }
    rows1, rows2, rows3 = [], [], []
    for k in ["route1_geo_expert", "route1_alt_pi0_mlp", "route2_vlm_sft", "route2_vlm_rft", "route3_vq_gpt"]:
        r = routes[k]
        so, sr_ = r["protocols"]["offline"]["summary"], r["protocols"]["rt_1.0"]["summary"]
        rows1.append([labels[k], f"{so['n_success']}/{so['n']} ({100*so['sr']:.1f}%)", f"{sr_['n_success']}/{sr_['n']} ({100*sr_['sr']:.1f}%)", f"{so['mean_steps']:.1f} / {sr_['mean_steps']:.1f}"])
        rows2.append([labels[k], f"{so['mean_at']:.4f}", f"{sr_['mean_at']:.4f}", f"{so['mean_sim_time_s']:.2f}s / {sr_['mean_sim_time_s']:.2f}s", f"{sr_['mean_hold_steps']:.1f} 步"])
        rows3.append([labels[k], f"{so['mean_infer_ms']:.4f} ms", f"{100*so['trigger_rate']:.1f}% ({so['n_trigger_episodes']})", f"{so['mean_peak_collision_force_N']:.2f}N", f"{so['max_peak_collision_force_N']:.2f}N"])
    para(doc, "表 A：成功率 SR 与平均执行步数", bold=True)
    table(doc, ["策略路线", "offline SR", "rt_1.0 SR", "平均控制步数 off/rt"], rows1, font_size=8.5)
    para(doc, "表 B：AT-Score 与实时延迟代价（sim_time 含推理保持步与撤退步）", bold=True)
    table(doc, ["策略路线", "offline AT", "rt_1.0 AT", "平均仿真时间 off/rt", "rt 平均保持步数"], rows2, font_size=8.5)
    para(doc, "表 C：力安全与单次推理延迟（F_gate=19N，触发后立即撤退）", bold=True)
    table(doc, ["策略路线", "单次平均推理延迟", "门控触发回合比例", "平均峰值碰撞力", "最大峰值碰撞力"], rows3, font_size=8.5)
    add_fig(doc, fig_path, width_in=6.6, caption="图 7-1 三条底层路线在统一力安全壳下的成功率、AT-Score 与推理延迟/安全门触发率对比")

    h2(doc, "7.3 配对统计显著性检验与训练细节")
    pt = d["paired_tests"]
    p_off_12 = pt["offline"]["route1_geo_expert_vs_route2_vlm_sft"]
    p_rt_12 = pt["rt_1.0"]["route1_geo_expert_vs_route2_vlm_sft"]
    p_off_13 = pt["offline"]["route1_geo_expert_vs_route3_vq_gpt"]
    p_srft = d["sft_vs_rft"]
    bullets(doc, [
        f"离线成功率显著性：GeoExpert 50% vs VLM-SFT 15.6%（McNemar n_a1_b0={p_off_12['mcnemar_n_a1_b0']}、n_a0_b1={p_off_12['mcnemar_n_a0_b1']}，精确 p={p_off_12['mcnemar_exact_p']:.4f}；AT 配对 Wilcoxon p={p_off_12['at_wilcoxon_p']:.4f}）——规则伺服显著优于 3B VLM。GeoExpert 50% vs VQ-GPT 9.4%（McNemar p={p_off_13['mcnemar_exact_p']:.4f}，Wilcoxon p={p_off_13['at_wilcoxon_p']:.4f}）也极显著。",
        f"实时协议差异：GeoExpert 在 rt_1.0 保持 SR 50%（推理约 0.009ms，保持步 0）；VLM-SFT 在 rt_1.0 掉到 0/32=0%，每回合平均被迫保持原动作 {sr_['mean_hold_steps']:.1f} 步（约 6.6 秒仿真保持时间），rt 相对 offline 的 AT 下降 Wilcoxon p={d['protocol_effect_rt_vs_offline']['route2_vlm_sft']['at_wilcoxon_p']:.4f}，而路线①/③的协议效应均不显著（保持步为 0，结果完全相同）。",
        f"SFT→RFT 精修效果（诚实报告为负面/无显著提升）：RFT 在离线把 SR 从 15.6% 微降到 9.4%（McNemar p={p_srft['offline']['mcnemar_exact_p']:.2f}，AT Wilcoxon p={p_srft['offline']['at_wilcoxon_p']:.3f}，差异不显著），在 rt 上从 0% 微到 3.1%（p=1.0）。原因：SFT 策略在训练种子 rollout 时 14 次尝试完整成功为 0，RFT 无法按纯成功样本筛选，只能保留 11 条“近失轨迹”（方块被抬起 z>0.10 且离篮心 xy 距离 <0.16）的 414 个动作块与教师数据按 1:1 窗口混合再训 1 个 epoch（93s），近失轨迹里夹带的次优动作没有带来泛化提升。",
        "训练与部署效率细节：路线② LoRA（r=16/α=32 作用于语言层 q/k/v/o/gate/up/down，冻结视觉塔，max_len=264，2 epoch）训练仅 291.6s；部署时把 LoRA 合并进基座权重，单次推理延迟从未合并的约 700–820ms 降到约 390ms（仍是 MLP 的 4 万倍、VQ-GPT 的 110 倍）。动作以文本整数 token 输出 `dx dy dz g; ...`（量化为 [-15,15] 整数 bin，g∈{0,1}），测试集中 VLM 输出解析失败率为 0%，说明紧凑 ΔEEF 格式本身对大模型是易学的。",
        "VQ-GPT 训练细节：VQ-VAE 码本 K=256、嵌入维 64、EMA 更新+死码重启（3000 步后重建 MSE 仅 0.000974，码本重建本身很好）；GPT 为 6 层、d=192、6 头因果 Transformer，教师强制下 4 个位置 token 的预测准确率分别为约 0.944/0.968/0.971/0.983（整体 ~97%），总训练耗时仅 17.7s。为什么训练 teacher-forced 准确率 97%、闭环 SR 却只有 9.4%：因为动作块 H=4 开环执行会把单步小误差累积到闭环轨迹里（自回归 exposure bias 与分布偏移），且离线教师轨迹只有 2392 步、场景覆盖有限。",
    ])

    h2(doc, "7.4 选型结论：回答组会核心问题")
    bullets(doc, [
        "明确回答“在我们的任务规模下，语言头+规则引擎是否比原生动作 VLA 更稳更省延迟”：就本组实验证据而言，答案是肯定的——高层规划用离散语言/技能符号，底层由规则伺服（或紧凑几何控制器）执行并外挂力安全壳，在本任务规模下显著更稳（SR 50% vs VLM 15.6% 离线、50% vs 0% 实时）且推理延迟低 4 个数量级以上（微秒级 vs 近 400ms）。",
        "如果把“原生动作 token”换成极小模型自回归（路线③ VQ-GPT），它保住了实时推理延迟（3.5ms/4步块，rt 与 offline 完全一致，不会被延迟拖垮），但在当前小规模数据下丢失了绝大部分成功率（9.4% vs 50%）——说明离散动作 token 路线的主要瓶颈不是延迟而是小数据下的闭环精度，需配合闭环数据扩充、DAgger 纠偏或更短执行窗口（H=1/2）来提升。",
        "路线② VLM 输出 ΔEEF 若要在未来可用，必须同时解决两件事：把单次推理从 390ms 降到 <30ms（或用异步动作块流水线/批推理降低有效保持步数），以及扩大教师轨迹数据并避免 H=4 开环复合误差。在此之前，不建议用 3B 级 VLM 直接替代规则伺服做底层闭环。",
    ])


def add_f2a_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    d = json.load(open(os.path.join(M, "f2a", "f2a_results.json"), encoding="utf-8"))
    make_f2a_fig(M)
    s = blank_slide(prs, "F2-A 三条底层路线统一对比：结果与选型", "统一力安全壳 F_gate=19N（24 标定种子 p99）+ 统一 offline / rt_1.0 协议 + 32 配对种子全量实测", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f2a_routes.png"), 0.3, 1.22, 12.7, 4.1)
    add_box(s, 0.55, 5.35, 6.05, 1.65, "统计显著性（32 配对种子）", [
        "离线 GeoExpert 50% vs VLM-SFT 15.6%：McNemar p=0.0068（显著）；vs VQ-GPT 9.4%：p=0.0005",
        "实时 GeoExpert 50% vs VLM-SFT 0%：ΔSR +50pp；RFT 相对 SFT 变化不显著（p≥1.0 或 0.17）",
    ], fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.35, 6.05, 1.65, "核心答案：语言规划+规则伺服在本规模更稳更省延迟", [
        "VLM 单次推理 ~390ms（合并 LoRA 后）→ rt 下每回合 82.5 步仿真保持 → 成功率归零；MLP/VQ-GPT 推理 0.01/3.5ms → 保持步=0",
        "输入公平性说明：路线①/参考 π₀ 读 27 维观测向量；路线②③用 84×84 图像+状态/pref/计时器提示，非纯像素端到端",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)
    return pg + 1
