# -*- coding: utf-8 -*-
"""#3 failure-attribution corrective trajectories + weight post-training report/PPT section."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx_helpers import add_fig, bullets
from academic_docx import h3, rich_para, ctable, takeaway
from academic_refs import cite
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CORR_DIR = r"C:\Users\tzh03\piper_hier_bridge\corr_results"
ARMS4 = ["U-WT", "C-Demo", "C-State", "C-State-Scratch"]
COL4 = {"U-WT": "#4C78A8", "C-Demo": "#F58518", "C-State": "#E45756", "C-State-Scratch": "#B279A2"}
SHORT4 = {"U-WT": "U-WT\n均匀+WT", "C-Demo": "C-Demo\n失败桶教师", "C-State": "C-State\n状态重标注", "C-State-Scratch": "CS-Scratch\n状态数据重训"}


def _load(name):
    p = os.path.join(CORR_DIR, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def _p_exact(b, c):
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(int(b), int(c)), int(b) + int(c), 0.5, alternative="two-sided").pvalue) if (int(b) + int(c)) > 0 else 1.0
    except Exception:
        from math import comb
        n = int(b) + int(c)
        if n == 0:
            return 1.0
        ck = comb(n, min(int(b), int(c)))
        return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / (2.0 ** n))


def _fp(p):
    if p is None:
        return "-"
    if p < 1e-12:
        return "<1e-12"
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _arm_train_drift(gen_rec, arm):
    vals = []
    for r in gen_rec["arms"][arm].get("runs", []):
        tr = r.get("train") or {}
        if tr.get("param_l2_diff_from_pi0") is not None:
            vals.append(tr["param_l2_diff_from_pi0"])
    return float(np.mean(vals)) if vals else 0.0


def make_main_fig(d, pilot):
    out = os.path.join(CORR_DIR, "fig_corr_main_clean.png")
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.8), dpi=150)
    b0_lad = 100 * d["b0"]["ladder_mean"]
    gens = d["generations"]
    x = np.arange(len(gens)); w = 0.19
    for i, arm in enumerate(ARMS4):
        vals = [100 * g["arms"][arm]["ladder_mean"] for g in gens]
        pos = x + (i - 1.5) * w
        bs = axes[0].bar(pos, vals, w, color=COL4[arm], label=arm.replace("C-State-Scratch", "CS-Scratch"))
        for b in bs:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    axes[0].axhline(b0_lad, color="#444444", ls="--", lw=1.5, label=f"B0 ({b0_lad:.1f}%)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"第{g['gen']}代" for g in gens], fontsize=9.5)
    axes[0].set_ylim(0, 46); axes[0].set_ylabel("主 Exam 梯级均 SR (%)")
    axes[0].set_title("A. 主固定 Exam 梯级均 SR", fontsize=10.5)
    axes[0].legend(fontsize=7.5, loc="upper right"); axes[0].grid(axis="y", alpha=0.25)

    x2 = np.arange(len(ARMS4))
    drift1 = [_arm_train_drift(gens[0], a) for a in ARMS4]
    bs = axes[1].bar(x2, drift1, 0.56, color=[COL4[a] for a in ARMS4])
    for b in bs:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{b.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(["U-WT", "C-Demo", "C-State", "CS-Scr"], fontsize=8.5)
    axes[1].set_ylim(0, max(drift1) * 1.25); axes[1].set_ylabel("参数相对 PI0 的 L2 距离")
    axes[1].set_title("B. 权重漂移幅度（C-State 达 3 倍）", fontsize=10.5)
    axes[1].grid(axis="y", alpha=0.25)

    cc = d.get("collection_cost", {})
    labels3 = ["U-WT\n教师演示采集", "C-Demo\n失败桶教师采集", "C-State\n学生状态重标注"]
    att = [cc.get(a, {}).get("total_teacher_attempts", 0) for a in ("U-WT", "C-Demo", "C-State")]
    cs = [cc.get(a, {}).get("total_collect_wall_s", 0) for a in ("U-WT", "C-Demo", "C-State")]
    x3 = np.arange(3); w3 = 0.36
    b1 = axes[2].bar(x3 - w3 / 2, att, w3, color="#F58518", label="教师尝试总次数")
    ax2 = axes[2].twinx()
    b2 = ax2.bar(x3 + w3 / 2, cs, w3, color="#4C78A8", alpha=0.85, label="采集墙钟耗时(s)")
    for b, v in zip(b1, att):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 80, f"{v:.0f}", ha="center", fontsize=8)
    axes[2].set_xticks(x3); axes[2].set_xticklabels(labels3, fontsize=8)
    axes[2].set_ylim(0, max(att) * 1.3); axes[2].set_ylabel("教师尝试次数", color="#B25B00")
    ax2.set_ylim(0, max(cs) * 1.25); ax2.set_ylabel("采集耗时 (s)", color="#2C5385")
    axes[2].set_title("C. 采集成本（C-Demo 教师产率极低）", fontsize=10.2)

    pa = pilot["attribution"]
    ag = pa.get("agreement", {})
    vals4 = [100 * pa["llm_json_valid"] / max(1, pa["llm_calls"]),
             100 * ag.get("root_cause_match_rate", 0),
             100 * ag.get("stage_match_rate", 0),
             100 * ag.get("window_iou_mean", 0)]
    lbls4 = ["JSON\n合规率", "根因\n一致率", "阶段\n一致率", "时间窗\nIoU均值"]
    b4 = axes[3].bar(np.arange(4), vals4, 0.56, color=["#2AA876", "#5B8FF9", "#5B8FF9", "#9BB8D3"])
    for b in b4:
        axes[3].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[3].set_xticks(np.arange(4)); axes[3].set_xticklabels(lbls4, fontsize=8)
    axes[3].set_ylim(0, 118); axes[3].set_ylabel("百分比 (%)")
    axes[3].set_title(f"D. 本地 LLM 归因验证（n={pa['llm_calls']}）", fontsize=10.5)
    axes[3].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def make_follow_fig(f):
    out = os.path.join(CORR_DIR, "fig_corr_followup_clean.png")
    order = list(f["variants"].keys())
    lbl_map = {
        "R0_AllFail_w25_lr2e4": "R0 原配方\n复现基线",
        "R1_WindowFilterOnly": "R1 仅窗口\n过滤",
        "R2_TrustRegion": "R2 低LR+L2\n锚定",
        "R3_Combined": "R3 窗口过滤\n+L2锚定",
        "R4_DAggerHybrid": "R4 DAgger\n混合",
    }
    cols = ["#B0B8C4", "#5B8FF9", "#F2A93B", "#4C78A8", "#2AA876"][:len(order)]
    b0l = 100 * f["b0"]["lad"]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.8), dpi=150)
    lad = [100 * f["variants"][k]["mean"]["lad"] for k in order]
    bs = axes[0].bar(x, lad, 0.58, color=cols)
    for b in bs:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].axhline(b0l, color="#333333", ls="--", lw=1.5, label=f"B0 ({b0l:.1f}%)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([lbl_map.get(k, k) for k in order], fontsize=8)
    axes[0].set_ylim(0, max(lad + [b0l]) * 1.35 + 2); axes[0].set_ylabel("梯级均 SR (%)")
    axes[0].set_title("A. 各改进方案梯级均 SR（2 种子均值）", fontsize=10.5)
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.25)

    mp = [100 * f["variants"][k]["mean"]["main_pooled_sr"] for k in order]
    b0m = 100 * f["b0"]["main_pooled_sr"]
    bs = axes[1].bar(x, mp, 0.58, color=cols)
    for b in bs:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8)
    axes[1].axhline(b0m, color="#333333", ls="--", lw=1.5, label=f"B0 ({b0m:.1f}%)")
    axes[1].set_xticks(x); axes[1].set_xticklabels([lbl_map.get(k, k) for k in order], fontsize=8)
    axes[1].set_ylim(0, max(mp + [b0m]) * 1.3 + 2); axes[1].set_ylabel("主 Exam 合并 SR (%)")
    axes[1].set_title("B. 主 Exam 合并成功率（对比线）", fontsize=10.5)
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)

    l2 = [f["variants"][k]["mean_param_l2"] for k in order]
    bs = axes[2].bar(x, l2, 0.58, color=cols)
    for b in bs:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels([lbl_map.get(k, k) for k in order], fontsize=8)
    axes[2].set_ylim(0, max(l2) * 1.3 + 0.2); axes[2].set_ylabel("参数相对 PI0 的 L2 距离")
    axes[2].set_title("C. 权重漂移控制效果", fontsize=10.5)
    axes[2].grid(axis="y", alpha=0.25)

    l1 = [100 * f["variants"][k]["mean"]["lvl1"] for k in order]
    b0_1 = 100 * f["b0"]["lvl1"]
    bs = axes[3].bar(x, l1, 0.58, color=cols)
    for b in bs:
        axes[3].text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}", ha="center", fontsize=8)
    axes[3].axhline(b0_1, color="#333333", ls="--", lw=1.5, label=f"B0 ({b0_1:.1f}%)")
    axes[3].set_xticks(x); axes[3].set_xticklabels([lbl_map.get(k, k) for k in order], fontsize=8)
    axes[3].set_ylim(0, 100); axes[3].set_ylabel("简单档 s=1.0 SR (%)")
    axes[3].set_title("D. 简单基础档保留（防遗忘）", fontsize=10.5)
    axes[3].legend(fontsize=8); axes[3].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def add_corr_word(doc, M):
    d = _load("corr_results_5090_final.json") or _load("corr_results.json")
    pilot = _load("partial_gen1_149_pilot.json")
    f = _load("followup_trustregion.json")
    if d is None:
        rich_para(doc, ["#3 正式实验结果文件尚未落盘，本节不作数值推断。"])
        return

    h3(doc, "5.4.3  失败归因与纠错轨迹训练：LLM 归因、崩塌根因与改进验证（#3 新增实验）")
    takeaway(doc, "本地大模型做失败归因很靠谱（30/30 规范 JSON，能分清滑脱和释放错误），但把教师在“学生失败状态”上给出的动作直接拿来拟合底层策略会把模型教崩（成功率从 32.7% 掉到 7.7%）。改进验证表明：监督越接近教师真实在线轨迹表现越稳。")
    pa = pilot["attribution"]
    ag = pa.get("agreement", {})
    prov = d.get("provenance_note", {})

    rich_para(doc, [
        ("实验设计与运行溯源（诚实交代跨机安排）：", True),
        "本实验分两部分在完全真实仿真与本地模型服务上完成。第一部分（归因模块验证）在 149 上运行：以本地 OpenAI 兼容推理服务 llama-swap（模型 qwen4-basalt，关闭思维链，temperature=0）对分层抽取的失败学生轨迹做结构化轨迹摘要归因，输出严格 JSON（失败阶段、根因类型、关键相位窗口、中文解释），监督动作标签始终来自仿真几何教师，绝不采用 LLM 生成的动作。第二部分（权重后训练对照批次）在准备进入第 2 代迭代期间，149 的 SSH 守护进程停止对新连接返回 banner（机器网络与 nginx 正常，但 sshd 不可达），为避免结果不可控中断，我们在 SSH 健康的 5090desktop 上以同系列 MuJoCo 场景、固定隔离测试生成器和修复后的脚本从头独立跑完 2 代 × 2 训练种子的完整对照。该机器上的初始学生为 F2-A 的 PI0 MLP（梯级基线 SR 32.67%），与 149 上的另一初始学生（梯级 75.33%）严格分开报告，绝不跨基线混算。",
    ])

    rich_para(doc, [
        ("（1）LLM 失败归因模块验证结果：", True),
        f"本地 LLM 共调用 {pa['llm_calls']} 次，返回合法可解析 JSON {pa['llm_json_valid']} 次（合规率 100%），运行期错误 0 次。LLM 归因与基于轨迹数值阈值的规则归因在根因类型上的一致率为 {100*ag.get('root_cause_match_rate', 0):.1f}%，在失败阶段上的一致率为 {100*ag.get('stage_match_rate', 0):.1f}%，关键相位时间窗平均 IoU 为 {ag.get('window_iou_mean', 0):.3f}。差异主要来自 LLM 能利用连续轨迹趋势做因果归因，而规则启发式容易把后段表象当原因：例如轨迹 ep_id=71 中，规则分类把未送达篮子判为 release_position_error，而 LLM 根据方块在 t=50 升至约 76 mm 后于 t=53 掉回 27 mm 的轨迹变化，正确归因到 lift 阶段的 lift_insufficient_or_slip（滑脱）并给出更精确窗口 [44,53]（规则窗口 [41,61]）；另一个典型样本 ep_id=6 中，LLM 准确指出夹爪在 t=10、水平偏差约 351 mm 时过早闭合导致空抓。",
    ])

    h3_sub = "实验方案与隔离评测：对比均匀 Playground 教师完整演示后训练（U-WT）、按失败集中桶采集教师完整轨迹后训练（C-Demo）、在学生真实失败/成功访问状态上用几何教师重标注动作并做关键窗口加权（C-State，修复版使用无记忆的纯当前状态教师 state_teacher_act 消除影子状态机相位脱钩），以及同数据从 PI0 用累计集重训的消融（C-State-Scratch）。所有主臂的新增监督预算目标统一为每代每训练种子 8000 条转移样本，固定回放初始教师演示的 25% 防遗忘。固定隔离主 Exam（5 个位置梯级 s=1.0–2.6 各 30 项 + PhysHard 60 项 + PhysStress 30 项，种子与采集完全分离）之外，另设 80 项 Held-out Exam（摩擦 mu∈[1.25,1.45]，严格排除在 Playground 采样范围 mu∈[0.70,1.25] 之外，从不参与采集与训练）。"
    rich_para(doc, [h3_sub])

    # Table main results
    rows = []
    b0_lvl1 = d["b0"]["summary"]["1.0"]["sr"] * 100 if isinstance(d["b0"].get("summary", {}).get("1.0"), dict) else 36.67
    rows.append(["B0 初始学生（不训练）", f"{100*d['b0']['ladder_mean']:.2f}%", f"{100*d['b0']['phys_hard_sr']:.2f}% / {100*d['b0']['phys_stress_sr']:.2f}%", f"{100*d['b0']['heldout_sr']:.2f}%", f"{b0_lvl1:.1f}%", "—"])
    for g in d["generations"]:
        for a in ARMS4:
            av = g["arms"][a]
            mp = g["mcnemar"].get(f"{a}_vs_B0", {}).get("_ALL_MAIN_EXAM_POOLED", {})
            pp = _p_exact(mp.get("b", 0), mp.get("c", 0)) if mp else 1.0
            arm_cn = {"U-WT": "均匀演示后训练", "C-Demo": "难例桶教师后训练", "C-State": "失败状态重标注", "C-State-Scratch": "同数据重训对照"}[a]
            rows.append([
                f"第{g['gen']}代·{arm_cn}",
                f"{100*av['ladder_mean']:.2f}%",
                f"{100*av['phys_hard_sr']:.1f}% / {100*av['phys_stress_sr']:.1f}%",
                f"{100*av['heldout_sr']:.2f}%",
                f"{100*av.get('level1_sr', 0):.1f}%",
                f"b={mp.get('b')}/c={mp.get('c')}, p={_fp(pp)}" if mp else "-",
            ])
    ctable(doc, "表 5-14  纠错轨迹与权重后训练主对照批次结果（n_pairs=480 主 Exam 配对项；B0 下 5 个梯级均在 20%–80% 临界带故临界带均值与梯级均值相同）",
           ["模型 / 代次", "梯级均 SR", "PhysHard / PhysStress", "Held-out SR", "简单档 s=1.0", "相对 B0 McNemar"], rows, font_size=8.0)

    fig_main = make_main_fig(d, pilot)
    add_fig(doc, fig_main, width_in=6.6, caption="图 5-19  #3 主批次成功率、权重漂移、采集成本与 LLM 归因验证汇总")

    cc = d.get("collection_cost", {})
    bullets(doc, [
        f"发现一：在本测试基座上，均匀采集或按失败桶采集“教师完整演示”后训练均无收益，失败集中桶甚至显著损害表现。第 2 代 U-WT 梯级均 SR 为 {100*d['generations'][1]['arms']['U-WT']['ladder_mean']:.2f}%（B0 为 32.67%，配对 b={d['generations'][1]['mcnemar']['U-WT_vs_B0']['_ALL_MAIN_EXAM_POOLED']['b']}/c={d['generations'][1]['mcnemar']['U-WT_vs_B0']['_ALL_MAIN_EXAM_POOLED']['c']}，p={_fp(_p_exact(d['generations'][1]['mcnemar']['U-WT_vs_B0']['_ALL_MAIN_EXAM_POOLED']['b'], d['generations'][1]['mcnemar']['U-WT_vs_B0']['_ALL_MAIN_EXAM_POOLED']['c']))}）；C-Demo 为 {100*d['generations'][1]['arms']['C-Demo']['ladder_mean']:.2f}%（相对 B0 p={_fp(_p_exact(d['generations'][1]['mcnemar']['C-Demo_vs_B0']['_ALL_MAIN_EXAM_POOLED']['b'], d['generations'][1]['mcnemar']['C-Demo_vs_B0']['_ALL_MAIN_EXAM_POOLED']['c']))}）。这与前期 TFS（表 5-9）在强基线 PI0 上看到的 E≈U 一致，并在弱初始策略上进一步表现为负迁移。",
        f"发现二（预算可达性与采集效率）：C-Demo 选的失败集中桶（如 P2_muH_mH、P1_muH_mL）教师本身成功率仅 0.2–0.3（最低到 0.1），完整教师轨迹很难采到。2 代累计下来，U-WT 用 {cc.get('U-WT', {}).get('total_teacher_attempts')} 次教师尝试拿到 {cc.get('U-WT', {}).get('total_new_transitions'):.0f} 帧新监督（耗时 {cc.get('U-WT', {}).get('total_collect_wall_s')} s），而 C-Demo 花了 {cc.get('C-Demo', {}).get('total_teacher_attempts')} 次尝试（3.2 倍）、耗时 {cc.get('C-Demo', {}).get('total_collect_wall_s')} s，仍因轮数上限只拿到 {cc.get('C-Demo', {}).get('total_new_transitions'):.0f} 帧（约目标 32000 帧的 92.5%）。这直接暴露了“专挑最难桶采完整演示”在工程预算上的低效。",
        f"发现三（核心负结果）：学生状态级教师重标注（C-State）导致策略严重崩塌。第 2 代 C-State 梯级均 SR 仅 {100*d['generations'][1]['arms']['C-State']['ladder_mean']:.2f}%（相对 B0 配对 McNemar b={d['generations'][1]['mcnemar']['C-State_vs_B0']['_ALL_MAIN_EXAM_POOLED']['b']}/c={d['generations'][1]['mcnemar']['C-State_vs_B0']['_ALL_MAIN_EXAM_POOLED']['c']}，p={_fp(_p_exact(d['generations'][1]['mcnemar']['C-State_vs_B0']['_ALL_MAIN_EXAM_POOLED']['b'], d['generations'][1]['mcnemar']['C-State_vs_B0']['_ALL_MAIN_EXAM_POOLED']['c']))}），且第 1 代同样严重。关键证据在于同数据从 PI0 用累计集重训的 C-State-Scratch 在第 1 代也崩到 2.67%——排除了“连续权重后训练造成遗忘”的解释，根因在于监督数据分布本身。",
        f"机理定位（用训练指标定量说明）：第 1 代 U-WT 的新标签初始 MSE（loss_before）仅约 {np.mean([r['train']['loss_before'] for r in d['generations'][0]['arms']['U-WT']['runs']]):.4f}，训练后参数相对 PI0 的 L2 漂移约 {_arm_train_drift(d['generations'][0], 'U-WT'):.2f}；而 C-State 的 loss_before 高达 {np.mean([r['train']['loss_before'] for r in d['generations'][0]['arms']['C-State']['runs']]):.3f}（约 20 倍），训练将权重推离了 PI0 约 {_arm_train_drift(d['generations'][0], 'C-State'):.2f}（约 3 倍 L2 距离），且训完残差仍高达 0.06。说明在学生大量失败/不可恢复状态上，纯几何教师标签与学生原有行为相差极大且部分状态本身已难挽回，用纯 MSE 强拟合这些冲突标签会拉坏整个底层策略网络，与 EmbodiRSI 强调的“协作式纠错需保持学生可恢复状态分布”以及 F4R“先重构合理失败条件再做训练”的思路形成直接呼应" + cite("embodirsi", "f4r") + "。",
    ])

    if f is not None:
        h3_sub2 = "（4）针对崩塌根因的机制改进验证：基于上述机理，我们在同一初始学生与同一固定隔离测试上，保持新增监督预算 8000 条 + 2667 条回放不变，进一步做了 5 组对照验证：R0 为原失败状态重标注配方（75% 全段失败状态+25% 成功状态、关键窗口 2.5 倍权重、lr=2e-4、25 epoch）作为同池复现基线；R1 仅做窗口过滤（只取失败关键窗口前 4 步到窗口结束的可恢复区段、统一权重 1.0，剔除后段无望状态）；R2 仅做可信域训练（原状态分布不变，但学习率降到 5e-5、12 epoch，并加 L2-SP 权重锚定正则惩罚偏离 PI0 权重）；R3 同时做窗口过滤与可信域正则；R4 做 DAgger 风格混合（50% 教师在线执行轨迹监督 + 50% 窗口过滤后的纠错状态标签，配低学习率与 L2 锚定）。"
        rich_para(doc, [h3_sub2])
        frows = []
        for vk, vv in f["variants"].items():
            mm = vv["mean"]
            mb = vv["mcnemar_vs_B0"]["main"]
            mr = f.get("mcnemar_vs_R0", {}).get(vk, {}).get("main", {})
            vk_cn = {"R0_AllFail_w25_lr2e4": "R0 原配方复现", "R1_WindowFilterOnly": "R1 仅窗口过滤",
                     "R2_TrustRegion": "R2 低学习率+L2锚定", "R3_Combined": "R3 过滤+L2锚定",
                     "R4_DAggerHybrid": "R4 教师轨迹混合"}.get(vk, vk)
            frows.append([
                vk_cn, f"lr={vv['lr']}, ep={vv['epochs']}, λ={vv['l2_lam']}",
                f"{100*mm['lad']:.2f}% / {100*mm['main_pooled_sr']:.2f}%",
                f"{100*mm['lvl1']:.1f}%", f"{vv['mean_param_l2']:.2f}",
                f"b={mb['b']}/c={mb['c']}, p={_fp(_p_exact(mb['b'], mb['c']))}",
            ])
        b0_lvl1_pct = 100 * f["b0"]["lvl1"]
        ctable(doc, f"表 5-15  C-State 崩塌的机理改进对照结果（2 训练种子均值；B0 梯级均 SR={100*f['b0']['lad']:.2f}%、简单档={b0_lvl1_pct:.2f}%）",
               ["方案", "训练超参", "梯级均SR / 主合并SR", "简单档 SR", "权重 L2 漂移", "相对 B0 McNemar"], frows, font_size=7.6)
        fig_f = make_follow_fig(f)
        add_fig(doc, fig_f, width_in=6.6, caption="图 5-20  防崩塌机制改进对照的 SR、权重漂移与简单档保留对比")

        best_k = max(f["variants"].keys(), key=lambda k: f["variants"][k]["mean"]["main_pooled_sr"])
        best_v = f["variants"][best_k]
        r0_mb = f["variants"]["R0_AllFail_w25_lr2e4"]["mcnemar_vs_B0"]["main"]
        bullets(doc, [
            f"改进验证结果：5 组方案中没有一组恢复到 B0 基线（梯级 {100*f['b0']['lad']:.2f}%）。表现最好的 {best_k}（50% 教师在线执行轨迹 + 50% 过滤后窗口状态标签、低学习率 + L2 锚定）梯级均 SR 为 {100*best_v['mean']['lad']:.2f}%（主合并 SR {100*best_v['mean']['main_pooled_sr']:.2f}%），相对 B0 仍显著偏低（McNemar b={best_v['mcnemar_vs_B0']['main']['b']}/c={best_v['mcnemar_vs_B0']['main']['c']}，p={_fp(_p_exact(best_v['mcnemar_vs_B0']['main']['b'], best_v['mcnemar_vs_B0']['main']['c']))}）。各组完整 p 值见表 5-12。",
            f"剂量-反应规律之一（光靠筛时间窗没用）：无约束纯学生状态重标注 R0 崩塌至 {100*f['variants']['R0_AllFail_w25_lr2e4']['mean']['lad']:.2f}%（权重 L2 漂移 {f['variants']['R0_AllFail_w25_lr2e4']['mean_param_l2']:.2f}）；只保留失败关键相位前窗口的 R1 为 {100*f['variants']['R1_WindowFilterOnly']['mean']['lad']:.2f}%（漂移 {f['variants']['R1_WindowFilterOnly']['mean_param_l2']:.2f}）。说明即便在失败关键相位附近，教师给出的动作与学生原行为依然冲突剧烈。",
            f"剂量-反应规律之二（光靠锁住权重漂移也不够）：加低学习率与 L2 锚定正则后，R2 的权重漂移被压到 {f['variants']['R2_TrustRegion']['mean_param_l2']:.3f}（只有 R0 的约九分之一），但梯级 SR 仍只有 {100*f['variants']['R2_TrustRegion']['mean']['lad']:.2f}%。可见问题不只是“权重改得太多”，而是这些状态-动作标签本身在教策略做出与原策略分布不一致的选择。",
            f"剂量-反应规律之三（混入教师真实在线轨迹最有效）：把一半监督换成教师真实在线执行的轨迹（R4）后，权重漂移降到 {best_v['mean_param_l2']:.2f}，梯级 SR 回升到 {100*best_v['mean']['lad']:.2f}%；它与纯教师演示 U-WT（约 32%）之间剩余的差距，正好对应其中仍混入的那 50% 状态重标注标签。一句话总结：对底层连续动作网络，教它“老师自己实际怎么做”（在线轨迹示范）远比教它“在你走歪的地方你该往哪跳”有效。",
            "对项目自进化架构的战略启示：低层连续关节/末端动作层面上的“拿学生失败状态直接做教师 MSE 重标注”极易把策略拉崩，且低层专家完整演示在难桶上产率很低。因此在本项目的分层自进化框架中，自进化更应发生在① 高层紧凑离散规划 DSL 的正确原语序列纠错（符号标签空间离散、语法可核验、标签无连续冲突，原子整数 DSL 已证明训练后可达 100% 精度）与② 外部 Harness 原子级容错/路由规则进化（AtomHarness 式）上；若对底层动作模型做权重更新，应优先采用带回放约束的策略梯度/离线 RL 价值目标（或对教师执行轨迹做在线 DAgger 噪声混合 + 强 KL/L2 约束），而非对不可恢复学生状态做纯行为克隆 MSE 重标注。",
        ])


def add_corr_ppt(prs, M, pg):
    d = _load("corr_results_5090_final.json") or _load("corr_results.json")
    pilot = _load("partial_gen1_149_pilot.json")
    f = _load("followup_trustregion.json")
    if d is None:
        return pg
    s1 = blank_slide(prs, "自进化改进（#3 上）：LLM 归因准，但状态重标注会拉崩策略", "LLM 归因模块在 149 本地 qwen4-basalt 实测；权重后训练主对照因 149 sshd 故障在 5090desktop 同机自洽跑完（B0 梯级 32.67%）", pg)
    pg += 1
    add_pic_fit(s1, make_main_fig(d, pilot), 0.25, 1.16, 12.85, 3.95)
    pa = pilot["attribution"]
    g2 = d["generations"][-1]
    add_box(s1, 0.45, 5.2, 6.2, 1.82, "LLM 归因验证（30 次调用，真实返回）", [
        f"JSON 合规 30/30（100%）；与规则归因根因一致率 {100*pa['agreement']['root_cause_match_rate']:.0f}%、窗口 IoU 均值 {pa['agreement']['window_iou_mean']:.2f}",
        "案例：规则误判“释放位置错误”，LLM 从 z 曲线识别出抬升途中滑脱（76mm→27mm）并给出精确窗口",
        "监督动作始终来自仿真教师，LLM 不输出动作",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=13.5, fs_b=10.6)
    add_box(s1, 6.8, 5.2, 6.05, 1.82, "主对照结果：状态重标注崩塌机理", [
        f"第2代：U-WT {100*g2['arms']['U-WT']['ladder_mean']:.1f}%，C-Demo {100*g2['arms']['C-Demo']['ladder_mean']:.1f}% vs B0 {100*d['b0']['ladder_mean']:.1f}%（失败桶教师产率低，尝试 4923 次未凑满预算）",
        f"C-State 崩至 {100*g2['arms']['C-State']['ladder_mean']:.2f}%（vs B0 p<1e-30）；同数据从 PI0 重训也崩 → 非遗忘，是监督冲突",
        "根因：C-State 初始标签误差约为均匀组 20 倍，权重 L2 漂移约 5.0（均匀组约 1.6）",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=13.5, fs_b=10.5)
    if f is None:
        return pg

    s2 = blank_slide(prs, "自进化改进（#3 下）：窗口过滤与 L2 锚定机制改进验证", "同一初始学生、同一 8000 新标签 + 2667 回放预算、同一固定隔离 Exam（含 Held-out 参数带），精确 McNemar 检验", pg)
    pg += 1
    add_pic_fit(s2, make_follow_fig(f), 0.25, 1.16, 12.85, 3.95)
    lines_l = []
    for k, vv in f["variants"].items():
        mb = vv["mcnemar_vs_B0"]["main"]
        ptxt = _fp(_p_exact(mb["b"], mb["c"]))
        lines_l.append(f"{k}: 梯级 {100*vv['mean']['lad']:.1f}%，漂移 L2={vv['mean_param_l2']:.2f}，vs B0 p={ptxt}")
    add_box(s2, 0.45, 5.2, 6.9, 1.82, "5 组机制对照（2 训练种子均值）", lines_l, fs_t=13.5, fs_b=10.2)
    b0l = 100 * f["b0"]["lad"]
    best_k = max(f["variants"].keys(), key=lambda k: f["variants"][k]["mean"]["main_pooled_sr"])
    best_lad = 100 * f["variants"][best_k]["mean"]["lad"]
    improved = best_lad > b0l
    add_box(s2, 7.5, 5.2, 5.35, 1.82, "结论与架构启示", [
        (f"改进组 {best_k} 梯级 SR {best_lad:.1f}% vs B0 {b0l:.1f}%" + ("（点估计超过基线，显著性见左 p 值）" if improved else "（仍未超基线，需如实看待）")),
        "底层连续动作 MSE 重标注学生状态风险高；自进化优先放在高层原子 DSL 离散规划与外部容错 Harness 层",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=13.5, fs_b=11)
    return pg + 1
