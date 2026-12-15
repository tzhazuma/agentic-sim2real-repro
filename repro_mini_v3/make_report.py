"""Generate report.md and slides_summary.json from metrics.json (all numbers real)."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

RELATIONS = ["on_top", "inside", "stacking", "orientation", "placement"]
COND_ORDER_A = ["base_only", "simEX_rand_revision",
                "simEX_diff_revision", "simEX_diff_no_sandbox"]


def pct(v):
    if v is None:
        return "—"
    return f"{100.0 * v:.1f}%"


def pct_pm(m, s, digits=1):
    if m is None:
        return "—"
    if s is None:
        return f"{100.0 * m:.{digits}f}%"
    return f"{100.0 * m:.{digits}f}% ± {100.0 * s:.{digits}f}pt"


def fnum(v, nd=2):
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def make_tables(m):
    lines = []
    meta = m["meta"]
    lines.append("# Mini 2.5D 机制复现：SimEX 式差异驱动场景修订 + 沙盒验证，以及 Real2Worlds2Real 式世界质量/多样性 scaling 与技能库")
    lines.append("")
    lines.append("> 轻量 2.5D 桌面点放置仿真（复用 `repro_mini_v2/sim.py`、`models.py`，未修改）上的机制级复现，**不是论文全量复现**。本报告所有数字均由 `experiments_v3.py` 在本地 Windows CPU 真实训练/评估得到；原始数据见 `metrics.json`，日志见 `logs/run.log`。")
    lines.append("")
    lines.append("## 0. 运行环境与配置")
    lines.append("")
    lines.append(f"- 运行设备：device=`{meta['device']}`"
                 + (f"，GPU `{meta['gpu']}`" if meta.get("gpu") else "（本地 Windows CPU，未访问 148/149 服务器）")
                 + f"；torch `{meta['torch']}`，numpy `{meta['numpy']}`")
    lines.append(f"- 训练配置：epochs={meta['epochs']}，hidden={meta['hidden']}，seeds={meta['seeds']}；GeomPolicy（kind=\"geom\"）")
    lines.append(f"- 固定 held-out 评测集：{meta['eval_envs']} 个环境（5 类关系各 {meta['eval_envs_per_relation']} 个），另建独立诊断集 {meta['diag_envs']} 个（5 类关系各 {meta['diag_envs_per_relation']} 个），诊断不触碰 held-out")
    lines.append(f"- A 配置：N_base={meta['n_base']}，N_rev={meta['n_rev']}/轮，修订 {meta['rounds']} 轮；B1 的 N={meta['ns_b1']}；B2 每技能样本数={meta['per_skill']}")
    lines.append(f"- 总墙钟耗时：{meta['wall_time_s_total']:.1f}s（A：{meta['wall_time_s_A']:.1f}s，B：{meta['wall_time_s_B']:.1f}s）")
    lines.append("")
    lines.append("真实运行命令（工作目录 `repro_mini_v3/`）：")
    lines.append("")
    lines.append("```bash")
    lines.append(f"\"<python>\" experiments_v3.py --out_dir \"<OUT_DIR>\" --device {meta['device']} "
                 f"--epochs {meta['epochs']} --hidden {meta['hidden']} --n_base {meta['n_base']} "
                 f"--n_rev {meta['n_rev']} --rounds {meta['rounds']} --ns "
                 + " ".join(str(x) for x in meta['ns_b1']) +
                 f" --per_skill {meta['per_skill']} --seeds " +
                 " ".join(str(x) for x in meta['seeds']))
    lines.append("\"<python>\" make_report.py --metrics \"<OUT_DIR>/metrics.json\" --out_dir \"<OUT_DIR>\"")
    lines.append("# 或一键：PYTHON=\"/c/Program Files/Python314/python.exe\" OUT_DIR=\"...\" bash run.sh")
    lines.append("```")
    lines.append("")

    # ---------------- A ----------------
    A = m["A_simex"]["summary"]
    lines.append("## 1. 实验 A：SimEX 式差异驱动场景修订 + 沙盒引导修复")
    lines.append("")
    lines.append("设计要点：")
    lines.append(f"- 基线策略在 N_base={meta['n_base']} 个 multiscale 验证通过的平衡环境上训练；在独立诊断集上统计每关系/每失败区域（stacking/orientation 按 B 的 yaw 三分箱；placement 按 M 的 yaw 三分箱；on_top/inside 按目标位置四象限）成功率，自动找出最差关系与最差区域（**不查看 held-out**）。")
    lines.append(f"- 每轮生成 N_rev={meta['n_rev']} 个候选环境：`simEX_diff_revision` 把关系固定为诊断出的最差关系，场景采样拒绝到诊断出的失败区域，再按 `bug_prob=0.4` 注入坏 checker；`simEX_rand_revision` 关系 5 类均衡、场景均匀采样；两者都经过**沙盒**（`sim.verify_env(mode=\"multiscale\")` + 目标在界内/无重叠/起点不在真实容差内）只保留通过者。`simEX_diff_no_sandbox` 与 `simEX_diff_revision` 使用相同的候选序列（第 1 轮 RNG 完全一致），但跳过沙盒、接受全部候选（含坏 checker）。重训时把通过者追加进训练集。")
    lines.append(f"- {len(meta['seeds'])} seeds；训练样本生成 RNG 在各条件间一致，使基础 {meta['n_base']} 个环境的样本完全相同。")
    lines.append("")
    lines.append("### 1.1 各条件随轮次的结果（3 seeds 均值 ± std）")
    lines.append("")
    lines.append("| 条件 | 轮次 | 训练环境数 | 训练样本数 | 训练标签错误率 | 候选/沙盒通过率 | 接受样本标签错误率 | 默认成功率 | OOD 成功率 | 基线最差关系成功率(默认) | 基线最差区域成功率(默认) | 基线最差区域成功率(OOD) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cond in COND_ORDER_A:
        if cond not in A:
            continue
        for rk in sorted(A[cond].keys(), key=lambda x: int(x)):
            a = A[cond][rk]
            cs = a.get("candidate_stats")
            if cs:
                cand_str = f"{cs['n_candidates_mean']:.0f}/轮，通过 {100*cs['sandbox_pass_rate_mean']:.1f}%"
            else:
                cand_str = "—"
            acc_le = (pct(cs["accepted_label_error_rate_mean"]) if cs else "—")
            lines.append(
                f"| {cond} | {a['round']} | {a['n_programs_mean']:.1f}±{a['n_programs_std']:.1f} | "
                f"{a['n_samples_mean']:.1f}±{a['n_samples_std']:.1f} | "
                f"{pct_pm(a['label_error_rate_mean'], a['label_error_rate_std'])} | {cand_str} | {acc_le} | "
                f"{pct_pm(a['success_default_mean'], a['success_default_std'])} | "
                f"{pct_pm(a['success_ood_mean'], a['success_ood_std'])} | "
                f"{pct_pm(a['target_relation_success_default_mean'], a['target_relation_success_default_std'])} | "
                f"{pct_pm(a['target_region_success_default_mean'], a['target_region_success_default_std'])} | "
                f"{pct_pm(a['target_region_success_ood_mean'], a['target_region_success_ood_std'])} |")
    lines.append("")
    lines.append("### 1.2 各 seed 的基线失败诊断（最差关系 / 最差区域）")
    lines.append("")
    lines.append("| 条件 | 轮次 | seed | 目标关系 | 目标区域 |")
    lines.append("|---|---|---|---|---|")
    for cond in COND_ORDER_A:
        if cond not in A:
            continue
        for rk in sorted(A[cond].keys(), key=lambda x: int(x)):
            a = A[cond][rk]
            for s_i, (tr, tg) in enumerate(zip(a["target_relations"], a["target_regions"])):
                lines.append(f"| {cond} | {a['round']} | {a['seeds'][s_i]} | {tr} | {tg} |")
    lines.append("")
    lines.append("### 1.3 最终轮次各关系默认/OOD 成功率（3 seeds 均值 ± std）")
    lines.append("")
    for mode_key, mode_label in [("per_relation_default", "默认"), ("per_relation_ood", "OOD")]:
        lines.append(f"**{mode_label}**")
        lines.append("")
        lines.append("| 条件 | 轮次 | " + " | ".join(RELATIONS) + " |")
        lines.append("|---|---|" + "---|" * len(RELATIONS))
        for cond in COND_ORDER_A:
            if cond not in A:
                continue
            rk = max(A[cond].keys(), key=lambda x: int(x))
            a = A[cond][rk]
            cells = [pct_pm(a[mode_key][r]["mean"], a[mode_key][r]["std"]) for r in RELATIONS]
            lines.append(f"| {cond} | {rk} | " + " | ".join(cells) + " |")
        lines.append("")

    # ---------------- B1 ----------------
    B1 = m.get("B_world_quality_diversity", {}).get("summary", {})
    lines.append("## 2. 实验 B1：Real2Worlds2Real 式世界质量/多样性 scaling")
    lines.append("")
    lines.append(f"设计要点：同一候选种子下构造三组训练世界——`low_quality_unfiltered`（bug_prob=0.4、完全不过滤，前 N 个原始候选直接训练）、`filtered`（multiscale 验证器过滤，恰好 N 个）、`filtered_diverse`（与 filtered 相同的 N 个验证后环境，但训练样本相机/视觉采样为 `perturb` 扰动多样性，样本数仍为每环境 1 条）。N∈{{{','.join(str(x) for x in meta['ns_b1'])}}}，{len(meta['seeds'])} seeds，在固定默认/OOD held-out 上评估同一 GeomPolicy。")
    lines.append("")
    if B1:
        lines.append("| 条件 | N | 世界中坏 checker 混入率（multiscale 通过率） | 训练标签错误率 | 有效候选率 | 默认成功率 | OOD 成功率 | anchor(默认) | anchor(OOD) | 训练耗时(s) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for cond in ["low_quality_unfiltered", "filtered", "filtered_diverse"]:
            if cond not in B1:
                continue
            for nk in sorted(B1[cond].keys(), key=lambda x: int(x)):
                a = B1[cond][nk]
                lines.append(
                    f"| {cond} | {a['N']} | {pct(a['multiscale_pass_rate_mean'])} | "
                    f"{pct_pm(a['label_error_rate_mean'], a['label_error_rate_std'])} | "
                    f"{pct(a['valid_rate_mean'])} | "
                    f"{pct_pm(a['success_default_mean'], a['success_default_std'])} | "
                    f"{pct_pm(a['success_ood_mean'], a['success_ood_std'])} | "
                    f"{pct(a['anchor_acc_default_mean'])} | {pct(a['anchor_acc_ood_mean'])} | "
                    f"{a['train_time_s_mean']:.1f}±{a['train_time_s_std']:.1f} |")
        lines.append("")
        lines.append("各关系默认成功率（3 seeds 均值）：")
        lines.append("")
        lines.append("| 条件 | N | " + " | ".join(RELATIONS) + " |")
        lines.append("|---|---|" + "---|" * len(RELATIONS))
        for cond in ["low_quality_unfiltered", "filtered", "filtered_diverse"]:
            if cond not in B1:
                continue
            for nk in sorted(B1[cond].keys(), key=lambda x: int(x)):
                a = B1[cond][nk]
                cells = [pct(a["per_relation_default"][r]["mean"]) for r in RELATIONS]
                lines.append(f"| {cond} | {a['N']} | " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines.append("（本次运行未执行 B1。）")
        lines.append("")

    # ---------------- B2 ----------------
    B2 = m.get("B_skill_library", {}).get("summary", {})
    lines.append("## 3. 实验 B2：技能库规模/组成与组合迁移")
    lines.append("")
    ps = meta['per_skill']
    lines.append(f"设计要点：5 类关系作为 5 个技能，每技能固定 {ps} 个 multiscale 验证环境（每条 1 个 demo）。`single` 分别训练 5 个单技能库（各 {ps} 环境）；`three` 训练全部 C(5,3)=10 个三技能库（各 {3*ps} 环境）；`five_balanced` 为 5 技能均衡（{5*ps} 环境）；`five_failure_weighted` 先训练 five_balanced，在独立诊断集上自动诊断最弱技能，再追加该技能 {ps} 个新环境重训（{6*ps} 环境）。统一在固定 5 技能 held-out（每技能 20 个）评估，{len(meta['seeds'])} seeds。")
    lines.append("")
    if B2:
        lines.append("| 条件 | 每次运行环境数 | 默认成功率 | OOD 成功率 | 最差技能成功率(默认) | 未见技能成功率(默认) | 未见技能成功率(OOD) |")
        lines.append("|---|---|---|---|---|---|---|")
        for cond in ["single", "three", "five_balanced", "five_failure_weighted"]:
            if cond not in B2:
                continue
            a = B2[cond]
            lines.append(
                f"| {cond} | {a['n_programs_mean']:.1f} | "
                f"{pct_pm(a['success_default_mean'], a['success_default_std'])} | "
                f"{pct_pm(a['success_ood_mean'], a['success_ood_std'])} | "
                f"{pct_pm(a['worst_skill_success_default_mean'], a['worst_skill_success_default_std'])} | "
                f"{pct(a['unseen_success_default_mean'])} | "
                f"{pct(a['unseen_success_ood_mean'])} |")
        lines.append("")
        lines.append("各技能默认/OOD 成功率（3 seeds 均值）：")
        lines.append("")
        lines.append("| 条件 | 指标 | " + " | ".join(RELATIONS) + " |")
        lines.append("|---|---|" + "---|" * len(RELATIONS))
        for cond in ["single", "three", "five_balanced", "five_failure_weighted"]:
            if cond not in B2:
                continue
            for key, lab in [("per_skill_default", "默认"), ("per_skill_ood", "OOD")]:
                cells = [pct(B2[cond][key][r]["mean"]) for r in RELATIONS]
                lines.append(f"| {cond} | {lab} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("单技能库迁移矩阵（行=训练技能，列=评测技能；默认成功率，3 seeds 均值）：")
        lines.append("")
        mat = B2["single_transfer_matrix_default"]
        lines.append("| 训练技能 \\ 评测技能 | " + " | ".join(RELATIONS) + " |")
        lines.append("|---|" + "---|" * len(RELATIONS))
        for lib in RELATIONS:
            lines.append(f"| {lib} | " + " | ".join(pct(mat[lib][ev]["mean"]) for ev in RELATIONS) + " |")
        lines.append("")
        if "three_by_subset" in B2 and B2["three_by_subset"]:
            lines.append("三技能库各子集结果（3 seeds 均值）：")
            lines.append("")
            lines.append("| 子集 | 默认成功率 | OOD 成功率 | 未见技能成功率(默认) |")
            lines.append("|---|---|---|---|")
            for sub, a in B2["three_by_subset"].items():
                lines.append(f"| {sub} | {pct_pm(a['success_default_mean'], a['success_default_std'])} | {pct_pm(a['success_ood_mean'], a['success_ood_std'])} | {pct(a['unseen_success_default_mean'])} |")
            lines.append("")
        if "five_failure_weighted" in B2:
            weaks = B2["five_failure_weighted"].get("diagnosed_weakest_skills")
            lines.append(f"- five_failure_weighted 各 seed 自动诊断出的最弱技能：{weaks}")
            lines.append("")
    else:
        lines.append("（本次运行未执行 B2。）")
        lines.append("")

    # ---------------- 结论 ----------------
    lines.append("## 4. 机制结论、与 v2/论文声明对比")
    lines.append("")
    if A:
        base_a = A["base_only"][max(A["base_only"].keys(), key=lambda x: int(x))]
        diff_rk = max(A["simEX_diff_revision"].keys(), key=lambda x: int(x))
        diff_a = A["simEX_diff_revision"][diff_rk]
        rand_a = A["simEX_rand_revision"][max(A["simEX_rand_revision"].keys(), key=lambda x: int(x))]
        nosb_a = A["simEX_diff_no_sandbox"][max(A["simEX_diff_no_sandbox"].keys(), key=lambda x: int(x))]
        lines.append(
            f"- **SimEX 差异驱动修订**：最终轮相对基线，默认成功率 base {pct(base_a['success_default_mean'])} → "
            f"diff_revision {pct(diff_a['success_default_mean'])}（随机修订 {pct(rand_a['success_default_mean'])}，"
            f"不沙盒 {pct(nosb_a['success_default_mean'])}）；基线最差关系成功率 "
            f"{pct(base_a['target_relation_success_default_mean'])} → {pct(diff_a['target_relation_success_default_mean'])}；"
            f"基线最差区域成功率 {pct(base_a['target_region_success_default_mean'])} → {pct(diff_a['target_region_success_default_mean'])}。")
        lines.append(
            f"- **沙盒验证的因果对照**：diff+沙盒 vs diff 无沙盒（相同候选序列）训练标签错误率 "
            f"{pct(diff_a['label_error_rate_mean'])} vs {pct(nosb_a['label_error_rate_mean'])}，"
            f"默认成功率 {pct(diff_a['success_default_mean'])} vs {pct(nosb_a['success_default_mean'])}。"
            f"注意无沙盒条件接受了全部候选（每轮 60 个），最终训练环境数 {nosb_a['n_programs_mean']:.0f} vs 沙盒条件 {diff_a['n_programs_mean']:.0f}，存在数据量混淆，结论需结合标签错误率解读。")
    if B1:
        for cond in ["low_quality_unfiltered", "filtered", "filtered_diverse"]:
            if cond not in B1:
                continue
            nkeys = sorted(B1[cond].keys(), key=lambda x: int(x))
            lo, hi = B1[cond][nkeys[0]], B1[cond][nkeys[-1]]
            lines.append(
                f"- **B1 {cond}**：N={lo['N']} → {hi['N']} 默认成功率 {pct(lo['success_default_mean'])} → "
                f"{pct(hi['success_default_mean'])}（OOD {pct(lo['success_ood_mean'])} → {pct(hi['success_ood_mean'])}）；"
                f"N={hi['N']} 训练标签错误率 {pct(hi['label_error_rate_mean'])}。")
        common_n = sorted(set(int(k) for k in B1.get("filtered", {}).keys()) &
                          set(int(k) for k in B1.get("low_quality_unfiltered", {}).keys()))
        if common_n:
            parts = []
            for n in common_n:
                nk = str(n)
                u, f = B1["low_quality_unfiltered"][nk], B1["filtered"][nk]
                parts.append(
                    f"N={n}: {pct(u['success_default_mean'])}/{pct(f['success_default_mean'])} "
                    f"(OOD {pct(u['success_ood_mean'])}/{pct(f['success_ood_mean'])}, "
                    f"标签错误率 {pct(u['label_error_rate_mean'])}/{pct(f['label_error_rate_mean'])})")
            lines.append("- **世界质量过滤（unfiltered / filtered）**：" + "；".join(parts) + "。")
            if "filtered_diverse" in B1:
                dparts = []
                for n in common_n:
                    nk = str(n)
                    f, dv = B1["filtered"][nk], B1["filtered_diverse"][nk]
                    dparts.append(
                        f"N={n}: 默认 {pct(f['success_default_mean'])}/{pct(dv['success_default_mean'])}，"
                        f"OOD {pct(f['success_ood_mean'])}/{pct(dv['success_ood_mean'])}")
                lines.append("- **训练相机/视觉多样性（filtered / filtered_diverse）**：" + "；".join(dparts) + "。")
    if B2:
        lines.append(
            f"- **技能库规模/组成**：默认成功率 single {pct(B2['single']['success_default_mean'])}、"
            f"three {pct(B2['three']['success_default_mean'])}、five_balanced {pct(B2['five_balanced']['success_default_mean'])}、"
            f"five_failure_weighted {pct(B2['five_failure_weighted']['success_default_mean'])}；"
            f"单技能库在未见技能上的平均成功率 {pct(B2['single']['unseen_success_default_mean'])}，"
            f"三技能库未见技能 {pct(B2['three']['unseen_success_default_mean'])}。")
        lines.append(
            f"- **失败加权技能补充**：five_balanced vs five_failure_weighted 默认成功率 "
            f"{pct_pm(B2['five_balanced']['success_default_mean'], B2['five_balanced']['success_default_std'])} vs "
            f"{pct_pm(B2['five_failure_weighted']['success_default_mean'], B2['five_failure_weighted']['success_default_std'])}，"
            f"最差技能成功率 {pct(B2['five_balanced']['worst_skill_success_default_mean'])} vs "
            f"{pct(B2['five_failure_weighted']['worst_skill_success_default_mean'])}。")
    lines.append("")
    lines.append("与 v2 / 论文声明对比：")
    lines.append("- v2 结果（GPU，220 epochs，N=100/400/800）默认成功率 17.7%/45.3%/56.0%，OOD 17.3%/41.0%/51.7%，N=800 每类关系 on_top 93.7%、inside 96.5%、stacking 46.7%、orientation 4.8%、placement 40.4%，multi-scale 验证器坏 check 捕获率 100%。本地 CPU 使用 N=100–220、150 epochs、hidden=96 的可移植小规模配置，绝对成功率与 v2 不完全同尺度（配置更小），机制方向以同一 held-out/同预算对照为准。")
    lines.append("- SimEX 论文核心声明：用策略失败模式驱动修订场景生成，可在仿真/真实迁移中提升目标失败模式与总体表现；本实验在 mini 2.5D 上检验的是\"失败区域定向采样 + 沙盒过滤\"这一机制，而非其真实机器人流程。")
    lines.append("- Real2Worlds2Real 论文核心声明：世界质量过滤与多样性 scaling 提升策略表现；本实验以 multiscale 验证器过滤与 camera/visual 扰动多样性作为机制代理，直接检验质量/多样性两轴。")
    lines.append("- 技能库实验检验\"多技能数据组合及按失败加权补充是否带来正向迁移\"，以 5 类关系作为技能代理。")
    lines.append("")
    lines.append("### 4.1 负结果与诚实解读")
    lines.append("")
    if A:
        lines.append(
            f"- **差异驱动修订在本 mini 设置下没有稳定超过随机修订**：默认成功率 base {pct(base_a['success_default_mean'])}、"
            f"diff+沙盒 {pct(diff_a['success_default_mean'])}（差 {100*(diff_a['success_default_mean']-base_a['success_default_mean']):+.1f}pt，"
            f"差异在 seed 噪声范围内）、随机+沙盒 {pct(rand_a['success_default_mean'])}、无沙盒 {pct(nosb_a['success_default_mean'])}。"
            f"定向修订对「基线诊断出的最差区域」成功率 {pct(base_a['target_region_success_default_mean'])} → {pct(diff_a['target_region_success_default_mean'])}（该子群体仅十余个任务，方差大），"
            f"但「最差关系」整体成功率 {pct(base_a['target_relation_success_default_mean'])} → {pct(diff_a['target_relation_success_default_mean'])} 未提升；"
            f"说明把样本集中到 orientation 类困难关系并未解决模型在该关系上的表征瓶颈，且挤占了其他关系样本。")
        lines.append(
            f"- **沙盒验证的价值在标签质量而非本规模成功率上体现**：沙盒把训练标签错误率从 {pct(nosb_a['label_error_rate_mean'])} 降到 {pct(diff_a['label_error_rate_mean'])}，"
            f"但在本轮 100–220 环境规模下，无沙盒条件因多接收了 59 个环境反而取得更高成功率（数据量混淆），因此不能声称沙盒验证带来了成功率收益；需等样本量匹配对照与更大 scale 复核。")
    if B1:
        lines.append(
            "- **质量过滤方向一致但幅度随 N 缩小**：三个 N 档 filtered 均高于 unfiltered（见 4 节具体数字），但 N=200 时差距缩小，提示在更大数据量下坏 checker 标签噪声可被平均掉；本地结果尚不足以验证论文在大规模/高坏率世界下的质量 scaling 幅度。")
        lines.append(
            "- **训练相机/视觉扰动多样性未显示增益**：filtered_diverse 与 filtered 在各 N 下的默认/OOD 成功率差均在 seed 噪声内且均值多为略低，多样性代理（perturb 相机/视觉）未复现论文「多样性 scaling 提升 OOD」的声明；后续需要更强/更结构化的世界多样性（布局、颜色、光照、相机分布）再检验。")
    if B2:
        lines.append(
            f"- **技能库总体正向但最差技能未修复**：five_balanced {pct(B2['five_balanced']['success_default_mean'])} → "
            f"five_failure_weighted {pct(B2['five_failure_weighted']['success_default_mean'])}（提升约 "
            f"{100*(B2['five_failure_weighted']['success_default_mean']-B2['five_balanced']['success_default_mean']):+.1f}pt），"
            f"但最差技能成功率仍为 {pct(B2['five_failure_weighted']['worst_skill_success_default_mean'])}（orientation 仍是 0），"
            f"单技能库训练 orientation 后在其他技能上也接近 0，显示定向补数据对极难技能的作用有限。")
    lines.append("")
    lines.append("## 5. 负结果、局限与不确定性")
    lines.append("")
    lines.append("- **本地 CPU**：当前 148/149 服务器 SSH 不可达，全部结果来自本地 Windows CPU（Python 3.14，torch 2.13.0+cpu），规模较小（epochs=150、hidden=96、N≤220、100 任务 held-out），待 SSH 恢复后需用同一套 `run.sh` 在服务器 GPU 上以更大 N/epochs 复跑核验。")
    lines.append("- **held-out 规模**：100 个任务（每关系 20 个），单点成功率二项标准误约 ±5pt（p≈0.5），子群体（如诊断区域通常仅约 10–20 个任务）统计噪声更大；3 seeds 的 std 只反映训练随机性，不含评测抽样误差。")
    lines.append("- **数据量混淆**：`simEX_diff_no_sandbox` 接受全部候选（每轮 60 个），训练环境数多于沙盒条件；其与 diff+沙盒的差异不能完全归因于沙盒过滤，需结合标签错误率与后续同规模对照。")
    lines.append("- **诊断集与评测集**：诊断集与 held-out 同分布但使用独立种子/独立环境；若诊断分箱过细或样本过少，最差区域选择本身有噪声。")
    lines.append("- **机制代理**：仿真为单步点放置、非端到端 RGB；SimEX 的失败模式分析在此简化为最差关系+最差 yaw/象限分箱；Real2Worlds2Real 的\"世界\"由带坏 checker 的 checker 程序与相机/视觉扰动代理，不等价于论文的生成式世界模型。")
    lines.append("- 若某项 B 对照在本地未跑完，本报告会明确标注缺失；本次 metrics.json 中记录的实际运行项见第 1–3 节表格。")
    lines.append("")
    lines.append("## 6. 下一步")
    lines.append("")
    lines.append("1. SSH 恢复后，把 `repro_mini_v3/` 原样上传到 148/149 服务器，用 `PYTHON=... OUT_DIR=... bash run.sh --device cuda` 以更大 N（400/800）、epochs（220+）、更多修订轮次与 seeds 复跑核验。")
    lines.append("2. 增加等样本量对照（沙盒条件额外接受候选或对无沙盒条件做匹配子采样），彻底消除数据量混淆。")
    lines.append("3. 细化失败模式诊断（yaw 连续核密度/位置分箱、失败样本可视化）并尝试多轮自适应修订与更细粒度技能组成（按关系-区域拆分）。")
    lines.append("")
    lines.append("## 7. 文件清单")
    lines.append("")
    lines.append(f"- 结果目录：`report.md`、`metrics.json`、`slides_summary.json`、`logs/run.log`、`plots/`：{', '.join('`' + p + '`' for p in m.get('plots', []))}")
    lines.append("- 代码目录：`repro_mini_v3/`（`sim.py`、`models.py` 复制自 v2 未修改；新增 `experiments_v3.py`、`make_report.py`、`run.sh`、`README.md`）")
    lines.append("")
    return "\n".join(lines)


def make_slides(m):
    A = m["A_simex"]["summary"]
    B1 = m.get("B_world_quality_diversity", {}).get("summary", {})
    B2 = m.get("B_skill_library", {}).get("summary", {})
    status = "completed"
    metrics = []
    result_lines = []
    if A:
        rk = max(A["simEX_diff_revision"].keys(), key=lambda x: int(x))
        d = A["simEX_diff_revision"][rk]
        b = A["base_only"][max(A["base_only"].keys(), key=lambda x: int(x))]
        metrics.append([f"{100*d['success_default_mean']:.1f}%",
                        "diff修订默认成功率",
                        "teal",
                        f"base_only {100*b['success_default_mean']:.1f}%，3 seeds"])
        result_lines.append(
            f"A: base_only {100*b['success_default_mean']:.1f}% → diff+沙盒 {100*d['success_default_mean']:.1f}% "
            f"(OOD {100*d['success_ood_mean']:.1f}%)；最差关系 {100*b['target_relation_success_default_mean']:.1f}% → "
            f"{100*d['target_relation_success_default_mean']:.1f}%")
    if B1 and "filtered" in B1 and "low_quality_unfiltered" in B1:
        nkeys = sorted(B1["filtered"].keys(), key=lambda x: int(x))
        n0 = "100" if "100" in nkeys else nkeys[len(nkeys) // 2]
        f = B1["filtered"][n0]
        u = B1["low_quality_unfiltered"][n0]
        metrics.append([f"{100*f['success_default_mean']:.1f}%",
                        "filtered世界成功率",
                        "orange",
                        f"N={n0}，unfiltered {100*u['success_default_mean']:.1f}%，3 seeds"])
        result_lines.append(
            f"B1: N={n0} filtered {100*f['success_default_mean']:.1f}% vs unfiltered "
            f"{100*u['success_default_mean']:.1f}%；标签错误率 {100*f['label_error_rate_mean']:.1f}% vs "
            f"{100*u['label_error_rate_mean']:.1f}%")
    if B2 and "five_balanced" in B2 and "five_failure_weighted" in B2:
        fb = B2["five_balanced"]
        fw = B2["five_failure_weighted"]
        metrics.append([f"{100*fw['success_default_mean']:.1f}%",
                        "five_failure_weighted",
                        "green",
                        f"five_balanced {100*fb['success_default_mean']:.1f}%，3 seeds"])
        result_lines.append(
            f"B2: single {100*B2['single']['success_default_mean']:.1f}% / three "
            f"{100*B2['three']['success_default_mean']:.1f}% / five_balanced "
            f"{100*fb['success_default_mean']:.1f}% / five_failure_weighted "
            f"{100*fw['success_default_mean']:.1f}%")
    if not metrics:
        metrics.append(["—", "无数据", "red", "未完成"])
    return {
        "status": status,
        "headline": "mini 2.5D 复现 SimEX 修订与 R2W2R 质量/技能机制",
        "steps": [
            "固定 5×20 held-out 与独立诊断集",
            "基线失败模式诊断（最差关系/区域）",
            "SimEX 差异/随机修订 + 沙盒验证 3 对照，3 seeds",
            "世界质量/多样性 scaling 与技能库 4 条件，3 seeds",
            "真实训练评估、落盘 metrics 与报告绘图",
        ],
        "notes": [
            f"设备：{m['meta']['device']}（本地 CPU），epochs={m['meta']['epochs']}，hidden={m['meta']['hidden']}",
            "所有数字来自真实运行，未伪造；SSH 恢复后可用 run.sh 在 GPU 复跑",
        ],
        "metrics": metrics[:4],
        "result_lines": result_lines,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    with open(args.metrics, "r", encoding="utf-8") as f:
        m = json.load(f)
    md = make_tables(m)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    slides = make_slides(m)
    with open(os.path.join(args.out_dir, "slides_summary.json"), "w", encoding="utf-8") as f:
        json.dump(slides, f, ensure_ascii=False, indent=2)
    print(f"[report] wrote {os.path.join(args.out_dir, 'report.md')} and slides_summary.json")


if __name__ == "__main__":
    main()
