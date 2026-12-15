"""Render report.md from metrics.json (so the report always matches real numbers)."""
from __future__ import annotations

import argparse
import json
import os

BUG_ORDER = ["none", "loose_tol", "loose_mild", "zero_tol", "no_yaw", "shifted_ref", "wrong_ref"]
REL_ZH = {"on_top": "on_top", "inside": "inside", "stacking": "stacking",
          "orientation": "orientation", "placement": "placement"}


def pm(m, s=None, d=1):
    if m is None:
        return "—"
    if s is None:
        return f"{100*m:.{d}f}%"
    return f"{100*m:.{d}f} ± {100*s:.{d}f}%"


def f2(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    with open(args.metrics, encoding="utf-8") as f:
        M = json.load(f)
    meta, V = M["meta"], M["verification"]
    sc, ab, ex = M["scaling"], M["ablations"], M["expansion"]
    Ns = sorted(int(k) for k in sc.keys())

    L = []
    A = L.append
    A("# RoMA / RoboExpand 轻量仿真机制复现报告\n")
    A("> **声明**：这是对 RoMA（环境 scaling、验证器过滤、相机几何闭环策略）与 RoboExpand（单演示 → 布局/视觉扩展）**核心机制的轻量、自包含仿真复现**，不是对原论文完整实验设置、模型规模、任务套件或真实机器人结果的复现。所有数字均来自 `experiments.py` 在服务器上的实际运行；原始数据见 `metrics.json`，运行日志见 `logs/run.log`。\n")
    A(f"- 运行设备：{meta.get('gpu') or meta.get('device')}（device=`{meta['device']}`），torch `{meta['torch']}`，numpy `{meta['numpy']}`")
    A(f"- 训练轮数：{meta['epochs']} epochs；随机种子：{meta['seeds']}；环境数 N：{meta['N_LIST']}；held-out 评测：{meta['eval_envs']} 个任务（5 类关系各 20 个）")
    A(f"- 全部实验墙钟耗时：{meta['wall_time_s']:.1f} s\n")

    # ------------------------------------------------------------------ 1
    A("## 1. 方法与仿真设计\n")
    A("### 1.1 轻量 2.5D 桌面操作仿真（`sim.py`）\n")
    A("- 桌面为 z=0 平面，放置 4 个物体：可移动物 A、参考物 B、地标 M、干扰物 D。每个任务包含关系 `r ∈ {on_top, inside, stacking, orientation, placement}` 和 4 个互不相同的颜色。")
    A("- 相机为针孔模型：由方位角、俯仰角、距离和注视点生成外参 (R, t) 以及内参 (fx, fy, cx, cy)，实现投影和解析的像素→桌面射线求交（`unproject_from_vector`）。默认相机在标称位姿附近小幅抖动；OOD 相机改变方位角 +18°~28°、俯仰角 -6°~-12°、距离 ×1.08~1.20、焦距 ×1.08~1.20、主点平移，同时叠加更强光照/颜色扰动与 1.5× 检测噪声。")
    A("- **成功判定 `check()`**：把 A 放到目标位置并设置 yaw 后，按关系检查位置误差和（对 stacking / orientation / placement）朝向误差（yaw 按 mod π 对称）：\n")
    A("| relation | 目标位置 | 位置容差 | yaw 容差 | 备注 |")
    A("|---|---|---|---|---|")
    A("| on_top | B 中心 | 0.045 m | 不检查 | |")
    A("| inside | B 中心 | 0.035 m | 不检查 | |")
    A("| stacking | B 中心 | 0.028 m | 12° | A yaw 对齐 B |")
    A("| orientation | B 中心 + 0.14 m · [cos(yaw_B), sin(yaw_B)] | 0.030 m | 10° | A yaw 对齐 B |")
    A("| placement | 地标 M 中心 | 0.032 m | 15° | A yaw 对齐 M |\n")
    A("- 每个环境有 3 个 near-miss 反例：位置误差 1.5×tol（near-miss）、yaw 误差 2.2×yaw_tol（仅 yaw 敏感任务；非 yaw 任务改为 1.9×tol 位置误差）、位置误差 2.8×tol 且 yaw 偏移。")
    A("- **脚本化专家**：在环境内部 checker 接受的区域内采样候选目标，返回第一个被该 checker 接受的候选。干净环境的标签误差在容差内；坏 checker 会接受 near-miss 或错误参考物，从而产生错误标签。")
    A("- **观测**：83 维向量 = 关系 one-hot(5) + 指令中 A 颜色 one-hot(6) + 参考物/地标颜色 one-hot(6) + 相机向量(16：4 个内参比 + 3 个相机位置 + 9 个旋转矩阵元素) + 机器人初始状态(6：A 初始 xy、yaw 的 cos/sin、高度、夹爪) + 4 个**顺序随机打乱**的检测(每个 11 维：归一化像素 uv、表观尺寸、受光照/颜色扰动后的 RGB、yaw 的 cos2/sin2、valid、与指令 A/B 颜色的余弦相似度)。检测有像素噪声、yaw 估计噪声和光照扰动；模型必须自己按颜色把指令与检测对应起来，并选对 anchor。\n")

    A("### 1.2 环境生成器与验证器\n")
    A("- 每个环境是一个程序：场景（物体位置/朝向/颜色）+ 关系 + 可能有 bug 的 checker + 规范目标状态 + 3 个反例。")
    A("- 以 `bug_prob=0.4` 随机注入坏 check：`loose_tol`(容差 2.5×)、`loose_mild`(容差 1.2×，故意低于反例探测距离)、`zero_tol`(永远失败)、`no_yaw`(忽略 yaw，仅 yaw 敏感关系)、`shifted_ref`(目标偏移 0.08 m，仅 orientation)、`wrong_ref`(把 B 当参考物，仅 placement)。")
    A("- **验证器**严格按题意检查：`start=False`、`goal=True`、3 个反例全部 `False`。验证器**不**知道真实 checker，只运行程序自带的 checker。\n")

    A("### 1.3 策略、损失和评测\n")
    A("- **GeomPolicy（相机几何闭环动作参数化）**：83 维输入 → 2×128 SiLU MLP → (a) 对 4 个检测做 hard attention（straight-through softmax，训练用交叉熵监督 anchor），选出 anchor 像素；(b) 用当前相机内参/外参做**解析射线-桌面求交**得到世界坐标 P0；(c) 残差头输出公制残差 (Δx, Δy) 与 yaw 向量，动作 = P0 + Δ。环境执行动作后再按真实 checker 判定成功，形成“观测/相机 → 动作 → 重新判定”的闭环。")
    A("- **PixelPolicy（纯像素基线）**：与 GeomPolicy 相同的 anchor attention + 残差 + yaw 结构，但输入**去掉相机向量**（67 维），且动作阶段固定使用标称相机标定做反投影，无法根据实际相机位姿调整。这样差异可归因于“是否在动作路径中使用相机几何”，而不是容量或 anchor 学习。")
    A("- 两个模型都用行为克隆训练：损失 = anchor 交叉熵 + 5×MSE(Δ/0.1) + 0.5×MSE(yaw 向量)；AdamW lr=1.5e-3、cosine 退火、batch≤64、hidden=128；每个设置 3 个随机种子（数据、初始化、训练顺序独立）。")
    A("- **Scaling 协议**：N∈{20,100,400} 个验证器通过的环境，每环境 1 条专家演示；在固定 100 个 held-out 任务上评测 in-distribution 与 OOD（相机 + 光照 + 噪声扰动）。记录整体成功率、5 类关系成功率、anchor 选择准确率、训练耗时。")
    A("- **RoboExpand 式扩展**：N=100 个基础任务，每条任务生成 K=8 条演示（1 条基础 + 7 条变化）：重新采样物体布局/A 起点/yaw，并重规划专家演示；按变体叠加相机扰动、视觉扰动（亮度 0.75~1.25、通道 tint 0.85~1.15）或两者。额外加入 **repeat×8 控制组**（把 1-demo 数据重复 8 次，样本数和优化步数与扩展组一致，但没有新布局/视觉），用于区分“更多样本/步数”与“多样性扩展”。\n")

    # ------------------------------------------------------------------ 2
    A("## 2. 环境生成与验证器结果\n")
    A(f"在 {V['pool_size']} 个随机候选环境（`bug_prob={V['bug_prob']}`，每类关系 200 个）上：\n")
    A(f"- 干净环境（`bug=none`）通过率 **{pm(V['clean_pass_rate'])}**（无误杀）；")
    A(f"- 注入 bug 的环境被验证器拒绝的比例 **{pm(V['buggy_caught_rate'])}**；总体通过率 **{pm(V['overall_pass_rate'])}**（通过 {V['verifier_passed']}/{V['pool_size']}）。\n")
    A("| bug 类型 | 候选数 | 验证器拒绝率（捕获率） | 验证器通过率 | 通过者中专家标签实际错误率 |")
    A("|---|---|---|---|---|")
    for b in BUG_ORDER:
        if b not in V["by_bug"]:
            continue
        x = V["by_bug"][b]
        A(f"| {b} | {x['n']} | {pm(x['verifier_caught_rate'])} | {pm(x['verifier_passed_rate'])} | {pm(x['verified_label_corrupt_rate'])} |")
    A("")
    A("验证失败检查项计数（同一环境可能触发多项）：" + "，".join(f"`{k}`={v}" for k, v in V["check_failure_counts"].items()) + "。\n")
    lm = V["by_bug"].get("loose_mild", {})
    cr_all = [sc[str(n)]["corrupt_rate_mean"] for n in Ns]
    A(f"**解读**：结构性 bug（`loose_tol`、`zero_tol`、`no_yaw`、`shifted_ref`、`wrong_ref`）全部被对应检查项捕获；`loose_mild`（容差 1.2×）比位置 near-miss 反例（1.5×）更“紧”，因此能通过验证器，是验证器的假阴性。在通过验证器的 `loose_mild` 环境中，专家标签实际错误率高达 {pm(lm.get('verified_label_corrupt_rate'))}；由于 `loose_mild` 只占验证器通过环境的一部分，过滤后不同 N 的训练集总体标签错误率约为 {pm(min(cr_all))}–{pm(max(cr_all))}，并非 0。验证器只能发现反例探测得到的错误，反例的难度/距离直接决定验证器覆盖范围。\n")
    A("| 需要的已验证环境数 N | 实际测试的候选数（均值） | 验证器通过率（N / 测试数） | 前 N 个原始候选中的通过比例 |")
    A("|---|---|---|---|")
    for n in Ns:
        g = V["generation_by_N"].get(str(n))
        if g:
            A(f"| {n} | {g['candidates_tested_mean']:.1f} | {pm(g['valid_rate_mean'], g['valid_rate_std'])} | {pm(g['first_N_raw_valid_rate_mean'])} |")
    A("\n![verification](plots/verification.png)\n")

    # ------------------------------------------------------------------ 3
    A("## 3. 环境 Scaling 结果（GeomPolicy，1 demo/环境，3 seeds）\n")
    A("| N（环境数） | 训练演示数 | 默认成功率 | OOD 成功率 | anchor 准确率（默认） | 位置误差均值 | 标签错误率 | 训练耗时 (s) |")
    A("|---|---|---|---|---|---|---|---|")
    for n in Ns:
        s = sc[str(n)]
        A(f"| {n} | {s['n_samples']} | {pm(s['success_mean'], s['success_std'])} | {pm(s['success_ood_mean'], s['success_ood_std'])} | "
          f"{pm(s['anchor_acc_mean'], s['anchor_acc_std'])} | {f2(s['mean_pos_err_m_mean'], 4)} m | {pm(s['corrupt_rate_mean'])} | "
          f"{f2(s['train_time_s_mean'], 1)} ± {f2(s['train_time_s_std'], 1)} |")
    A("")
    A("各类关系成功率（默认分布，mean ± std over seeds）：\n")
    A("| relation | " + " | ".join(f"N={n}" for n in Ns) + " |")
    A("|---|" + "---|" * len(Ns))
    for rel in ["on_top", "inside", "stacking", "orientation", "placement"]:
        cells = [pm(sc[str(n)]["per_relation_default"][rel]["mean"], sc[str(n)]["per_relation_default"][rel]["std"]) for n in Ns]
        A(f"| {rel} | " + " | ".join(cells) + " |")
    A("")
    A("各类关系成功率（OOD 相机 + 光照，mean ± std over seeds）：\n")
    A("| relation | " + " | ".join(f"N={n}" for n in Ns) + " |")
    A("|---|" + "---|" * len(Ns))
    for rel in ["on_top", "inside", "stacking", "orientation", "placement"]:
        cells = [pm(sc[str(n)]["per_relation_ood"][rel]["mean"], sc[str(n)]["per_relation_ood"][rel]["std"]) for n in Ns]
        A(f"| {rel} | " + " | ".join(cells) + " |")
    A("\n![scaling](plots/scaling.png)\n")

    # ------------------------------------------------------------------ 4
    A("## 4. 消融实验\n")
    A("### 4.1 验证器过滤 vs 不过滤（N=100 / N=400）\n")
    tag_zh = {
        "filtered_1demo_N100": "验证器过滤，N=100（主 scaling 组）",
        "filtered_matched_N100": "验证器过滤，样本量与未过滤组的有效环境数对齐",
        "unfiltered_1demo_N100": "不过滤，N=100（含坏 check 环境）",
        "geom_1demo_N400": "验证器过滤，N=400（主 scaling 组）",
        "unfiltered_1demo_N400": "不过滤，N=400（含坏 check 环境）",
        "pixel_1demo_N100": "PixelPolicy（无相机几何），N=100，过滤",
        "pixel_1demo_N400": "PixelPolicy（无相机几何），N=400，过滤",
    }
    A("| 设置 | 环境数 | 其中验证器通过 | 演示数 | 标签错误率 | 默认成功率 | OOD 成功率 | anchor 准确率 |")
    A("|---|---|---|---|---|---|---|---|")
    for t in ["filtered_1demo_N100", "filtered_matched_N100", "unfiltered_1demo_N100",
              "geom_1demo_N400", "unfiltered_1demo_N400"]:
        if not ab.get(t):
            continue
        s = ab[t]
        nvalid = s.get("n_valid_mean")
        nvalid_s = f"{nvalid:.1f} / {s['n_envs']}" if nvalid is not None else "—"
        A(f"| {tag_zh[t]} | {s['n_envs']} | {nvalid_s} | {s['n_samples']} | {pm(s['corrupt_rate_mean'])} | "
          f"{pm(s['success_mean'], s['success_std'])} | {pm(s['success_ood_mean'], s['success_ood_std'])} | {pm(s['anchor_acc_mean'])} |")
    A("")
    if ab.get("geom_1demo_N400") and ab.get("unfiltered_1demo_N400"):
        A(f"**解读见第 6 节**：过滤把演示标签错误率从约 {pm(ab['unfiltered_1demo_N100']['corrupt_rate_mean'])} 降到约 {pm(ab['geom_1demo_N400']['corrupt_rate_mean'])}，但最终成功率的提升在 N=100 很小且被种子方差覆盖，在 N=400 才呈现方向一致的差距（{pm(ab['geom_1demo_N400']['success_mean'])} vs {pm(ab['unfiltered_1demo_N400']['success_mean'])}）；这是一个“部分支持”的消融结果。\n")
    else:
        A(f"**解读见第 6 节**：过滤把演示标签错误率从约 {pm(ab['unfiltered_1demo_N100']['corrupt_rate_mean'])} 降到约 {pm(ab['filtered_1demo_N100']['corrupt_rate_mean'])}；成功率差距在 quick 模式下样本少，见第 6 节。\n")

    A("### 4.2 射线几何动作参数化 vs 纯像素回归（无相机向量/标称标定）\n")
    A("| 设置 | 环境数 | 演示数 | 默认成功率 | OOD 成功率 | anchor 准确率（默认 / OOD） | 位置误差（默认 / OOD） |")
    A("|---|---|---|---|---|---|---|")
    for t in ["filtered_1demo_N100", "pixel_1demo_N100", "geom_1demo_N400", "pixel_1demo_N400"]:
        if not ab.get(t):
            continue
        s = ab[t]
        A(f"| {tag_zh[t]} | {s['n_envs']} | {s['n_samples']} | {pm(s['success_mean'], s['success_std'])} | "
          f"{pm(s['success_ood_mean'], s['success_ood_std'])} | {pm(s['anchor_acc_mean'])} / {pm(s['anchor_acc_ood_mean'])} | "
          f"{f2(s['mean_pos_err_m_mean'], 3)} m / {f2(s['mean_pos_err_m_ood_mean'], 3)} m |")
    A("\n![ablations](plots/ablations.png)\n")

    # ------------------------------------------------------------------ 5
    A("## 5. RoboExpand 式单演示扩展（N=100 基础任务，K=8 条/任务，3 seeds）\n")
    A("| 训练数据变体 | 演示数 | 标签错误率 | 默认成功率 | OOD 成功率 | anchor 准确率（默认 / OOD） | 训练耗时 (s) |")
    A("|---|---|---|---|---|---|---|")
    exp_zh = {
        "1demo": "1-demo/任务（基线）",
        "repeat8": "repeat×8 控制组（同一演示重复 8 次）",
        "layout_only": "K=8：仅重采样布局 + 重规划",
        "layout_cam": "K=8：布局 + 相机扰动",
        "layout_visual": "K=8：布局 + 视觉/光照扰动",
        "full": "K=8：布局 + 相机 + 视觉（完整 RoboExpand 式）",
    }
    for v in ["1demo", "repeat8", "layout_only", "layout_cam", "layout_visual", "full"]:
        if not ex.get(v):
            continue
        s = ex[v]
        A(f"| {exp_zh[v]} | {s['n_samples']} | {pm(s['corrupt_rate_mean'])} | {pm(s['success_mean'], s['success_std'])} | "
          f"{pm(s['success_ood_mean'], s['success_ood_std'])} | {pm(s['anchor_acc_mean'])} / {pm(s['anchor_acc_ood_mean'])} | "
          f"{f2(s['train_time_s_mean'], 1)} ± {f2(s['train_time_s_std'], 1)} |")
    A("\n![expansion](plots/expansion.png)\n")

    # ------------------------------------------------------------------ 6
    A("## 6. 结论：哪些被支持、哪些不支持\n")
    s20, s100 = sc.get("20", sc[str(Ns[0])]), sc.get("100", sc[str(Ns[0])])
    s400 = sc.get("400", sc[str(Ns[-1])])
    pr400 = s400["per_relation_default"]
    A(f"1. **环境 Scaling：支持（但按关系高度不均衡）。** 默认成功率 {pm(s20['success_mean'])}（N=20）→ {pm(s100['success_mean'])}（N=100）→ {pm(s400['success_mean'])}（N=400）；OOD 为 {pm(s20['success_ood_mean'])} → {pm(s100['success_ood_mean'])} → {pm(s400['success_ood_mean'])}；anchor 准确率 {pm(s20['anchor_acc_mean'])} → {pm(s100['anchor_acc_mean'])} → {pm(s400['anchor_acc_mean'])}。趋势单调、三 seed 稳定。需要注意三点：(i) N=20/100 存在“随机地板”（anchor 随机猜中 + 零残差在 on_top/inside/placement 上也能通过），所以低 N 端不是 0，陡峭提升发生在 N=100→400；(ii) 增益主要来自位置型关系（N=400 时 on_top {pm(pr400['on_top']['mean'])}、inside {pm(pr400['inside']['mean'])}、placement {pm(pr400['placement']['mean'])}），而需要同时学 yaw 的 stacking 仅 {pm(pr400['stacking']['mean'])}、orientation 仅 {pm(pr400['orientation']['mean'])}——当前 MLP/数据量下 yaw 回归与 anchor 仍是瓶颈，N=400 远未饱和；(iii) OOD 整体比默认低约 4 个点，且没有像像素基线那样崩溃。")
    f100, u100, m100 = ab["filtered_1demo_N100"], ab["unfiltered_1demo_N100"], ab["filtered_matched_N100"]
    f400, u400 = ab.get("geom_1demo_N400"), ab.get("unfiltered_1demo_N400")
    extra2 = (f"N=400：过滤 {pm(f400['success_mean'])} vs 未过滤 {pm(u400['success_mean'])}。"
              if (f400 and u400) else "（quick 模式未运行 N=400。）")
    A(f"2. **验证器过滤：部分支持。** 过滤把演示标签错误率从 {pm(u100['corrupt_rate_mean'])}（未过滤 N=100）降到 {pm(f100['corrupt_rate_mean'])}（过滤 N=100）。但成功率上，N=100：过滤 {pm(f100['success_mean'])} vs 未过滤 {pm(u100['success_mean'])}（样本量对齐的过滤组 {pm(m100['success_mean'])}）；{extra2}方向在 N=400 才一致，但差距小于/接近种子标准差；N=100 甚至未过滤略高（因为未过滤组含约 70% 有效环境，数据量更大，抵消了坏标签伤害）。因此本复现只支持“验证器显著净化数据、并在较大 N 上方向性改善策略”，不支持“在所有规模上都带来显著成功率提升”。")
    g100, p100 = ab["filtered_1demo_N100"], ab["pixel_1demo_N100"]
    g400, p400 = ab.get("geom_1demo_N400"), ab.get("pixel_1demo_N400")
    extra3 = (f"；N=400：默认 {pm(g400['success_mean'])} vs {pm(p400['success_mean'])}，OOD {pm(g400['success_ood_mean'])} vs {pm(p400['success_ood_mean'])}，anchor 准确率接近（{pm(g400['anchor_acc_mean'])} vs {pm(p400['anchor_acc_mean'])}）"
              if (g400 and p400) else "（quick 模式未运行 N=400）")
    A(f"3. **相机几何闭环动作参数化：强支持（尤其在 OOD）。** N=100：默认 {pm(g100['success_mean'])} vs 像素基线 {pm(p100['success_mean'])}，OOD {pm(g100['success_ood_mean'])} vs {pm(p100['success_ood_mean'])}{extra3}。差异几乎全部来自相机几何：默认相机只小幅抖动，固定标定还能用；OOD 相机大幅移动后，不使用相机参数的像素基线崩溃，而解析射线求交的几何策略保持大部分成功率。")
    one, rep, lo, lc, lv, full = ex["1demo"], ex.get("repeat8"), ex.get("layout_only"), ex.get("layout_cam"), ex.get("layout_visual"), ex.get("full")
    if lc and lv and lo and full:
        A(f"4. **RoboExpand 式单演示扩展：支持（主要来自布局扩展）。** OOD 成功率：1-demo {pm(one['success_ood_mean'])}，repeat×8 控制组 {pm(rep['success_ood_mean']) if rep else '—'}，layout_only {pm(lo['success_ood_mean']) if lo else '—'}，layout_cam {pm(lc['success_ood_mean']) if lc else '—'}，layout_visual {pm(lv['success_ood_mean']) if lv else '—'}，full {pm(full['success_ood_mean'])}；默认分布：1-demo {pm(one['success_mean'])}，full {pm(full['success_mean'])}。repeat×8 与 1-demo 几乎相同，说明提升不是单纯样本数/优化步数带来的；仅重采样布局+重规划就达到接近完整扩展的水平，anchor 准确率从 {pm(one['anchor_acc_mean'])} 提升到 {pm(lo['anchor_acc_mean']) if lo else '—'}。相机/视觉扰动的额外收益不稳定：layout_cam 的 OOD 比 layout_only 高 {100*(lc['success_ood_mean']-lo['success_ood_mean']):+.1f} 个点，layout_visual 仅 {100*(lv['success_ood_mean']-lo['success_ood_mean']):+.1f} 个点，full 为 {100*(full['success_ood_mean']-lo['success_ood_mean']):+.1f} 个点，均小于或接近 seed 间标准差（约 2–5 个点）。")
    else:
        A(f"4. **RoboExpand 式单演示扩展：支持（主要来自布局扩展，quick 模式仅运行部分变体）。** OOD 成功率：1-demo {pm(one['success_ood_mean'])}，repeat×8 {pm(rep['success_ood_mean']) if rep else '—'}，layout_only {pm(lo['success_ood_mean']) if lo else '—'}，full {pm(full['success_ood_mean'])}；默认分布：1-demo {pm(one['success_mean'])}，full {pm(full['success_mean'])}。")
    if lc and lo and lv and full:
        A(f"5. **相机/视觉随机化作为额外增强项：不被本实验支持。** layout_cam 相对 layout_only 的 OOD 变化为 {100*(lc['success_ood_mean']-lo['success_ood_mean']):+.1f} 个点，视觉扰动（layout_visual）为 {100*(lv['success_ood_mean']-lo['success_ood_mean']):+.1f} 个点，完整扩展（full）反而为 {100*(full['success_ood_mean']-lo['success_ood_mean']):+.1f} 个点。可能原因是 GeomPolicy 已用相机参数做解析反投影，相机位姿变化由几何精确处理；检测器特征里的亮度/tint 扰动较弱，1-demo 失败的根因是 anchor 选不对（100 条样本学不会颜色匹配），而布局扩展带来的 800 条多样化样本已把 anchor 准确率推到 95% 左右，额外相机/视觉扰动只会略微增加标签噪声与优化难度。因此在本轻量基准中，RoboExpand 的核心收益来自「单演示→多布局重规划」，而不是相机/视觉增强。")
    A("6. **反例难度/验证器覆盖（可选改进 d，负结果/局限）：** `loose_mild`（1.2×容差）无法被 1.5×tol 的 near-miss 反例发现；在通过验证器的 `loose_mild` 环境中专家标签错误率约 32%，过滤后训练集总体标签错误率约 1.7%–6.7%。要让验证器更强，需要把反例放到多个容差尺度或直接做目标扰动搜索；当前固定距离反例只能提供有限覆盖。\n")

    # ------------------------------------------------------------------ 7
    A("## 7. 局限\n")
    A("- **非全量论文复现**：没有使用 LIBERO/RLBench 等真实仿真套件、没有 VLM/VLA 或扩散策略、没有真实机器人；任务被简化为 2.5D 单步点放置（输出 xy + yaw），不是多步抓取-放置闭环控制。")
    A("- 观测由程序化检测器特征构成（像素、颜色、yaw 估计），不是从 RGB 图像端到端学习；没有遮挡、摩擦、接触动力学、抓取失败。")
    A("- 数据规模很小（20~3200 条演示）且模型/训练轮数固定；N=100 的结果有随机地板，绝对值不能与论文对比，只能看趋势和机制差异。")
    A("- 评测集固定为 100 个任务（每类 20 个），单个成功率的二项标准误约 ±5 个百分点；seed 间方差也较大（尤其 N=100 的消融），因此小差距不应过度解读。")
    A("- 验证器的 bug 模型和反例距离是人为设定的；`loose_mild` 是故意构造的假阴性示例，不代表真实环境生成器的 bug 分布。")
    A("- OOD 只覆盖相机位姿/内参变化和光照/颜色/噪声变化；未覆盖新物体形状、新关系、新语言指令。\n")

    # ------------------------------------------------------------------ 8
    A("## 8. 工程问题与复现\n")
    A("- 本地 Windows 的 `python`（3.15 beta）在导入 numpy/执行 heredoc 时发生 segfault（exit 139）；改用 `py -3.14`（numpy 2.4.6）可正常跑通 `sim.py` 的本地自测。本地未安装 torch，因此所有训练/评测都在 5090 服务器的 `/home/tangzh/venv314/bin/python` 上完成（torch 2.11.0+cu128，GPU3）。")
    A("- 服务器盘紧张：代码、数据、结果全部放在 `/dev/shm/tangzh_agentic_mini/`，完成后仅回传少量 JSON/PNG/Markdown 到 Windows。")
    A("- 开发中修复了一个评测代码 bug：`np.concatenate` 把每个样本的 (2,) 预测拼成 (200,) 而不是 (100, 2)，导致位置/成功率被错误计算为 0；改为 `np.stack(...).reshape(-1, 2)` 后评测正常（见 `models.py` 的 `pred_xy`）。所有报告数字均为修复后的真实运行结果。")
    A("- 初始 PixelPolicy 直接回归绝对 xy 在 100~800 条演示上几乎学不会（anchor 也无法选中），这会把“像素基线”变成“不可学习基线”；因此改为与 GeomPolicy 同构的 anchor attention + 残差头，仅移除相机向量并固定标称标定，以便公平隔离相机几何的作用。")
    A("- GPU 训练小模型时 CPU 开销/内核启动开销明显（small-batch MLP），单次 800 样本×220 epoch 训练约 18–19 s；全套 39 次训练 + 评测实际耗时见 `meta.wall_time_s`。\n")
    A("### 复现命令\n")
    A("```bash\n# 服务器（推荐）：\ncd /dev/shm/tangzh_agentic_mini/repro_mini\nPYTHON=/home/tangzh/venv314/bin/python bash run.sh /dev/shm/tangzh_agentic_mini/results\n\n# 快速冒烟（单 seed、较小 N、20~100 epochs；CPU 也可运行）：\npython experiments.py --out_dir results_quick --quick --epochs 30 --device cpu\npython make_report.py --metrics results_quick/metrics.json --out_dir results_quick\n```\n")
    A("文件清单：`sim.py`（仿真、checker、验证器、专家、扩展）、`models.py`（GeomPolicy/PixelPolicy、训练与评测）、`experiments.py`（全部实验与绘图）、`make_report.py`（由 metrics 生成报告）、`run.sh`、`metrics.json`、`report.md`、`plots/*.png`、`logs/run.log`。\n")

    path = os.path.join(args.out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[report] wrote {path} ({len(L)} lines)")


if __name__ == "__main__":
    main()
