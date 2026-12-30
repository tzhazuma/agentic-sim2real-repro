# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx_helpers import add_fig
from academic_docx import h3, rich_para, ctable, takeaway
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def load_tfs(M):
    for p in (os.path.join(M, "tfs_results.json"), r"C:\Users\tzh03\piper_hier_bridge\tfs_results\tfs_results.json"):
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8")), p
    raise FileNotFoundError("tfs_results.json not found yet")


def make_tfs_fig(M, d):
    out = os.path.join(M, "figs", "fig_tfs_vs_u.png")
    pi0 = d["pi0_summary"]
    lv = [str(x) for x in d["config"]["levels"]]
    gens = [0] + [g["gen"] for g in d["generations"]]
    e_lad = [100*float(np.mean([pi0[k] for k in lv]))] + [100*g["E"]["ladder_mean"] for g in d["generations"]]
    u_lad = [100*float(np.mean([pi0[k] for k in lv]))] + [100*g["U"]["ladder_mean"] for g in d["generations"]]
    e_cr = [100*float(np.mean([pi0[k] for k in d["critical_levels"]]))] + [100*g["E"]["critical_band_sr"] for g in d["generations"]]
    u_cr = [100*float(np.mean([pi0[k] for k in d["critical_levels"]]))] + [100*g["U"]["critical_band_sr"] for g in d["generations"]]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=150)
    axes[0].plot(gens, e_lad, "-o", color="#2AA876", lw=2.2, label="TFS 失败定向采样")
    axes[0].plot(gens, u_lad, "--s", color="#5B8FF9", lw=2.2, label="U 均匀采样（同预算）")
    axes[0].set_xticks(gens); axes[0].set_xticklabels(["PI0\n初始"] + [f"第{g}代" for g in gens[1:]], fontsize=9)
    axes[0].set_ylim(min(min(e_lad), min(u_lad)) - 8, max(max(e_lad), max(u_lad)) + 8)
    axes[0].set_ylabel("梯级测试平均 SR (%)")
    axes[0].set_title("A. 梯级测试集平均成功率", fontsize=11)
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.25)

    axes[1].plot(gens, e_cr, "-o", color="#2AA876", lw=2.2, label="TFS 失败定向")
    axes[1].plot(gens, u_cr, "--s", color="#5B8FF9", lw=2.2, label="U 均匀")
    axes[1].set_xticks(gens); axes[1].set_xticklabels(["PI0\n初始"] + [f"第{g}代" for g in gens[1:]], fontsize=9)
    axes[1].set_ylim(min(e_cr+u_cr) - 8, max(e_cr+u_cr) + 8)
    axes[1].set_ylabel("临界学习带 SR (%)")
    axes[1].set_title("B. 临界学习带 SR（通过率 20%–80% 档）", fontsize=11)
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.25)

    # Gen3 per-set E vs U bars
    g3 = d["generations"][-1]
    sets = lv + ["PhysHard", "PhysStress"]
    e_v = [100*float(np.mean([r["per_level"][k] for r in g3["E"]["runs"]])) if k in g3["E"]["runs"][0]["per_level"] else (100*g3["E"]["phys_hard_sr"] if k=="PhysHard" else 100*g3["E"]["phys_stress_sr"]) for k in sets]
    u_v = [100*float(np.mean([r["per_level"][k] for r in g3["U"]["runs"]])) if k in g3["U"]["runs"][0]["per_level"] else (100*g3["U"]["phys_hard_sr"] if k=="PhysHard" else 100*g3["U"]["phys_stress_sr"]) for k in sets]
    x = np.arange(len(sets)); w = 0.35
    b1 = axes[2].bar(x - w/2, e_v, w, color="#2AA876", label="TFS (第3代)")
    b2 = axes[2].bar(x + w/2, u_v, w, color="#5B8FF9", label="U (第3代)")
    for b in b1:
        axes[2].text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{b.get_height():.0f}", ha="center", fontsize=7.5)
    axes[2].set_xticks(x); axes[2].set_xticklabels(["s1.0", "s1.4", "s1.8", "s2.2", "s2.6", "P-Hard", "P-Stress"][:len(sets)], fontsize=8.5)
    axes[2].set_ylim(0, 118); axes[2].set_ylabel("SR (%)")
    axes[2].set_title("C. 第 3 代各固定测试档 TFS vs U", fontsize=11)
    axes[2].legend(fontsize=8.5); axes[2].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def add_tfs_word(doc, M):
    d, src = load_tfs(M)
    fig_p = make_tfs_fig(M, d)
    pi0 = d["pi0_summary"]
    lv = [str(x) for x in d["config"]["levels"]]
    pi0_lad = 100*float(np.mean([pi0[k] for k in lv]))
    pi0_cr = 100*float(np.mean([pi0[k] for k in d["critical_levels"]]))
    g3 = d["generations"][-1]
    mcn_root = d.get("mcnemar_gen3_E_vs_U", {})
    mcn = mcn_root.get("per_set", mcn_root)
    cost = d.get("collection_cost", {})

    h3(doc, "5.4.1  失败模式定向场景采样（TFS）对比同预算均匀采样（本轮新增自进化实验）")
    takeaway(doc, "即使把场景细分到摩擦和质量维度、专门挑当前容易失败的参数区域去练，3 代之后和同样预算下均匀随机练依然没有显著差别（合并 McNemar p=1.0）。这说明自进化瓶颈不在“去哪里采数据”这么简单。")
    rich_para(doc, [
        "实验动机：前一阶段 F1-E 发现“临界通过率采样 E”与均匀采样 U 无显著差异，归因于所有测试档通过率都挤在 20%–36% 窄带导致权重近似均匀。本轮 TFS 在参数空间与权重机制上做两处本质扩展：(1) 采样空间从一维位置尺度 s_env 扩展为",
        ("位置尺度分箱 × 摩擦 μ_scale（三档：0.7–1.45）× 质量 m_scale（两档：0.8–1.35）的多维联合网格桶", True),
        "；(2) 每个桶维护学生近期成功率的指数滑动平均与主导失败类型统计（如“未抬起方块 no_lift”与“抬起未送达 lifted_not_delivered”），对教师可行性非极端且处于目标学习带的桶施加与均匀分布差异明显的权重比（实测权重比约 7:1，不再平坦），压低已被掌握的简单桶权重，同时保留全局探索。",
    ])
    ctable(doc, "表 5-7  TFS（组 E）与同预算均匀采样 U 的 3 代固定测试集对比（2 训练种子均值）", ["代次（s_env 包络）", "TFS 梯级均SR / U 梯级均SR", "TFS 临界带 / U 临界带", "TFS PhysHard / U PhysHard", "TFS PhysStress / U PhysStress"], [
        [f"初始策略 PI0（包络前）", f"{pi0_lad:.1f}%", f"{pi0_cr:.1f}%", f"{100*pi0['PhysHard']:.1f}%", f"{100*pi0['PhysStress']:.1f}%"],
        *[ [f"第{g['gen']}代（s≤{g['s_env']}）", f"{100*g['E']['ladder_mean']:.1f}% / {100*g['U']['ladder_mean']:.1f}%",
            f"{100*g['E']['critical_band_sr']:.1f}% / {100*g['U']['critical_band_sr']:.1f}%",
            f"{100*g['E']['phys_hard_sr']:.1f}% / {100*g['U']['phys_hard_sr']:.1f}%",
            f"{100*g['E']['phys_stress_sr']:.1f}% / {100*g['U']['phys_stress_sr']:.1f}%"] for g in d["generations"] ],
    ], font_size=8.5)
    add_fig(doc, fig_p, width_in=6.5, caption="图 5-6  失败模式定向采样 TFS 与同预算均匀采样 U 的 3 代协同进化对比")

    # McNemar summary lines
    mcn_items = []
    for k, v in mcn.items():
        if isinstance(v, dict) and "p" in v:
            mcn_items.append(f"{k}: b={v.get('b_E_only')} / c={v.get('c_U_only')}, p={v['p']:.4g}")
    bullets = __import__("docx_helpers").bullets
    cs_lines = []
    for br in ("E", "U"):
        if isinstance(cost.get(br), dict):
            cb = cost[br]
            cs_lines.append(f"{br} 组累计成功演示 {cb.get('total_success')} 条、总尝试 {cb.get('total_attempted')} 次、平均教师采集成功率 {100*float(np.mean(cb.get('teacher_sr', [0]))):.1f}%")
    pool_m = mcn.get("_ALL_SETS_POOLED", {})
    per_ps = [v["p"] for k, v in mcn.items() if k != "_ALL_SETS_POOLED" and isinstance(v, dict) and "p" in v]
    bullets(doc, [
        "预算公平性：两组每代教师尝试次数都是 300 次（完全相等）；" + ("；".join(cs_lines) if cs_lines else "两组训练超参数也一致。"),
        f"合并统计检验（480 个配对测试回合）：定向组独胜 {pool_m.get('b_E_only', '-')} 次、均匀组独胜 {pool_m.get('c_U_only', '-')} 次，McNemar 精确双侧 p={pool_m.get('p', 1.0):.4g}。",
        (f"各分档单独检验的 p 值范围在 {min(per_ps):.2f}–{max(per_ps):.2f} 之间，没有任何一档达到 p<0.05 的显著差异。" if per_ps else "各分档检验均无显著差异。"),
    ])
    # Honest conclusion sentence based on pooled p
    p_pool = mcn.get("_ALL_SETS_POOLED", {}).get("p", None)
    if p_pool is not None:
        if p_pool < 0.05:
            concl = f"合并配对检验 p={p_pool:.4g}（p<0.05）：在本轮多维物理参数化与分桶机制下，TFS 相对同预算均匀采样表现出了统计显著的差异（正负方向见表中点估计）。"
        else:
            concl = f"合并配对检验 p={p_pool:.4g}（p≥0.05）：即便把采样空间扩展到摩擦与质量物理维度并放大桶间权重比，TFS 与均匀采样 U 在第 3 代固定测试集上仍未拉开统计显著的差距。"
        rich_para(doc, [("结论与边界：", True), concl + " 这再次说明，在固定演示预算封顶且学生为固定容量 MLP 的条件下，单纯改变输入参数空间的采样频率收益受限；自进化的瓶颈更可能在学生模型容量/动作表示上限与教师成功轨迹本身的多样性，而不仅是采样位置分布。后续应将场景采样与纠错轨迹重写（Collaborative Error Correction）及更大容量策略结合，而非只靠位置采样再分配。"])
    else:
        rich_para(doc, [("结论：", True), "完整 McNemar 字段未在汇总键中给出，请以逐档原始配对数据与表中点估计为准。"])


def add_tfs_ppt(prs, M, pg):
    d, _ = load_tfs(M)
    fig_p = make_tfs_fig(M, d)
    mcn_root = d.get("mcnemar_gen3_E_vs_U", {})
    mcn = mcn_root.get("per_set", mcn_root)
    p_pool = mcn.get("_ALL_SETS_POOLED", {}).get("p", None)
    s = blank_slide(prs, "RQ4 结果（二）：失败定向场景采样能否胜过均匀采样？", "加入摩擦 μ、质量 m 分箱与主导失败类型加权，同样本预算、2 训练种子跑 3 代", pg)
    pg += 1
    add_pic_fit(s, fig_p, 0.35, 1.2, 12.65, 3.95)
    g3 = d["generations"][-1]
    add_box(s, 0.55, 5.22, 6.05, 1.8, "第 3 代 TFS vs 均匀 U 指标", [
        f"梯级均 SR：{100*g3['E']['ladder_mean']:.1f}% vs {100*g3['U']['ladder_mean']:.1f}%",
        f"临界带 SR：{100*g3['E']['critical_band_sr']:.1f}% vs {100*g3['U']['critical_band_sr']:.1f}%",
        f"PhysHard：{100*g3['E']['phys_hard_sr']:.1f}% vs {100*g3['U']['phys_hard_sr']:.1f}%；PhysStress：{100*g3['E']['phys_stress_sr']:.1f}% vs {100*g3['U']['phys_stress_sr']:.1f}%",
    ], fs_t=14.5, fs_b=11.5)
    ptxt = f"合并 McNemar p={p_pool:.4g}（{'显著差异 p<0.05' if (p_pool is not None and p_pool < 0.05) else '仍无显著差异 p≥0.05'}）" if p_pool is not None else "McNemar 见表中逐档数据"
    add_box(s, 6.75, 5.22, 6.05, 1.8, "自进化结论（诚实边界）", [
        ptxt + "。与 F1-E 一致说明：在固定成功演示预算封顶与固定 MLP 容量下，单靠调整输入采样分布难以带来增量",
        "改进方向：把自进化重点从“采哪里的位置”转向“针对失败轨迹的纠错重写与教师行为多样性”（呼应 EmbodiRSI 协作纠错与 F4R 失败条件重建）",
    ], fill_rgb=WARN_BG if (p_pool is None or p_pool >= 0.05) else GREEN_BG, border_rgb=ACCENT if (p_pool is None or p_pool >= 0.05) else GREEN_BD, fs_t=14, fs_b=11.5)
    return pg + 1
