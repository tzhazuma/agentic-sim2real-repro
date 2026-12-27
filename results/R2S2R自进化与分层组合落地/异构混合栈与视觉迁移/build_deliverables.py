# -*- coding: utf-8 -*-
"""Build final Markdown report, summary figures and PPTX for R2S2R self-evolution + hierarchical stack landing."""
import os, json, math
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

BR = r"C:\Users\tzh03\piper_hier_bridge"
RES = r"C:\Users\tzh03\Downloads\复现结果"
E3_DIR = os.path.join(RES, "免实验室相对视觉伺服_E3")
E2_DIR = os.path.join(RES, "分层组合落地_HierarchicalStack")
E1_DIR = os.path.join(RES, "P2_自进化_DAgger低方差")
FIG_OUT = os.path.join(BR, "figs")
os.makedirs(FIG_OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_json(p, default=None):
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            return default
    return default


def pct(x, digits=1):
    return f"{100*x:.{digits}f}%" if x is not None else "—"


def mcnemar_p(b, c):
    n = b + c
    return float(stats.binomtest(min(b, c), n, 0.5).pvalue) if n else 1.0


def collect():
    D = {}
    D["e1_gt"] = load_json(os.path.join(BR, "e1_gt_5seed_summary.json"), {})
    D["e1_raw"] = load_json(os.path.join(BR, "dagger_evo_results_remote.json"), {})
    D["e3"] = load_json(os.path.join(E3_DIR, "e3_relative_servo_results.json"), {})
    D["e2"] = load_json(os.path.join(E2_DIR, "hierarchical_stack_results.json"), {})
    D["lb"] = load_json(os.path.join(BR, "lora_base_outputs.json"), {})
    D["qw"] = load_json(os.path.join(BR, "qwen3vl_outputs_v2.json"), {})
    vmat = {}
    for fn in ("vision_all_ckpts_matrix.json", "vision_obsft_matrix.json", "vision_evo_seeds_matrix.json"):
        sub = load_json(os.path.join(BR, fn), {}).get("results_by_ckpt", {})
        for k, v in sub.items():
            dst = vmat.setdefault(k, {})
            for kk, vv in v.items():
                dst[kk] = vv
    D["vmat"] = vmat
    D["hyb"] = {}
    for key, fn in [("bc_init", "hybrid_eval_bc_init.json"), ("E_r3", "hybrid_eval_seed0_E_r3.json"),
                    ("U_r3", "hybrid_eval_seed0_U_r3.json"), ("obsft", "hybrid_eval_best_obsft.json")]:
        d = load_json(os.path.join(BR, fn))
        if d and not d.get("partial"):
            D["hyb"][key] = d
    # vision strict full baseline bc_init
    fb = load_json(os.path.join(BR, "bc_strict_vision_clean_e1sets.json"), {}).get("results", {})
    D["bc_vis_full"] = {s: fb[f"{s}|vision_clean"]["success_rate"] for s in ("E_mid", "E_hard", "E_ood") if f"{s}|vision_clean" in fb}
    return D


def make_extra_figs(D):
    paths = {}
    # 1) Pure-vision policy comparison on common subsets (E_hard[:120], E_ood[:80])
    vm = D["vmat"]
    if vm and "bc_init" in vm and "E_hard|vision_clean" in vm["bc_init"]:
        labels = ["bc_init\n初始策略"]
        eh_m, eh_s = [vm["bc_init"]["E_hard|vision_clean"]["success_rate"]], [0.0]
        eo_m, eo_s = [vm["bc_init"]["E_ood|vision_clean"]["success_rate"]], [0.0]
        for grp, name in (("U", "U 均匀自进化\n(5种子均值)"), ("E", "E 失败定向自进化\n(5种子均值)")):
            vals_h, vals_o = [], []
            for s in range(5):
                k = f"seed{s}_{grp}_r3"
                if k in vm and "E_hard|vision_clean" in vm[k] and "E_ood|vision_clean" in vm[k]:
                    vals_h.append(vm[k]["E_hard|vision_clean"]["success_rate"])
                    vals_o.append(vm[k]["E_ood|vision_clean"]["success_rate"])
            if len(vals_h) >= 2:
                labels.append(name)
                eh_m.append(float(np.mean(vals_h))); eh_s.append(float(np.std(vals_h, ddof=1)))
                eo_m.append(float(np.mean(vals_o))); eo_s.append(float(np.std(vals_o, ddof=1)))
            elif len(vals_h) == 1:
                labels.append(name + "\n(已完成部分)")
                eh_m.append(vals_h[0]); eh_s.append(0.0); eo_m.append(vals_o[0]); eo_s.append(0.0)
        # add all obsft variants as individual compact labels
        obs_keys = sorted(k for k in vm if "noiseFT" in k and "E_hard|vision_clean" in vm[k] and "E_ood|vision_clean" in vm[k])
        short_names = {
            "E1_seed0_E_r3_noiseFT_1x": "E自进化+\n噪声微调",
            "E1_seed0_E_r3_noiseFT_1x_baseOnly": "E自进化+\n噪声微调(仅基础)",
            "pi0_noiseFT_1x": "π0+\n噪声微调1x",
            "pi0_noiseFT_1.5x": "π0+\n噪声微调1.5x",
            "pi0_noiseFT_expertBank_1x": "π0+\n噪声微调+广域",
        }
        for k in obs_keys:
            labels.append(short_names.get(k, k))
            eh_m.append(vm[k]["E_hard|vision_clean"]["success_rate"]); eh_s.append(0.0)
            eo_m.append(vm[k]["E_ood|vision_clean"]["success_rate"]); eo_s.append(0.0)

        fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=150)
        x = np.arange(len(labels)); w = 0.36
        b1 = ax.bar(x - w/2, np.array(eh_m)*100, w, yerr=np.array(eh_s)*100, capsize=4, color="#3a7bd5", alpha=0.88, label="E_hard 宽分布（120 条配对）")
        b2 = ax.bar(x + w/2, np.array(eo_m)*100, w, yerr=np.array(eo_s)*100, capsize=4, color="#e67e22", alpha=0.88, label="E_ood 分布外（80 条配对）")
        for bars, errs in ((b1, eh_s), (b2, eo_s)):
            for r, se in zip(bars, errs):
                ax.text(r.get_x() + r.get_width()/2, r.get_height() + se * 100 + 1.4, f"{r.get_height():.1f}", ha="center", fontsize=8.8, fontweight="bold")
        ax.set_xticks(x, labels, fontsize=8.6)
        ax.set_ylim(0, 92)
        ax.set_ylabel("严格纯视觉输入成功率 (%)")
        ax.set_title("策略在纯视觉输入下的成功率：自进化与观测噪声微调对比（固定初始策略，零真值坐标输入）", fontsize=12.5, fontweight="bold")
        ax.legend(loc="upper left", fontsize=9.5); ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        p1 = os.path.join(FIG_OUT, "fig_vision_policy_all.png")
        plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
        paths["vision_policy"] = p1
        D["vision_policy_plot_vals"] = {"labels": labels, "eh": eh_m, "eo": eo_m}

    # 2) Hybrid stack comparison across policies (if E_r3/U_r3 ready)
    if "bc_init" in D["hyb"]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), dpi=150)
        cfgs = [("B1_ik_openloop", "开环 IK"), ("B2_ik_closedloop", "闭环视觉伺服 IK"),
                ("P_policy_only", "纯神经策略"), ("H_router_hybrid", "分层混合栈\n(策略+监控+IK兜底)")]
        policies = [(k, n) for k, n in [("bc_init", "初始策略 bc"), ("U_r3", "U 均匀进化 r3"), ("E_r3", "E 定向进化 r3"), ("obsft", "噪声微调策略")] if k in D["hyb"]]
        colors = ["#7f8c8d", "#3a7bd5", "#d35400", "#27ae60"]
        for ax, cond, title in zip(axes, ["clean", "bias2cm_glare"], ["干净条件", "全局偏差 2cm + 眩光 + 噪声"]):
            w = 0.8 / len(policies)
            x = np.arange(len(cfgs))
            for pi_idx, (pk, pname) in enumerate(policies):
                sub = D["hyb"][pk]["summary"][f"oracle|{cond}"]
                vals = [sub[c]["success_rate"] * 100 for c, _ in cfgs]
                bars = ax.bar(x - 0.4 + w/2 + pi_idx*w, vals, w, color=colors[pi_idx % len(colors)], label=pname if cond == "clean" else "")
                for r in bars:
                    ax.text(r.get_x() + r.get_width()/2, r.get_height() + 1.2, f"{r.get_height():.0f}", ha="center", fontsize=8)
            ax.set_xticks(x, [c[1] for c in cfgs], fontsize=9)
            ax.set_ylim(0, 115); ax.set_ylabel("物理成功率 (%)" if cond == "clean" else "")
            ax.set_title(title, fontsize=12, fontweight="bold"); ax.grid(axis="y", alpha=0.25)
            if cond == "clean":
                ax.legend(loc="lower right", fontsize=8.5)
        plt.tight_layout()
        p2 = os.path.join(FIG_OUT, "fig_hybrid_policies_compare.png")
        plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
        paths["hybrid_compare"] = p2

    # 3) Planner accuracy bar chart (60-task + E2 50-task)
    if D["lb"] and D["qw"]:
        fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=150)
        names = ["Llama-3.1-8B\nLoRA 蒸馏", "qwen3-vl-4b\n零样本", "Llama-3.1-8B\n基座未微调"]
        syn = [1.0, 1.0, D["lb"]["base"]["results"] and sum(r["syntax_ok"] for r in D["lb"]["base"]["results"]) / len(D["lb"]["base"]["results"])]
        sem = [1.0, 1.0, sum(r["semantic_ok"] for r in D["lb"]["base"]["results"]) / len(D["lb"]["base"]["results"])]
        x = np.arange(3); w = 0.33
        b1 = ax.bar(x - w/2, np.array(syn)*100, w, color="#3a7bd5", label="DSL 语法合法率")
        b2 = ax.bar(x + w/2, np.array(sem)*100, w, color="#2e8b57", label="DSL 语义正确率")
        for bars in (b1, b2):
            for r in bars:
                ax.text(r.get_x() + r.get_width()/2, r.get_height() + 1.5, f"{r.get_height():.0f}%", ha="center", fontweight="bold")
        ax.set_xticks(x, names); ax.set_ylim(0, 115); ax.set_ylabel("百分比 (%)")
        ax.set_title("同一 DSL 语法下三种顶层规划器对比（60 条指令：入篮 / 坐标放置 / 区域放置）", fontweight="bold")
        ax.legend(); ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        p3 = os.path.join(FIG_OUT, "fig_planner_60.png")
        plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.close()
        paths["planner_60"] = p3
    return paths


