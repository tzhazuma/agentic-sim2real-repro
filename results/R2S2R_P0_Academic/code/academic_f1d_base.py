# -*- coding: utf-8 -*-
import os, json
from collections import defaultdict
from docx_helpers import bullets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
from docx_helpers import add_fig
from academic_docx import h3, rich_para, ctable
from academic_refs import cite
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

PROTS = ["offline", "low", "medium", "realtime"]


def load_groups(M):
    d = json.load(open(os.path.join(M, "f1d", "f1d_results.json"), encoding="utf-8"))
    runs = [r for r in d["runs"] if not r.get("incomplete")]
    g = defaultdict(list)
    for r in runs:
        g[(r["task_id"], r["policy_label"], r["protocol"])].append(r)
    return runs, g


def make_f1d_academic_fig(M):
    runs, g = load_groups(M)
    out = os.path.join(M, "figs", "fig_f1d_base_academic.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
    import numpy as np
    x = np.arange(4); w = 0.34
    for ax, task, pol, ttl in [(axes[0], "C-TR-01", "servo", "C-TR-01 包裹分拣任务"), (axes[1], "W-U12", "button_servo", "W-U12 按钮分流任务")]:
        ms = [100*sum(r["outcome"]=="success" for r in g.get((task,pol,p),[]))/len(g.get((task,pol,p),[1])) if g.get((task,pol,p)) else 0 for p in PROTS]
        zs = [100*sum(r["outcome"]=="success" for r in g.get((task,"zero",p),[]))/len(g.get((task,"zero",p),[1])) if g.get((task,"zero",p)) else 0 for p in PROTS]
        b1 = ax.bar(x - w/2, ms, w, color="#2AA876", label="自研策略")
        b2 = ax.bar(x + w/2, zs, w, color="#B0B8C4", label="官方 zero_policy")
        for b in b1:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+2, f"{b.get_height():.0f}", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(["offline", "low (0.125x)", "medium (0.25x)", "realtime (1.0x)"], fontsize=8)
        ax.set_ylim(0, 126); ax.set_ylabel("SR (%)"); ax.set_title(ttl + "（每格 n=1–2，均 valid=True）", fontsize=10)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def add_f1d_base_word(doc, M):
    runs, g = load_groups(M)
    fig_p = make_f1d_academic_fig(M)
    h3(doc, "5.5.3  RUABench 官方四档时间协议接入与视觉伺服实测（F1-D 基线）")
    rich_para(doc, [
        "接入方式：在 149 服务器的 Isaac Sim 5.1 环境中通过官方 VLAAdapter 接口注册策略（`build_zero_policy`、`build_ctr01_policy`、`build_wu12_policy`、`build_ctr01_slow_policy`），运行 RUABench",
        cite("ruabench"), "官方 offline、low（0.125x）、medium（0.25x）、realtime（1.0x）四档时间协议。共纳入 21 个正式测试回合（全部官方 valid=True，早期触发 infrastructure_invalid 或未完成回合经优化后重跑，未混入统计）。",
    ])
    ctable(doc, "表 5-11  RUABench 基线自研策略在各协议下的官方 SR、Score 与 AT 表现", ["任务与策略", "协议", "n（valid 数）", "SR", "平均 Score", "平均官方 AT"], [
        *[[f"C-TR-01 视觉伺服 servo" if i == 0 else "", p, f"{len(g.get(('C-TR-01','servo',p),[]))}",
           f"{100*sum(r['outcome']=='success' for r in g.get(('C-TR-01','servo',p),[]))/len(g.get(('C-TR-01','servo',p),[1])):.0f}%",
           f"{sum((r.get('score') or 0) for r in g.get(('C-TR-01','servo',p),[]))/max(1,len(g.get(('C-TR-01','servo',p),[]))):.0f}",
           f"{sum((r.get('at_score') or 0) for r in g.get(('C-TR-01','servo',p),[]))/max(1,len(g.get(('C-TR-01','servo',p),[]))):.3f}"] for i, p in enumerate(PROTS)],
        *[[f"W-U12 按钮脚本 button_servo" if i == 0 else "", p, f"{len(g.get(('W-U12','button_servo',p),[]))}",
           f"{100*sum(r['outcome']=='success' for r in g.get(('W-U12','button_servo',p),[]))/len(g.get(('W-U12','button_servo',p),[1])):.0f}%",
           f"{sum((r.get('score') or 0) for r in g.get(('W-U12','button_servo',p),[]))/max(1,len(g.get(('W-U12','button_servo',p),[]))):.0f}",
           f"{sum((r.get('at_score') or 0) for r in g.get(('W-U12','button_servo',p),[]))/max(1,len(g.get(('W-U12','button_servo',p),[]))):.3f}"] for i, p in enumerate(PROTS)],
    ], font_size=8.5)
    add_fig(doc, fig_p, width_in=6.4, caption="图 5-12  RUABench 官方四档时间协议下自研策略与官方 zero_policy 的 SR 对比")
    bullets(doc, [
        "视觉伺服实现与零策略对照：C-TR-01 策略仅用外视 RGB 亮度 blob 检测与腕部相机闭环居中配合解析 FK/IK（不读仿真 GT 物体位置）。官方 zero_policy 在所有任务与协议上 SR=0%、Score=0，验证了任务非平凡性。C-TR-01 在 seed 42 四档协议全部拿到 Score=100，实时协议实测 RTF=0.999、最大滞后 lag=0.203s（低于官方 0.25s 预算），单次推理平均约 43 ms。",
        "失败根因（目标识别而非控制）：C-TR-01 在 seed 43 上失败（Score=0）是因为包裹表面印有编号而任务要求抓取 parcel 6，脚本启发式只会抓最左侧的 parcel 0——策略把包裹 0 干净放进了篮子，但因抓错目标导致 target_intercepted=false。这直接促使我们在本轮 P0 扩展中为该策略增加包裹编号识别能力（结果见 5.5.4 节）。",
        "W-U12 探测型脚本边界与延迟消融：W-U12 脚本按固定顺序按压两个预设按钮并等 30 s 放球，最终入篮方向取决于随机按钮映射（seed 43 匹配得 100 分，seed 42 不匹配得部分分 50）。servo_slow 对照（注入每次调用 0.35 s 额外延迟）在 offline 仍能完成物理任务（sim 12.9 s 成功），但因墙钟耗时超过 20 s 预算上限使官方 AT 从 0.406 跌至 0.0，在 realtime 1.0x 下则失败——直接证实推理延迟与墙钟预算对闭环操作的硬约束。",
        "局限：本组每格种子数仅 1–2 个，覆盖 2 个任务而非全部 73 个动态任务配置，且未运行官方预训练大模型基线（仅用官方 zero_policy 对照）。",
    ])


def add_f1d_base_ppt(prs, M, pg):
    M_dir = M
    fig_p = make_f1d_academic_fig(M_dir)
    s = blank_slide(prs, "支撑实验（四）：RUABench 官方四档时间协议接入", "官方 VLAAdapter 接口在 Isaac Sim 5.1 跑通 offline / 0.125x / 0.25x / 1.0x 四档协议", pg); pg += 1
    add_pic_fit(s, fig_p, 0.4, 1.15, 12.5, 3.95)
    add_box(s, 0.5, 5.2, 6.1, 1.82, "正向结果", [
        "21 个正式回合全部 valid=True；zero_policy 对照全 0",
        "C-TR-01 seed 42 四档全 Score=100；realtime RTF=0.999、lag 0.203s<0.25s",
        "W-U12 按钮任务多协议 Score=50–100",
    ], fs_t=14, fs_b=11.5)
    add_box(s, 6.75, 5.2, 6.1, 1.82, "失败归因与改进引出（见 5.5.4）", [
        "seed 43 目标为 parcel 6，旧脚本无 OCR 会抓默认 parcel 0 → 抓错对象",
        "注入 0.35s 延迟后实时档失败；离线 AT 因墙钟超预算归零",
        "样本规模小（每格 n=1–2）、仅覆盖 2 任务 → 引出本轮包裹编号 OCR 扩展",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=13.5, fs_b=11)
    return pg + 1
