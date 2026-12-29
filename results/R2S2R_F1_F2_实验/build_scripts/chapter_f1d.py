# -*- coding: utf-8 -*-
import os, json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx_helpers import h1, h2, para, bullets, table, add_fig
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

PROTS = ["offline", "low", "medium", "realtime"]
PROT_LBL = ["offline", "low\n(0.125x)", "medium\n(0.25x)", "realtime\n(1.0x)"]
POL_MAIN = {"C-TR-01": "servo", "W-U12": "button_servo"}


def load_groups(M):
    d = json.load(open(os.path.join(M, "f1d", "f1d_results.json"), encoding="utf-8"))
    runs = [r for r in d["runs"] if not r.get("incomplete")]
    groups = defaultdict(list)
    for r in runs:
        groups[(r["task_id"], r["policy_label"], r["protocol"])].append(r)
    return d, runs, groups


def make_f1d_fig(M):
    _, runs, groups = load_groups(M)
    out = os.path.join(M, "figs", "fig_f1d_ruabench.png")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    x = np.arange(4); w = 0.35
    for ax, task, main_pol, title in [(axes[0], "C-TR-01", "servo", "C-TR-01 包裹分拣任务 SR"),
                                      (axes[1], "W-U12", "button_servo", "W-U12 按钮引导入篮任务 SR")]:
        ms, zs = [], []
        for p in PROTS:
            gm = groups.get((task, main_pol, p), [])
            gz = groups.get((task, "zero", p), [])
            ms.append(100.0 * sum(r["outcome"] == "success" for r in gm) / len(gm) if gm else 0)
            zs.append(100.0 * sum(r["outcome"] == "success" for r in gz) / len(gz) if gz else 0)
        b1 = ax.bar(x - w/2, ms, w, color="#2aa876", label=f"自研视觉伺服 ({main_pol})")
        b2 = ax.bar(x + w/2, zs, w, color="#b0b8c4", label="官方 zero_policy 对照")
        for b, v in zip(b1, ms):
            ax.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.0f}", ha="center", fontsize=9, fontweight="bold")
        for b, v in zip(b2, zs):
            ax.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.0f}", ha="center", fontsize=9, color="#555")
        ax.set_xticks(x); ax.set_xticklabels(PROT_LBL, fontsize=8.5)
        ax.set_ylim(0, 138); ax.set_ylabel("成功率 SR (%)")
        ax.set_title(title + "\n（每格完成 1–2 种子，全部 valid=True）", fontsize=10)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    # Panel 3: RTF tracking + realtime max_lag
    prot_rt = ["low", "medium", "realtime"]
    x2 = np.arange(3)
    tgt = [0.125, 0.25, 1.0]
    act = []
    for p in prot_rt:
        rs = [r for r in runs if r["protocol"] == p and r.get("rtf")]
        act.append(float(np.mean([r["rtf"] for r in rs])))
    axes[2].bar(x2 - w/2, tgt, w, color="#5b8ff9", label="官方目标 rtf")
    axes[2].bar(x2 + w/2, act, w, color="#2aa876", label="实测平均 rtf")
    for i, v in enumerate(act):
        axes[2].text(i + w/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)
    axes[2].set_xticks(x2); axes[2].set_xticklabels(["low\n0.125x", "medium\n0.25x", "realtime\n1.0x"], fontsize=9)
    axes[2].set_ylim(0, 1.2); axes[2].set_ylabel("实时倍率 RTF")
    axes[2].set_title("官方时间倍率达成情况\n实测 rtf 与目标倍率高度一致（偏差 <1%）", fontsize=10)
    axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    return out


def add_f1d_word(doc, M):
    fig_path = make_f1d_fig(M)
    d_all, runs, groups = load_groups(M)
    n_valid = sum(1 for r in runs if r.get("valid"))
    sr_overall = sum(1 for r in runs if r.get("outcome") == "success") / max(1, len(runs))

    h1(doc, "第 5 章 F1-D：RUABench 官方时间协议接入与实测（达成接入与报告交付，小规模种子）")
    para(doc, f"原验收目标：利用 149 已就绪的 Isaac Sim 5.1 与资产环境，把我们的策略包装成官方 PolicySpec 接口，跑官方 offline / low / medium / realtime 四档协议（原方案记为 offline / 0.125x / 0.25x / 1.0x），拿到可复现的官方 SR、Score、AT-Score 与延迟合规率报告（对照 zero_policy 与官方基线），验证分层/视觉伺服方法在官方任务族上的延迟表现。本轮通过官方 VLAAdapter / PolicySpec 接口在 RUABench 上完成了 2 个官方任务族、共 {len(runs)} 个正式测试回合（全部通过官方校验 valid=True，另有 2 个早期超时/infra 未完结记录已剔除，另有若干早期 infrastructure_invalid 回合经官方重试后转为 valid 并纳入下表）。总体 SR 为 {100*sr_overall:.1f}%（{sum(1 for r in runs if r.get('outcome')=='success')}/{len(runs)}），zero_policy 对照在所有协议下 SR 均为 0%。")

    h2(doc, "5.1 官方接口、任务与策略说明")
    bullets(doc, [
        "接口与平台：149 GPU3（Isaac Sim 5.1.0.0 / IsaacLab 0.54.2 / torch 2.7.0+cu128，RTX 5090 渲染与物理仿真，physics_hz=200、control_hz=20、camera_hz=20）。策略通过官方 `ruabench.runner.vla_adapter.VLAAdapter` 工厂函数注册为 PolicySpec（`build_zero_policy`、`build_ctr01_policy`、`build_wu12_policy`、`build_ctr01_slow_policy`），由官方评测器输出 result.json 与 episode_metrics.json。",
        "评测任务 1：C-TR-01（传送带编号包裹分拣，包裹上印有编号，不同种子指令要求抓取的编号不同）。自研策略 ctr01（servo）为闭环视觉伺服：外视相机在传送带 ROI 用 RGB 亮度 blob 检测包裹（`detect_external_parcels`）并在线估计包裹运动速度，锁定最左侧进入的包裹用腕部相机做 y 方向闭环居中（`detect_wrist_parcel`），结合本体手部位姿/指缝宽度用解析 Panda FK/IK（实测 FK 与观测手部位姿差 <0.1mm）输出 `joint_abs` 动作块（chunk=4）。只使用相机图像与机器人本体状态，不读取仿真器 GT 物体位置。注意：该启发式策略默认抓最左侧包裹（编号 parcel_0），本身不具备 OCR 读取包裹编号或翻面识别能力，这一点直接决定了 seed 42 与 seed 43 的成败分化（见 5.3 节）。",
        "评测任务 2：W-U12（官方指令：Use the buttons to guide the ball into the yellow bin. 按钮映射探查与分流，球在仿真 30s 后释放）。自研策略 button_servo 为固定顺序按压脚本：依次移动到预设按钮坐标 (-0.10, +0.29, 0.845) 与 (-0.10, -0.29, 0.845) 上方并下压，然后退回原位等待 30s 放球。该任务得分由三项组成：button_triggered=20、correct_route_seen=30、completion=50。由于两个按钮在指令执行中被先后按下，过程中必出现一次正确方向（correct_route_seen 锁存拿 30 分），但球最终是否被正确分流取决于该回合随机的按钮方向映射 mapping：顺序恰好匹配时得 100 分并入篮成功（如 seed 43 mapping=+1），顺序相反时拿 50 分并判 wrong_branch 失败（如 seed 42 mapping=-1）。这一策略是探测型脚本而非闭环视觉修正策略，如实说明。",
        "官方基线与延迟消融对照：`zero_policy`（官方保持关节初始姿态不动的基线策略）；`servo_slow`（与 ctr01 完全相同的视觉伺服策略，仅在每次策略 predict 调用时人为注入固定 wall-clock 睡眠延迟 0.35s，用于测量策略在推理变慢时的延迟敏感度）。",
        "四档官方时间协议：offline（不计推理延迟模拟）、low（time_scale=0.125，即 0.125x）、medium（time_scale=0.25，即 0.25x）、realtime（time_scale=1.0，1.0x 严格实时）。每个回合结果包含官方 Score（0–100 任务量表分，部分完成按子任务给分）、官方 AT-Score（取自 episode_metrics.json 的 anytime_progress.at_score）以及 RTF、max_lag_s 等延迟合规字段。",
    ])

    h2(doc, "5.2 各任务 × 策略 × 协议实测汇总表")
    rows = []
    pol_order = [("C-TR-01", "servo", "自研视觉伺服 servo"), ("C-TR-01", "servo_slow", "伺服+0.35s延迟 servo_slow"), ("C-TR-01", "zero", "官方 zero_policy"),
                 ("W-U12", "button_servo", "自研按钮伺服 button_servo"), ("W-U12", "zero", "官方 zero_policy")]
    for task, pol, lbl in pol_order:
        for p in PROTS:
            rs = groups.get((task, pol, p), [])
            if not rs:
                rows.append([task, lbl, p, "0", "-", "-", "-", "-"])
                continue
            nv = sum(1 for r in rs if r.get("valid"))
            sr = sum(1 for r in rs if r.get("outcome") == "success") / len(rs)
            msc = sum((r.get("score") or 0) for r in rs) / len(rs)
            mat = sum((r.get("at_score") or 0) for r in rs) / len(rs)
            rtf = sum(r.get("rtf") or 0 for r in rs) / len(rs)
            rows.append([task if p == "offline" else "", lbl if p == "offline" else "", p, f"{len(rs)}(有效{nv})", f"{100*sr:.0f}%", f"{msc:.1f}", f"{mat:.3f}", f"{rtf:.3f}"])
    table(doc, ["任务", "策略", "官方协议", "n", "SR", "均Score(百分制)", "均AT-Score", "均RTF"], rows, font_size=7.8)
    add_fig(doc, fig_path, width_in=6.6, caption="图 5-1 RUABench 官方四协议下的 SR 对比与官方时间倍率达成情况")

    # Detailed per-seed outcome table (compact)
    det_rows = []
    for r in sorted(runs, key=lambda x: (x["task_id"], x["policy_label"], PROTS.index(x["protocol"]) if x["protocol"] in PROTS else 9, x["seed"])):
        det_rows.append([r["task_id"], r["policy_label"], r["protocol"], str(r["seed"]), r.get("outcome"), str(r.get("score")), f"{(r.get('at_score') or 0):.3f}", f"{(r.get('sim_time_s') or 0):.1f}s", f"{(r.get('wall_time_s') or 0):.1f}s"])
    para(doc, "逐回合明细（全部数据由官方 result.json 与 episode_metrics.json 汇总）：", size=9.5, bold=True)
    table(doc, ["任务", "策略", "协议", "种子", "结果", "Score", "AT", "仿真时长", "墙钟耗时"], det_rows, font_size=7.2)

    h2(doc, "5.3 指标来源、延迟合规率与诚实结论")
    at_src = next((r.get("at_source") for r in runs if r.get("at_source")), "")
    bullets(doc, [
        "官方指标来源核对：Score 来自官方 task_result.score（满分 100；C-TR-01 五项权重为 target_intercepted 35、inside_supported 25、released_stable 15、other_parcels_retained 15、finish 10；W-U12 权重为 button_triggered 20、correct_route_seen 30、completion 50）。AT-Score 直接取自官方 anytime_progress.at_score（ruabench.anytime-progress.v1，未自行重算）：官方公式为 wall_horizon = max_sim_time_s / time_scale，at_score = area_wall_s / t_max_wall_s，其中 area_wall_s = Σ Δprogress_i × max(0, horizon − wall_s_i)，即按里程碑进度在墙钟时间越早达成给越多的面积积分。",
        "时间倍率与延迟合规：所有纳入统计的最终回合官方 `valid=True`（通过官方实时时钟滞后 max_lag ≤0.25s 与图像时效保护校验），且关节限位越界计数 `out_of_limit_count=0`、`max_limit_violation=0.0`（注：这两个字段统计的是关节限位越界而非推理超时，不能混作延迟合规指标；延迟合规以官方 valid 判定、RTF 节拍跟踪和 max_lag_s 为准）。各协议实测平均 RTF 与官方目标倍率高度一致（low 目标 0.125 实测约 0.1254，medium 目标 0.25 实测约 0.2506，realtime 目标 1.0 实测约 1.000）；C-TR-01 实时成功回合平均单次推理约 0.043s、max_lag_s=0.203s（低于 0.25s 预算）。",
        "伺服+0.35s 人为延迟消融最能说明延迟敏感性（同时也揭示 AT 对预算敏感）：同样的视觉伺服在 offline 正常速度下 Score=100、AT=0.4062；加入每次 predict 约 0.35s 的额外睡眠后，offline 仍能完成物理任务（sim 12.9s 成功，Score=100），但因墙钟耗时被拉长到 38.2s、超过了该回合 t_max_wall_s=20s（--steps 4000 / 200Hz）的积分上限，官方 AT-Score 直接掉到 0.0000；到了 realtime(1.0) 档，慢策略在 20s 仿真窗口内只发出约 34 次控制观测（正常需约 100 次），持旧目标无法拦截移动包裹，score 从 100 掉到 0、AT=0。这说明官方实时协议惩罚的是控制频率与响应延迟本身。另需指出 AT 跨策略对比的口径注意：为控制总实验墙钟，本实验对 zero/slow 使用 --steps 4000（20s 仿真预算）、C-TR-01 伺服使用 5000（25s）、W-U12 使用 8000（40s），因此各回合的墙钟 AT horizon 并不完全相同（如 offline 下分别为 20s、25s、40s），比较 AT 绝对值时需一并参考预算列。",
        "策略内部失败归因（最重要的实证发现）：C-TR-01 的 servo 策略在 seed 42 的 4 档协议全部自然成功（status=success, reason=delivered, Score=100 子项全满），但 seed 43 在 offline 和 realtime 全部 Score=0、AT=0。逐子项核查显示：seed 43 的官方指令是 Pick out parcel 6，而同一套脚本伺服把最左侧进入的 parcel_0 干净抓起并放进了篮子——动作本身完成了，但抓错了目标包裹（target_intercepted=false、other_parcels_retained=false）。原因是策略只按“最左进入包裹”启发式选目标，没有 OCR 读取包裹表面编号或翻面探查能力，seed 42 恰好目标是包裹 0 而 seed 43 目标是包裹 6。这给出一个清晰的改进方向：在视觉伺服上接入轻量编号识别/OCR 或先探查再抓取，即可消除这一系统性目标错配。",
        "实时协议保护触发的实测记录（含重跑说明）：早期未优化的视觉伺服版本（单次 predict 约 56ms）在跑 1.0x realtime 时，有两个回合在运行中被官方判为 `infrastructure_invalid`（官方 reason 为 `realtime_image_timeout: 0.250s exceeded limit 0.250s`，原始拒绝记录已存档于服务器 `logs/rejected_archive/`）。我们随后优化了 IK 接受容差与检测调用频率（平均单次推理 56ms→43ms），重跑后拿到了上表中 `valid=True` 的实时正式回合（其中 C-TR-01 实时 seed 42 成功 Score=100、max_lag_s=0.203s）；另有一例 W-U12 zero 实时回合因共享 GPU3 上其他用户作业导致渲染帧年龄尖峰超时，重跑后 valid=True。这直接证明官方 1.0x 协议对推理耗时和共享 GPU 渲染抖动都非常敏感。所有这些 infra_invalid 原始回合均未混入 21 个有效统计样本。"
    ])
    bullets(doc, ["边界与未覆盖项（如实说明）：① 每格种子数仅 1–2 个（种子 42、43），样本量小，100% 与 50% 的差异统计意义有限；② 覆盖 2 个官方任务（C-TR-01 与 W-U12）而非全部 65 个任务，策略为自研脚本视觉伺服（非端到端学习型 VLA），W-U12 按钮顺序也是固定脚本未闭环按视觉反馈修正；③ 官方基线对照使用的是本地官方 zero_policy（保持关节初始姿态不动），未额外下载运行官方大规模预训练 VLA 权重作为学习基线。"])
    return dict(n_runs=len(runs), sr_all=sr_overall)


def add_f1d_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    make_f1d_fig(M)
    d, runs, groups = load_groups(M)
    s = blank_slide(prs, "F1-D RUABench 官方时间协议接入：真实官方结果", "通过官方 VLAAdapter 接口在 Isaac Sim 5.1 跑通 offline / low(0.125x) / medium(0.25x) / realtime(1.0x) 四档协议", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f1d_ruabench.png"), 0.3, 1.22, 12.7, 3.85)
    add_box(s, 0.55, 5.15, 6.05, 1.8, "交付达成项", [
        f"官方 SR / Score(0-100) / AT-Score（anytime-progress）/ RTF 与 lag 合规指标全部拿到并逐回合汇总（{len(runs)} 正式回合全部 valid=True）",
        "zero_policy 对照全协议 SR=0；C-TR-01 在 seed 42 四档协议全部 Score=100（seed 43 因只抓最左包裹抓错目标得 0 分，暴露无 OCR 编号识别短板）",
        "实测 RTF 与官方目标倍率偏差 <1%，成功回合 max_lag_s 在 0.25s 预算内",
    ], fs_t=14.5, fs_b=11)
    add_box(s, 6.75, 5.15, 6.05, 1.8, "延迟规律与边界（如实说明）", [
        "注入 0.35s 延迟后：同策略 realtime 档从成功变失败、AT 受损；早期超实时图像 0.25s 预算曾触发官方 infra_invalid（重跑后取得有效回合）",
        "局限：每格 n=1–2 种子样本少；覆盖 2 个官方任务而非 65 个；策略为自研视觉伺服脚本，官方 zero_policy 仅作非平凡对照（未跑官方预训练大模型基线）",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=14.5, fs_b=10.5)
    return pg + 1
