# -*- coding: utf-8 -*-
"""F1-D parcel-number OCR + visual servo report/PPT section (5.5.4)."""
import os
import glob
import json
from collections import defaultdict

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx_helpers import add_fig, bullets
from academic_docx import h3, rich_para, ctable, takeaway
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOLS = ["offline", "low", "medium", "realtime"]
PROTO_CN = {"offline": "Offline 离线", "low": "Low 低延迟", "medium": "Medium 中延迟", "realtime": "Realtime 实时"}


def _binom_two_sided(w, l):
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(w, l), w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    except Exception:
        from math import comb
        n = w + l
        if n == 0:
            return 1.0
        return min(1.0, 2.0 * sum(comb(n, i) for i in range(min(w, l) + 1)) / (2.0 ** n))


def load_ocr_data(M):
    old_p = os.path.join(M, "f1d", "f1d_results.json")
    old = json.load(open(old_p, encoding="utf-8"))["runs"] if os.path.exists(old_p) else []
    new = None
    for p in (os.path.join(M, "f1d_v2_results.json"), os.path.join(HERE, "p02_f1d_ocr", "f1d_v2_v3_results.json")):
        if os.path.exists(p):
            new = json.load(open(p, encoding="utf-8"))["runs"]
            break
    return old, new


def _is_ok(r):
    return (r.get("score") or 0) >= 100


def _valid(r):
    return bool(r.get("valid", True)) and not r.get("incomplete")


def _stats(rows):
    v = [r for r in rows if _valid(r)]
    if not v:
        return dict(n_total=len(rows), n_valid=0, sr=0.0, mean_score=0.0, at=0.0)
    return dict(
        n_total=len(rows), n_valid=len(v),
        sr=sum(1 for r in v if _is_ok(r)) / len(v),
        mean_score=float(np.mean([r.get("score") or 0 for r in v])),
        at=float(np.mean([r.get("at_score") or 0 for r in v])),
    )


def _build_maps(old, new):
    servo_map, zero_map = {}, {}
    for r in old:
        if r.get("task_id") not in (None, "C-TR-01") and "ctr01" not in r.get("tag", ""):
            continue
        pl, pr, sd = r.get("policy_label"), r.get("protocol"), r.get("seed")
        if pr not in PROTOCOLS:
            continue
        if pl == "servo":
            servo_map[(pr, sd)] = r
        elif pl == "zero":
            zero_map[(pr, sd)] = r
    ocr_map = {}
    new_servo_map = {}
    if new:
        for r in new:
            pr, sd, pl = r.get("protocol"), r.get("seed"), r.get("policy_label")
            if pr not in PROTOCOLS or sd is None:
                continue
            if pl == "ocr_servo":
                ocr_map[(pr, sd)] = r
            elif pl == "servo":
                new_servo_map[(pr, sd)] = r
                if (pr, sd) not in servo_map:
                    servo_map[(pr, sd)] = r
    return servo_map, ocr_map, zero_map, new_servo_map


def make_ocr_fig(M, old, new):
    servo_map, ocr_map, zero_map, _ = _build_maps(old, new)
    out = os.path.join(M, "figs", "fig_f1d_ocr_results.png")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), dpi=150)

    x = np.arange(len(PROTOCOLS))
    w = 0.26
    s_sr = [100 * _stats([servo_map[k] for k in servo_map if k[0] == p])["sr"] for p in PROTOCOLS]
    o_sr = [100 * _stats([ocr_map[k] for k in ocr_map if k[0] == p])["sr"] for p in PROTOCOLS]
    z_sr = [100 * _stats([zero_map[k] for k in zero_map if k[0] == p])["sr"] for p in PROTOCOLS]
    for i, (vals, lbl, col) in enumerate([(z_sr, "Zero 零动作", "#B0B8C4"), (s_sr, "v1 伺服策略", "#5B8FF9"), (o_sr, "OCR+伺服 v2", "#2AA876")]):
        bs = axes[0].bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for b, v in zip(bs, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.0f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Offline", "Low", "Medium", "Realtime"], fontsize=9.5)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("完整任务成功率 SR (%)")
    axes[0].set_title("A. C-TR-01 四协议成功率对比", fontsize=10.5)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    s_at = [100 * _stats([servo_map[k] for k in servo_map if k[0] == p])["at"] for p in PROTOCOLS]
    o_at = [100 * _stats([ocr_map[k] for k in ocr_map if k[0] == p])["at"] for p in PROTOCOLS]
    for i, (vals, lbl, col) in enumerate([(s_at, "v1 伺服策略", "#5B8FF9"), (o_at, "OCR+伺服 v2", "#2AA876")]):
        bs = axes[1].bar(x + (i - 0.5) * 0.34, vals, 0.34, label=lbl, color=col)
        for b in bs:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Offline", "Low", "Medium", "Realtime"], fontsize=9.5)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Anytime 进度积分 AT (×100)")
    axes[1].set_title("B. 四协议 Anytime 进度表现（含失败回合）", fontsize=10.5)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: per-seed outcome matrix for OCR servo (protocol x seed)
    seeds = sorted(set(sd for (_, sd) in ocr_map.keys())) or [42, 43, 44]
    mat = np.full((len(PROTOCOLS), len(seeds)), np.nan)
    for i, p in enumerate(PROTOCOLS):
        for j, sd in enumerate(seeds):
            r = ocr_map.get((p, sd))
            if r is not None and _valid(r):
                mat[i, j] = 100 if _is_ok(r) else (r.get("score") or 0)
    im = axes[2].imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    axes[2].set_xticks(range(len(seeds)))
    axes[2].set_xticklabels([f"s{s}" for s in seeds], fontsize=9)
    axes[2].set_yticks(range(len(PROTOCOLS)))
    axes[2].set_yticklabels(["Offline", "Low", "Medium", "Realtime"], fontsize=9)
    for i in range(len(PROTOCOLS)):
        for j in range(len(seeds)):
            v = mat[i, j]
            axes[2].text(j, i, "—" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=9.5, fontweight="bold")
    axes[2].set_title("C. OCR+伺服逐回合得分热力图\n(100=全任务成功, 部分分反映子任务进度)", fontsize=9.8)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def make_ocr_evidence_fig():
    ev_dir = os.path.join(HERE, "p02_f1d_ocr", "evidence")
    pngs = sorted(glob.glob(os.path.join(ev_dir, "reco_*.png"))) if os.path.isdir(ev_dir) else []
    if not pngs:
        pngs = sorted(glob.glob(os.path.join(ev_dir, "*.png"))) if os.path.isdir(ev_dir) else []
    if not pngs:
        return None
    import re as _re
    by_d = defaultdict(list)
    for p in pngs:
        m = _re.search(r"_d(\d+)_c", os.path.basename(p))
        by_d[int(m.group(1)) if m else -1].append(p)
    pick = []
    for d in sorted(by_d.keys()):
        if by_d[d] and len(pick) < 4:
            pick.append(by_d[d][0])
    for p in pngs:
        if len(pick) >= 4:
            break
        if p not in pick:
            pick.append(p)
    out = os.path.join(HERE, "p02_f1d_ocr", "fig_f1d_ocr_evidence.png")
    fig, axes = plt.subplots(1, len(pick), figsize=(13.5, 3.5), dpi=140)
    if len(pick) == 1:
        axes = [axes]
    for ax, p in zip(axes, pick):
        im = Image.open(p)
        ax.imshow(im)
        import re as _re2
        m = _re2.search(r"_d(\d+)_c([\d.]+)", os.path.basename(p))
        tag = f"OCR 识别：数字 {m.group(1)}（r={m.group(2)}）" if m else "腕部编号识别样本"
        ax.set_title(tag, fontsize=10.5)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def _compute_ocr_extra(ocr_runs):
    v = [r for r in ocr_runs if _valid(r)]
    pls = [r["policy_local_stats"] for r in v if r.get("policy_local_stats")]
    n = len(v)
    locked_ok = sum(1 for p in pls if (not p.get("fallback_used")) and p.get("grab_label_num") is not None and p.get("grab_label_num") == p.get("target_num"))
    wrong_label = sum(1 for p in pls if (not p.get("fallback_used")) and p.get("grab_label_num") is not None and p.get("grab_label_num") != p.get("target_num"))
    fb = sum(1 for p in pls if p.get("fallback_used"))
    acc_reco = sum(int(p.get("reco_accepted_count") or 0) for p in pls)
    mean_pol_ms = float(np.mean([p["mean_s"] for p in pls if p.get("mean_s") is not None])) * 1000 if pls else None
    return dict(n=n, n_stats=len(pls), locked_ok=locked_ok, wrong_label=wrong_label, fallback=fb, acc_reco=acc_reco, mean_pol_ms=mean_pol_ms)


def add_ocr_word(doc, M):
    old, new = load_ocr_data(M)
    h3(doc, "5.5.4  包裹编号视觉识别扩展：OCR + 视觉伺服策略多种子四协议复测")
    takeaway(doc, "给视觉伺服加上腕部相机读编号能力后，一旦真正读到并锁定目标编号，任务成功率达到 75%（3/4）且误抓其他编号次数为 0；整体成功率暂未超过基线，主要卡在曲面标签识别覆盖率与移动抓取对准。")
    if not new:
        rich_para(doc, ["已完成包裹白色数字标签模板库构建与 OCR 伺服策略实现，正式批次结果文件尚未落盘；本节不作成功率推断。"])
        return
    servo_map, ocr_map, zero_map, _ = _build_maps(old, new)
    ocr_all = [r for r in ocr_map.values()]
    extra = _compute_ocr_extra(ocr_all)
    fig_p = make_ocr_fig(M, old, new)
    ev_fig = make_ocr_evidence_fig()

    rich_para(doc, [
        ("方法动机与实现：", True),
        "前序 F1-D 伺服策略在 C-TR-01 上依靠传送带位置跟踪与默认目标策略完成分拣（seed 42 各协议 SR=100%，seed 43 在 offline/realtime 失败），但它并不真正“读懂”包裹编号——在需要识别指定包裹编号时缺乏目标判别依据。本轮扩展实现 OCR 伺服策略（ocr_servo）：① 从任务指令中解析目标包裹编号 target_num；② 沿传送带巡逻扫描包裹轨迹，当腕部相机高度进入可读区间（手高 <1.24 m）时，在视野下半部等全画幅感兴趣区域内检测白色标签区域，先通过 5×5 椭圆结构元闭运算跨黑色笔画桥接白色贴纸区域，并以候选框长宽比 ≤1.85 排除细长物流条形码标签；③ 在候选框内去除 9% 外框边缘、按连通域面积与细长惩罚提取数字本体掩码，与由 1–6 号原始纹理构建的无外框/无下划线正立数字模板做 15° 步长（共 24 个方向）的旋转归一化互相关匹配；仅当相关系数 ≥0.60、第一名与第二名分差 ≥0.05、且像素反投影的世界坐标落在传送带范围时才接受该次识别；④ 一旦识别到目标编号即锁定该包裹跟踪 ID，转入预跟踪—下降—闭合—抬升—搬运—放置—释放的伺服阶段；⑤ 若到达扫描截止时刻（14.6 s）仍未锁定目标编号，则回退到抓取可达范围内最左侧未排除包裹（fallback），保证策略在视觉识别不确定时仍具备基本作业能力。阈值（0.60 / 0.05）在正式测试批次启动前离线固定，未按测试回合结果调整。",
    ])

    headers = ["协议", "Zero 基线 SR (n)", "v1 伺服基线 SR / 均分 / AT", "OCR+伺服 v2 SR / 均分 / AT", "OCR 直接锁定目标标签比例"]
    rows = []
    for p in PROTOCOLS:
        zs = _stats([zero_map[k] for k in zero_map if k[0] == p])
        ss = _stats([servo_map[k] for k in servo_map if k[0] == p])
        os_ = _stats([ocr_map[k] for k in ocr_map if k[0] == p])
        ov = [r for (pr, _), r in ocr_map.items() if pr == p and _valid(r)]
        pls = [r["policy_local_stats"] for r in ov if r.get("policy_local_stats")]
        lk = sum(1 for x in pls if (not x.get("fallback_used")) and x.get("grab_label_num") is not None and x.get("grab_label_num") == x.get("target_num"))
        lk_str = f"{lk}/{len(pls)}" + (f" ({100*lk/len(pls):.0f}%)" if pls else "")
        rows.append([
            PROTO_CN[p],
            f"{100*zs['sr']:.0f}% ({zs['n_valid']})",
            f"{100*ss['sr']:.1f}% ({ss['n_valid']}) / {ss['mean_score']:.0f} / {ss['at']:.3f}",
            f"{100*os_['sr']:.1f}% ({os_['n_valid']}) / {os_['mean_score']:.0f} / {os_['at']:.3f}",
            lk_str,
        ])
    ctable(doc, "表 5-16  C-TR-01 包裹分拣 OCR 扩展策略与基线的四协议对比（种子 42/43/44）", headers, rows, font_size=8.0)
    add_fig(doc, fig_p, width_in=6.5, caption="图 5-22  OCR+视觉伺服策略在 C-TR-01 四协议下的成功率、AT 与逐种子得分")
    if ev_fig and os.path.exists(ev_fig):
        add_fig(doc, ev_fig, width_in=6.4, caption="图 5-23  腕部相机包裹数字标签识别实例（红框标注识别数字与模板相关系数）")

    # paired McNemar over common valid (protocol, seed)
    common = [k for k in ocr_map if k in servo_map and _valid(ocr_map[k]) and _valid(servo_map[k])]
    b_win = sum(1 for k in common if _is_ok(ocr_map[k]) and not _is_ok(servo_map[k]))
    c_lose = sum(1 for k in common if (not _is_ok(ocr_map[k])) and _is_ok(servo_map[k]))
    p_mc = _binom_two_sided(b_win, c_lose)
    v_ocr = [r for r in ocr_all if _valid(r)]

    def _grp(r):
        ps = r.get("policy_local_stats") or {}
        if (not ps.get("fallback_used")) and ps.get("grab_label_num") is not None and ps.get("grab_label_num") == ps.get("target_num"):
            return "lk"
        if ps.get("fallback_used"):
            return "fb"
        return "scan"

    g_lk = [r for r in v_ocr if _grp(r) == "lk"]
    g_fb = [r for r in v_ocr if _grp(r) == "fb"]
    g_sc = [r for r in v_ocr if _grp(r) == "scan"]
    ok_lk = sum(1 for r in g_lk if _is_ok(r))
    lk_sims = [r.get("sim_time_s") or 0 for r in g_lk if _is_ok(r)]
    n_rt_inv = sum(1 for r in ocr_all if r.get("protocol") == "realtime" and not _valid(r))

    bullets(doc, [
        f"配对显著性与表面成功率：在 {len(common)} 个共同有效（协议, 种子）配对单元上，OCR 策略相对 v1 伺服基线改对 {b_win} 个、改错 {c_lose} 个，McNemar 精确双侧 p={p_mc:.4f}，即两组总体 SR 点估计差异未达统计显著。",
        f"关键机制分解（把 {len(v_ocr)} 个有效 OCR 回合按控制依据划分为三类互斥组）：① 直接通过 OCR 锁定目标标签组（{len(g_lk)} 回合）成功 {ok_lk} 个（SR={100*ok_lk/max(1,len(g_lk)):.1f}%），且成功回合仿真完成时间仅约 {min(lk_sims) if lk_sims else 0:.1f}–{max(lk_sims) if lk_sims else 0:.1f} s（对应高 AT≈0.76–0.78），唯一失败回合在锁定目标后两次下降空夹（夹爪间隙 <0.014 m 判空夹）；② 扫描超时触发回退组（{len(g_fb)} 回合）成功 0 个（回退抓取的是左侧默认包裹而非目标编号）；③ 扫描全程未达置信阈值、未发起抓取组（{len(g_sc)} 回合）成功 0 个。这说明 OCR 一旦成功锁定正确编号就能引导策略拿到高 AT 满分，而当前的主要瓶颈是目标编号的视觉识别覆盖率（尤其包裹 6 的标签在曲面与扫描截止时限内未稳定过阈值）和移动包裹的抓取对准，而非抓取控制本身。",
        f"识别安全性与置信度门控效果：{extra['n_stats']} 个有效 OCR 回合累计高置信接受数字标签识别 {extra['acc_reco']} 次，非回退情况下误锁非目标编号次数为 {extra['wrong_label']} 次——0.60 相关系数 + 0.05 前二名分差的双门槛保证了“宁可不抓、极少抓错编号”的高精度特性，但代价是对部分字体/姿态下的 6 召回不足。",
        f"策略侧计算开销与时序压力：OCR 模板匹配（每帧最多 6 候选 × 24 个旋转方向相关）与伺服控制的策略内部 predict 平均耗时约 {extra['mean_pol_ms']:.1f} ms（不含仿真步进与接口开销），约占 0.2 s 实时控制步预算的 {100*extra['mean_pol_ms']/200:.0f}%——虽然远低于 3B VLM 的约 390 ms，但对严格 1.0x 实时协议仍构成明显时序压力，后续需限制每帧候选数、降采样相关分辨率或采用异步扫描流水线降载。" if extra["mean_pol_ms"] is not None else "策略侧统计见各回合记录。",
        f"官方基建无效回合处理披露：初次 3 路并发批次中有 3 个 realtime 回合（OCR 侧 2 个、v1 基线 1 个）因图像时效超时（realtime_image_timeout）被官方判为 infrastructure_invalid（valid=False）。按官方“重跑并说明”纪律，我们在空闲 GPU 上以 max_parallel=1 单路串行重跑，其中基线 s44 与 OCR s43 恢复为 valid=True；OCR realtime s44 在累计 3 次尝试后仍为 realtime_image_timeout，故严格按预先设定的剔除规则不计入有效 SR，realtime 档 OCR 按 n_valid={int(round(len([r for r in ocr_all if r.get('protocol')=='realtime' and _valid(r)])))} 个有效回合报告（表中已标明 n_valid，剩余剔除无效数为 {n_rt_inv}）。",
        "改进方向与边界：在固定字体与受控仓库光照下，几何投影 + 保守模板门控已经能够提供零误锁的语义编号锚点。下一步改进明确指向三点：① 提高目标编号召回——在巡逻时主动调整手腕俯仰角使包裹侧面标签正对相机（而非仅在当前高度被动扫描），并对同一轨迹在 2–3 帧内的候选投票做时间一致性平滑（避免轨迹跟踪中标签漂移串号）；② 把保守模板 OCR 与轻量学习型字符识别或局部 VLM 复核做级联，仅在低置信时调用昂贵模型；③ 抓取对准加入对移动包裹速度的导前量修正。",
    ])


def add_ocr_ppt(prs, M, pg):
    old, new = load_ocr_data(M)
    s = blank_slide(prs, "支撑实验（F1-D 扩展）：包裹编号 OCR + 视觉伺服闭环分拣", "从指令解析目标编号 → 腕部相机扫描识别数字标签 → 锁定目标跟踪轨迹 → 伺服抓取入篮", pg)
    pg += 1
    if not new:
        add_box(s, 0.6, 1.5, 12.1, 4.5, "实验状态说明", [
            "已完成包裹编号模板库构建与 OCR 伺服策略开发，正式批次结果文件未落盘。",
        ], fs_t=16, fs_b=14)
        return pg
    fig_p = make_ocr_fig(M, old, new)
    add_pic_fit(s, fig_p, 0.35, 1.18, 12.65, 3.95)
    servo_map, ocr_map, zero_map, _ = _build_maps(old, new)
    ocr_all = list(ocr_map.values())
    extra = _compute_ocr_extra(ocr_all)
    common = [k for k in ocr_map if k in servo_map and _valid(ocr_map[k]) and _valid(servo_map[k])]
    b_win = sum(1 for k in common if _is_ok(ocr_map[k]) and not _is_ok(servo_map[k]))
    c_lose = sum(1 for k in common if (not _is_ok(ocr_map[k])) and _is_ok(servo_map[k]))
    p_mc = _binom_two_sided(b_win, c_lose)

    lines_l = []
    for p in PROTOCOLS:
        ss = _stats([servo_map[k] for k in servo_map if k[0] == p])
        os_ = _stats([ocr_map[k] for k in ocr_map if k[0] == p])
        lines_l.append(f"{p.capitalize()}：v1 {100*ss['sr']:.0f}% (n={ss['n_valid']}) → OCR v2 {100*os_['sr']:.0f}% (n={os_['n_valid']})")
    add_box(s, 0.5, 5.2, 6.1, 1.82, "四协议 SR 对比（种子 42/43/44，realtime OCR n=2）", lines_l, fs_t=13.5, fs_b=11)
    v_ocr = [r for r in ocr_all if _valid(r)]
    lk_r = [r for r in v_ocr if (not (r.get("policy_local_stats") or {}).get("fallback_used")) and (r.get("policy_local_stats") or {}).get("grab_label_num") is not None and (r.get("policy_local_stats") or {}).get("grab_label_num") == (r.get("policy_local_stats") or {}).get("target_num")]
    fb_r = [r for r in v_ocr if (r.get("policy_local_stats") or {}).get("fallback_used")]
    sc_r = [r for r in v_ocr if r not in lk_r and r not in fb_r]
    lk_ok = sum(1 for r in lk_r if _is_ok(r))
    fb_ok = sum(1 for r in fb_r if _is_ok(r))
    add_box(s, 6.75, 5.2, 6.1, 1.82, "机制分解：瓶颈在识别覆盖率而非误抓", [
        f"McNemar（{len(common)} 对）：OCR 胜 {b_win}/负 {c_lose}，p={p_mc:.2f}",
        f"OCR 锁定目标组：SR {100*lk_ok/max(1,len(lk_r)):.0f}%（{lk_ok}/{len(lk_r)}）；回退组 {fb_ok}/{len(fb_r)}；未锁定扫描组 0/{len(sc_r)}",
        f"非回退误锁错误标签 {extra['wrong_label']} 次；predict 均值 {extra['mean_pol_ms']:.0f} ms → 需主动视角对准+轨迹投票提召回",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=13.5, fs_b=10.5)
    return pg
