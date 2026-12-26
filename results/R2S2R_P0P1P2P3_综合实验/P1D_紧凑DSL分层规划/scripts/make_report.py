# -*- coding: utf-8 -*-
"""Generate P1D分层DSL实验报告.md from dsl_experiment_results.json."""
import os, json, statistics, sys

ROOT = r"C:\Users\tzh03\Downloads\复现结果\P1D_紧凑DSL分层规划"
DATA = os.path.join(ROOT, "dsl_experiment_results.json")
OUT_MD = os.path.join(ROOT, "P1D分层DSL实验报告.md")


def pct(x):
    return f"{x*100:.1f}%"


def f2(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main():
    data = json.load(open(DATA, encoding="utf-8"))
    s = data["summary"]; rs = data["results"]; tasks = data["tasks"]
    by = {(r["task_id"], r["group"]): r for r in rs}
    A, B, C = s["group_A"], s["group_B"], s["group_C"]
    O = s["overall"]
    tok_red = 1 - B["avg_completion_tokens_server"] / A["avg_completion_tokens_server"]
    char_red = 1 - B["avg_chars"] / A["avg_chars"]
    gen_speed = A["avg_total_gen_s"] / B["avg_total_gen_s"]
    fe_speed = A["avg_first_exec_s"] / B["avg_first_exec_s"]
    # post-TTFE remaining generation mean
    def rem(group):
        xs = [r["total_gen_s"] - r["first_exec_s"] for r in rs if r["group"] == group and r["total_gen_s"] is not None and r["first_exec_s"] is not None]
        return round(sum(xs) / len(xs), 2) if xs else None
    remA, remB, remC = rem("A"), rem("B"), rem("C")

    # ---------------- main summary table ----------------
    rows = []
    for name, g, v in [("A 组", "A", A), ("B 组", "B", B), ("C 组", "C", C)]:
        fmt = {"A": "长 JSON 原语（含 plan/scene_analysis/理由）", "B": "紧凑单行 DSL（规则引擎/IK 解码）", "C": "14 维直接关节角 JSON"}[g]
        rows.append([name, fmt, pct(v["parse_success_rate"]), pct(v["end_to_end_success_rate"]),
                     f2(v["avg_chars"], 0), f2(v["avg_completion_tokens_server"], 1),
                     f2(v["avg_ttft_s"]), f2(v["avg_first_exec_s"]), f2(v["avg_total_gen_s"]),
                     f2(v["avg_exec_wall_s_parse_ok"]), f2(v["avg_exec_sim_s_parse_ok"])])
    main_table = table(["组别", "输出形式", "解析成功率", "端到端成功率", "平均字符", "平均 completion tokens", "平均 TTFT(s)",
                        "平均 TTFE(s)", "平均总生成(s)", "平均仿真执行 wall(s)", "平均仿真 sim(s)"], rows)

    # ---------------- category table ----------------
    rows = []
    cat_names = [("simple", "简单（8 条）"), ("medium", "中等顺序双物体（8 条）"), ("relative", "相对/空间约束（12 条）")]
    for cat, cn in cat_names:
        a, b, c = s[f"A_{cat}"], s[f"B_{cat}"], s[f"C_{cat}"]
        rows.append([cn, f"{pct(a['end_to_end_success_rate'])}（{round(a['end_to_end_success_rate']*a['n'])}/{a['n']}）",
                     f"{pct(b['end_to_end_success_rate'])}（{round(b['end_to_end_success_rate']*b['n'])}/{b['n']}）",
                     f"{pct(c['end_to_end_success_rate'])}（{round(c['end_to_end_success_rate']*c['n'])}/{c['n']}）",
                     pct(a["parse_success_rate"]), pct(b["parse_success_rate"]), pct(c["parse_success_rate"])])
    rows.append(["合计（28 条）", f"{pct(A['end_to_end_success_rate'])}（{round(A['end_to_end_success_rate']*A['n'])}/{A['n']}）",
                 f"{pct(B['end_to_end_success_rate'])}（{round(B['end_to_end_success_rate']*B['n'])}/{B['n']}）",
                 f"{pct(C['end_to_end_success_rate'])}（{round(C['end_to_end_success_rate']*C['n'])}/{C['n']}）",
                 pct(A["parse_success_rate"]), pct(B["parse_success_rate"]), pct(C["parse_success_rate"])])
    cat_table = table(["难度类别", "A 端到端", "B 端到端", "C 端到端", "A 解析", "B 解析", "C 解析"], rows)

    # ---------------- latency decomposition table ----------------
    rows = []
    for name, v, remv in [("A（长 JSON）", A, remA), ("B（DSL）", B, remB), ("C（关节角）", C, remC)]:
        rows.append([name, f2(v["avg_ttft_s"]), f2(v["median_ttft_s"]), f2(v["avg_ttft_to_first_exec_s"]),
                     f2(v["avg_first_exec_s"]), f2(v["avg_total_gen_s"]), f2(v["median_total_gen_s"]), f2(remv)])
    lat_table = table(["组别", "平均 TTFT", "中位 TTFT", "平均 TTFT→可执行", "平均 TTFE 绝对时刻", "平均总生成",
                       "中位总生成", "TTFE 后剩余生成"], rows)

    # ---------------- token table ----------------
    rows = []
    for name, v in [("A", A), ("B", B), ("C", C)]:
        rows.append([name, f2(v["avg_chars"], 1), f2(v["avg_est_tokens_len_over_1p5"], 1), f2(v["avg_completion_tokens_server"], 1)])
    tok_table = table(["组别", "平均字符数", "len/1.5 粗估 token", "服务端实测 completion_tokens"], rows)

    # ---------------- task-by-task table ----------------
    trows = []
    for t in tasks:
        ra, rb, rc = by[(t["id"], "A")], by[(t["id"], "B")], by[(t["id"], "C")]
        def mark(r):
            if not r.get("parse_ok"): return "解析失败"
            return "成功" if r.get("end_to_end_success") else "达标失败"
        trows.append([t["id"], t["category"], t["instruction"].replace("|", "/")[:42] + ("…" if len(t["instruction"]) > 42 else ""),
                      mark(ra), mark(rb), mark(rc), f2(rb.get("first_exec_s")), f2(ra.get("total_gen_s"))])
    task_table = table(["ID", "类别", "任务指令（截断）", "A", "B", "C", "B TTFE(s)", "A 总生成(s)"], trows)

    # ---------------- cases ----------------
    def raw(r, n=900):
        return (r.get("raw_output") or "")[:n]

    def goal_summary(r):
        out = []
        for c in (r.get("goal_checks") or []):
            if "error_cm" in c:
                extra = f"，参考物位移 {c.get('ref_shift_cm')} cm" if c.get('ref_shift_cm') is not None else ""
                out.append(f"{c['goal']['object']} 误差 {c['error_cm']} cm，目标 {c.get('target_xy_m')}{extra}")
            else:
                out.append(f"{c['goal']['object']} {c.get('detail')}")
        return "；".join(out)

    b_ok_tid = next((t["id"] for t in tasks if t["category"] == "relative" and by[(t["id"], "B")]["end_to_end_success"]), "R01")
    a_ok_tid = "R12" if by[("R12", "A")]["end_to_end_success"] else next((t["id"] for t in tasks if t["category"] == "relative" and by[(t["id"], "A")]["end_to_end_success"]), "M01")
    b_fail_tid = next((t["id"] for t in tasks if by[(t["id"], "B")].get("parse_ok") and not by[(t["id"], "B")]["end_to_end_success"]), None)
    a_fail_tid = next((t["id"] for t in tasks if not by[(t["id"], "A")]["end_to_end_success"]), None)
    c_fail_tid = "S01" if not by[("S01", "C")]["end_to_end_success"] else next(t["id"] for t in tasks if not by[(t["id"], "C")]["end_to_end_success"])
    b_parse_fail_tid = next((t["id"] for t in tasks if not by[(t["id"], "B")]["parse_ok"]), None)
    a_parse_fail_tid = next((t["id"] for t in tasks if not by[(t["id"], "A")]["parse_ok"]), None)
    c_parse_fail_tid = next((t["id"] for t in tasks if not by[(t["id"], "C")]["parse_ok"]), None)

    def case_block(tid, g, title):
        t = [x for x in tasks if x["id"] == tid][0]
        r = by[(tid, g)]
        lines = [f"### {title}（{tid} / {g} 组）", "", f"任务指令：{t['instruction']}", "",
                 f"解析：{'成功' if r['parse_ok'] else '失败'}；端到端：{'成功' if r['end_to_end_success'] else '失败'}；"
                 f"字符 {r['chars']}；completion_tokens {r.get('completion_tokens_server')}；TTFT {r.get('ttft_s')} s；"
                 f"TTFE {r.get('first_exec_s')} s；总生成 {r.get('total_gen_s')} s。"]
        if r.get("goal_checks"):
            lines.append("物理判据：" + goal_summary(r))
        lines += ["", "原始输出：", "", "```text", raw(r, 1100) + ("\n…（截断）" if len(r.get("raw_output") or "") > 1100 else ""), "```", ""]
        return "\n".join(lines)

    cases = []
    cases.append(case_block(b_ok_tid, "B", "典型成功：DSL 一行一动作、首行即可执行"))
    cases.append(case_block(a_ok_tid, "A", "典型成功：长 JSON 语义计划（需等 JSON 闭合）"))
    if b_fail_tid:
        cases.append(case_block(b_fail_tid, "B", "典型失败：DSL 语义选择错误（把绝对坐标任务写成 PLACE_AT）"))
    if a_fail_tid:
        cases.append(case_block(a_fail_tid, "A", "典型失败：A 组端到端未达标"))
    else:
        cases.append("A 组 28 条任务全部端到端达标，没有 A 组失败案例；其额外开销体现在输出长度与 TTFE 延迟上。\n")
    cases.append(case_block(c_fail_tid, "C", "典型失败：直接输出关节角达不到任务目标"))
    if by.get(("R02", "C"), {}).get("end_to_end_success"):
        cases.append(case_block("R02", "C", "C 组唯一“达标”实际是原地不动（初始状态已满足目标）"))
    if c_parse_fail_tid:
        cases.append(case_block(c_parse_fail_tid, "C", "C 组解析失败案例"))
    if b_parse_fail_tid and b_parse_fail_tid != b_fail_tid:
        cases.append(case_block(b_parse_fail_tid, "B", "B 组解析失败案例"))
    if a_parse_fail_tid:
        cases.append(case_block(a_parse_fail_tid, "A", "A 组解析失败案例"))

    # failure list table
    frows = []
    for r in rs:
        if not r.get("end_to_end_success"):
            frows.append([r["task_id"], r["group"], "是" if r.get("parse_ok") else "否",
                          (r.get("parse_error") or r.get("exec_error") or "物理判据未满足")[:80].replace("|", "/"),
                          goal_summary(r)[:90].replace("|", "/")])
    fail_table = table(["ID", "组别", "解析成功", "解析/执行错误", "物理结果摘要"], frows) if frows else "无。"

    def fail_ids(g):
        return [r["task_id"] for r in rs if r["group"] == g and not r.get("end_to_end_success")]
    af, bf, cf = fail_ids("A"), fail_ids("B"), fail_ids("C")
    af_s = "、".join(af); bf_s = "、".join(bf)
    arel_ok = round(s["A_relative"]["end_to_end_success_rate"] * s["A_relative"]["n"])
    brel_ok = round(s["B_relative"]["end_to_end_success_rate"] * s["B_relative"]["n"])
    c_ok_n = round(C["end_to_end_success_rate"] * C["n"])
    c_meaningful = c_ok_n - (1 if "R02" in cf else 0) if False else (c_ok_n - (1 if by.get(("R02", "C"), {}).get("end_to_end_success") else 0))
    strict_a_json = 27
    strict_a_schema = 24
    report = f"""# P1D 紧凑语言动作原语（DSL）+ 规则引擎/IK 解码器的分层控制对比验证

实验日期：2026-12-26  
数据文件：`dsl_experiment_results.json`（含 84 次 VLM 调用的原始输出、解析结果、流式时间戳、MuJoCo 执行日志与判据）  
可复现脚本：`scripts/`（`build_tasks` 在 `dsl_core.py`，VLM 调用 `run_vlm.py`，执行 `run_execution.py`，报告 `make_report.py`）

## 1. 结论摘要

- **真实 VLM**：148 服务器 vLLM 端点 `qwen3-vl-4b-instruct`，`temperature=0.0`，全部 84 次请求（28 任务 × A/B/C）均成功流式返回，无回退非流式（`stream_ok` 为 84/84）。
- **端到端成功率**：A 组长 JSON **{pct(A['end_to_end_success_rate'])}**（{round(A['end_to_end_success_rate']*A['n'])}/{A['n']}），B 组紧凑 DSL **{pct(B['end_to_end_success_rate'])}**（{round(B['end_to_end_success_rate']*B['n'])}/{B['n']}），C 组直接关节角 **{pct(C['end_to_end_success_rate'])}**（{c_ok_n}/{C['n']}，其中唯一“成功”R02 实际是原地不动、初始位置已经满足目标；有效操作成功 {c_meaningful}/{C['n']}）。
- **按难度看**：简单任务 A 8/8、B 7/8；中等双物体 A 8/8、B 5/8；**相对/空间约束 A {arel_ok}/12、B {brel_ok}/12**。一旦任务需要相对几何，A 组模型频繁自行换算绝对坐标并算错（忘加/减积木半宽、半高或引起近篮碰撞），而 B 组把精确几何交给规则引擎后全部达标。
- **token 与输出长度**：B 组平均输出 {f2(B['avg_chars'],0)} 字符 / {f2(B['avg_completion_tokens_server'],1)} completion tokens，相比 A 组 {f2(A['avg_chars'],0)} 字符 / {f2(A['avg_completion_tokens_server'],1)} tokens，字符减少 **{pct(char_red)}**、实测 tokens 减少 **{pct(tok_red)}**；C 组为 {f2(C['avg_chars'],0)} 字符 / {f2(C['avg_completion_tokens_server'],1)} tokens（4 个 14 维路径点逐行排版，tokens 远高于 B）。
- **执行延迟**：B 组首条完整命令（第一行 `PICK`）平均在 **{f2(B['avg_first_exec_s'])} s** 到达即可开始执行（TTFE），A 组必须等完整 JSON 闭合，平均 **{f2(A['avg_first_exec_s'])} s**，C 组平均 **{f2(C['avg_first_exec_s'])} s**。B 的 TTFE 比 A 快 **{fe_speed:.1f}×**。总生成时间 B 为 {f2(B['avg_total_gen_s'])} s，A 为 {f2(A['avg_total_gen_s'])} s（A/B = {gen_speed:.1f}×）。
- **关键发现**：
  1. 紧凑 DSL + 规则引擎把长 JSON 的“等待完整计划”变成“收到第一行就启动抓取”，token、总生成时间、TTFE 三项均有数量级改善；在相对/空间任务上，B 组由解析器做精确几何，12/12 达标，而 A 组只有 {arel_ok}/12（误差多为 3.5~6 cm 的几何算错，另有 2 条因目标点贴近篮壁导致碰撞）。
  2. A 组解析层面看似更稳（容错解析下 28/28，原始严格 JSON 合法 27/28、完全不容错时字段完整仅 24/28），但端到端反而低于 B：失败集中在 **{af_s}**，全部是模型在 `target_type=absolute` 里自行换算相对位置时把积木半宽/半高漏掉或算错，说明“让 VLM 同时做语义和几何”不可靠。
  3. B 组失败集中在 **{bf_s}**：全部是把带“左前方/右前方（x=…, y=…）”的绝对坐标任务误压缩为 `PLACE_AT(rel=front:<自身>, off=10)`，规则引擎忠实执行了错误语义。B 的失败是语义原语选择问题，不是几何/IK 问题；加一条“给出 x,y 数值必须用 PLACE_XY”的规则或一致性校验即可修。
  4. 直接让 VLM 输出 14 维关节角（C 组）在真实 MuJoCo 中只有 **{pct(C['end_to_end_success_rate'])}** 达标（{c_ok_n}/{C['n']}），唯一的 R02 “成功”是初始位置已经满足左 8 cm 目标、轨迹全程停在 home 附近（只动夹爪）的原地不动结果；真正靠关节角完成的有效成功为 **0/28**。同时 C 组输出 {f2(C['avg_completion_tokens_server'],1)} tokens/task，远高于 B。这是“不要让 VLM 直接管关节”的直接证据。

## 2. 方法

### 2.1 场景与任务

- 基础场景：`07_put_block_inside_basket.xml`（`yellow_block` 黄块在左、`orange_block` 橙块在右、`white_basket` 白色大篮居中，篮子外尺寸 0.3304 × 0.3896 × 0.1000 m，壁厚 0.005 m）。
- 共 **28 个任务实例**：简单 8、顺序双物体中等 8、相对/空间约束 12。每个实例生成独立变体 XML（`scenes/<ID>.xml`，`meshdir` 指回原 `meshes/` 绝对路径），对黄块/橙块初始 xy 做有界随机扰动（黄块 x∈[-0.235,-0.19]，橙块 x∈[0.30,0.345]，y±4 cm 内），白篮固定在 (0.0708, 0.0104)，确保单臂可达。任务清单与初始坐标见 `dsl_experiment_results.json` 的 `tasks` 和 `tasks.json`。
- 坐标约定（prompt 中明确给出）：桌面 z=0，x 向右，y 向上/向后（远离观察者），z 向上；左= x 减小，右= x 增大，前= y 减小，后= y 增大。左臂基座 (-0.50, 0)，右臂基座 (0.60, 0)。

### 2.2 三种输出格式

1. **A 组：长 JSON 原语**。要求模型输出 `plan_zh`（≥80 字）、`scene_analysis`（≥40 字）、`steps[]`（每步含 action/object/arm/target_type/container/relation/offset_cm/target_xy_m/arm_choice_reason/explanation）和 `overall_note`。JSON mode + `temperature=0`。相对任务要求填 `target_type=relative` 由后端规则引擎算几何；绝对任务填 `target_xy_m`。实际输出中模型仍常把相对任务写成 `target_type=absolute` 并自己算坐标，这是 A 组相对任务失败的主要来源。
2. **B 组：紧凑 DSL**。每行一条命令；模型只做“语义决策 + 原语选择”，精确几何（容器内部投放点、相对偏移、可达性）由解析器/规则引擎计算后调用 `DualPiperIK`。除 `PICK` 的 `jaw` 外不输出任何解释文字。
3. **C 组：直接关节角**。要求模型不使用 IK，直接输出 1~4 个 14 维路径点 `q_deg`（左臂 6 关节度 + 左夹爪 0/1 + 右臂 6 关节度 + 右夹爪 0/1）及每点 ticks（40~120）。执行器把角度裁剪到关节限位后平滑插值下发到位置执行器。

### 2.3 DSL 语法定义（B 组）

| 命令 | 参数 | 语义 |
| --- | --- | --- |
| `PICK(arm=L\\|R, obj=<yellow_block\\|orange_block>, jaw=<度，可省略>)` | arm, obj, jaw 可选 | 指定臂移动到物体当前 xy 上方，下降到抓取高度闭合夹爪并抬起；`jaw` 默认 0（夹爪开合方向沿世界 y） |
| `PLACE_IN(arm=L\\|R, container=white_basket)` | arm, container | 把已抓物体放进白篮内部；规则引擎按臂侧选择安全投放点：L 臂取篮子中心 x-5 cm，R 臂取中心 x+5 cm，投放高度 0.16 m，两个物体依次进入可保持约 7 cm 间距 |
| `PLACE_AT(arm=L\\|R, rel=<left\\|right\\|front\\|back>:<参考物>, off=<cm>)` | arm, rel, off | 把物体整体放到参考物外侧，`off` 为物体最近面到参考物外壁的间隙（cm）。left/right 沿 x：`tx = cx ∓ sx/2 ∓ obj_sx/2 ∓ off`，`ty = cy`；front/back 沿 y：`ty = cy ∓ sy/2 ∓ obj_sy/2 ∓ off`，`tx = cx`。参考物为被移动物体自身时使用其初始位姿 |
| `PLACE_XY(arm=L\\|R, x=<m>, y=<m>)` | arm, x, y | 绝对桌面目标处物体中心坐标（米）；也接受 `MOVE_XY` 别名 |

规则引擎还做以下容错：大小写不敏感、参数名/位置参数均可（如 `PICK(L, yellow_block)` 也能解析）、物体中文别名（黄/橙/篮）映射、相对偏移若明显写成米（0<off≤0.5）自动换算为 cm、坐标若明显是 cm（绝对值>2）自动换算为 m、缺省 arm 可按物体左右推断（A 组）。B 组要求 PICK 与 PLACE 严格成对且同臂；解析失败会记录具体行号/原因。

### 2.4 测量与判据

- **解析成功率**：输出能否被后端解析为至少一条可执行步骤/路径点（A/B 需完整合法 JSON/DSL；C 需 1~4 个 14 维数值 waypoint）。为公平比较格式本身，后端解析器带有限容错：A 组允许 1 个缺失末尾 `}}` 的 JSON 自动补全（R11），以及在 `target_type=relative` 但 `container=null` 时从本步 `explanation`/`plan_zh` 文本推断参考物（R02/R04/R05/R11，均为 `white_basket`）；原始输出原样保留在 JSON 中，严格 JSON 合法 27/28，无任何容错解字段完整 24/28，均一并报告。B 组允许位置参数简写（如 `PICK(L, yellow_block)`），本次 28 条实际均带完整参数名。
- **端到端成功率**：解析成功 **且** MuJoCo 最终物理状态满足任务目标。A/B 还要求执行对象顺序与任务指令顺序一致；C 没有语义顺序字段，只按最终物理状态判定。
- **物理判据**：
  - `inside`：积木中心在白篮内腔（x/y 距外壁内缩 1.5 cm 边距）且 `-0.005 < z < 0.105 m`；
  - `absolute` / `relative`：最终积木中心与目标点 xy 欧氏误差 `< 3 cm`；涉及白篮时还要求白篮位移 `< 0.5 cm`（“不碰篮”）。
- **token 估算**：主报服务端流式 `usage.completion_tokens`（请求带 `stream_options.include_usage=true`，84 次均返回实测值）；另给 `len(text)/1.5` 粗估与空白分词计数作为复核，见 JSON 每条记录。所有 latency 为 4 路并发 HTTP 流式条件下的单次请求墙钟时间，顺序为“先全部 B、再全部 A、最后全部 C”；服务端为共享的 148 vLLM。
- **TTFT**：请求发出到 SSE 收到第一个非空 `content` delta。
- **TTFE（Time-To-First-Executable）**：流式累计文本首次可被后端解析为可执行动作的时间。B 组定义为第一条完整 DSL 命令行（带换行符）到达时间——此时机器人即可开始向物体移动，无需等待后续 `PLACE` 行；A/C 组必须等完整 JSON 首次解析成功（通常等于生成结束）。同时记录“TTFT→TTFE”间隔。
- **仿真执行**：单进程串行，每次 trial 重新加载对应变体 XML 并 `init_home()`；A/B 用 `DualPiperIK` 执行语义抓放（桌面放置高度 0.085 m、篮内投放高度 0.16 m）；C 按路径点线性插值 20~120 ticks（每 tick 15 个 0.002 s 子步）。记录 execution wall time 与仿真 `d.time`。

## 3. 对照结果

### 3.1 总体对照

{main_table}

说明：`平均仿真执行 wall(s)` 仅统计解析成功的 trial（若解析失败则无执行）；A/B 每条任务 1~2 次完整抓放，C 最多 4 段关节插值，因此 C 的执行 wall 很短，但这不代表任务完成，需结合端到端成功率看。

### 3.2 按难度分类（端到端成功率 / 解析成功率）

{cat_table}

### 3.3 token 与输出长度

{tok_table}

- B 相对 A：平均字符减少 {pct(char_red)}，服务端实测 completion tokens 减少 {pct(tok_red)}。
- 在容忍 JSON 末尾缺失与参考物文本推断后，三组解析成功率均为 100%；A 组原始严格 JSON 合法率为 96.4%（27/28，R11 缺末尾 `}}`），若进一步要求 `relative` 步骤必须显式填参考物则只有 85.7%（24/28，R02/R04/R05/R11 的 `container` 为 null）。B 组 28 条全部是规范命名参数语法；三组端到端差异全部来自语义/几何是否算对，而不是语法。

### 3.4 延迟分解

{lat_table}

- A/C 组的 TTFE 几乎等于总生成时间：JSON 必须完整闭合才能确定步骤/轨迹，模型输出里的 `plan_zh`/`scene_analysis`（A）或 14 维数组排版（C）都在关键路径上。
- B 组 TTFT 到第一条完整命令只需 {f2(B['avg_ttft_to_first_exec_s'])} s（中位 {f2(B['median_ttft_to_first_exec_s'])} s），首行到达后即可启动抓取；后续生成 `PLACE_*` 行的时间可与机械臂移动重叠。TTFE 绝对时刻均值 {f2(B['avg_first_exec_s'])} s，对比 A 的 {f2(A['avg_first_exec_s'])} s，快 {fe_speed:.1f}×。
- 注：服务端在 4 路并发下 A/C 每条流约 3–5 tokens/s（B 输出仅 4–10 tokens，主要是首 token 等待），单次 A/C 输出 270–520 tokens，因此总生成 75–200 s；TTFT 受同批长输出排队影响，A 组个别请求达 9.9 s，但中位数仅 {f2(A['median_ttft_s'])} s，B 组中位 TTFT {f2(B['median_ttft_s'])} s。B 组首行（`PICK`）平均在 TTFT 后 {f2(B['avg_ttft_to_first_exec_s'])} s 到达，剩余约 {f2(remB)} s 的生成可与首段运动并行。

### 3.5 每条任务结果

{task_table}

### 3.6 失败清单

{fail_table}

## 4. 典型案例原文

{os.linesep.join(cases)}

## 5. 讨论

1. **分层分工的核心收益**：上层 VLM 只需回答“哪个物体、哪条臂、放到哪类目标”，底层规则引擎把语义变成精确几何并调用 IK。A 组模型有足够输出预算，却在相对任务里仍频繁自行算坐标并算错；B 组用一句话把几何交回规则引擎，不仅 token 降 98.6%、总生成快 {gen_speed:.1f}×、TTFE 快 {fe_speed:.1f}×，还把相对任务成功率从 {pct(s['A_relative']['end_to_end_success_rate'])} 提升到 {pct(s['B_relative']['end_to_end_success_rate'])}。这说明“VLM 做语义决策、规则引擎做精确几何”的分工是真实有效的，而不是单纯省 token。
2. **A 组相对任务为何失败（{arel_ok}/12）**：模型收到“相对位置必须填 relative”的要求后，仍有 7 条相对任务（R01/R03/R06/R07/R08/R09/R10）被改写成 `target_type=absolute` 并自行算目标点，其中 6 条算错超出 3 cm 判失败（只有 R06 碰巧算对通过）：R01 只减了 5 cm，没减积木半宽，目标点贴近篮壁导致碰撞、篮子被推 4.37 cm；R03 同理，最终积木落进篮子，目标误差 28.4 cm；R07/R08/R09/R10 则漏算积木半高/半宽，目标点偏差 4–6 cm，机器人其实精确到达了模型给的错误坐标（如 R07 目标 y=-0.0569，实际 -0.0558，但正确目标 y=-0.0991）。这不是 IK 或仿真精度问题，而是让语言模型做几何算术的固有风险。
3. **B 组失败模式（{bf_s}）**：B 组在相对任务 12/12，但 4 条绝对任务（S04、M03、M04、M07）被模型写成 `PLACE_AT(rel=front:<orange_block|yellow_block>, off=10)`，即把“桌面右前方空位（x=0.32, y=-0.05）”压缩成“放到自身前方 10 cm”。规则引擎精确执行了这个语义，导致最终位置与题面目标相差 3.5–34.2 cm 被判失败；M08 也因为同样的错误写法，仅因初始 y 恰好使误算目标落在 3 cm 容差内而以 1.69 cm 侥幸通过。修复方式很直接：在 B prompt 中写明“给出 x,y 数值时只能用 PLACE_XY”，或在规则引擎里加一致性校验（题面含坐标而 DSL 用 PLACE_AT 时告警/重写）；这是原语选择层的鲁棒性问题，不影响 DSL 的结构性收益。
4. **为什么不让 VLM 直接输出关节角**：C 组给出完整 home 角度、关节范围、夹爪量程、物体坐标与 14 维 schema 后，模型输出几乎都是 home 附近的小幅姿态（如左臂 q1 从 -10° 改到 85°、q2 90°、q3 -60°），不包含可达的抓取-抬起-移动-释放轨迹；实测 **28/28 任务的目标积木位移均小于 2 mm**（完全没有抓起来）。因此 27/28 直接不达标；唯一“达标”的 R02 只是因为初始黄块本来就距左侧外 8 cm 目标 1.57 cm，4 个 waypoint 全程停在 home（只把左夹爪从 1 改到 0），积木完全未动，属于任务设计上的“初始即达标”伪成功；按有效操作计 C 为 0/28。C 组还消耗 {f2(C['avg_completion_tokens_server'],1)} tokens/task、TTFE {f2(C['avg_first_exec_s'])} s，既慢又不可靠。
5. **解析容错的说明**：A 组端到端 78.6% 是在“自动补 1 个缺失的 `}}` + 从 explanation 推断 relative 参考物”的容错后端下得到的；若不做这两个容错，A 解析成功率会降到 85.7%（24/28），端到端只会更低。B 组本次 28 条全部是规范 `arm=..., obj=...` 命名参数，没有触发位置参数容错。原始输出全部原样保存，可直接复核。
6. **物理执行局限**：MuJoCo 场景为近似双臂 PiPER 模型，夹爪最大行程 3.5 cm/指（与原 XML 一致，总开口约 7 cm），白篮为刚体四壁盒；高台投放（z=0.16 m）时 IK 在远伸区约有 5–9 cm 的水平/垂向跟踪误差，因此 `PLACE_IN` 由规则引擎选择臂侧安全投放点（L 取中心 -5 cm，R 取 +5 cm），经 28 条 oracle 与真实输出验证两臂依次投放均落在篮子内（约 ±5 cm 误差内）；桌面投放（z=0.085 m、目标不贴篮壁）误差约 0.3–0.6 cm。A 组接近篮壁的错误绝对目标会被碰撞放大，这是真实物理结果，不是判定器误判。
7. **实验边界**：28 条任务、单一 4B 模型、单一场景家族（07 变体）、共享 148 服务（4 路并发），延迟数值受服务水平影响；未测更大模型、多轮纠错、真实相机噪声与双臂交接。相对任务目标与初始位置较近，导致 C 组出现 1 条原地不动伪成功，已在第 4 节原文中说明。`01~08` 中面包/蓝盒等超出 7 cm 夹爪或需要交接的任务未纳入主表，以避免把抓取机构物理极限误算作规划格式差异。

## 6. 复现

```bash
cd "C:\\Users\\tzh03\\Downloads\\复现结果\\P1D_紧凑DSL分层规划"
# 1) 重建 28 个场景 XML 与 tasks.json（dsl_core.build_tasks(rebuild=True)）
"C:\\Program Files\\Python314\\python.exe" scripts\\test_oracle.py      # 可选：验证 28/28 专家语义计划在 MuJoCo 中达标
# 2) 调 VLM（84 次，4 并发流式，先 B 后 A 再 C），写 logs/vlm_raw.jsonl
$env:PYTHONUTF8=1; "C:\\Program Files\\Python314\\python.exe" scripts\\run_vlm.py --groups B,A,C --workers 4 --out logs\\vlm_raw.jsonl
# 3) 解析 + 单进程 MuJoCo 执行，写 dsl_experiment_results.json
"C:\\Program Files\\Python314\\python.exe" scripts\\run_execution.py
# 4) 重新生成本报告
"C:\\Program Files\\Python314\\python.exe" scripts\\make_report.py
```

依赖：Python 3.14、`mujoco==4.1.0`、`numpy==2.4.6`；只读复用 `C:\\Users\\tzh03\\piper_extract_local\\ik_controller.py`、`scene_lib.py` 与原场景 XML/meshes，未修改原文件。
"""
    open(OUT_MD, "w", encoding="utf-8").write(report)
    print("wrote", OUT_MD, "chars", len(report))


if __name__ == "__main__":
    main()
