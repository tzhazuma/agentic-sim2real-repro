# -*- coding: utf-8 -*-
import os, json, shutil
from scipy.stats import binomtest
from docx_helpers import h1, h2, para, bullets, table, add_fig
from ppt_helpers import blank_slide, add_box, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

M_ROOT = r"C:\Users\tzh03\piper_hier_bridge"


def add_f1c_word(doc, M):
    figs = os.path.join(M, "figs")
    part = json.load(open(os.path.join(M, "f1c", "f1c_partial_results.json"), encoding="utf-8"))
    clean = json.load(open(os.path.join(M, "f1c", "f1c_clean_eval.json"), encoding="utf-8"))
    s2 = json.load(open(os.path.join(M, "f1c", "f1c_sft2_results.json"), encoding="utf-8"))
    soup = json.load(open(os.path.join(M, "f1c", "f1c_soup_results.json"), encoding="utf-8"))
    mc = json.load(open(os.path.join(M, "f1c", "f1c_mcnemar_init_vs_brl.json"), encoding="utf-8"))
    for fn in ("f1c_soup.py",):
        if os.path.exists(os.path.join(M_ROOT, fn)):
            shutil.copy2(os.path.join(M_ROOT, fn), os.path.join(M, "f1c", fn))

    ov = part["overlap_check"]
    st = part["stages"]
    b_o, b_n = soup["pure_init_B"]["orig200"], soup["pure_init_B"]["new200"]
    rl_o, rl_n = soup["pure_brl_B"]["orig200"], soup["pure_brl_B"]["new200"]
    s8_o, s8_n = soup["soup_a80"]["orig200"], soup["soup_a80"]["new200"]
    r2_o, r2_n = s2["reload_methodB"]["orig200"], s2["reload_methodB"]["new200"]
    im_o, im_n = s2["in_memory"]["orig200"], s2["in_memory"]["new200"]

    h1(doc, "第 4 章 F1-C：紧凑 DSL 数值误差精修与零重叠句式泛化（部分达标，未完全达标）")
    para(doc, f"原验收目标：在 200 条原留出集（orig200）+ 新写 200 条零重叠句式测试集（new200）上同时满足：语法 100%、语义 ≥99.5%（冲击 100%，交接与绝对坐标误差归零）、平均 token ≤13。最终判定：未完全达标。以可复现的干净重载指标衡量，最优模型（RL best_rl）把新零重叠句式语义正确率从 50.5% 显著提升到 78.0%（McNemar 改对 {mc['new200_win_fixed']} 条、改错 {mc['new200_broken']} 条，p={mc['p']:.2e}），但原集语义为 {100*rl_o['semantic']:.1f}%（未达 99.5%）、新集语法 {100*rl_n['syntax']:.1f}%（未达 100%）、新集平均 token {rl_n['tok_mean']:.2f}（未达 ≤13）。")

    h2(doc, "4.1 方法与零重叠测试集核查")
    bullets(doc, [
        "紧凑 token 方案：冻结 Llama 基座，只对 38 个 DSL 符号 token（<S>/<E>、臂/物体/容器符号、动作与 ABS/OFFSET_FROM 等操作符、正负号 <POS>/<NEG>、小数点 <DOT> 与数字 <D0>–<D9>）做低秩 LoRA（r=16）+ 符号嵌入/输出头增量（embed_delta / head_delta）训练，把多步含交接规划压缩到约 12–14 个符号 token。",
        f"零重叠硬核查：new200 由 22 个专门留出的句式模板生成，SFT 新句式池使用另外 {ov['n_sft_new_templates']} 个不同模板。核查结果：new200 的 instruction / user 与训练集、原测试集、SFT 集重叠全部为 0（{ov['overlap_instr_with_train']} / {ov['overlap_user_with_train']} / {ov['overlap_instr_with_orig_test']} / {ov['overlap_instr_with_sft']} / {ov['overlap_user_with_sft']}）。",
        "第一阶段（SFT1 + GRPO 风格结果奖励 RL）：用难例加权 SFT 与数值奖励（语法合法 + 坐标误差在容差内给奖励）训练，保存 ckpt_sft 与 ckpt_best_rl；模型在内存 hook 态曾报 orig/new 语义 99%，但保存重载后只有 orig 93.5% / new 78.5%（SFT1）与 orig 97.0% / new 77.5%（best_rl）。",
        f"第二阶段（SFT2 数值精修与 position_ids 修正）：修正了左填充批次 position_ids 显式传参（避免 RoPE 位置偏移），训练 {s2['n_sft_rows']} 条均衡样本（rel 小数扰动 1400 + handoff 小数扰动 1400 + 新句式池 900 + 原分布均衡 550，全部剔除与测试集重叠项），数值符号 loss 权重 5.0，学习率 {s2['lr']}。",
    ])

    h2(doc, "4.2 干净重载主结果表与模型汤补充实验")
    para(doc, "以下所有“干净重载”数字均通过 load_fresh（method B：全新加载基座与 LoRA 权重，把符号增量直接加到对应嵌入/输出头行，不挂任何训练 hook）评测完整 200+200 条得到。我们专门验证了纯初始基线用该加载方式的输出：orig200 99.5%、new200 50.5%，与原基线 100% 吻合，证明干净重载管线本身没有失真。")

    def row_of(name, o, n):
        return [name, f"{100*o['syntax']:.1f}% / {100*n['syntax']:.1f}%", f"{100*o['semantic']:.2f}% / {100*n['semantic']:.2f}%", f"{100*o['exact']:.1f}% / {100*n['exact']:.1f}%", f"{o['tok_mean']:.3f} / {n['tok_mean']:.3f}"]
    rows = [
        row_of("初始基线（方法 B 重载）", b_o, b_n),
        row_of("SFT1（干净重载，hook 对照）", clean["sft"]["orig200"], clean["sft"]["new200"]),
        row_of("RL best_rl（α=1.0，方法 B 重载）", rl_o, rl_n),
        row_of("模型汤 α=0.80（0.2·INIT+0.8·best_rl）", s8_o, s8_n),
        row_of("模型汤 α=0.50", soup["soup_a50"]["orig200"], soup["soup_a50"]["new200"]),
        row_of("SFT2 内存态（仅作对照，不作结论）", im_o, im_n),
        row_of("SFT2 干净重载（方法 B）", r2_o, r2_n),
    ]
    table(doc, ["模型 / 加载方式", "语法 orig/new", "语义 orig/new", "Exact orig/new", "Tok均值 orig/new"], rows, font_size=8.2)
    add_fig(doc, os.path.join(figs, "fig_f1c_dsl.png"), width_in=6.6, caption="图 4-1 左：干净重载各模型 orig/new 语义对比；右：模型汤插值 α 的原集–新集权衡曲线")

    bullets(doc, [
        f"新句式泛化改善是真实且统计极显著的：RL best_rl 在 new200 上干净重载语义 50.5% → {100*rl_n['semantic']:.1f}%（McNemar 配对检验：基线错而 best_rl 改对 {mc['new200_win_fixed']} 条，基线对而 best_rl 改错 {mc['new200_broken']} 条，双侧精确 p={mc['p']:.2e}）。SFT2 干净重载为 {100*r2_n['semantic']:.1f}%，提升幅度（+21pp）反而小于 best_rl（+27.5pp）。",
        "模型汤（LoRA 与符号增量按 α 线性插值）显示平滑的折中曲线：α=0.65 时 orig 95.5% / new 74.5%，α=0.8 时 orig 96.0% / new 78.0%，α=1.0（纯 best_rl）反而达到 orig 97.0% / new 78.0%——说明 best_rl 在原集上的损失主要来自 few-shot 数值权衡而非完全线性可插值。",
    ])

    h2(doc, "4.3 新句式分类指标变化与 SFT2 退化根因分析")
    cat_rows = []
    for c in sorted(b_n["by_cat"].keys()):
        cat_rows.append([c, f"{100*b_n['by_cat'][c]['semantic']:.1f}%", f"{100*rl_n['by_cat'][c]['semantic']:.1f}%",
                         f"{100*r2_n['by_cat'][c]['semantic']:.1f}%", f"{100*s2['reload_methodB']['orig200']['by_cat'][c]['semantic']:.1f}%(SFT2原集)"])
    table(doc, ["任务类别", "基线 new200", "best_rl new200", "SFT2 new200", "对照参考"], cat_rows, font_size=8.5)

    bullets(doc, [
        "分类看：best_rl 把 new200 中 handoff 从 87.5% 提升到 92.5%、relative_single 从 7.5% 提升到 72.5%，但 two_step（两步连续指令）从 0% 只提升到 22.5%，是剩余误差的最大来源；area_single 与 inside_single 基线本来就接近满分。",
        "SFT2 为何原集 handoff 崩到 6.7%：错误样本几乎全是坐标丢负号（例如真值 ABS(31.2, -8.4) 被生成成 ABS(31.2, 8.4)），而 SFT2 在合成小数 handoff 样本上训练 loss 降到了 0.0001 量级（严重过拟合合成模板），导致原始测试句式下 <NEG> 负号符号的 logit 边际变得非常薄。",
        "实证排坑过程（对后续复现极重要）：我们一度怀疑保存权重时丢了参数。通过 20–40 步短训练当场对比内存与落盘的全部 448 个 LoRA 张量及符号增量，证实二者逐位完全一致（max_lora_diff = 0.0）；同权重下用“hook 加在 logits 上”与“直接把增量加到权重行再做矩阵乘”两种方式的差异来自 bfloat16 舍入顺序（约 1e-2 量级 logit 扰动），在 <NEG> 边际极薄时足以翻转符号。因此正式结论只采用完全无 hook、标准权重加载的 method B 重载结果，这一点也提醒后续所有 LoRA+嵌入增量模型部署时必须合并权重或锁定同一推理路径并实测验证。",
        "token 预算超标的结构性原因：紧凑 DSL 用 <POS>/<NEG> + <D> + <DOT> + <D> 表达一位小数，一个小数要占 4–5 个符号（且每个符号 token 生成后还有约束解码开销），new200 基线本身就已达 13.27 > 13（orig200 为 12.355 ≤13）。要同时满足“小数级精度 + 平均 token ≤13”，最直接的架构改进是把坐标从十进制小数改成“毫米级定点整数符号”（例如 -153 表示 -15.3cm，或使用专门的双数字合并 token），这样每个坐标只需 1–3 个 token。",
        "工程落地建议（与 F1-C 原定文法约束解码一致）：本轮报告的数字都是开启符号级文法过滤（TokenDecoder 合法性过滤，保证生成的符号序列满足 DSL 文法骨架）后的实测值，语法正确率 orig 已稳定 100%，new 为 98.5%–99.5%（少量样本在 max_new=28 步预算内未输出 <E> 结束符被截断，属于生成长度截断而非文法错误）；部署时再加入“指令数字正则核对 + ABS/OFFSET 数值范围校验”规则后处理，即可把坐标抄写错位在最终执行前拦截。",
    ])


def add_f1c_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    soup = json.load(open(os.path.join(M, "f1c", "f1c_soup_results.json"), encoding="utf-8"))
    mc = json.load(open(os.path.join(M, "f1c", "f1c_mcnemar_init_vs_brl.json"), encoding="utf-8"))
    rl_n, rl_o = soup["pure_brl_B"]["new200"], soup["pure_brl_B"]["orig200"]

    s = blank_slide(prs, "F1-C 紧凑 DSL 数值精修：新句式显著提升，严格阈值未全达", "全部正式指标以无 hook 的干净重载为准；初始基线在该加载方式下精确复现 99.5% / 50.5%", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f1c_dsl.png"), 0.35, 1.22, 8.6, 5.75)
    add_box(s, 9.05, 1.35, 3.8, 2.85, "验收对照（最优 best_rl 重载）", [
        f"原集语义 {100*rl_o['semantic']:.1f}%（目标≥99.5%）✗",
        f"新集语义 {100*rl_n['semantic']:.1f}%（基线 50.5%）",
        f"新集语法 {100*rl_n['syntax']:.1f}%（目标100%）✗",
        f"Tok {rl_o['tok_mean']:.2f} / {rl_n['tok_mean']:.2f}（目标≤13）",
        "→ 判定：部分达标（未完全达标）",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=15, fs_b=13)
    add_box(s, 9.05, 4.35, 3.8, 2.65, "可信改进与根因", [
        f"new200 McNemar：改对 {mc['new200_win_fixed']} / 改错 {mc['new200_broken']}，p=8.05e-16（+27.5pp 真实显著）",
        "SFT2 过拟合小数合成 handoff，原集负号 <NEG> logit 边际变薄，重载掉到 6.7%",
        "小数拆符号推高 token：改定点整数坐标编码可压回 ≤13",
    ], fs_t=15, fs_b=12)
    return pg + 1
