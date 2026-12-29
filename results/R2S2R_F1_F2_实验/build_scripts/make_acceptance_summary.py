# -*- coding: utf-8 -*-
import os, json

M = r"C:\Users\tzh03\piper_hier_bridge\f12_master_results"

def L(rel):
    return json.load(open(os.path.join(M, rel), encoding="utf-8"))

v3 = L("f1a/f1a_v3_results.json")["formal_summary"]
fb = L("f1b/f1b_results_formal_final.json")
soup = L("f1c/f1c_soup_results.json")
mc_c = L("f1c/f1c_mcnemar_init_vs_brl.json")
f1e = L("f1e/f1e_results.json")
lam = L("f2b/lam_v2_results.json")
wam = L("f2b/wam_results.json")
bt = L("f2ca/build_twin_outputs/error_report.json")
p4 = L("f2cb_cloth_p4_summary.json")

l4 = v3["L4_severe_physics"]["F1_v3"]
x2 = v3["X2_bias7cm"]["F1_v3"]
s_fb = fb["summary"]["FT_CrossArm"]
brl_o, brl_n = soup["pure_brl_B"]["orig200"], soup["pure_brl_B"]["new200"]
g3 = f1e["generations"][-1]

items = [
    dict(id="F1-A 力门控分级",
         target_short="L4 严重碰撞 ≤10% 且 SR ≥97%；X2 大偏差 SR ≥95%",
         measured_short=f"L4 SR {100*l4['sr']:.1f}%、严重碰撞 {100*l4['severe_cont']:.1f}%；X2 SR {100*x2['sr']:.2f}%、严重碰撞 {100*x2['severe_cont']:.1f}%（F1_v3）",
         target_ppt="L4碰撞≤10%且SR≥97%；X2 SR≥95%",
         measured_ppt=f"L4 SR {100*l4['sr']:.1f}%/碰撞0%；X2 SR {100*x2['sr']:.2f}%",
         verdict="全部达标"),
    dict(id="F1-B 跨臂接管自愈",
         target_short="料篮推移/滑脱 SR ≥95%，无故障保持 100%，McNemar p<0.05",
         measured_short=f"跨臂策略 5 条件全部 100%；相对本地重试推篮 p={fb['mcnemar']['Cross_vs_Local_basket_push_out']['p']:.2e}、滑脱 p={fb['mcnemar']['Cross_vs_Local_block_slip_out']['p']:.2e}（全新种子 20001–20030）",
         target_ppt="推篮/滑脱≥95%、无故障100%、p<0.05",
         measured_ppt="跨臂五条件全100%；p=1.2e-7 / 1.9e-9",
         verdict="全部达标"),
    dict(id="F1-C 紧凑 DSL 精修",
         target_short="双集语法 100%、语义 ≥99.5%、平均 token ≤13",
         measured_short=f"干净重载 best_rl：语义 {100*brl_o['semantic']:.1f}%/{100*brl_n['semantic']:.1f}%，语法 {100*brl_o['syntax']:.1f}%/{100*brl_n['syntax']:.1f}%，Tok {brl_o['tok_mean']:.2f}/{brl_n['tok_mean']:.2f}；新集较基线 50.5% 提升显著（p=8.05e-16）",
         target_ppt="双集语法100%、语义≥99.5%、Tok≤13",
         measured_ppt=f"重载语义{100*brl_o['semantic']:.1f}%/{100*brl_n['semantic']:.1f}%，Tok {brl_n['tok_mean']:.2f}（新集+27.5pp）",
         verdict="部分达标（未全达）"),
    dict(id="F1-D RUABench 协议",
         target_short="接入官方四档时间协议并给出 SR/Score/AT/延迟合规报告（含对照）",
         measured_short="4 档官方协议跑通，21 个正式回合全部 valid=True；拿到官方 SR/Score/AT-Score 与 RTF/lag 指标；zero_policy SR=0。局限：每格 n=1–2、覆盖 2/65 任务",
         target_ppt="四档官方协议 SR/Score/AT 报告与对照",
         measured_ppt="21 回合全 valid=True；zero 全0；覆盖2任务小样本",
         verdict="达成(小样本)"),
    dict(id="F1-E 临界协同进化",
         target_short="同预算 2 种子下 E 在第 2/3 代困难档显著优于 U（p<0.05）；无差异则写边界",
         measured_short=f"3 代完成：gen3 E 梯级均SR {100*g3['E']['ladder_mean']:.1f}% vs U {100*g3['U']['ladder_mean']:.2f}%，各档 McNemar p≥0.5，E 未显著优于 U（边界确认）",
         target_ppt="E 显著优于 U（p<0.05）；无差异写边界",
         measured_ppt="E≈U（p≥0.5），确认边界",
         verdict="未达 E>U(边界确认)"),
    dict(id="F2-A 三路线对比",
         target_short="统一力安全壳/延迟协议输出 SR/AT/碰撞三表并明确回答选型问题",
         measured_short="统一 F_gate=19N 与 offline/rt_1.0 协议完成 5 策略×32 配对种子三表与检验；规则伺服 SR 50% 显著优于 VLM 15.6%（rt 0%）与 VQ 9.4%",
         target_ppt="统一三表+延迟与选型结论",
         measured_ppt="三表齐全：规则伺服50%>VLM 15.6%/rt 0%；VQ 9.4%但3.5ms",
         verdict="达成(对比交付)"),
    dict(id="F2-B LAM 与 WAM",
         target_short="LAM 困惑度 ≥50% 且不坍缩、下游不低于 BC 的 90%，报告延迟对比",
         measured_short=f"码本困惑度 {lam['codebook_perplexity']:.1f}/256=86.8% 达标；下游动作块 MAE {lam['lam_policy_delta_mae_deg']:.2f}° vs BC {lam['bc_delta_mae_deg']:.2f}°（比值 ~0.18，远低于 0.9，未达标）；WAM 预检 AUROC {wam['auroc_high_error_from_seed_divergence']:.3f}",
         target_ppt="LAM困惑度≥50%；下游≥BC 90%",
         measured_ppt="困惑度86.8%✓；下游MAE比值0.18✗；WAM AUROC 0.905",
         verdict="部分达标"),
    dict(id="F2-C 标定与布料",
         target_short="重投影 <1.5px、机械臂掩码 IoU ≥0.7、布料折叠 IoU ≥0.6",
         measured_short=f"留出内点重投影 {bt['held_out_inlier_reproj_mean_px']:.3f}px ✓；布料 IoU {p4['p4_best_iou']:.3f}（新初态均值 {p4['perturbed_mean_iou']:.3f}）✓；机械臂 IoU 因照片无同框机械臂未直接测得（替代物体投影 IoU 均值 {bt['held_out_3d_box_projection_iou_mean']:.3f}）",
         target_ppt="重投影<1.5px、机械臂IoU≥0.7、布料IoU≥0.6",
         measured_ppt="重投影1.38px✓、布料0.610✓；机械臂IoU未直接测得",
         verdict="部分达标"),
    dict(id="F2-D Benchmark v1.0",
         target_short="冻结清单/评分与一键评测 + 雷达或帕累托图 + RoboTwin 3 任务冒烟",
         measured_short="manifest SHA256 自校验冻结、一键脚本 117s 跑完 416 trials、雷达与延迟图产出；RoboTwin 2.0 三任务冒烟 3/3 通过；额外 LIBERO-plus 两组官方配置 75%/91.7%",
         target_ppt="冻结清单与评分+雷达图+RoboTwin 3任务冒烟",
         measured_ppt="416试验一键复现✓、RoboTwin 3/3✓、LIBERO-plus扩展✓",
         verdict="全部达标"),
]

acc = dict(
    items=items,
    overall_note="总体判定汇总：严格数值指标全部达标 3 项（F1-A、F1-B、F2-D）；交付型目标达成 2 项（F1-D 官方接入与报告、F2-A 三路线对比，前者每格仅 1–2 种子样本有限）；部分达标 3 项（F1-C、F2-B、F2-C，各有子指标达成、部分核心指标未达成）；F1-E 按原验收“若无差异如实写边界”分支确认临界采样无显著收益（E 显著优于 U 未达成）。所有未达标项均已在对应章节给出实测数字、根因与下一步改进方案。",
    slide_subtitle="5 项达成（含 2 项交付型/小样本限定）· 3 项部分达标 · 1 项边界确认（E未显著优于U）— 未达标项均有根因分析与改进路线",
)
json.dump(acc, open(os.path.join(M, "acceptance_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("acceptance_summary.json written with", len(items), "items")
