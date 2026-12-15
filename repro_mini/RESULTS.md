# 核心结论与数字来源（`RESULTS.md`）

> 所有数字来自本目录 `metrics.json`（实际运行结果，RTX 5090 / torch 2.11.0+cu128，220 epochs，seeds [0,1,2]），完整上下文与解读见 `report.md`。属于**轻量机制复现**（2.5D 桌面点放置仿真），不是论文全量复现。注：`quick_report.md` 是 `--quick` 冒烟配置（20 epochs、单 seed、N=20/100、11.3 s）的报告，仅用于验证流程可跑通，不作为结论依据。

| # | 结论 | 关键数字 | 来源（`metrics.json` 路径） |
|---|---|---|---|
| 1 | **验证器**：不误杀干净环境，结构化 bug 全捕获，但 `loose_mild` 是假阴性 | 总体通过 70.6%（706/1000）；干净环境通过率 100.0%（587/587）；坏 check 捕获 71.2%（294/413）；`loose_mild` 119 个全部通过且其中专家标签错误率 31.9%；`loose_tol`/`zero_tol`/`no_yaw`/`shifted_ref`/`wrong_ref` 捕获率均 100% | `verification.overall_pass_rate`, `clean_pass_rate`, `buggy_caught_rate`, `by_bug.*` |
| 2 | **环境 Scaling（GeomPolicy，1 demo/环境）**：单调提升且 OOD 不崩溃，但按关系高度不均衡 | 默认 12.7% → 17.7% → 45.0%（N=20/100/400）；OOD 12.3% → 18.3% → 40.7%；anchor 准确率 27.3% → 38.0% → 84.0%；N=400 时 on_top 87.3%、inside 87.7%、stacking 21.7%、orientation 4.8%、placement 24.6% | `scaling.20/100/400.success_mean`, `success_ood_mean`, `anchor_acc_mean`, `per_relation_default` |
| 3 | **验证器过滤**：显著净化标签，但成功率增益仅为部分支持 | 标签错误率 21.0%（未过滤 N=100）→ 1.7%（过滤 N=100）；成功率 N=100 过滤 17.7% vs 未过滤 15.7%（样本量对齐过滤组 14.0%）；N=400 过滤 45.0% vs 未过滤 42.7%，差距接近/小于 seed 标准差 | `ablations.unfiltered_1demo_N100`, `filtered_1demo_N100`, `filtered_matched_N100`, `geom_1demo_N400`, `unfiltered_1demo_N400` |
| 4 | **相机几何闭环动作参数化**：强支持，尤其 OOD | N=400 默认 45.0% vs 像素基线 39.3%，OOD 40.7% vs 5.7%（N=100 OOD 18.3% vs 1.7%）；anchor 准确率接近（84.0% vs 81.7%），差距来自是否使用相机参数做射线反投影 | `ablations.geom_1demo_N100/N400`, `pixel_1demo_N100/N400` |
| 5 | **RoboExpand 式单演示扩展**：支持，收益主要来自布局扩展而非样本数或相机/视觉随机化 | OOD：1-demo 18.3% → repeat×8 18.7% → layout_only 51.3% → layout_cam 55.0% → layout_visual 51.7% → full 48.7%；默认 full 50.7%；anchor 准确率 38.0% → 95.7%（layout_only） | `expansion.1demo`, `repeat8`, `layout_only`, `layout_cam`, `layout_visual`, `full` |
| 6 | **相机/视觉扰动增强与反例覆盖**：改进尝试的负结果/局限 | layout_cam 相对 layout_only OOD +3.7pt、layout_visual +0.3pt、full −2.7pt（均在 seed 标准差 2–5pt 范围内）；`loose_mild` 逃逸验证器导致过滤后训练集标签错误率仍有 1.7%–6.7% | `expansion.*.success_ood_mean/std`；`scaling.*.corrupt_rate_mean`；`verification.by_bug.loose_mild.verified_label_corrupt_rate` |

图表：`plots/verification.png`、`plots/scaling.png`、`plots/ablations.png`、`plots/expansion.png`。原始日志：`logs/run.log`。
