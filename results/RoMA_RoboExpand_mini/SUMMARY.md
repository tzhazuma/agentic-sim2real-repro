# RoMA / RoboExpand Mini 复现：一页纸摘要

**方法**：自包含的轻量 2.5D 桌面点放置仿真（`sim.py`），5 类关系（on_top/inside/stacking/orientation/placement），针孔相机投影与解析射线反投影，脚本化专家在 checker 接受区域内采样标签，以 `bug_prob=0.4` 注入 6 类坏 checker（loose_tol、loose_mild、zero_tol、no_yaw、shifted_ref、wrong_ref），验证器仅通过运行环境程序检查 start=False / goal=True / 3 个 near-miss 反例全 False。策略为 83 维观测上的 anchor attention + 残差头（`GeomPolicy`，用相机内参/外参做几何反投影；`PixelPolicy` 去掉相机向量、用标称标定反投影），行为克隆训练（220 epochs，seeds [0,1,2]，held-out 100 任务，默认 + OOD 相机/光照/噪声）。**声明：轻量机制复现，非论文全量复现**（无 LIBERO/RLBench、无 VLA/扩散策略、无真实机器人）。

**真实数字**（来源 `metrics.json`，完整见 `report.md`）：

| 模块 | 结果 |
|---|---|
| 验证器（1000 候选，bug_prob=0.4） | 总体通过 706/1000 = 70.6%；干净 100.0%（587/587）；坏 check 捕获 71.2%（294/413）；`loose_mild`(1.2×tol) 假阴性 119/119，其中专家标签错误率 31.9% |
| Scaling N=20→100→400（默认 / OOD） | 12.7%→17.7%→45.0% / 12.3%→18.3%→40.7%；anchor 准确率 27.3%→38.0%→84.0%；N=400 各关系：on_top 87.3%、inside 87.7%、stacking 21.7%、orientation 4.8%、placement 24.6% |
| 验证器过滤消融 | 标签错误率 21.0%→1.7%（N=100）；成功率 N=100 17.7% vs 15.7%（对齐组 14.0%），N=400 45.0% vs 42.7%（差距接近 seed 标准差）→ 部分支持 |
| 相机几何 vs 像素基线（N=400） | 默认 45.0% vs 39.3%；OOD 40.7% vs 5.7%（N=100 OOD 18.3% vs 1.7%）→ 强支持 |
| RoboExpand 式扩展（N=100，K=8，OOD） | 1-demo 18.3% → repeat×8 18.7% → layout_only 51.3% → layout_cam 55.0% → layout_visual 51.7% → full 48.7%；layout_only anchor 95.7% |

**改进尝试与负结果**：
- 验证器过滤在 N=100 未带来显著成功率提升（未过滤组因含 ~70% 有效环境、样本更多而抵消坏标签伤害）；N=400 方向一致但邻接噪声。
- 相机/视觉随机化叠加为负结果/噪声：相对 layout_only 的 OOD 变化为 +3.7pt（cam）、+0.3pt（visual）、−2.7pt（full），均在 2–5pt seed 标准差内；收益主要来自布局重采样+重规划本身。
- 反例固定距离（1.5×tol）无法覆盖 `loose_mild`（1.2×tol），过滤后训练集标签错误率仍 1.7%–6.7%。

**局限**：非全量论文复现；程序化检测器特征而非端到端 RGB；单步点放置而非多步抓放闭环；规模小、N=100 有随机地板、绝对值不可与论文对比；评测集 100 任务（二项标准误约 ±5pt）；OOD 只覆盖相机/光照/噪声。

**文件清单**：
- 本目录：`metrics.json`、`report.md`、`quick_report.md`（quick 冒烟配置，不作结论依据）、`SUMMARY.md`、`logs/run.log`、`plots/{verification,scaling,ablations,expansion}.png`
- 代码：`C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro\repro_mini\`（`sim.py`、`models.py`、`experiments.py`、`make_report.py`、`run.sh`、`requirements.txt`、`README.md`、`RESULTS.md`、`report.md`、`metrics.json`、`plots/`、`logs/`）
