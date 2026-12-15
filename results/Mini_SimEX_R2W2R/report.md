# Mini 2.5D 机制复现：SimEX 式差异驱动场景修订 + 沙盒验证，以及 Real2Worlds2Real 式世界质量/多样性 scaling 与技能库

> 轻量 2.5D 桌面点放置仿真（复用 `repro_mini_v2/sim.py`、`models.py`，未修改）上的机制级复现，**不是论文全量复现**。本报告所有数字均由 `experiments_v3.py` 在本地 Windows CPU 真实训练/评估得到；原始数据见 `metrics.json`，日志见 `logs/run.log`。

## 0. 运行环境与配置

- 运行设备：device=`cpu`（本地 Windows CPU，未访问 148/149 服务器）；torch `2.13.0+cpu`，numpy `2.4.6`
- 训练配置：epochs=150，hidden=96，seeds=[0, 1, 2]；GeomPolicy（kind="geom"）
- 固定 held-out 评测集：100 个环境（5 类关系各 20 个），另建独立诊断集 100 个（5 类关系各 20 个），诊断不触碰 held-out
- A 配置：N_base=100，N_rev=60/轮，修订 2 轮；B1 的 N=[50, 100, 200]；B2 每技能样本数=16
- 总墙钟耗时：348.4s（A：140.9s，B：207.5s）

真实运行命令（工作目录 `repro_mini_v3/`）：

```bash
"<python>" experiments_v3.py --out_dir "<OUT_DIR>" --device cpu --epochs 150 --hidden 96 --n_base 100 --n_rev 60 --rounds 2 --ns 50 100 200 --per_skill 16 --seeds 0 1 2
"<python>" make_report.py --metrics "<OUT_DIR>/metrics.json" --out_dir "<OUT_DIR>"
# 或一键：PYTHON="/c/Program Files/Python314/python.exe" OUT_DIR="..." bash run.sh
```

## 1. 实验 A：SimEX 式差异驱动场景修订 + 沙盒引导修复

设计要点：
- 基线策略在 N_base=100 个 multiscale 验证通过的平衡环境上训练；在独立诊断集上统计每关系/每失败区域（stacking/orientation 按 B 的 yaw 三分箱；placement 按 M 的 yaw 三分箱；on_top/inside 按目标位置四象限）成功率，自动找出最差关系与最差区域（**不查看 held-out**）。
- 每轮生成 N_rev=60 个候选环境：`simEX_diff_revision` 把关系固定为诊断出的最差关系，场景采样拒绝到诊断出的失败区域，再按 `bug_prob=0.4` 注入坏 checker；`simEX_rand_revision` 关系 5 类均衡、场景均匀采样；两者都经过**沙盒**（`sim.verify_env(mode="multiscale")` + 目标在界内/无重叠/起点不在真实容差内）只保留通过者。`simEX_diff_no_sandbox` 与 `simEX_diff_revision` 使用相同的候选序列（第 1 轮 RNG 完全一致），但跳过沙盒、接受全部候选（含坏 checker）。重训时把通过者追加进训练集。
- 3 seeds；训练样本生成 RNG 在各条件间一致，使基础 100 个环境的样本完全相同。

### 1.1 各条件随轮次的结果（3 seeds 均值 ± std）

| 条件 | 轮次 | 训练环境数 | 训练样本数 | 训练标签错误率 | 候选/沙盒通过率 | 接受样本标签错误率 | 默认成功率 | OOD 成功率 | 基线最差关系成功率(默认) | 基线最差区域成功率(默认) | 基线最差区域成功率(OOD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base_only | 0 | 100.0±0.0 | 100.0±0.0 | 0.0% ± 0.0pt | — | — | 19.3% ± 3.8pt | 18.3% ± 2.5pt | 10.0% ± 7.1pt | 4.2% ± 5.9pt | 4.2% ± 5.9pt |
| simEX_rand_revision | 1 | 132.7±3.3 | 132.7±3.3 | 0.0% ± 0.0pt | 60/轮，通过 54.4% | 0.0% | 19.0% ± 2.8pt | 18.3% ± 3.3pt | 3.3% ± 4.7pt | 0.0% ± 0.0pt | 0.0% ± 0.0pt |
| simEX_rand_revision | 2 | 163.7±4.6 | 163.7±4.6 | 0.0% ± 0.0pt | 60/轮，通过 51.7% | 0.0% | 22.3% ± 2.1pt | 24.0% ± 4.1pt | 3.3% ± 4.7pt | 0.0% ± 0.0pt | 0.0% ± 0.0pt |
| simEX_diff_revision | 1 | 130.3±4.2 | 130.3±4.2 | 0.0% ± 0.0pt | 60/轮，通过 50.6% | 0.0% | 17.7% ± 2.4pt | 17.0% ± 3.6pt | 5.0% ± 7.1pt | 0.0% ± 0.0pt | 0.0% ± 0.0pt |
| simEX_diff_revision | 2 | 161.0±5.4 | 161.0±5.4 | 0.0% ± 0.0pt | 60/轮，通过 51.1% | 0.0% | 19.7% ± 0.5pt | 19.0% ± 2.9pt | 5.0% ± 0.0pt | 8.3% ± 5.9pt | 12.5% ± 10.2pt |
| simEX_diff_no_sandbox | 1 | 160.0±0.0 | 160.0±0.0 | 9.6% ± 3.3pt | 60/轮，通过 50.6% | 21.7% | 18.7% ± 1.9pt | 19.0% ± 2.8pt | 5.0% ± 4.1pt | 9.7% ± 7.1pt | 5.6% ± 7.9pt |
| simEX_diff_no_sandbox | 2 | 220.0±0.0 | 220.0±0.0 | 13.3% ± 2.8pt | 60/轮，通过 51.1% | 28.9% | 26.0% ± 2.2pt | 24.7% ± 2.5pt | 5.0% ± 4.1pt | 8.3% ± 11.8pt | 8.3% ± 11.8pt |

### 1.2 各 seed 的基线失败诊断（最差关系 / 最差区域）

| 条件 | 轮次 | seed | 目标关系 | 目标区域 |
|---|---|---|---|---|
| base_only | 0 | 0 | stacking | yawB_bin1 |
| base_only | 0 | 1 | orientation | yawB_bin0 |
| base_only | 0 | 2 | orientation | yawB_bin0 |
| simEX_rand_revision | 1 | 0 | stacking | yawB_bin1 |
| simEX_rand_revision | 1 | 1 | orientation | yawB_bin0 |
| simEX_rand_revision | 1 | 2 | orientation | yawB_bin0 |
| simEX_rand_revision | 2 | 0 | stacking | yawB_bin1 |
| simEX_rand_revision | 2 | 1 | orientation | yawB_bin0 |
| simEX_rand_revision | 2 | 2 | orientation | yawB_bin0 |
| simEX_diff_revision | 1 | 0 | stacking | yawB_bin1 |
| simEX_diff_revision | 1 | 1 | orientation | yawB_bin0 |
| simEX_diff_revision | 1 | 2 | orientation | yawB_bin0 |
| simEX_diff_revision | 2 | 0 | stacking | yawB_bin1 |
| simEX_diff_revision | 2 | 1 | orientation | yawB_bin0 |
| simEX_diff_revision | 2 | 2 | orientation | yawB_bin0 |
| simEX_diff_no_sandbox | 1 | 0 | stacking | yawB_bin1 |
| simEX_diff_no_sandbox | 1 | 1 | orientation | yawB_bin0 |
| simEX_diff_no_sandbox | 1 | 2 | orientation | yawB_bin0 |
| simEX_diff_no_sandbox | 2 | 0 | stacking | yawB_bin1 |
| simEX_diff_no_sandbox | 2 | 1 | orientation | yawB_bin0 |
| simEX_diff_no_sandbox | 2 | 2 | orientation | yawB_bin0 |

### 1.3 最终轮次各关系默认/OOD 成功率（3 seeds 均值 ± std）

**默认**

| 条件 | 轮次 | on_top | inside | stacking | orientation | placement |
|---|---|---|---|---|---|---|
| base_only | 0 | 46.7% ± 10.3pt | 36.7% ± 13.1pt | 8.3% ± 8.5pt | 3.3% ± 2.4pt | 1.7% ± 2.4pt |
| simEX_rand_revision | 2 | 53.3% ± 6.2pt | 33.3% ± 8.5pt | 11.7% ± 2.4pt | 0.0% ± 0.0pt | 13.3% ± 4.7pt |
| simEX_diff_revision | 2 | 50.0% ± 4.1pt | 31.7% ± 4.7pt | 6.7% ± 2.4pt | 3.3% ± 2.4pt | 6.7% ± 4.7pt |
| simEX_diff_no_sandbox | 2 | 55.0% ± 0.0pt | 46.7% ± 4.7pt | 10.0% ± 7.1pt | 3.3% ± 4.7pt | 15.0% ± 4.1pt |

**OOD**

| 条件 | 轮次 | on_top | inside | stacking | orientation | placement |
|---|---|---|---|---|---|---|
| base_only | 0 | 43.3% ± 11.8pt | 38.3% ± 11.8pt | 6.7% ± 6.2pt | 1.7% ± 2.4pt | 1.7% ± 2.4pt |
| simEX_rand_revision | 2 | 56.7% ± 4.7pt | 38.3% ± 11.8pt | 11.7% ± 2.4pt | 1.7% ± 2.4pt | 11.7% ± 4.7pt |
| simEX_diff_revision | 2 | 45.0% ± 10.8pt | 33.3% ± 6.2pt | 6.7% ± 2.4pt | 5.0% ± 4.1pt | 5.0% ± 7.1pt |
| simEX_diff_no_sandbox | 2 | 60.0% ± 7.1pt | 43.3% ± 2.4pt | 10.0% ± 4.1pt | 3.3% ± 4.7pt | 6.7% ± 2.4pt |

## 2. 实验 B1：Real2Worlds2Real 式世界质量/多样性 scaling

设计要点：同一候选种子下构造三组训练世界——`low_quality_unfiltered`（bug_prob=0.4、完全不过滤，前 N 个原始候选直接训练）、`filtered`（multiscale 验证器过滤，恰好 N 个）、`filtered_diverse`（与 filtered 相同的 N 个验证后环境，但训练样本相机/视觉采样为 `perturb` 扰动多样性，样本数仍为每环境 1 条）。N∈{50,100,200}，3 seeds，在固定默认/OOD held-out 上评估同一 GeomPolicy。

| 条件 | N | 世界中坏 checker 混入率（multiscale 通过率） | 训练标签错误率 | 有效候选率 | 默认成功率 | OOD 成功率 | anchor(默认) | anchor(OOD) | 训练耗时(s) |
|---|---|---|---|---|---|---|---|---|---|
| low_quality_unfiltered | 50 | 61.3% | 16.0% ± 4.9pt | 100.0% | 7.3% ± 3.9pt | 7.0% ± 3.3pt | 32.0% | 32.0% | 1.5±0.2 |
| low_quality_unfiltered | 100 | 60.7% | 18.0% ± 6.5pt | 100.0% | 12.3% ± 6.1pt | 13.3% ± 6.1pt | 35.7% | 36.3% | 3.1±0.2 |
| low_quality_unfiltered | 200 | 56.8% | 22.7% ± 1.7pt | 100.0% | 25.3% ± 3.4pt | 23.0% ± 0.8pt | 50.3% | 48.7% | 6.3±1.3 |
| filtered | 50 | 100.0% | 0.0% ± 0.0pt | 58.3% | 9.3% ± 1.7pt | 10.3% ± 2.5pt | 26.7% | 26.7% | 1.8±0.2 |
| filtered | 100 | 100.0% | 0.0% ± 0.0pt | 59.9% | 19.3% ± 3.8pt | 18.3% ± 2.5pt | 39.7% | 38.0% | 4.8±0.6 |
| filtered | 200 | 100.0% | 0.0% ± 0.0pt | 59.3% | 29.3% ± 1.7pt | 27.3% ± 0.9pt | 57.3% | 55.7% | 6.1±2.1 |
| filtered_diverse | 50 | 100.0% | 0.0% ± 0.0pt | 58.3% | 10.0% ± 2.2pt | 11.0% ± 2.9pt | 28.0% | 27.3% | 1.6±0.4 |
| filtered_diverse | 100 | 100.0% | 0.0% ± 0.0pt | 59.9% | 17.0% ± 2.8pt | 17.7% ± 3.3pt | 38.7% | 40.3% | 3.9±1.1 |
| filtered_diverse | 200 | 100.0% | 0.0% ± 0.0pt | 59.3% | 28.3% ± 3.7pt | 26.7% ± 3.7pt | 55.7% | 52.7% | 6.9±0.5 |

各关系默认成功率（3 seeds 均值）：

| 条件 | N | on_top | inside | stacking | orientation | placement |
|---|---|---|---|---|---|---|
| low_quality_unfiltered | 50 | 15.0% | 20.0% | 0.0% | 0.0% | 1.7% |
| low_quality_unfiltered | 100 | 21.7% | 31.7% | 1.7% | 0.0% | 6.7% |
| low_quality_unfiltered | 200 | 53.3% | 43.3% | 13.3% | 1.7% | 15.0% |
| filtered | 50 | 25.0% | 16.7% | 0.0% | 0.0% | 5.0% |
| filtered | 100 | 46.7% | 36.7% | 8.3% | 3.3% | 1.7% |
| filtered | 200 | 66.7% | 48.3% | 18.3% | 0.0% | 13.3% |
| filtered_diverse | 50 | 20.0% | 23.3% | 1.7% | 0.0% | 5.0% |
| filtered_diverse | 100 | 45.0% | 33.3% | 5.0% | 0.0% | 1.7% |
| filtered_diverse | 200 | 63.3% | 50.0% | 11.7% | 3.3% | 13.3% |

## 3. 实验 B2：技能库规模/组成与组合迁移

设计要点：5 类关系作为 5 个技能，每技能固定 16 个 multiscale 验证环境（每条 1 个 demo）。`single` 分别训练 5 个单技能库（各 16 环境）；`three` 训练全部 C(5,3)=10 个三技能库（各 48 环境）；`five_balanced` 为 5 技能均衡（80 环境）；`five_failure_weighted` 先训练 five_balanced，在独立诊断集上自动诊断最弱技能，再追加该技能 16 个新环境重训（96 环境）。统一在固定 5 技能 held-out（每技能 20 个）评估，3 seeds。

| 条件 | 每次运行环境数 | 默认成功率 | OOD 成功率 | 最差技能成功率(默认) | 未见技能成功率(默认) | 未见技能成功率(OOD) |
|---|---|---|---|---|---|---|
| single | 16.0 | 10.9% ± 5.8pt | 11.0% ± 5.8pt | 16.0% ± 16.2pt | 9.6% | 9.9% |
| three | 48.0 | 10.4% ± 4.4pt | 10.3% ± 4.2pt | 1.5% ± 2.3pt | 6.9% | 6.7% |
| five_balanced | 80.0 | 14.0% ± 2.2pt | 14.0% ± 4.3pt | 0.0% ± 0.0pt | — | — |
| five_failure_weighted | 96.0 | 17.0% ± 3.3pt | 15.7% ± 3.3pt | 0.0% ± 0.0pt | — | — |

各技能默认/OOD 成功率（3 seeds 均值）：

| 条件 | 指标 | on_top | inside | stacking | orientation | placement |
|---|---|---|---|---|---|---|
| single | 默认 | 23.0% | 22.0% | 4.0% | 0.3% | 5.0% |
| single | OOD | 22.7% | 22.0% | 4.3% | 0.3% | 5.7% |
| three | 默认 | 24.0% | 18.3% | 3.5% | 0.2% | 5.8% |
| three | OOD | 23.5% | 17.5% | 2.8% | 0.2% | 7.3% |
| five_balanced | 默认 | 38.3% | 21.7% | 1.7% | 1.7% | 6.7% |
| five_balanced | OOD | 38.3% | 21.7% | 1.7% | 1.7% | 6.7% |
| five_failure_weighted | 默认 | 35.0% | 31.7% | 10.0% | 0.0% | 8.3% |
| five_failure_weighted | OOD | 33.3% | 30.0% | 6.7% | 0.0% | 8.3% |

单技能库迁移矩阵（行=训练技能，列=评测技能；默认成功率，3 seeds 均值）：

| 训练技能 \ 评测技能 | on_top | inside | stacking | orientation | placement |
|---|---|---|---|---|---|
| on_top | 38.3% | 25.0% | 3.3% | 0.0% | 5.0% |
| inside | 30.0% | 30.0% | 6.7% | 0.0% | 8.3% |
| stacking | 26.7% | 23.3% | 5.0% | 0.0% | 6.7% |
| orientation | 0.0% | 0.0% | 0.0% | 1.7% | 0.0% |
| placement | 20.0% | 31.7% | 5.0% | 0.0% | 5.0% |

三技能库各子集结果（3 seeds 均值）：

| 子集 | 默认成功率 | OOD 成功率 | 未见技能成功率(默认) |
|---|---|---|---|
| inside+orientation+placement | 6.7% ± 1.2pt | 6.3% ± 2.1pt | 5.8% |
| inside+stacking+orientation | 6.3% ± 1.2pt | 7.3% ± 1.7pt | 5.8% |
| inside+stacking+placement | 11.7% ± 3.7pt | 11.0% ± 2.4pt | 10.8% |
| on_top+inside+orientation | 11.7% ± 4.5pt | 11.7% ± 4.6pt | 0.8% |
| on_top+inside+placement | 14.7% ± 2.4pt | 15.3% ± 1.2pt | 3.3% |
| on_top+inside+stacking | 15.3% ± 2.5pt | 15.7% ± 2.5pt | 4.2% |
| on_top+orientation+placement | 7.3% ± 2.4pt | 6.7% ± 1.7pt | 5.0% |
| on_top+stacking+orientation | 8.7% ± 1.7pt | 9.0% ± 2.2pt | 5.8% |
| on_top+stacking+placement | 14.3% ± 3.9pt | 13.7% ± 1.9pt | 13.3% |
| stacking+orientation+placement | 7.0% ± 1.6pt | 6.0% ± 0.8pt | 14.2% |

- five_failure_weighted 各 seed 自动诊断出的最弱技能：['orientation', 'placement', 'orientation']

## 4. 机制结论、与 v2/论文声明对比

- **SimEX 差异驱动修订**：最终轮相对基线，默认成功率 base 19.3% → diff_revision 19.7%（随机修订 22.3%，不沙盒 26.0%）；基线最差关系成功率 10.0% → 5.0%；基线最差区域成功率 4.2% → 8.3%。
- **沙盒验证的因果对照**：diff+沙盒 vs diff 无沙盒（相同候选序列）训练标签错误率 0.0% vs 13.3%，默认成功率 19.7% vs 26.0%。注意无沙盒条件接受了全部候选（每轮 60 个），最终训练环境数 220 vs 沙盒条件 161，存在数据量混淆，结论需结合标签错误率解读。
- **B1 low_quality_unfiltered**：N=50 → 200 默认成功率 7.3% → 25.3%（OOD 7.0% → 23.0%）；N=200 训练标签错误率 22.7%。
- **B1 filtered**：N=50 → 200 默认成功率 9.3% → 29.3%（OOD 10.3% → 27.3%）；N=200 训练标签错误率 0.0%。
- **B1 filtered_diverse**：N=50 → 200 默认成功率 10.0% → 28.3%（OOD 11.0% → 26.7%）；N=200 训练标签错误率 0.0%。
- **世界质量过滤（unfiltered / filtered）**：N=50: 7.3%/9.3% (OOD 7.0%/10.3%, 标签错误率 16.0%/0.0%)；N=100: 12.3%/19.3% (OOD 13.3%/18.3%, 标签错误率 18.0%/0.0%)；N=200: 25.3%/29.3% (OOD 23.0%/27.3%, 标签错误率 22.7%/0.0%)。
- **训练相机/视觉多样性（filtered / filtered_diverse）**：N=50: 默认 9.3%/10.0%，OOD 10.3%/11.0%；N=100: 默认 19.3%/17.0%，OOD 18.3%/17.7%；N=200: 默认 29.3%/28.3%，OOD 27.3%/26.7%。
- **技能库规模/组成**：默认成功率 single 10.9%、three 10.4%、five_balanced 14.0%、five_failure_weighted 17.0%；单技能库在未见技能上的平均成功率 9.6%，三技能库未见技能 6.9%。
- **失败加权技能补充**：five_balanced vs five_failure_weighted 默认成功率 14.0% ± 2.2pt vs 17.0% ± 3.3pt，最差技能成功率 0.0% vs 0.0%。

与 v2 / 论文声明对比：
- v2 结果（GPU，220 epochs，N=100/400/800）默认成功率 17.7%/45.3%/56.0%，OOD 17.3%/41.0%/51.7%，N=800 每类关系 on_top 93.7%、inside 96.5%、stacking 46.7%、orientation 4.8%、placement 40.4%，multi-scale 验证器坏 check 捕获率 100%。本地 CPU 使用 N=100–220、150 epochs、hidden=96 的可移植小规模配置，绝对成功率与 v2 不完全同尺度（配置更小），机制方向以同一 held-out/同预算对照为准。
- SimEX 论文核心声明：用策略失败模式驱动修订场景生成，可在仿真/真实迁移中提升目标失败模式与总体表现；本实验在 mini 2.5D 上检验的是"失败区域定向采样 + 沙盒过滤"这一机制，而非其真实机器人流程。
- Real2Worlds2Real 论文核心声明：世界质量过滤与多样性 scaling 提升策略表现；本实验以 multiscale 验证器过滤与 camera/visual 扰动多样性作为机制代理，直接检验质量/多样性两轴。
- 技能库实验检验"多技能数据组合及按失败加权补充是否带来正向迁移"，以 5 类关系作为技能代理。

### 4.1 负结果与诚实解读

- **差异驱动修订在本 mini 设置下没有稳定超过随机修订**：默认成功率 base 19.3%、diff+沙盒 19.7%（差 +0.3pt，差异在 seed 噪声范围内）、随机+沙盒 22.3%、无沙盒 26.0%。定向修订对「基线诊断出的最差区域」成功率 4.2% → 8.3%（该子群体仅十余个任务，方差大），但「最差关系」整体成功率 10.0% → 5.0% 未提升；说明把样本集中到 orientation 类困难关系并未解决模型在该关系上的表征瓶颈，且挤占了其他关系样本。
- **沙盒验证的价值在标签质量而非本规模成功率上体现**：沙盒把训练标签错误率从 13.3% 降到 0.0%，但在本轮 100–220 环境规模下，无沙盒条件因多接收了 59 个环境反而取得更高成功率（数据量混淆），因此不能声称沙盒验证带来了成功率收益；需等样本量匹配对照与更大 scale 复核。
- **质量过滤方向一致但幅度随 N 缩小**：三个 N 档 filtered 均高于 unfiltered（见 4 节具体数字），但 N=200 时差距缩小，提示在更大数据量下坏 checker 标签噪声可被平均掉；本地结果尚不足以验证论文在大规模/高坏率世界下的质量 scaling 幅度。
- **训练相机/视觉扰动多样性未显示增益**：filtered_diverse 与 filtered 在各 N 下的默认/OOD 成功率差均在 seed 噪声内且均值多为略低，多样性代理（perturb 相机/视觉）未复现论文「多样性 scaling 提升 OOD」的声明；后续需要更强/更结构化的世界多样性（布局、颜色、光照、相机分布）再检验。
- **技能库总体正向但最差技能未修复**：five_balanced 14.0% → five_failure_weighted 17.0%（提升约 +3.0pt），但最差技能成功率仍为 0.0%（orientation 仍是 0），单技能库训练 orientation 后在其他技能上也接近 0，显示定向补数据对极难技能的作用有限。

## 5. 负结果、局限与不确定性

- **本地 CPU**：当前 148/149 服务器 SSH 不可达，全部结果来自本地 Windows CPU（Python 3.14，torch 2.13.0+cpu），规模较小（epochs=150、hidden=96、N≤220、100 任务 held-out），待 SSH 恢复后需用同一套 `run.sh` 在服务器 GPU 上以更大 N/epochs 复跑核验。
- **held-out 规模**：100 个任务（每关系 20 个），单点成功率二项标准误约 ±5pt（p≈0.5），子群体（如诊断区域通常仅约 10–20 个任务）统计噪声更大；3 seeds 的 std 只反映训练随机性，不含评测抽样误差。
- **数据量混淆**：`simEX_diff_no_sandbox` 接受全部候选（每轮 60 个），训练环境数多于沙盒条件；其与 diff+沙盒的差异不能完全归因于沙盒过滤，需结合标签错误率与后续同规模对照。
- **诊断集与评测集**：诊断集与 held-out 同分布但使用独立种子/独立环境；若诊断分箱过细或样本过少，最差区域选择本身有噪声。
- **机制代理**：仿真为单步点放置、非端到端 RGB；SimEX 的失败模式分析在此简化为最差关系+最差 yaw/象限分箱；Real2Worlds2Real 的"世界"由带坏 checker 的 checker 程序与相机/视觉扰动代理，不等价于论文的生成式世界模型。
- 若某项 B 对照在本地未跑完，本报告会明确标注缺失；本次 metrics.json 中记录的实际运行项见第 1–3 节表格。

## 6. 下一步

1. SSH 恢复后，把 `repro_mini_v3/` 原样上传到 148/149 服务器，用 `PYTHON=... OUT_DIR=... bash run.sh --device cuda` 以更大 N（400/800）、epochs（220+）、更多修订轮次与 seeds 复跑核验。
2. 增加等样本量对照（沙盒条件额外接受候选或对无沙盒条件做匹配子采样），彻底消除数据量混淆。
3. 细化失败模式诊断（yaw 连续核密度/位置分箱、失败样本可视化）并尝试多轮自适应修订与更细粒度技能组成（按关系-区域拆分）。

## 7. 文件清单

- 结果目录：`report.md`、`metrics.json`、`slides_summary.json`、`logs/run.log`、`plots/`：`plots/A_simex_revision.png`, `plots/B_world_quality_diversity.png`, `plots/B_skill_library.png`
- 代码目录：`repro_mini_v3/`（`sim.py`、`models.py` 复制自 v2 未修改；新增 `experiments_v3.py`、`make_report.py`、`run.sh`、`README.md`）
