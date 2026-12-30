# R2S2R P0 Academic Report & Expansion Experiments

归档内容：分层容错机器人与 Real2Sim2Real 自进化项目的 P0 阶段学术报告 Word 与 30 页学术汇报 PPT、全部核心结果 JSON、实验与复现脚本、图表以及 29 篇已核实 arXiv 文献清单（lit_refs.json）。

## 目录结构

- `report/`：学术报告 Word（`R2S2R_P0学术汇报报告.docx`）与汇报 PPT（`R2S2R_P0学术汇报.pptx`）。
- `results_json/`：原子整数 DSL 干净重载结果、P0-1 StackV2 冻结基准结果、TFS 三代自进化结果、WAM 在线多臂消融结果、F1-D 旧基线与 v3 包裹编号 OCR 扩展结果。
- `code/`：报告/PPT 构建脚本（`build_academic_all.py` + `academic_*.py`）、原子 DSL 训练与独立干净重载评测脚本（`atomic_sft.py`、`atomic_dsl.py`、`atomic_eval_only.py`）、P0-1 实验脚本、TFS 协同进化脚本、F1-D OCR v3 策略与批次脚本。
- `figures/`：报告与 PPT 使用的高分辨率图。

## 核心真实结果摘要

1. **原子整数坐标紧凑 DSL（P0-2a，已达成全部验收指标）**
   - 方法：坐标编码为 1 个原生多位整数 BPE token（`u = round(10*v_cm) + 500`），25 个结构符号复用；纯 LoRA SFT（lr=4e-5，数值 token 损失权重 2.0，6100 条训练样本，与测试集 instruction/user 零重叠），符号增量预烘焙进基座权重，无任何运行时 hook。
   - 干净重载（独立进程磁盘加载）模型纯输出：orig200 语法/语义/精确 = 100.0%/100.0%/100.0%，平均 10.37 token；零重叠 new200 = 100.0%/100.0%/100.0%，平均 10.80 token（原指标：双集语法 100%、语义 ≥99.5%、token ≤13，全部达成）。
   - 同脚本干净重载初始基线：orig/new 语义 99.50%/50.50%，token 12.36/13.27。
   - McNemar（纯模型 vs 基线）：orig 改对 1/改错 0（p=1），new200 改对 99/改错 0（p=3.16e-30）。规则核对在本轮已足够强的模型输出上改对/误改均为 0（保持恒等，提供安全冗余）。

2. **统一 FaultTolerantStack v2（P0-1）**
   - 直接移植 v3 参数在冻结锚点负迁移（SR 33.33%，p=0.000275），消融定位到逐路点 IK 跳变与停顿误触发持续接触计时。
   - 机理修正（端点平滑关节插值）+ 仅在独立校准种子 900001–900020 选参后，留出进化池（910001–910016）SR 达 85.42%（P6 58.33%，McNemar p=0.0044），CR_sev 39.58%（P6 41.67%，不更高）；冻结锚点 CR_sev 72.92% 仍偏高，如实写入报告讨论。

3. **WAM 在线预检与失败定向自进化的负面边界**
   - WAM 在线预检（B 同模型双种子分歧、D uncond/joint 跨模型分歧）以“停顿减速”干预在 32 配对种子上均未提升 SR（A 40.62% vs B 37.5% p=1.0，D 40.62% vs A p=1.0）；在线诊断显示分歧分数预测整回合失败 AUROC 0.760 但预测未来急碰撞 AUROC 仅 0.263，且触发率由标定 20.15% 漂移到 34.22% 形成自锁。
   - TFS（多维物理分箱+失败类型加权采样）在 3 代后对比同预算均匀采样 U 合并 McNemar p=1.0（E 梯级 74.33% vs U 74.0%），说明固定演示预算与固定 MLP 容量下采样位置再分配收益饱和。

4. **F1-D 包裹编号 OCR 扩展（v3）**
   - 离线验证并修正了标签连通域提取（形态学闭运算桥接笔画、9% 去外框、细长条码排除、15° 步长旋转匹配），阈值（相关系数 0.60、前二名分差 0.05）在正式测试批次前固定。
   - 正式批次统计摘要见 `results_json/ocr_v3_summary.json`；完整逐回合数据见 `results_json/f1d_v2_results.json`。

5. **WAM 预检切换专家接管与迟滞双阈值（后续 #2 实验，32 配对种子）**
   - 改为 WAM 触发后切换到几何专家 `TeacherPolicy`（GeoExpert）接管重规划，而非停顿减速：单阈值 E1 SR 37.5%，迟滞双阈值 E2 SR 40.62%（与无预检基线 A 的 40.62% 逐种子成败完全相同，McNemar b=0/c=0，p=1.0），E3 SR 43.75%。
   - 对照臂同样拿到点估计收益：纯专家 T_only SR 50.0%，固定周期切专家 G2 SR 50.0%（G2 vs A p=0.453），随机切换 G1 SR 43.75%；E2 vs G1 p=1.0、E2 vs G2 p=0.453，说明专家接管本身有微弱非显著收益但不依赖 WAM 时机选择。
   - 迟滞退出机制未按预期生效：E2 共 55 次接管中 36 次由最大驻留 max_b 强制退出、仅 2 次由迟滞条件主动退出——切入专家轨迹后 div 未回落到按基线分布标定的 τ_lo 以下。
   - 另注：本轮对全部归档 McNemar p 值用 scipy 双侧精确公式做了全量复核，发现早期 `wam_online_c2_results.json` 的两处非 1.0 p 值被旧辅助函数重复乘 2（B vs C2 已由 0.1846 修正为 0.0923，结论不变），报告与代码均已修正。

6. **真机环境只读勘察记录（对应 `report/5090desktop_真机环境与摄像头勘察记录.docx`）**
   - 仅做远程只读勘察（无运动、无使能、不发 CAN 控制帧、不开视频流）：5090desktop 当前为双 AgileX PiPER（arm_a→can0 适配器序列尾号 570C20343133 等，具体见文档表格，1 Mbit/s），三视角 RealSense D435 固件序列号 top=254522071383 / wrist_a=254622071713 / wrist_b=152222071348 全部在线，另有 1 台 Azure Kinect。文档内含 CAN 流量计数、主从协议、commissioning 低速配置、现成 ChArUco 标定与真机 LeRobot 数据集位置，以及到现场后的安全接管检查清单。

7. **#3 失败归因纠错轨迹与权重后训练（见 Word 5.4.3 与 PPT 对应两页）**
   - LLM 归因模块验证（149 本地 qwen4-basalt，30 次调用）：JSON 合规率 30/30（100%），与规则轨迹归因根因一致率 56.7%、阶段一致率 60%、时间窗 IoU 均值 0.477；监督动作始终来自仿真教师。真实返回原文见 `results_json/partial_gen1_149_pilot.json`。
   - 权重后训练主对照（因 149 sshd 停止响应新连接，在 5090desktop 同机自洽跑完 2 代×2 种子×4 臂，B0 为该机器 F2-A PI0 梯级基线 32.67%，严格不与 149 另一基线混算）：均匀教师后训练 U-WT（第2代梯级 32.0%，vs B0 p=0.065）与失败桶教师后训练 C-Demo（29.33%，vs B0 p=2.94e-4）均无正收益；C-Demo 在教师可行率仅 0.2–0.3 的难桶上累计尝试 4923 次教师（3.2 倍于 U-WT）仍只收到 29612 帧（目标 32000）。
   - 核心机理发现：学生失败状态教师重标注 C-State 严重崩塌（第2代梯级 7.66%，vs B0 p≈7e-41），且第 1 代从同一 PI0 用同数据重训也崩到 2.67% → 不是连续后训练遗忘，而是状态重标注监督分布冲突（初始标签 MSE 约为均匀组 20 倍，权重 L2 漂移约 5.0 vs 1.6）。针对该根因的窗口过滤、低学习率+L2-SP 锚定与 DAgger 混合改进验证（5 组）结果见 `results_json/followup_trustregion.json` 及报告表 5-15：无约束 R0 崩塌至梯级 2.33%（L2 漂移 4.69），仅窗口过滤 R1 为 6.67%，仅 L2 锚定 R2 把漂移压到 0.56 但 SR 仅 10.33%，表现最好的 50% 教师在线轨迹混合臂 R4 梯级达 21.0%（漂移 0.40）但仍显著低于 B0 32.67%（p=3.2e-16）。呈现清晰的“教师在线轨迹占比越高、保留越好”的剂量-反应规律。

## 复现环境说明

- 原子 DSL：服务器 149，`PYTHONPATH=/data/tangzh/f12_work/pylibs:/data/tangzh/f12_work/peft_only` + Python3.12；训练脚本 `atomic_sft.py`，训练完成后可用 `atomic_eval_only.py` 独立重跑干净重载评测（结果写入 `atomic_dsl_results.json`）。
- OCR 批次：RUABench v2 工作目录 `/data/tangzh/f1d_ruabench_v2/`，`f1d_policy_v2.py` 依赖同目录 `ocr_v2_core.py` 与 `ocr_templates.npz`（由 `ocr_templates_v2.npz` 重命名/上传），运行 `F1D_BATCH_GPU=0 F1D_GPU=0 python3 f1d_batch_v2.py spec_formal_v3.json`，采集汇总 `python3 f1d_collect_v2.py`。
