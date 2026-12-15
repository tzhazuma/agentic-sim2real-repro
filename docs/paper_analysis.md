# 9 篇核心论文实验与内容分析（PPT 用）

> 分析日期：2026-12-15。所有数字均来自 arXiv 原文 / 项目页 / 官方仓库；无法从原文确认的内容标注为「推断」。
> 原文来源：arXiv 2611.41797 (RoMA)、2611.31098 (Real2Worlds2Real)、2611.36418 (RoboExpand)、2612.14378 (Dataset as Policy)、SPAR Technical Report (manyuan97/spar)、2609.38982 (SimEX)、2612.07934 (Cléo)、2607.05369 (GaP)、2610.18835 (RoboSimStudio)。

---

## 0. 总览：这 9 篇在讲什么

| 主题簇 | 论文 | 一句话 |
|---|---|---|
| 用 VLM/编码智能体「造环境 + 训策略」 | RoMA、Real2Worlds2Real、RoboExpand、Cléo | 让 coding agent 合成仿真环境/数据，再训练或后训练机器人策略 |
| 让 VLM 原生当机器人策略 | SPAR、RoMA | 不接 action head，VLM 直接输出 JSON/动作原语 |
| 用编码智能体「组合/改进程序」 | Dataset as Policy、GaP、RoboSimStudio、SimEX | 把演示片段、技能库、仿真试验当作程序组件，在反馈中迭代 |

---

## 1. RoMA: VLM as Universal Robot Policy via Environment Scaling (arXiv 2611.41797)

**研究问题与动机**
机器人学习同时受困于两个瓶颈：缺乏大规模、可自动验证的交互经验；策略难以跨 embodiment / 环境迁移。现有 benchmark 靠人工编写，规模停留在几十到几百个任务。

**方法框架**
- **VLM 作为 agentic world model**：用 GPT-6 Astra 作为编码智能体，在 SAPIEN 中从零合成 5,000 个可执行环境。每个环境是一个独立 Python 文件，含 `build()`（初始场景）、3 条改写指令、`check()`（读取物理状态返回布尔成功判定）、`goal()`（目标态）、`counterexamples()`（近似失败反例）。
- **验证协议**：每个 `check()` 必须满足「起始态 False、目标态 True、所有反例 False」；99.9% 通过，86.1% 含至少 1 个反例（中位 2 个），20.1% 环境因此被修订。平均每个接受环境需 2.3 次测量报告、1.3 次场景构建、1.2 次渲染预览。
- **资产与覆盖**：3,115 个扫描物体（OmniObject3D 3,024 / YCB 54 / GSO 37）、105 个铰接件；机械臂 Franka 75% + PiPER-Pika 25%；任务族占比 On top 40%、Articulated 26%、Inside 24%、Placement 6%、Orientation 5%。
- **VLM 作为机器人策略（RoMA-27B）**：基于 Qwen3.8-27B（冻结视觉编码器）后训练。输入 = 指令 + 前视/腕部 RGB + 相机内参/外参 + 机器人状态 + 上一轮反馈/笔记；输出 = 自由推理文本 + 持久笔记 + 最多 4 个原语动作（笛卡尔位移 cm、腕部旋转、夹爪开合、preset/home/wait/done）。
- **核心技巧**：2D 像素定位 + 标定射线求交 `p = C + λ R K⁻¹ [u,v,1]ᵀ` 与支撑面相交，把 3D 感知转化为「2D grounding + 标定算术」，无需外部深度/分割工具。
- **训练**：SFT 用 6,835 条 agent 求解轨迹（中位 8 轮，bf16、序列 24,576、batch 64、lr 1.4e-5、5% warmup + cosine）；GRPO RL 在 160 GPU（20×8 节点）上跑 20 个 update，每步 16 rollouts × 176 组（2,816 rollouts），奖励为 `check()` 的二值结果。RL 使合成环境训练成功率 47.1% → 62.6%（Fig. 6），每轮平均奖励 0.235 → 0.308。

**实验设计**
- 仿真 1：**LIBERO-Pro（MuJoCo）**，遵循 CaP-X 协议共 3,000 rollouts（3 个 suite × 位置/任务两种扰动各 500）。训练全程不碰 LIBERO/MuJoCo 或任何 LIBERO-Pro 资产（864 个资产哈希核验），完全 zero-shot。基线：LIBERO 上训练的 PEAR-27B、MuJoCo 训练的 Guava-4B、zero-shot 的 nanoAstra-9B / Qwen3.8-27B base / RoboUniverse-35B-A3B。
- 仿真 2：**RoboLab-120（Isaac Sim）**，Franka + 未见过的 Robotiq 夹爪，120 任务（64 Simple / 39 Moderate / 17 Complex），每任务 10 rollouts 共 1,200 episodes，指标为成功率 + subtask Score。基线：4 个 DROID 训练的 leaderboard 策略（Cosmos3-Nano-Policy、π0.5、DreamZero、GR00T N1.6）与 PEAR-27B（仅 LIBERO RL / 加 Isaac Sim RL）。
- 真机：**AgileX PiPER 6-DoF + Pika 夹爪**，前视 + 腕部 RGB，10 个桌面任务 ×3 次 = 30 trials，无任何真实机器人训练数据。
- 通用能力：7 个 benchmark 的配对评测（Table 2 / Table 11）。

**主要结果（原文表/图）**
- LIBERO-Pro（Table 3）：**总体 56.07%（1,682/3,000）**，Object 53.4、Goal 44.0、**Spatial 70.8**（位置扰动 67.8 / 任务扰动 73.8）。Spatial 超过 LIBERO 上 RL 的 PEAR-27B（68.1%），位置扰动领先 6.8 pp；zero-shot 基线 nanoAstra 0.8%、base 3.3%、RoboUniverse 7.1%。
- RoboLab-120（Table 4）：**总体 39.3%（472/1,200）**，Simple 44.2 / Moderate 38.5 / **Complex 22.9**，Score 53.0；超过 DROID 训练的 Cosmos3-Nano-Policy（36.8% / 51.9）与 π0.5（28.0%），也超过加了 Isaac Sim RL 的 PEAR-27B（37.3% / Complex 13.2%；zero-shot PEAR 22.1% / Complex 3.5%）。
- 真机（Table 5）：**23/30 = 76.7%**；Simple 8/9（88.9%）、Medium 8/9（88.9%）、Hard 7/12（58.3%）。Hard 含胶带圈套易拉罐（毫米级间隙）、叠罐、两阶段嵌套。
- RL 收益（§3.3 / Fig. 3）：LIBERO-Pro 53.30% → 56.07%（1,599→1,682/3,000），推理 token 减少 14.2%，畸形回复 1,394 → 121，因畸形输出终止的 episode 178 → 3。
- 效率：每轮 4.75 s（2×H100，比 PEAR-27B 快 8.9×）；多动作回复平均 2.08 动作/轮，VLM 调用减少 52.0%（Table 1）。定位误差：首轮水平误差中位 1.5 cm，抓取时指尖-物体误差中位 0.7 cm（Fig. 10）。
- 通用能力保持（Table 2）：MATH-500 98.6、RealWorldQA 83.5、MMMU 79.6、MMMU-Pro 75.4/73.9、IFBench 71.3、ERQA 62.8，所有配对 95% bootstrap CI 跨 0。

**消融 / Scaling 实验及结论**
- **环境数量 scaling（Fig. 7）**：100 → 5,000 环境，LIBERO-Pro 总体 11.07% → 56.07%（+45.0 pp）；Spatial 8.8% → 70.8%、Object 14.8% → 53.4%、Goal 9.6% → 44.0%。结论：任务多样性仍是当前区间的主要驱动力。
- **SFT → +RL（Fig. 3 / Fig. 6）**：成功率 +2.77 pp，token −14.2%，畸形终止大幅下降。
- **多动作回复（Table 1）**：动作/轮 2.08，节省 52% 调用。
- **通用能力保持（Fig. 8）**：SFT 2→6 epoch 三个基准基本平稳。
- 注：`check()` 的验证覆盖反例但非形式化完备性证明（作者自述）。

**局限性（§5 作者自述）**
- 每轮 4.75 s 只够准静态高精度任务，10–50 Hz 动态/柔顺力控仍是空白；作者建议短推理链+蒸馏、或高低频双速率异步执行。
- 失败集中在三块：未见夹爪动力学/紧公差下的细粒度接触与抓取几何；长程子目标跟踪与遮挡下的主动再观察；杂物中细微视觉-语义歧义。
- `check()` 只是对抗性测试，不是完备性证明；进一步 scaling 的瓶颈将转向物理丰富度（可变形、双臂/灵巧、移动操作）。
- 真机只覆盖一套硬件（PiPER+Pika，10 任务 30 trials，已标定相机）。

**开源情况与仿真复现可行性**
- **开源：非常完整**。Apache-2.0；权重 `h-siyuan/RoMA-27B`（HF）；vLLM 推理与闭环评测 runner；SFT（ms-swift + DeepSpeed ZeRO-3）与 RL（patched veRL v0.8.0）recipe；可插拔 HTTP `/reset` `/step` `/close` 模拟器接口 + CPU 参考模拟器；SAPIEN 环境 `h-siyuan/roma-envs`（**初始发布 100 个环境**，非全部 5,000）；LIBERO-Pro 纯本体感知评测器（README 称复现 57.00% = 1,710/3,000，论文 56.07%）；RoboLab-120 评测 worker。
- **评分：中**。仿真评测可完全复现；但论文级训练（5,000 环境 + 160 GPU）门槛极高，且只放出 100 个环境。
- **最可行的小规模复现方案**：① 直接用公开的 RoMA-27B 权重 + 官方 LIBERO-Pro 评测脚本，复现 zero-shot 数字（单机多卡 vLLM 即可）；② 用 100 个 `roma-envs` 在本机做 100→N 的小规模 SFT 曲线，验证「环境数量 → 成功率」趋势；③ 复现 check() 验证协议统计（99.9%/86.1%/20.1%）只需跑环境生成器的 verifier。

**PPT 要点（5 条）**
- 用 VLM 编码智能体合成 5,000 个带自动验证 `check()` 的 SAPIEN 环境，零机器人数据、零人工演示。
- RoMA-27B = Qwen3.8-27B + SFT（6,835 条轨迹）+ GRPO（`check()` 二值奖励，160 GPU / 20 步）。
- 关键机制：2D grounding + 标定射线算术（`p = C + λRK⁻¹[u,v,1]ᵀ`）把像素变成厘米级 3D 动作，无需外部感知工具。
- 零样本跨模拟器/硬件：LIBERO-Pro 56.07%（Spatial 70.8%）、RoboLab-120 39.3%、真机 23/30（76.7%）。
- 环境 scaling 100→5,000 带来 +45.0 pp（11.07%→56.07%）；通用能力（MMMU/MATH-500）基本无损。

---

## 2. Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation (arXiv 2611.31098)

**研究问题与动机**
Real2Sim2Real 能在仿真里学策略、再迁到真机，但要在多样任务与物理交互上扩展仍困难：数字孪生不够忠实、缺少多样化「digital cousins」、物理参数靠默认值。需要自改进、可扩展的智能体框架把「造世界」与「开发策略」连成闭环。

**方法框架**
- **输入/输出**：输入为少量 RGB 图像/视频 + 任务语言描述；输出为可执行仿真世界（数字孪生 + 多样化 cousins）以及可部署到真机的策略。
- **智能体与工具**：GPT-6 Astra 作为编码智能体，工具编排 harness（SAM3、COLMAP、VGGT、Blender、3DGS、PhysX、Newton、cuRobo、BODex grasp、MPC 等）。三层可复用技能：核心原则 / 任务工作流 / 专项技能，加上从执行记录蒸馏出的「个人技能」。
- **仿真世界构建**：① 场景理解与重建（分割、物体建模、Blender 脚本迭代、场景装配）；② 物理推理与校准（根据视频推断摩擦/阻尼/质量/刚度并迭代重放比对）；③ 生成 digital cousins（物体几何/外观/材质变化、布局/背景/光照变化，保持功能关系）；④ 用渲染视图 + 仿真交互反馈（稳定性、穿透、关节运动、任务相关检查）验证并修订。
- **策略开发**：智能体按任务自适应选择 code-as-policy 控制程序（抓取 + cuRobo 运动规划 / MPC）、RL、模仿学习（ACT、Diffusion Policy）、DAgger 式纠错、RL decorator；用仿真 rollout 反馈决定是否补数据/再训练。

**实验设计**
- 真机平台：**Dexmate 机器人 + Sharpa 灵巧手 + Orbbec RGB-D**；每任务 30 trials。
- 任务：(1) 世界构建对比：Peg 插销、Cup 叠杯、Gear 齿轮插入、Wipe 取纸巾擦桌、Cap 拧瓶盖；所有方法共享 ACT（60 条真机演示）初始策略 + 同等数据的 RL-decorator 微调。(2) 策略开发对比：Lift、PickPlace、Nut 拧螺母 5 圈、Cup；所有方法可用 60 条演示。
- 基线：Real-World Training（继续真机交互微调）、PolaRiS、SimFoundry（世界构建）；ASPIRE、ENPIRE、ACT（策略开发）。
- Scaling（Stack Cups，Diffusion Policy 统一学习器）：交互数据量 0→3,000 条演示；世界多样性 10→1,000 worlds（固定 1,000 条演示，100 个未见场景评测）。
- 世界质量（Table 2）：Fruits、HOPE-Video、ARKitScenes 真实捕获；PSNR/SSIM/LPIPS、Depth、Object F1、Position quality、Visible-surface F-score@1cm、Stability、Penetration、Support recall、Surface occupancy IoU；消融 w/o agent（固定流水线）、w/o adaptive refinement。
- 物理参数估计（Table 3）：7 个任务（摩擦、恢复系数、摆长），数据 EV-RealPhys、GAUGE、IRIS；对比默认参数、LLM 手册值、NIRPI、Garcia et al.、2D 跟踪+解析、Qwen3-VL-8B、Claude Opus 5.5。
- 技能复用：柠檬切割的世界构建 token 消耗（skill 0→3）；LIBERO-Pro Long 20 个长程任务（半位置扰动半任务扰动，各 50 初始态），技能库 0→136。

**主要结果**
- 真机世界构建（Table 1a）：Ours **100.0 / 100.0 / 93.3 / 70.0 / 93.3**（Peg/Cup/Gear/Wipe/Cap）；Real-World Training 86.7/96.7/86.7/60.0/93.3；PolaRiS 83.3/66.7/60.0/50.0/63.3；SimFoundry 73.3/83.3/40.0/46.7/56.7；ACT 基线 66.7/53.3/43.3/46.7/53.3。
- 真机策略开发（Table 1b）：Ours **100.0 / 90.0 / 73.3 / 100.0**（Lift/PickPlace/Nut/Cup）；ASPIRE 90.0/86.7/63.3/80.0；ENPIRE 76.7/83.3/53.3/80.0；ACT 56.7/50.0/40.0/53.3。
- 世界质量（Table 2）：PSNR 23.8、SSIM 0.85、LPIPS 0.25、Object F1 0.69、Position quality 0.062、Visible-surface F-score@1cm 0.108、Stability 0.63、Support recall 0.58、Surface occupancy IoU 0.16，全面优于 PolaRiS/SimFoundry 和两个消融变体。
- 物理校准（Table 3）：参数误差 **4.2%**、预测误差 **2.6%**、约束违背 **0.0%**；对比：LLM 手册值 25.0%/18.3%/20.1%，Claude Opus 5.5 25.4%/15.4%/20.0%，2D 跟踪+解析 24.4%/13.1%。
- Scaling（Fig. 4）：交互数据增加使成功率上升后趋平台，加 DAgger 纠错后继续提升；世界多样性 10→1,000 时（固定 1,000 演示）未见场景成功率由 **17% 升至 71%**（Fig. 4b）。
- 技能复用（Fig. 5）：柠檬切割世界构建 token 28.1M → 13.9M（约 −50%），SSIM 0.925 vs 0.929；LIBERO-Pro Long 总体 **52.9% → 82.2%**（位置扰动 46.8→78.8，任务扰动 59.0→85.6），无技能库的 π0.5 / CaP-Agent0 ≤8%。

**消融 / Scaling 结论**
- w/o agent（固定流水线）与 w/o adaptive refinement 在所有保真度维度明显下降（如 SSIM 0.61 / 0.66 vs 0.85），证明 agentic 编排与反馈式精修都必要。
- 世界多样性在固定数据预算下仍持续提升泛化 → 多样性是独立于数据量的 scaling 轴。
- 技能库扩展同时降低世界构建 token 成本并提升长程任务成功率。

**局限性**
- 论文未设独立 Limitations 章节。以下为**推断**：依赖专有 GPT-6 Astra 与 Omniverse/Isaac/PhysX 工具链，复现成本高；真机只在一台 Dexmate + Sharpa 手上评测 5+4 个任务（每任务 30 trials）；物理校准只在 7 个较简单参数任务上验证；world-building 有显著 token/算力开销（单任务千万级 token）；scaling 只在一个 Stack Cups 任务上系统展开。

**开源情况与仿真复现可行性**
- **开源：部分**。repo `real2worlds2real/real2worlds2real`（MIT），公开校准场景重建等接口、示例（`examples/titanic`）与演示；README 明确说「任务级策略开发代码（任务规格、手写任务的仿真后端、真机 worker）不在本次发布中」。
- **评分：低–中**。完整流水线依赖 NVIDIA Omniverse/RTX 渲染 + 商业/闭源智能体；核心资产重建链路未完全开源。
- **最可行的小规模复现方案**：① 用公开数据（ARKitScenes/HOPE-Video）复现 Table 2 的「重建质量评测」部分，或复现 Table 3 的物理参数估计协议（单视频→摩擦/恢复系数），工具链可用开源 SAM/Blender + PyBullet；② 用仓库公开的 calibrated scene reconstruction 在自己的桌面上做 1 个任务的孪生 + 2–3 个 cousins，验证反馈式精修流程。

**PPT 要点（5 条）**
- 自改进的 agentic Real2Sim2Real 框架：从少量观测构建「数字孪生 + 多样 digital cousins」，再在仿真里编排策略开发。
- 工具编排 + 视觉/执行反馈精修 + 可复用技能库（三层内置技能 + 蒸馏的个人技能），跨任务自提升。
- 真机（Dexmate + Sharpa 手）：世界构建与策略开发 5/4 个任务上全面超过 PolaRiS/SimFoundry/ASPIRE/ENPIRE，多数任务 90–100%。
- 世界表示质量（PSNR 23.8 / SSIM 0.85 / Stability 0.63）与物理校准（参数误差 4.2%、预测误差 2.6%）显著领先。
- 两条 scaling 曲线：交互数据量↑→成功率↑（DAgger 再增益）；世界多样性 10→1,000 → 未见场景 17%→71%；技能库 0→136 使 LIBERO-Pro Long 52.9%→82.2%。

---

## 3. ROBOEXPAND: A Real2Sim2Real Data Engine with Agentic Reconstruction and Multi-View Video Generation (arXiv 2611.36418)

**研究问题与动机**
真实机器人演示收集昂贵，每条演示只覆盖一种布局/外观；仿真能扩展覆盖，但几何、接触动力学、外观的 sim2real 差距会阻碍策略迁移。核心问题：如何把「单条真实演示」扩成动作多样 + 外观多样的训练数据，同时保持动作-观测对齐。

**方法框架**
- **输入/输出**：输入为一条真实机器人 episode（语言指令 ℓ、多视角视频 V、记录动作 A）+ 机器人 URDF M；输出为仿真数据集 D_sim（每条含执行轨迹、多视角 RGB-D 渲染视频、指令）。
- **① Reconstruction Agent**：从机器人轮廓标定相机外参 → 关键帧几何重建（已知机器人尺寸提供尺度）→ 附加碰撞体与物理参数 → **重放记录动作**，按「最早分歧点」定位错误（接触、释放、掉落、稳定）并修订（Algorithm 1）。输出 `{S*}、{τ_ref}、Θ_cam`。
- **② Trajectory Generalization Agent**：把参考轨迹切成 K 个运动段 → 在支撑面采样区域 Ω 采样新布局 → 对物体相对目标做坐标变换，未受布局影响的段复用、其余用 **cuRobo** 重规划 → 边界拼接 → 仿真执行并校验任务事件 → 保留成功 rollout（Algorithm 2）。
- **③ Multi-View Sim2Real Video Generation**：共享 Wan2.2-Fun-5B-Control 主干 + LoRA，三路相机（头 + 左右腕）在 block 6/12/18/24 通过 cross-view residual blocks 交换特征；以模拟深度 + 每视角参考图 + 共享 VLM 描述（Qwen3.7-plus）+ Video Depth Anything Small 深度为条件。训练数据从 234,781 条多视角真实 episode 筛选出 150,000 条 clip（RoboCOIN 71.99%、RoboMIND 14.36%、RealSource-World 13.65%）。两阶段训练：cross-view 块 4K 步 + 联合 LoRA 16K 步（可训练参数 100.3M），121 帧窗口、640×352、24 FPS。

**实验设计**
- 平台：Astribot、AgileX、Franka、UR5e、Tienyi 2.0（仿真规划）；真机 rollout 在 Astribot（Lemon Placement、Cup Handover）、AgileX（Drawer Loading）、Tienyi 2.0（Corn Placement）三平台四任务。
- 策略学习：π0.5 全量微调，每任务 80 条演示，30K steps、batch 256、action chunk 50；每条件 10 次真机 rollout。
- 基线：视频生成对比 RoboRender、Wan-Fun-Control、Cosmos-Transfer2.5；策略数据来源对比 Real（遥操作）、Reconstructed sim（原始仿真渲染）。
- 指标：规划成功率；FID/FVD/PSNR/SSIM/LPIPS；12 位专家对 50 个 RoboTwin 2.0 轨迹 ×15 场景参照的盲评排序（3,000 次排序，5 项标准）；真机任务成功率。

**主要结果**
- 轨迹泛化（Table 1）：9 任务 5 平台，规划成功率 **93.8%（720/768）**，任务级 76.9%–100%。
- 视频保真（Table 2，500 个留出 episode、1,424 个匹配视角）：Ours **FID 6.415、FVD 65.961、PSNR 21.340、SSIM 0.7688、LPIPS 0.1862**；次优 Wan-Fun-Control 17.815 / 333.984 / 15.764 / 0.6709 / 0.3136；RoboRender 23.105 / 272.640 / 14.100 / 0.6068 / 0.4202；Cosmos-Transfer2.5 65.616 / 906.624 / 10.818 / 0.4091 / 0.5770。
- 专家盲评（Table 3）：Ours 综合平均排名 **1.515**，Top-1 62.67%、Top-2 88.47%；RoboRender 2.215（23.30/64.17）、Wan 2.953（8.77/29.37）、Cosmos 3.318（5.27/18.00）。分项最强：视觉质量 1.438；相对最弱：时序一致性 1.583。
- 真机默认场景（Table 4，80 演示/任务）：**RoboExpand 72.5%（29/40）**，接近真实演示 **75.0%（30/40）**，远高于原始重建仿真渲染 **40.0%（16/40）**。逐任务：Lemon 90/100/60，Cup 60/50/20，Drawer 70/80/40，Corn 70/70/40（Ours/Real/Recon）。
- 视觉泛化（Table 5，Astribot 两任务×5 种外观变化，共 200 trials）：合成混合数据平均 **68%** vs 默认场景真实数据 **39%**（+29 pp）；Lemon 50%→90%（Clutter 0%→70%），Cup 28%→46%（光照各 +20–40 pp）。

**消融 / Scaling 实验**
- 视频生成器消融（Table 6，4K 更新、同数据）：独立视角 PSNR 17.84 / SSIM 0.7216 / LPIPS 0.2846 → latent concat 18.29 / 0.7294 / 0.2727 → cross-view residual 19.09 / 0.7437 / 0.2554 → 完整（+history training）19.33 / 0.7473 / 0.2489。history-conditioned training 使 overlap L1 降低 47.5%、末段 LPIPS 0.3057→0.2934。
- 轨迹泛化成功率即「单演示 → 多布局」的扩展性代理指标（93.8%）。

**局限性**
- 论文无独立 Limitations 章节。**推断**：重建质量高度依赖单条演示的视角覆盖与动作可重放性（文中 banana 抓取仍失败）；视频生成器需要 150K 多视角真实 clip 与 5B 级视频扩散模型，训练成本高；真机评测仅 10 trials/条件、4 任务；未覆盖可变形/力度交互的物理校准。

**开源情况与仿真复现可行性**
- **开源：部分**。repo `RoboExpand/RoboExpand`（Apache-2.0），公开重建仿真资产、生成 episode 演示与结果说明；README 未见完整训练代码/视频模型权重发布清单（需自行确认）。
- **评分：中**。数据引擎前半段（重建 + 轨迹泛化）可用开源工具复现；视觉生成依赖 5B 视频模型与大规模私有筛选数据。
- **最可行的小规模复现方案**：① 在开源仿真（如 ManiSkill/SAPIEN）中取 1 条演示，做「分段复用 + cuRobo 重规划 + 布局采样」，只复现 Table 1 的规划成功率流程；② 用公开多视角数据（RoboMIND 等）小规模微调一个轻量 depth-conditioned 视频模型，对比 PSNR/LPIPS 随 cross-view 模块消融的变化（Table 6 思路）。

**PPT 要点（5 条）**
- 从一个真实机器人演示出发，扩展出「动作多样 + 外观多样」的仿真训练数据，保持动作-状态-视频对齐。
- 三段式数据引擎：重建 Agent（重放动作、按接触/运动差异修几何与物理）→ 轨迹泛化 Agent（分段复用 + cuRobo 重规划）→ 多视角视频生成（共享 DiT + cross-view 残差模块）。
- 规划成功率 93.8%（720/768，9 任务 5 平台）；视频指标 FID 6.415 / FVD 65.961，全面优于 RoboRender、Wan-Fun-Control、Cosmos-Transfer2.5。
- 真机 π0.5 微调：RoboExpand 数据 72.5% vs 原始仿真渲染 40.0% vs 真实演示 75.0%。
- 视觉泛化：合成外观混合训练 68% vs 真实默认场景 39%（+29 pp）。

---

## 4. Dataset as Policy: Generalizing Dexterity through Agentic Composition (arXiv 2612.14378)

**研究问题与动机**
模仿学习（VLA）每遇到新物体/场景/任务就要重新采集遥操作演示并训练；而 code-as-policy 虽无需机器人数据，却难以写出灵巧手（22 DoF、指数多接触构型）所需的接触丰富的手指动作。核心问题：如何把公开遥操作数据里的接触运动「组合」成新任务程序，无需策略训练。

**方法框架**
- **数据**：公开 SharpaDex v1.0 数据集（300 小时、28,993 条演示、59 个任务、同一款 Sharpa 手）。按每只手的**接触变化**（指尖力阈值 1 N）切分为 grasp / manipulation / release 三类「contact snippet」，得 **56,904 抓取 + 99,320 操作 + 55,423 释放 = 211,647 个 snippet**。
- **Snippet graph**：节点 p_i=(τ_i, h_in, h_out)，h 表示手持何物（∅ 或 (类别, 指尖集合)）；边连接同一只手且手状态兼容的 snippet，于是可跨演示/任务组合路径。
- **在线适配**：① 视觉引导：接触坐标系 c（指尖质心、拇指指向、掌法向），用立体点云拟合简单形状得物体位姿 `b_T_o`，agent 选接触放置 `o_T_c`，变换腕轨迹；② 触觉引导：按指尖缩放闭合量 α_k，二分法 + 指尖力反馈（≥最小力、力平衡、垂直按压）确认接触，失败换位置重试。
- **Agentic 组合**：Claude Opus 5.5 作为编码智能体在图上为每只手规划路径，写 Python 任务程序（碰撞检测运动规划连接节点；数据里没有的动作如搅拌由 agent 写代码），带 snippet 检索、失败恢复、按物体索引的记忆。

**实验设计**
- 真机平台：**Sharpa North**（两臂 7-DoF、7-DoF 躯干、两只 22-DoF SharpaWave 手；每指尖视觉触觉传感器 30 Hz 测 6 轴力；头立体相机 + 两腕相机 480×480@30 Hz）。演示由另一台同型号机器人采集（不同桌/背景/光照/安装/相机）。
- 测试：3 个未见瓶子拧盖（每瓶 10 trials）、闪烁彩光下的抓放（10 trials）、数据集中没有的 8 阶段盐任务（10 trials）；共 50 trials。
- 基线：π0.5 在全部 59 个 SharpaDex 任务上微调；RAX（无演示、实机探索写控制代码的 code-as-policy agent，与 DaP 共用 Claude Opus 5.5 与机器人接口，仅差 contact snippets）。
- 数据引擎实验：DaP 自解新任务（苹果/柠檬放高低两个碗）10 trials，取 50 条验证过的执行微调 π0.5，测 10 trials。

**主要结果**
- 综合（Fig. 4D）：**DaP 40/50 = 80%**；RAX **9/50 = 18%**（仅抓放 9/10）；π0.5 **0/50 = 0%**。
- 分项：三瓶拧盖 9/10、4/10、9/10（Bottle 2 玻璃窄颈最难）；闪灯抓放 10/10；8 阶段盐任务 8/10。
- 数据引擎：DaP 10/10；用其 50 条自采执行微调 π0.5 后 **9/10** 且比 DaP 本身更快。

**消融 / 对比结论**
- 本质消融是 RAX（同 LLM、同接口、无 snippet）= 18% vs DaP = 80%，作者据此把差距归因于 contact snippets。
- π0.5 在全量数据集上微调后对未见物体/场景/新任务零成功，说明纯模仿学习无法外推。
- 数据引擎表明 DaP 可作为「无需遥操作的灵巧数据采集器」。

**局限性**
- 论文未设独立 Limitations 章节。**推断/文内可见**：仅在真机、单型号机器人/手上验证；强依赖同款手的大规模公开数据集与触觉传感器；没有仿真评测；Bottle 2 成功率仅 40%；agent 推理时机器人会空闲等待（数据引擎训练前需剪掉停顿）；任务规模小（5 个测试用例各 10 次）。

**开源情况与仿真复现可行性**
- **开源：数据公开、方法代码未见**。SharpaDex v1.0 在 HuggingFace 公开；DaP 项目页仅链接数据集，未发现代码仓库。
- **评分：低**。核心依赖 22-DoF 灵巧手 + 指尖触觉 + 真实机器人 + 特定数据集；这些在常见仿真里都难以等价复现。
- **最可行的小规模复现方案**：① 在仿真里用公开灵巧手资产（如 Shadow/Sharpa 的 URDF）与简化夹爪，复现「按力阈值切 snippet → 构图 → 组合执行」的流程并统计 snippet 数量/图连通性；② 用 SharpaDex 数据做离线分析：接触分割、图规模、镜像/重定向到仿真手的可行性。

**PPT 要点（5 条）**
- 把 300 小时灵巧手遥操作数据切成 211,647 个「contact snippet」，构图后由 coding agent 组合成新任务程序——无需策略训练。
- 视觉（立体点云拟合 + 接触坐标系）+ 触觉（指尖力二分调 α_k）双闭环把 snippet 适配到新物体。
- 真机 5 项任务：DaP 80%（40/50）vs 无 snippet 的 RAX 18% vs 全数据微调 π0.5 0%。
- 跨演示组合出数据集中不存在的 8 阶段长程任务，成功 8/10；3 个未见瓶子拧盖 9/4/9 分。
- 作为数据引擎：50 条自采执行微调 π0.5 → 9/10 且更快，实现「无需遥操作」的灵巧数据采集。

---

## 5. SPAR: Scaling Native Robot Control in Foundation Models — From Pre-Training to Real-Time Deployment（美团，Technical Report 2026）

**研究问题与动机**
开源原生 Robot-Use Agent（RUA，VLM 直接输出 EEF 位姿 token）跳过具身预训练与 SFT、直接把 RL 加在基座 VLM 上：跨任务泛化受限、每步需要数千 token 的慢 CoT（PEAR-27B 3.23k token/步，4.3 s/步）。如何在全生命周期（CPT→Co-SFT→RL→实时推理）训练原生机器人控制，同时不损坏通用多模态能力？

**方法框架**
- **闭环物理数据引擎**：约 500K 真实机器人轨迹（7 个硬件平台：YAM ~118K、Galaxea R1 ~114K、AgiBot G1 ~72K、CobotMagic ~55K、DROID ~58K、Galaxea R1-Lite ~19K、RoboCOIN 多平台 ~47K；约 57M 帧、~16B 唯一机器人 token）+ 7 个仿真套件。四阶段 setpoint tokenization：SO(3) 旋转解缠 → 弦长/SLERP 约束分段 → 夹爪起点对齐（迟滞触发）→ 闭环仿真重放校验（LIBERO 通过率 99.9%）。输出统一 JSON ΔEEF 多轮对话。
- **Stage 1 具身 CPT**：约 45B 联合 robot–VLM token（35% 机器人 / 65% VLM：40% 具身推理、30% 3D 空间与计数、15% 2D 指向、15% 通用 VQA），两阶段运动学课程退火（kinematic annealing）。
- **Stage 2 Co-SFT**：278K 上下文，7 个套件 + 8–16% VLM 协同监督（84–92% 机器人），扩展到 46 任务双臂池，再做 50/50 权重平均。
- **Stage 3 多轮在线 agentic RL**：KL 正则 + FDPO（Frontier-Discounted Policy Optimization，二值终局奖励 + 前沿折扣的多阶段进度塑形），128 个并行 Isaac Sim 环境（双臂 RoboDojo，G=8，β_KL=0.01，0% LIBERO/VLM 回放）。
- **实时边缘推理**：单张 RTX 5090D（24GB），混合前缀缓存 + 后缀投机解码 + 状态保护混合精度 + 持久 megakernel。
- 模型：Qwen3.5-9B（未改架构），并同流水线扩到 Qwen3.5-27B。

**实验设计**
- 仿真基准：LIBERO-2000（4 套件 40 任务 ×50 episodes = 2,000/checkpoint，T_max=60 宏轮）；LIBERO-Plus（1,400 episodes，7 类扰动）；LIBERO-Pro（1,510 扰动用例，4 扰动宏平均）；双臂 RoboDojo（Isaac Sim，14-DoF ARX，3 相机）：RoboDojo-2（328 episodes，2 任务，含 109 未见布局）与全量 RoboDojo 54 任务（~2,100 episodes / Strat-432）；附加 RoboTwin 2.0、RoboCasa-24（1,200 trials）、CALVIN。
- 16-benchmark VLM 审计（59,214 样本，4 类能力）。
- 基线：GPT-6 Astra / GPT-6.1 Sol、6 个开源 VLA（StarVLA 系列、π0.5、ABot-M0、Xiaomi-Robotics-0）、PEAR-27B（xhigh/low）、OpenETA-27B、多种工业基座 VLA。
- 真机：14-DoF 双臂 AgileX Piper、双臂 YAM、单臂 SO-101；3 相机 267.9–292.9 ms P50。

**主要结果**
- LIBERO-2000（Table 3）：**Fast（0 CoT）99.55%（1,991/2,000；100/100/99.8/98.4），Think 99.15%**。对比 GPT-6 Astra Max 80.6%、π0.5 96.9%、PEAR-27B 74.4%、开源 VLA 91.65–98.10%。
- LIBERO-Plus **89.71%**（Think）/ 89.64%（Fast）；LIBERO-Pro **80.25%**（Fast）/ 78.11%（Think），比 π0.5 高 27.0 pp。
- 16-bmk VLM：Base 68.16 → Co-SFT 73.09（+4.93）→ RL Fast 73.00 / Think 73.25（+5.09）；action-only SFT 掉到 52.11（−16.1），2D pointing −44.4 pp；SPAR-27B 76.85%。
- RoboDojo-2（Table 6）：FDPO Step 40 达 **87.46%**（94.55 Align / 80.25 Pickup，未见布局 88.07%），11.0 h；Step 30 84.10% 用 8.4 h，快于 Binary RL（81.04%，11.4 h）与 Progress RL（75.84%，6.1 h）；超过 PEAR-27B 75.0%（直测 70.64%）。
- 全量 RoboDojo 54 任务（Table 7）：SPAR-9B **12.27%（24/54 非零任务）**，PEAR-27B 4.16%（7/54）→ 2.95×；SPAR-27B **16.20%（26/54）**，3.89× PEAR，5-Hard 69.50%（69.5×）。
- 推理延迟（Table 10）：9B 单 5090D **92.0 ms P50（LIBERO，12.26× 加速）**，三套件均值 148.7 ms，双臂 175–176 ms；27B 单卡 551.8 ms / 双卡 444.2 ms。
- 真机演示（Fig. 15–16）：彩虹分类 122 轮、三明治装配 97 轮（含滑落自恢复）、拼 "MEITUAN" 186 轮（7/7 直立）、零样本新顺序 "TIME" 137 轮，多任务统一策略 0-CoT。

**消融 / Scaling 实验及结论（Table 8–10，Fig. 13–14）**
- **CPT 课程退火**：同等 ~44B 联合 token，均匀采样 RoboDojo-2 停在 46.04%，两阶段退火到 60.67%（+14.63 pp），未见布局 61.47%。
- **VLM 协同监督**：0% VLM 的 SFT 使 2D pointing −44.4 pp；8% VLM token 完全消除遗忘（71.55%）并把 LIBERO-2000 从 73.20% 提到 83.85%。
- **多源 SFT 协同**：单域 RoboDojo SFT 4.57% → 加 CPT 38.72% → 7 套件 Co-SFT 60.67%（+21.95 pp）。46 任务 Co-SFT 从 Base 初始化 17.38% vs 从 CPT 初始化 41.77%（翻倍以上）。
- **CoT 格式**：冗长视觉描述（~70 tok/轮）反而拖累；紧凑运动学短 CoT（~22 tok/轮）最优；0-CoT 推理在 LIBERO-Pro/长程 RoboDojo 上甚至优于 Think。
- **RL 目标**：FDPO > Binary RL > Progress RL（同起点、同步数/算力预算）；去掉 SCAH 使 rollout 长度 28.0→55.2 轮（慢 2.16×）。
- **9B→27B scaling**：全 RoboDojo 12.27%→16.20%，VLM 73.0→76.85。
- **量化与闭环**：10,000 episodes LIBERO-2000 审计，megakernel 97.80%（较 cached BF16 仅 −0.90 pp，10.9× 加速）。

**局限性**
- 作者列出的后续方向：扩大基座规模、更多真实多 embodiment 语料与更广真机部署；把离散 setpoint tokenization 扩展到力/触觉反馈和全身移动操作（言下之意当前不支持）。
- 其他：训练语料以自有/公开遥操作数据为主，仿真评测集中在 LIBERO 系与 RoboDojo；真机结果为定性演示而非大样本统计；VLM 审计依赖 16 个基准。**推断**：完整训练需要数十 B token 与大规模 GPU 集群，社区难以从零复现。

**开源情况与仿真复现可行性**
- **开源：非常完整**。代码 `github.com/manyuan97/spar`；模型 HF 合集 `manyuan97/spar`（9B/27B）；预训练数据 RoboDesk（HF，16K BFD packing，CC-BY-NC-SA-4.0）；CPT / Co-SFT / FDPO RL（基于 verl）训练脚本；LIBERO/Plus/Pro/RoboDojo 评测脚本；实时推理引擎。
- **评分：中（仿真评测可复现，训练不可）**。权重与评测脚本公开，仿真数字可直接复跑；但自己训练需 ~500K 真实轨迹（未公开）+ 数十 B token 算力。
- **最可行的小规模复现方案**：① 下载 SPAR-9B 权重，跑 LIBERO/LIBERO-Pro 评测脚本验证 0-CoT vs Think 差异；② 复现 16-bmk VLM 审计中的子集（RoboRefIt、Where2Place 等 2D pointing）验证「action-only SFT 导致指向崩塌」；③ 用公开 LIBERO 数据 + 开源 Qwen3.5 小模型做 8% VLM 混合的 Co-SFT 小实验。

**PPT 要点（5 条）**
- 主张：开源 RUA 缺的是「全生命周期」——具身 CPT（~45B 联合 token）+ 多源 Co-SFT（278K 上下文）+ 多轮 RL（FDPO），而非只做 RL。
- 数据：~500K 真实轨迹 / 7 平台 / ~16B 机器人 token + 7 仿真套件 → 四阶段物理 setpoint tokenization 成 JSON ΔEEF 对话。
- 结果：SPAR-9B（Qwen3.5-9B）LIBERO-2000 99.55%（0-CoT）/ 99.15%（Think），LIBERO-Pro 80.25%，全 RoboDojo 12.27%（24/54，2.95× PEAR-27B）。
- 关键洞见：0-CoT 已超过 Think（推理内化进「System 1」权重）；8% VLM 协同监督消除 2D pointing 遗忘（+5.09 pp）。
- 工程：单张消费级 RTX 5090D 上 92.0 ms/步（12.26×），真机双臂自恢复/零样本新顺序演示；27B 版本 16.20% 全 RoboDojo。

---

## 6. SimEX: Simulation-Integrated Robotics AutoResearch (arXiv 2609.38982)

**研究问题与动机**
Coding agent 直接生成代码（Code as Policies）缺少对机器人和物理环境的理解，依赖人工原语；而在真机上反复试错（physical autoresearch/ENPIRE）成本高、有安全风险、需要自动复位与监控。核心想法：**把仿真当作 coding agent 与真机之间的「桥梁/实验室」**——用仿真预演，再用极少量真机试探校正。

**方法框架**
- **Toolbox**：`toolbox.py`（感知与控制原语）+ `skill.md`（使用知识、实测极限、已知失败模式）。Robot API 固定（RGBD 输入、IK/可达性查询、关节/EE 目标、夹爪指令），无高层技能。任务时把 toolbox + 任务描述交给 LLM 写可执行程序（code-as-policy）。
- **准备**：给定工作区图像，编码智能体在 mjlab 的 YAM 站模板 + 3D mesh 库中自主重建场景，初始化 toolbox。
- **Stage 1 仿真中的开放式能力发现**：循环「广泛探测（agent 自己生成任务、环境变化与成功谓词）→ 选一个系统性弱项作为子目标 → 在固定任务集上爬山式改 toolbox（能力库回放防遗忘）」，并维护多个独立 population（每个 20 个优化迭代）互不复制但可借鉴想法。
- **Stage 2 少试次真机适配**：每个迭代做 1 次真机 rollout → 在仿真里重放同一策略以对齐模拟器 → agent 提出多个假设并实现候选修复 → 在仿真中筛选（固定脚本重放 + 少量测试任务）→ agent 判断可信度并选用哪个修复进入下一次真机 rollout。共 5 次真机试次（每任务约 10 分钟机器人交互）。
- 一个真机 rollout → 一次仿真对齐 → 一批候选修复筛选，把稀缺真机反馈放大。

**实验设计**
- 三个任务族（各 7 个 held-out 评测任务）：Plate to Tote（长程物体搬运）、Towel Folding（可变形）、Barcode Scanning（长程+接触）。机器人：双臂 YAM + 1 顶视 + 2 腕部相机。
- 每任务每方法 25 个评测 trials（5 seeds × 5 rollouts，适配方法另有 5 次真机适配 trial）；编码/写策略模型默认 Fable 5.1。
- 受控 sim-to-sim：Barcode 与 Plate 用 MuJoCo 沙盒 → Isaac Sim 评测；Towel 用 FLASH 沙盒 → MJWarp Flex 评测（两个实现不同的物理引擎）。
- 真机：YAM，每族 1 个代表任务（4 盘、对折毛巾、扫 2 件）每方法 10 trials。
- 基线：Direct CaP、ENPIRE*、Zero-Shot Sim2Real（DrEureka 式）、ASPIRE*，以及两个 SimEX 变体（no discovery / direct repair）。
- 跨编码智能体：Fable 5.1、Opus 5、GPT-5.5、GPT-6 Astra。

**主要结果**
- Sim-to-sim 聚合（Fig. 3，7 任务均值，顺序为 Direct CaP / ENPIRE* / ZS Sim2Real / ASPIRE* / no discovery / direct repair / **SimEX**）：
  - Plate to tote：25 / 35 / 27 / 30 / 60 / 79 / **94**
  - Towel folding：17 / 34 / 36 / 38 / 47 / 39 / **67**
  - Barcode scanning：1 / 0 / 1 / 18 / 24 / 58 / **85**
- 真机（Table 1，10 trials/任务）：**SimEX 10/10（Plate）、8/10（Towel）、8/10（Barcode）= 26/30**；最强基线 ENPIRE* 仅 2/10、1/10、0/10（共 3/30）；ASPIRE* 2/0/0；ZS Sim2Real 0/2/0；Direct CaP 0/0/0。
- 在线适配（Fig. 4，Barcode 真机 rollout 序列）：SimEX 从近 0 起步，一次部署 rollout + 一次修复后大幅提升，sandbox 引导的增益是 direct repair 的两倍以上。
- 跨 agent（Fig. 6）：SimEX 分别为 85（Fable 5.1）、77（Opus 5）、67（GPT-5.5）、82（GPT-6 Astra），均领先最强外部基线 >50 pp；GPT-5.5→GPT-6 Astra 自身从 67→82。
- 与在线 agent 控制对比：SimEX 每任务约 30 s 单次模型调用即可执行；在线策略等待模型时间超过执行时间的 50 倍，均在预算内未完成。

**消融实验（Fig. 5）**
- 完整 SimEX 85% → 去 population 66%（−19）、去 capability bank 69%（−16）、去 repair alternatives 78%（−7）、去 hypothesis generation 72%（−13）。最大损失来自 Stage 1 的多样性/防遗忘机制。

**局限性（作者结论部分）**
- 仅评估单一机器人平台（YAM），需扩展到更多平台。
- Stage 2 真机试次之间仍由人工复位场景，尚未全自动。
- **推断**：强依赖前沿编码智能体（API 成本/能力敏感，GPT-5.5 与 GPT-6 Astra 差 15 pp）；只覆盖 3 个任务族；每任务 5 次真机试次预算。

**开源情况与仿真复现可行性**
- **开源：未见代码**。仅有项目页 `robo-simex.github.io`（论文与视频），未检索到代码仓库。
- **评分：中**。所需仿真器（MuJoCo/Isaac/FLASH/MJWarp）均开源，方法本身是「agent + harness」的提示/流程工程，可用任意编码 agent 重新实现；但需付费前沿模型与较长 agent 运行时间。
- **最可行的小规模复现方案**：在 MuJoCo 里取 1 个 pick-place 任务，用 Claude/GPT 编码 agent 实现简化版 SimEX：Stage 1 只做 probe + hill-climb（10 轮内），Stage 2 用第二个物理参数不同的 MuJoCo 场景充当「真机」做 3–5 次试次，比较 direct repair vs sandbox 筛选的成功率。

**PPT 要点（5 条）**
- 核心：仿真不是「高保真数字孪生」，而是 coding agent 的「大致正确的实验室」——转移的是知识、极限与策略，而非单个策略。
- 两阶段：Stage 1 开放式仿真 autoresearch（自生成任务+成功谓词、子目标爬山、能力库回放、population）；Stage 2 用 1 次真机 rollout → 仿真对齐 → 多假设候选修复筛选。
- 只给每任务 5 次真机试次（约 10 分钟交互）且零演示：真机 3 任务 26/30，最强基线 3/30。
- Sim-to-sim（MuJoCo→Isaac、FLASH→MJWarp）：Plate 94%、Towel 67%、Barcode 85%（mean over 7 tasks）。
- 结论跨 4 个编码 agent 稳定（85/77/67/82）；消融显示 population（−19）与能力库回放（−16）最关键。

---

## 7. Cléo: From Robot-Use To Robot-Dev Agents (arXiv 2612.07934，Technical Report)

**研究问题与动机**
机器人需要高频闭环控制，但现有 robot-use agent 靠慢速、审慎的 System 2 推理（每步停顿等待模型）→ 牺牲实时性。提出「robot-dev agent」范式：agent **不直接操作机器人**，而是构建环境、生成数据、训练策略，并在仿真/真机循环中迭代改进；部署时机器人跑一个快速策略，agent 退出控制回路。

**方法框架**
- **流程（四个阶段）**：① Agentic real2sim：从真实场景的**单次观测**由前沿编码智能体（GPT-6 Astra 或 Claude Opus 5.5）重建仿真；② 生成数据：老师（agent 写控制器或跑 RL）在仿真中利用**特权状态**（可读取精确位姿、可暂停、可并行多次）生成演示；③ 训练学生：后训练 π0.5 映射图像+状态→关节动作，或训练 Qwen3.6-35B-A3B 输出 NAT 风格动作 token；④ 真机部署：学生策略实时运行（π0.5 ~45 ms/次推理，RTX 5090；Qwen3.6 ~83 ms/action chunk）。
- **双循环自改进**：sim loop（学生失败处由老师在仿真接管 → DAgger 数据）与 real loop（真实 rollout 暴露仿真遗漏 → 修订仿真与 DAgger 数据 → 重训）。
- **决策模型**：微调 Qwen3.8-27B 异步运行（~140 ms/决策，另一张 5090），用语言选择下一个技能并发送给 System 1 策略。
- 规格：零任务专属人工演示。

**实验设计**
- 全为真机演示 + 仿真内成功率曲线，无传统仿真 benchmark 表格。机器人：真实平台（含双臂、以及六臂装置）。
- 任务族：① 抓取与抓放（多样未见物体、桌面清理、早餐托盘）；② 反应性技能（气垫球对打、乒乓球拍接球+颠球）；③ 精密操作（工具头在夹爪间交接、插销对位插入、手电筒电池/灯盖/拧亮）；④ 力控操作（拔笔帽、白板写 "BAIR"、盖笔帽、投笔入杯）；⑤ 六臂协同分拣叠杯。
- 评测方式：每版本仿真 70 trials、真机 60 trials（不同物体）；易/难物体各 30 trials（3 物体×10）。

**主要结果**
- 抓取（Fig. 6–7）：Astra 直接在仿真中操作成功率 **65.7%**，给特权状态后升至 **100%**；后训练 π0.5 从 V1→V6 在仿真与真机同步上升，sim-to-real gap 在最后几个 checkpoint 收窄；Qwen3.6-35B-A3B + NAT 到 V4 仿真达 **84.3%**，超过 Astra 的 65.7%。
- 推理时间（Fig. 6b）：每次成功抓取的总模型推理时间，VLA 约 **0.3 s**（25 ms/次调用），Astra 平均 **74 s**（约 200× 差距）。
- 其余任务（反应性、精密、力控、六臂协同）以真机 1× 实时视频证明可行（无成功率数字）。

**消融 / 对比结论**
- 本质对比：robot-use（每次动作等 agent 推理）vs robot-dev（训练后实时策略）；约 200× 推理时间差异 + 真机实时闭环。
- 内部对比：Astra 直接仿真控制 65.7% vs 特权状态 100% vs 学到的 VLA 84.3%+（到 V4）。
- 自改进循环有效：随 V1→V6 仿真与真机成功率均提升（Fig. 6–7）。

**局限性（§5 作者自述）**
- 复杂物体难仿真：绳子、纸张等变形难以准确建模，仿真可用的策略可能不迁移到真机。
- 复杂任务难以零样本解决：系鞋带、折盒子等即使仿真中也需要视频示例或人工指导。
- **推断**：技术报告性质，缺少标准化 benchmark 数字、方差/置信区间与基线对比；依赖前沿闭源模型（Astra/Opus 5.5）与真机硬件。

**开源情况与仿真复现可行性**
- **开源：未见代码/权重**。报告是网页静态版（cleo.blog），未提及代码仓库。
- **评分：低–中**。真机新奇任务无法直接仿真复现；但「agent 建仿真 → 老师生成数据 → 学生训练 → DAgger 循环」的流程可在开源仿真中用开源 VLA（π0.5 权重公开）和编码 agent 小规模重搭。
- **最可行的小规模复现方案**：在 MuJoCo/Isaac 中选 1 个 pick-place 任务，让编码 agent 写 privileged-state 脚本老师生成 200–500 条演示，训练一个小 vision policy（Diffusion/π0.5 微调），比较「无 DAgger vs 有 DAgger」的成功率与 sim2real 近似（sim-to-sim）。

**PPT 要点（5 条）**
- 范式转变：从 robot-use agents（agent 在控制回路里推理）到 **robot-dev agents**（agent 开发环境、数据、策略；执行时退出回路）。
- Cléo 流程：单观测 agentic real2sim → 特权状态老师生成演示 → 后训练 π0.5 / Qwen3.6+NAT → 真机实时部署；sim/real 双循环 + DAgger 自改进。
- 产品化速度：π0.5 约 45 ms/次、Qwen3.6 约 83 ms/chunk（RTX 5090），对比 Astra 直接控制每次成功抓取需 74 s（约 200×）。
- 证据：Astra 仿真直接抓取 65.7% → 特权状态 100% → 学到的策略 84.3%+（sim），真机随版本上升；覆盖反应/精密/力控/六臂协同。
- 边界：绳子/纸张等复杂物体难仿真，系鞋带/折盒类复杂任务仍需视频或人工指导。

---

## 8. GaP: A Graph-as-Policy Multi-Agent Self-Learning Harness For Variational Automation (VA) Tasks (arXiv 2607.05369, CoRL 2026)

**研究问题与动机**
通用 VLA 难以达到商业/工业可靠性；工业「变异性自动化（VA）」任务（物体几何与位姿有非平凡变化，如订单分拣、做爆米花、装货）需要可解释、可持续运行的策略。编码智能体有潜力把 model-based 技能（ROS/TAMP）与 model-free 策略（GraspGen 等）结合，但容易产生幻觉/违反约束 → 需要一个 harness 来「引导」生成并自学习。

**方法框架**
- **问题定义**：VA 任务 `T = ⟨L, E, R, O, X, B, J⟩`（语言、工作站环境、机器人、物体集含 3D 模型与关节机构、状态空间、位姿信念分布 B、多目标奖励 J=成功率+吞吐/周期）。假设环境、机器人、传感器、物体模型与位姿范围已知，内部分仿真直接由模型实例化（无需场景重建/系统辨识/域随机化）。
- **Graph-as-Policy**：用有向计算图 `G=(V,E)` 表示策略——节点是来自 **MORSL（Modular Open Robot Skill Library）**的原子技能节点（感知、规划、控制，含 ROS 服务与 GraspGen 等模型无关策略），边是数据流/控制流（条件分支、并行）。图生成后由边缘解释器执行，部署时无需 agent。
- **多智能体编码 harness**：任务分解 agent、子图作者 agent 等（Gemini-3.1-Flash-Lite，temperature 0.1）生成图，含静态类型/边校验。
- **内部仿真自学习**：`Build Scene` → 多候选图并行排练 → `Analyze Failure` → `Graph Update`（LLM 改感知/运动参数/图拓扑）→ 在 100 个新实例上验证，只接受提升成功率或吞吐的修改。优化目标 J 含成功率与周期时间。
- 仿真环境用 RoboSimStudio。

**实验设计**
- 8 个新 VA benchmark（4 仿真 + 4 真机），其中 6 个源自 LIBERO：
  - I-a/b Fulfill Grocery Orders（按指令找目标物放入篮子；LIBERO + X-Y 20×20 cm² 位置扰动、basket swap、permutation、mixed all；真机为 Franka + 腕相机 + 真实杂货）
  - II-a/b Pack Grocery Items（6 物体全部装筐，6 次抓取尝试，成功率=装入数/6）
  - III-a/b Make Popcorn（开灶、拿锅、放灶、等待、关灶；真机 Franka + 便携灶 + Jiffy-Pop）
  - IV Insert USB-C Cables（真机 UR5 + ZED Mini，7 口插座组，力/力矩反馈探测；5 种文本目标 + 位姿变化，共 130 次插入）
  - V Wash Crates（仿真，双 Franka 协同抓箱翻转，±15° yaw、±2.5 cm 位移）
- 基线：CaP-X（单 agent、无自学习）、π0.5、MolmoAct2（LIBERO 微调）、TipTop（TAMP，128 粒子、60 s 超时）；以及 π0.5/MolmoAct2 + GaP（GaP 先把腕相机移到目标上方再交给 VLA）。
- 指标：成功率、吞吐（cycles/hr）、周期时间、执行时间；Table 1 用 5,500 次仿真试验（每格 100 instances）。

**主要结果**
- 仿真 Table 1（Fulfill Grocery Orders，各列 = LIBERO-Pro object swap / X-Y 20×20 / basket swap / permutation / mixed all / Pack fixed / Pack varied）：
  - CaP-X：0.22 / 0.07 / 0.05 / 0.11 / 0.10 / 0.01 / 0.01
  - π0.5：0.24 / 0.78 / 0.15 / 0.20 / 0.20 / 0.17 / 0.18（原始 LIBERO 0.96）
  - MolmoAct2：0.43 / 0.90 / 0.26 / 0.10 / 0.20 / 0.18 / 0.18（原始 0.97）
  - TipTop：0.22 / 0.29 / 0.24 / 0.31 / 0.24 / 0.34 / 0.46
  - π0.5 w/GaP：0.60 / 0.79 / 0.32 / 0.50 / 0.39 / 0.67 / 0.66；MolmoAct2 w/GaP：0.62 / 0.84 / 0.58 / 0.39 / 0.66 / 0.59 / 0.59
  - **GaP：0.95 / 0.95 / 0.97 / 0.93 / 0.97 / 0.99 / 0.98**
- 真机 Table 2：Fulfill Grocery Orders **25/25** vs TipTop 8/25；Pack Grocery Items **28/30** vs 10/30；Make Popcorn **18/20** vs 0/20。单次 pick-and-place 平均完成时间：GaP 67 s vs TipTop 95 s。
- 自学习（Make Popcorn，Fig. 2）：初始图 33% → 自主迭代 10 轮后仿真 **94%**，真机 18/20（90%）；失败中 1 次 IK 误差、1 次运动学累积误差导致误抓。
- 吞吐优化（Table 3）：GaP 初始→自学习后：Fulfill Grocery 0.97→0.97（吞吐 49.7→**124.1** cycles/hr）；Pack 0.97→0.97（7.3→**16.2**）；Popcorn 0.33→**0.94**（30.5→**76.6**）。周期时间最多降低 57%。图生成 <30 次 Gemini 调用（约 $0.01、1 s）；自学习约 15 min/迭代，Popcorn 累计最多 150 min。
- USB-C 插入（Table 4）：130 trials 中 121 成功 = **0.93**；单口 5/5；升序 32/35（整任务 2/5）、降序 32/35（4/5）、奇数列 20/20（5/5）、偶数列 14/15（4/5）；位姿变化 −15°~15°、±5 cm 单次 4/5–5/5；每次插入约 30 s。
- Wash Crates（Table 5）：GaP 0.953（143/150）vs 人工手写图 0.987（148/150）；平均周期 179.13 s vs 176.47 s；3 小时持续吞吐 18.33 vs 19.33 successes/hr。

**消融实验（§5.4）**
- 不用图、让单个 LLM 直接生成原始 Python → 成功率 0（接口/语法错误）。
- 把多智能体合并成单个 LLM → 0（静态结构校验全败，悬空引用/节点冲突）。
- 图校验提升连通性（否则类型/边检查失败）。
- TipTop 换成 MORSL 技能后明显提升（Fulfill 0.24→0.53、Pack 0.34→0.60），但 GaP（0.97/0.97）再进一步。
- 自学习消融即 Fig. 2 的迭代过程（GraspGen → 混合 OBB 抓取 → 定位锅柄 → 调放置偏移）。

**局限性（§6 作者自述）**
- 执行可靠性尚未达到工业级，仍需额外自学习与参数调优。
- 执行时间远低于工业标准（500 units/hr，即 7 s/实例），需减少 VLM 推理请求与 IK 运动规划时间。
- 8 个 VA benchmark 多为准静态 pick-and-place，仅 Cable Insertion 需要力传感；扩展到其他任务仍需工作。

**开源情况与仿真复现可行性**
- **开源：较完整（beta）**。`github.com/graph-robots/graph-as-policy`（Beta 代码，含图构建示例、agent quickstart、benchmark harness、workflow schema）；技能库 `graph-robots/open-robot-skills`；自学习流水线 `graph-robots/agentic-self-learning`（2026-11 开源）。
- **评分：中–高**。LIBERO 系仿真任务（I-a、II-a、III-a）在开源 LIBERO/LIBERO-Pro 之上，所需 LLM（Gemini）API 与感知模型（SAM3 等）可获取。
- **最可行的小规模复现方案**：① 在 LIBERO/LIBERO-Pro 环境复现 Fulfill Grocery Orders 的 X-Y 20×20 位置扰动与 basket swap 两种设定，对比固定脚本/单 LLM 生成 vs 图结构策略的成功率；② 跑 Make Popcorn 仿真任务的 5–10 轮自学习，记录接受/拒绝的图更新类型。

**PPT 要点（5 条）**
- Graph-as-Policy：把机器人策略表示成可执行计算图（节点=技能库 MORSL 原子技能，边=数据/控制流），多智能体编码 harness 自动生成并静态校验。
- 仿真自学习：内部排练→失败分析→图更新，按「成功率 + 吞吐」双重目标筛选，部署时无需 agent（<30 次 LLM 调用、约 $0.01 生成一个图）。
- 位置扰动下极稳：LIBERO-Pro object swap 0.95、permutation 0.93、mixed all 0.97、Pack 0.99/0.98，而 π0.5/MolmoAct2 仅 0.1–0.4。
- 真机：Grocery 25/25、Pack 28/30、Popcorn 18/20、USB-C 插入 121/130（0.93）；Wash Crates 0.953 逼近人工手写图 0.987。
- 自学习：Popcorn 33%→94%，周期时间最多降 57%；但可靠性/节拍仍未到工业标准（目标 7 s/件）。

---

## 9. RoboSimStudio: An Interactive Toolkit for Rapid Real2Sim of Robot Manipulation Tasks (arXiv 2610.18835)

**研究问题与动机**
准确建模机器人与物体的交互物理（接触力学、耦合接触动力学、变形、刚度与摩擦）是 Real2Sim 的难点。现有框架（MuJoCo、IsaacLab、ManiSkill3、Genesis 等）虽支持多种物理，但求解器、接触模型、物理参数的选择与迭代精修需要大量手工；视觉逼真不等于物理准确。目标：让**人和编码智能体都能交互式地编辑并快速精修多物理仿真**。

**方法框架**
- **RoboSimStudio（RSS）**：基于 **Newton** 多物理仿真 + **Viser** 浏览器交互界面；把求解器（MuJoCo-Warp、VBD、XPBD）、接触模型、材料参数变成显式可编辑项；支持与外部引擎（SuperDex、Genesis）通过交换接触力/位姿做协同仿真；机器人接口覆盖 Franka、UR5e、单/双臂 YAM（FK/IK、pyroki、cuRobo 运动规划、关节/EE 控制）。
- **面向人的界面**：选择/拖拽物体、检查器显示带单位与范围的物理参数（刚度、阻尼等实时可调）、直接控制机械臂；**力反馈**：用低成本 Gello leader 臂驱动仿真机器人，接触力经电机回传，带速度相关死区防止把仿真延迟误当接触。
- **面向智能体的接口**：输入真实任务视频；把 rollout 组织成运动原语，把仿真状态转成**时空文本反馈**（目标误差、物体运动、接触事件、抓取/滑移、任务进展）+ 视觉观测，agent 据此归因并修改策略或仿真参数，循环直至仿真行为与视频一致。
- **人机协同**：人类可在同一仿真中观察 agent 改动、直接拖滑块调参并异步给反馈。

**实验设计**
- 人类视觉反馈 Real2Sim：构建 **18 个接触丰富操作仿真任务**（刚性接触、铰接、线缆、布料、软体，如 connector insertion、leaf pressing、strip polishing、tool hanging、drawer unlocking、cable routing、crate flipping、towel folding、film peeling、sponge wiping、heat-transfer printing 等，Fig. 5）。
- 人类力反馈：tool-hanging 遥操作演示（Gello 力反馈）。
- Agentic Real2Sim2Real pilot：**双臂海绵擦除**任务（一臂扶杆，另一臂用海绵擦掉标记条），输入为**手机视频**（无 CAD、无标定相机）；两个编码 agent（Claude Fable 5.1 in Claude Code、GPT-6 Astra in Codex）独立构建多物理仿真；用 RSS 改变海绵刚度、生成 30 个空间布局；用 GaP 在仿真反馈下改进图策略；真机部署；真实失败（杆支架在仿真中被固定）→ agent 把固定约束改成自由刚体并验证新仿真能复现倾倒。

**主要结果**
- 完成 18 个多物理接触仿真任务（定性展示，Fig. 5）。
- Agentic 构建：两个 agent 各自约 **1 小时**完成（其中一个 56 分钟内通过验证：14 min 机械臂与杆、42 min 首次擦拭、51 min 场景、56 min 验证通过）。
- 仿真耦合：Newton 内 MuJoCo-Warp（刚体/铰接）+ SuperDex（海绵变形）协同，可评估擦拭时接触力与压力分布。
- 策略改进（Fig. 7f）：GaP 从 0% 初始擦拭面积经 **14 轮迭代提升到 100%**（iter 9: 29%、iter 11: 71%、iter 14: 100%）；改进后的策略部署到真机完成擦拭。
- 真机失败驱动修订：固定支撑→自由刚体后，修订仿真能复现偏心擦拭下的杆位移/倾翻（定性）。

**消融 / 对比分析**
- Table 1 框架能力对比：RSS 在「耦合多物理求解器、物理参数调节、面向 coding agent 的结构化反馈、人机共享精修、视频驱动 agentic Real2Sim、力反馈 Real2Sim、失败驱动仿真修订」等维度为 ✓，对比 MuJoCo/IsaacLab/ManiSkill3/Genesis/Newton 多为 –/∼/Custom。
- 人机对比：force-feedback 遥操作让操作者直接感知接触模型与参数质量（补充纯视觉判断）。

**局限性（§5 作者自述）**
- 是一个发展中系统的 pilot 研究；agent 构建依赖 RSS 已有的材料模型、物理耦合与机器人资产，能力受支持的求解器限制。
- 与外部引擎协同仿真带来计算开销，可能限制仿真吞吐。
- sim-to-real 只在单个操作任务上评测；仿真与真机的吻合度主要靠定性观察。
- 未来需要跨任务的定量评测（仿真精度、接触力、物体轨迹、agent 构建时间、真机策略成功率）。

**开源情况与仿真复现可行性**
- **开源：是**。`github.com/robosimstudio/robosimstudio`（开源、含示例；基于开源 Newton + Viser，README 展示 20 个操作任务）；项目页 `robosimstudio.github.io`。
- **评分：高**。工具链全开源，不需闭源模型即可复现「人类视觉/力反馈 Real2Sim」与多数任务；agentic 部分需自备编码 agent API。
- **最可行的小规模复现方案**：① 用 RSS 在 GUI 中构建 1 个接触任务（如 connector insertion 或 towel folding），做刚度/摩擦参数扫描并观察行为；② 用 Claude Code/Codex + RSS 在 1 个简单任务（如圆柱-平面推/擦）上做 agentic Real2Sim，对比有无时空文本反馈的收敛速度；③ 复现「失败→修约束→再仿真」的单步流程。

**PPT 要点（5 条）**
- 定位：面向 Real2Sim 的交互式多物理仿真工具箱，把求解器/接触模型/物理参数变成显式可编辑项（Newton + Viser）。
- 人与 agent 共用同一仿真：浏览器里拖物体、拉滑块调刚度/阻尼；Gello 力反馈遥操作可「感受」接触并评估接触模型。
- 多物理耦合：MuJoCo-Warp + VBD + XYZ 外部引擎协同，覆盖刚体、铰接、线缆、布料、软体；构建 18 个接触丰富任务。
- Agentic Real2Sim2Real：从手机视频约 1 小时搭出双臂海绵擦拭多物理仿真（56 分钟验证通过）；GaP 14 轮把擦拭面积 0%→100% 并部署真机。
- 真机失败驱动修订：把杆支架从固定改为自由刚体后，仿真复现位移/倾翻；局限性是单任务定性验证、依赖支持的求解器、协同仿真开销大。

---

## 横向对比表

| 论文 | 核心贡献 | 关键实验 | 关键结果 | 仿真复现可行性 |
|---|---|---|---|---|
| **RoMA** (2611.41797) | VLM 编码智能体合成 5,000 个带自动 `check()` 的 SAPIEN 环境；RoMA-27B 用 2D grounding + 标定射线算术做端到端策略，零机器人数据 | LIBERO-Pro 3,000 rollouts（MuJoCo）；RoboLab-120 1,200 eps（Isaac Sim）；真机 PiPER+Pika 10 任务 30 trials | LIBERO-Pro 56.07%（Spatial 70.8）；RoboLab-120 39.3%（Complex 22.9）；真机 23/30=76.7%；环境 100→5,000 使 11.07→56.07% | **中**（评测与 100 环境/权重全开源；全训练需 160 GPU 且仅发布 100 环境） |
| **Real2Worlds2Real** (2611.31098) | 自改进 agentic Real2Sim2Real：数字孪生 + digital cousins + 物理校准 + 策略开发编排 + 技能蒸馏复用 | 真机 Dexmate+Sharpa：5 任务世界构建 + 4 任务策略开发（各 30 trials）；世界保真度；7 任务物理校准；LIBERO-Pro Long；scaling | 真机 93.3–100%；参数误差 4.2%/预测 2.6%；世界多样性 10→1,000 未见场景 17→71%；技能库 0→136 使 Long 52.9→82.2% | **低–中**（MIT 部分开源，任务级代码未放；依赖 Omniverse + Astra） |
| **RoboExpand** (2611.36418) | 单条真实演示 → 重建 + 布局泛化 + 多视角视频生成 的 Real2Sim2Real 数据引擎 | 9 任务规划（5 平台）；视频保真 1,424 视角 + 50 轨迹专家盲评；π0.5 真机 4 任务（每条件 10 trials） | 规划 93.8%；FID 6.415/FVD 65.961 全面领先；真机 72.5% vs 原始仿真 40.0% vs 真实 75.0%；视觉泛化 68% vs 39% | **中**（Apache-2.0 仓库含资产/演示；视频生成需 5B 模型与大规模数据） |
| **Dataset as Policy** (2612.14378) | 切 300h 遥操作数据成 211,647 个 contact snippet 构图，coding agent + 视触觉适配组合成新任务程序，无需策略训练，并当数据引擎 | 真机 Sharpa North（22-DoF 触觉手）3 未见瓶拧盖 + 闪灯抓放 + 8 阶段盐任务（各 10 trials）；π0.5 数据引擎 | DaP 80%（40/50）vs RAX 18% vs π0.5 0%；50 条自采执行微调 π0.5 后 9/10 | **低**（需 22-DoF 触觉手 + 真实数据；代码未开源，仅数据集公开） |
| **SPAR** (美团报告) | 原生 RUA 全生命周期：~500K 真实轨迹数据引擎 + 45B CPT + 278K Co-SFT + FDPO RL + 单卡实时推理 | LIBERO-2000、LIBERO-Plus/Pro、双臂 RoboDojo-2 与全量 54 任务、16-bmk VLM 审计（59,214 样本）、真机双臂/单臂 | 99.55%（0-CoT）/99.15%（Think）LIBERO；LIBERO-Pro 80.25%；全 RoboDojo 12.27%（24/54，2.95× PEAR）；92.0 ms/步（12.26×）；27B 16.20% | **中**（权重/代码/评测/部分数据全开源；训练需 500K 真实数据与大规模算力） |
| **SimEX** (2609.38982) | 把仿真当 coding agent 的「实验室」：Stage1 开放式仿真 autoresearch 建 toolbox，Stage2 少试次真机 + 仿真筛选修复 | sim-to-sim（MuJoCo→Isaac、FLASH→MJWarp）3 族 21 任务（25 trials/格）；真机 YAM 3 任务各 10 trials；4 个编码 agent；消融 | 真机 26/30 vs 最强基线 3/30；sim-to-sim Plate 94/Towel 67/Barcode 85；跨 agent 67–85% | **中**（仿真器开源但未见代码；依赖付费前沿 agent） |
| **Cléo** (2612.07934) | 提出 robot-dev agent 范式：agent 建仿真、用特权状态生成数据、训快速策略、双循环自改进，执行时退出回路 | 真机多任务演示（抓取/桌面清理、气垫球/乒乓、插销/手电筒、写 BAIR、六臂叠杯）；仿真/真机成功率曲线 | Astra 仿真直接 65.7% → 特权状态 100%；VLA 到 V4 84.3%；VLA 0.3 s vs Astra 74 s/次成功抓取（~200×） | **低–中**（无代码/数据；流程可小规模重搭） |
| **GaP** (2607.05369) | Graph-as-Policy：多智能体编码 harness 从 MORSL 技能库生成可执行计算图 + 内部仿真自学习（成功率+吞吐） | 8 个 VA benchmark（4 仿 4 真）：Grocery/Pack（5,500 仿 trials）、Popcorn、USB-C 130 trials、Wash Crates 150 trials + 3h 吞吐；消融 | 位置扰动 0.93–0.99 vs VLA 0.1–0.4；真机 25/25、28/30、18/20；USB-C 121/130；Wash 0.953 vs 人工 0.987；周期时间最多 −57% | **中–高**（Beta 代码 + 技能库 + 自学习流水线开源；LIBERO 系任务） |
| **RoboSimStudio** (2610.18835) | 交互式多物理 Real2Sim 工具箱（Newton + Viser），求解器/接触/参数显式可编辑，人与 agent 共享，含力反馈 | 18 个接触丰富任务；Gello 力反馈；双臂海绵擦拭 agentic Real2Sim2Real pilot（手机视频，两个 agent，GaP 14 轮，真机） | 约 1 小时（56 分钟验证）搭出多物理仿真；GaP 擦拭面积 0%→100%（14 轮）并真机成功；失败→改固定约束为自由刚体可复现 | **高**（全开源工具链；定性评测少） |

---

## 关键横向对比结论（供 PPT 收尾/讨论）

1. **「环境/数据 scaling」已被多条路线验证**：RoMA 用 100→5,000 环境把 zero-shot LIBERO-Pro 从 11.07% 推到 56.07%；Real2Worlds2Real 用 10→1,000 世界把未见场景从 17% 推到 71%；SPAR 用 ~500K 真实轨迹 + ~45B CPT token 把全 RoboDojo 拉开 PEAR-27B 2.95–3.89×。规模不是唯一变量：Real2Worlds2Real 显示世界多样性在固定数据预算下独立增益，SPAR 显示课程退火（+14.6 pp）与多源协同（+22.0 pp）比单纯堆 token 更关键。

2. **策略形态分三条路线，各有明确代价**：
   - **VLM 原生策略（SPAR、RoMA）**：不接 action head，保留通用推理且可用 RL（GRPO/FDPO）直接优化；代价是依赖大规模 CPT/SFT 与标定算术，RoMA 仍需 4.75 s/轮，SPAR 靠专门推理引擎压到 92 ms/步。
   - **训练出的快速策略（Real2Worlds2Real、RoboExpand、Cléo、SimEX 的产物）**：部署时实时、便宜，但泛化上限由训练数据/仿真器决定；RoboExpand 用真实数据 75% vs 合成 72.5% 已接近，但 Cléo/RoboExpand 都指出复杂变形物体仍是短板。
   - **程序/图组合（Dataset as Policy、GaP、SimEX 的 toolbox）**：无需训练、可解释、在未见物体/布局上强（DaP 80% vs VLA 0%；GaP 0.93–0.99 vs VLA 0.1–0.4），但依赖技能/片段库与昂贵的前沿 LLM 调用，节拍和工业可靠性尚未达标（GaP 自述距离 7 s/件还很远；DaP 推理时机器人空等）。

3. **可靠性 vs 速度是共同主线**：SPAR 的「0-CoT 反而优于 Think」、GaP 的「部署时无 agent」、Cléo 的「robot-dev 而不是 robot-use」、SimEX 的「一个真机 rollout 放大成一批仿真实验」，本质上都在把推理成本从**执行期**挪到**开发期**。

4. **「混合/协同监督」防止能力退化**：SPAR 证明 0% VLM 的纯机器人 SFT 会让 2D pointing 掉 44.4 pp，8% VLM 协同监督即可消除遗忘；RoMA 用配对评测证明后训练不损 MMMU/MATH-500。这对所有「拿 VLM 后训练做机器人」的工作都是可复用结论。

5. **仿真复现优先级（从易到难）**：
   - **高**：RoboSimStudio（开源工具链、单任务即可跑）→ **中高**：GaP（LIBERO 系仿真任务 + beta 代码）。
   - **中**：SimEX（开源仿真器 + 前沿 agent 自搭 harness）、RoboExpand（前半段规划/重建）、SPAR（权重+评测脚本可复现数字）、RoMA（评测可复现、训练不可）。
   - **低/低–中**：Real2Worlds2Real（缺任务级代码 + Omniverse）、Cléo（无代码、真机演示为主）、Dataset as Policy（硬件与数据集门槛）。

6. **两个值得在 PPT 中强调的「反直觉」发现**：
   - RoMA：通用能力没有因机器人后训练下降（7 个 benchmark CI 跨 0）；SPAR 进一步显示 CPT + VLM Co-SFT + RL 反而让 16-bmk 提升 5.09 pp。
   - SPAR / GaP：更长的推理（verbose CoT / 部署期 agent）不一定更好——0-CoT 在 LIBERO-Pro 和长程双臂任务上优于 Think；图结构程序的稳定性来自「静态校验 + 仿真筛选」而非让 LLM 一次写对。

---

*备注：`paper_analysis.json` 为同内容的机器可读版本（字段：id、title、venue/date、problem、method、experiments、results、ablations、limitations、open_source、sim_repro（rating/reason/min_plan）、ppt_bullets）。*
