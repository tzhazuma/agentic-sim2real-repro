# Sim-to-Real、Agentic 数据合成与仿真 Scaling 文献综述

> 整理日期：2026-12-15
> 范围：9 篇项目核心相关论文 + 24 篇 2025–2026 年相关代表工作，共 33 篇
> 配套数据：`papers.csv`（同目录，含 title / arxiv_id / year / institution / topic / method / open_source / url / relevance）

**核实方式**：所有 arXiv 编号、标题、首版日期均通过 arXiv API 按 id 逐条核实（含 2611.41797、2611.31098、2611.36418、2612.14378、2609.38982、2612.07934、2607.05369、2610.18835 共 8 个编号，全部命中且标题一致）；SPAR 无 arXiv 编号，核实为美团机器人研究院的 GitHub 仓库与技术报告。作者单位取自各论文 PDF 首页（`pdftotext` 抽取）或项目页；开源状态来自项目页 / 论文脚注中给出的 GitHub、HuggingFace 链接，并实际访问项目页确认链接存在，未确认者明确标注“未发现 / 未确认”。

---

## 0. 速览

- **33 篇构成**：核心 9 篇（RoMA、Real2Worlds2Real、RoboExpand、DaP、SPAR、SimEX、Cléo、GaP、RoboSimStudio）+ 相关代表工作 24 篇（A 类 8 篇、B 类 10 篇、C 类 6 篇，部分论文同时跨类）。
- **时间分布**：2025 年 9 篇，2026 年 24 篇 —— 该方向在 2026 年下半年（尤其 9–12 月）出现密集爆发，9 篇核心论文中有 8 篇发表于 2026 年 9–12 月（仅 GaP 为 2026 年 7 月）。
- **开源情况**：33 篇中 22 篇有公开代码/数据/权重（其中 SIM1 部分资产仍在 TODO），另有 1 篇仅开源数据集（DaP）、2 篇仅见项目页（人形灵巧操作 CoRL 2025、AURA）、1 篇状态未确认（Cléo）、7 篇未发现公开实现；**开源率约 2/3**。核心 9 篇中有 6 篇完全开源（RoMA、Real2Worlds2Real、RoboExpand、SPAR、GaP、RoboSimStudio），DaP 开源了数据集。
- **一句话趋势**：2025 年的主线是“**把仿真做真、把合成数据做大**”（Domain Randomization、系统辨识、Real2Sim2Real 基础设施、十亿帧级合成预训练）；2026 年的主线快速转向“**让 coding agent 自己造环境、造数据、训策略、改仿真**”（Agentic Real2Sim2Real / autoresearch / 自改进闭环），并第一次把“**环境数量**”作为可扩展的 Scaling 轴（RoMA：100 → 5,000 个环境）。

---

## 1. 项目核心 9 篇论文（已核实）

| # | 论文 | 编号 / 链接 | 年份 | 机构 | 一句话定位 | 开源 |
|---|------|-------------|------|------|-----------|------|
| 1 | **RoMA**: VLM as Universal Robot Policy via Environment Scaling | [2611.41797](https://arxiv.org/abs/2611.41797) · [项目页](https://vlm-as-policy.github.io/RoMA) | 2026-11 | NTU S-Lab | VLM coding agent 合成 5,000 个可执行仿真环境，环境 Scaling 直接抬升策略性能 | 是（[RoMA](https://github.com/vlm-as-policy/RoMA)） |
| 2 | **Real2Worlds2Real**: Scaling Self-Improving Agentic Real2Sim2Real | [2611.31098](https://arxiv.org/abs/2611.31098) | 2026-11 | UIUC / CMU / UC Berkeley / NVIDIA | 自改进 agent 编排“数字孪生→数字表亲→数据生成→策略学习→skill 蒸馏” | 是（[real2worlds2real](https://github.com/real2worlds2real/real2worlds2real)） |
| 3 | **RoboExpand**: Real2Sim2Real Data Engine with Agentic Reconstruction and Multi-View Video Generation | [2611.36418](https://arxiv.org/abs/2611.36418) · [项目页](https://roboexpand.github.io/) | 2026-11 | 人大 / 港大 / 北京人形机器人创新中心 / 北航 / 中国矿大(北京) | 单条真实示教 → 重建精炼 + 轨迹泛化 + 多视角视觉迁移 | 是（[RoboExpand](https://github.com/RoboExpand/RoboExpand)） |
| 4 | **Dataset as Policy (DaP)**: Generalizing Dexterity through Agentic Composition | [2612.14378](https://arxiv.org/abs/2612.14378) · [项目页](https://jingliangli.com/DaP/) | 2026-12 | Sharpa Robotics / NTU | coding agent 从 300h 触觉手数据切 contact snippets 并组合成新任务程序 | 部分（HF 数据集 SharpaDex-v1.0） |
| 5 | **SPAR**: Scaling Native Robot Control in Foundation Models | [GitHub](https://github.com/manyuan97/spar) · [项目页](https://manyuan97.github.io/spar/) | 2026-12 | 美团机器人研究院 | Qwen3.5-9B 原生文本/JSON 控机器人；CPT→Co-SFT→在线 RL→单卡部署全栈 | 是（代码 + HF 权重/数据） |
| 6 | **SimEX**: Simulation-Integrated Robotics AutoResearch | [2609.38982](https://arxiv.org/abs/2609.38982) · [项目页](https://robo-simex.github.io/) | 2026-09 | Amazon FAR / UT Austin / CMU | 仿真内 probe-and-optimize + 少量真机试验同时修正 toolbox 与 simulator | 未发现 |
| 7 | **Cléo**: From Robot-Use To Robot-Dev Agents | [2612.07934](https://arxiv.org/abs/2612.07934) | 2026-12 | UC Berkeley / CMU / Magenta Labs | robot-dev agent 端到端建环境、造数据、训策略并自主迭代，零任务示教 | 未确认 |
| 8 | **GaP**: A Graph-as-Policy Multi-Agent Self-Learning Harness | [2607.05369](https://arxiv.org/abs/2607.05369) · [项目页](https://graph-robots.github.io/gap) | 2026-07 (CoRL 2026 Spotlight) | Bosch / NVIDIA / UC Berkeley | 多 agent harness 生成计算图 + 内部仿真并行排练迭代 | 是（[gap](https://github.com/graph-robots/gap)） |
| 9 | **RoboSimStudio**: Interactive Toolkit for Human and Agent Rapid Real2Sim | [2610.18835](https://arxiv.org/abs/2610.18835) · [项目页](https://robosimstudio.github.io) | 2026-10 | NVIDIA / UC Berkeley | 基于 Newton 的 Real2Sim 工具包，物理参数显式可编辑，供人与 agent 调参 | 是（[robosimstudio](https://github.com/robosimstudio/robosimstudio)） |

**核心 9 篇的读法**：可以按“**环境/世界从哪来**（RoMA、RoboSimStudio、RoboExpand、Real2Worlds2Real）→ **数据和技能怎么来**（DaP、SPAR、RoboExpand）→ **谁来驱动整个闭环**（SimEX、Cléo、GaP、Real2Worlds2Real）”这条链来组织 PPT。其中 RoboSimStudio（物理可调工具）与 GaP（多 agent 编排 + 内部仿真）同出一支（UC Berkeley / NVIDIA / Bosch），是“agent 自学习 harness”这条线的一体两面。

---

## 2. 分类框架

```
                    ┌───────────────────────────────────────────────┐
   A. Sim-to-Real   │ 物理/外观对齐：Real2Sim2Real、域随机化、系统辨识  │
   (把仿真做真)      │ 代表：DISCOVERSE、EmbodieDreamer、SPI-Active、    │
                    │       RoboTwin 2.0、SIM1、Grounding VLA          │
                    └───────────────┬───────────────────────────────┘
                                    │ 交叉：用 agent 做 Real2Sim / 改物理
                                    ▼
      ┌──────────────────────────────────────────────────────────────────┐
      │  B. Agentic 数据合成（谁来造环境/数据/策略）                         │
      │  · Agentic Real2Sim2Real 闭环：Real2Worlds2Real、RoboExpand、     │
      │    Real2Gym、SimEX、Cléo、GaP、Agentic Real2Sim                   │
      │  · 代码生成环境平台：SimWorld Studio、Gym-Anything、EmbodiedGen V2│
      │  · 任务/数据扩展与自改进：EmbodiedSmith、AgenticTask、Agent-World  │
      │  · 自动课程/反馈设计：AURA、Controlled Study                      │
      │  · 组合式数据→程序：DaP、OWMM-Agent                               │
      └───────────────┬──────────────────────────────────────────────────┘
                      │ 交叉：环境数量/任务数量本身成为 Scaling 轴
                      ▼
   C. 仿真 Scaling   ┌───────────────────────────────────────────────┐
   (把量做大)        │ 环境数量：RoMA（100→5000）、Gym-Anything        │
                     │ 数据规模：InternData-A1、GraspVLA、SIM1         │
                     │ 模型/评测：SPAR、RoboDojo、AutoRSR              │
                     └───────────────────────────────────────────────┘
```

三条主线的**交叉关系**是本次调研最值得在 PPT 中强调的结构：

1. **A × B（Agentic Sim-to-Real）**：2025 年前的 Real2Sim2Real 主要靠人工/专用管线；2026 年出现了一批把“重建、物理参数调整、验证与修复”全部交给 coding agent / VLM agent 的工作（Agentic Real2Sim、Real2Gym、RoboExpand、Real2Worlds2Real、RoboSimStudio、RoboSimReady 等）。核心 9 篇中的 6 篇都落在这个交叉点上。
2. **B × C（环境合成即 Scaling）**：RoMA 把“合成环境数量”做成可调的 Scaling 变量；Gym-Anything、EmbodiedSmith、AgenticTask、SimWorld Studio 则把“环境/任务生成吞吐”本身当作研究对象。
3. **A × C（合成数据 Scaling）**：InternData-A1、GraspVLA、SIM1 用实验回答“纯合成数据能否顶替真机数据、合成/真实的等效倍率是多少”。

---

## 3. 分主题代表工作

### 3.1 A 类：Sim-to-Real / Real2Sim2Real / 域随机化 / 系统辨识（8 篇）

| 论文 | 链接 | 年份 / 机构 | 核心思想 | 与核心论文关系 | 开源 | 仿真复现 |
|------|------|------------|---------|--------------|------|---------|
| **DISCOVERSE** | [2507.21981](https://arxiv.org/abs/2507.21981)（IROS 2025） | 2025 / 清华、浙大、华科、港科广、西交、同济、DISCOVER Robotics 等 | 首个开源 3DGS 仿真框架：GS 重建外观+几何、MuJoCo 物理、多传感器并行 | 为 RoboExpand/Real2Worlds2Real/RoboSimStudio 提供开源高保真仿真底座 | 是（[TATP-233/DISCOVERSE](https://github.com/TATP-233/DISCOVERSE)） | 高 |
| **Agentic Real2Sim** | [2607.19190](https://arxiv.org/abs/2607.19190) | 2026 / UBC、JHU、Erlangen-Nürnberg、Columbia、UCLA、NUS、Cambridge、Style3D | VLM agent 把真实交互记录转为可仿真 episodic twin 并接下游微调/评估；覆盖刚体、可变形体、人形 | 与 Real2Worlds2Real 的“世界构建”阶段直接同类；可作基线/工具候选 | 是（[agentic_real2sim](https://github.com/agentic-real2sim/agentic_real2sim)） | 中高 |
| **Real2Gym** | [2609.37089](https://arxiv.org/abs/2609.37089) | 2026 / 上海 AI Lab、上交、浙大、中科大、港中文、复旦、港大 | 视频→可编辑场景+动作可行性验证+任务变体；agent 生成阶段代码并把成败蒸馏为可复用程序与恢复策略 | 与 RoboExpand/Real2Worlds2Real 同属 agentic Real2Sim2Real 且开源 | 是（[Real2Gym](https://github.com/real2gym/Real2Gym)、[R2G_Agent](https://github.com/real2gym/R2G_Agent)） | 中高 |
| **EmbodieDreamer** | [2507.05198](https://arxiv.org/abs/2507.05198) | 2025 / GigaAI、中科院自动化所、北大 | PhysAligner 可微物理校准控制增益/摩擦；VisAligner 视频扩散把低保真渲染转为照片级视频 | “物理对齐 + 视觉对齐”双通道；与 RoboExpand 多视角视觉迁移近亲 | 是（[EmbodieDreamer](https://github.com/GigaAI-research/EmbodieDreamer)） | 高 |
| **Sim-to-Real RL for Vision-Based Dexterous Humanoid Manipulation** | [2502.20396](https://arxiv.org/abs/2502.20396)（CoRL 2025） | 2025 / UC Berkeley、NVIDIA、UT Austin | 自动 real-to-sim tuning + 接触/物体目标奖励 + 分治策略蒸馏 + 混合物体表示 | 自动 real-to-sim 调参与 SimEX/RoboSimStudio 的“仿真校正”同源 | 项目页（代码未确认） | 中 |
| **SPI-Active** | [2505.14266](https://arxiv.org/abs/2505.14266) | 2025 / CMU、Google DeepMind | 大规模并行采样辨识物理参数 + 主动探索最大化 Fisher 信息 | 系统辨识（SysID）路线代表，与 DR 形成方法论对照，可为 Real2Sim 参数估计提供工具 | 是（[LeCAR-Lab/SPI-Active](https://github.com/LeCAR-Lab/SPI-Active)） | 高 |
| **How Should a Sim-to-Real Transfer Budget Be Spent?** | [2606.22062](https://arxiv.org/abs/2606.22062) | 2026 / Purdue | 受控 sim-to-sim 中比较 SysID 与 DR 的预算分配：少量辨识 rollout 即关闭大部分差距；宽随机化不能替代测量 | 为“域随机化 vs 系统辨识”争论提供最新定量证据 | 未发现 | 高（纯仿真） |
| **Grounding Sim-to-Real Generalization (VLA 实证)** | [2603.22876](https://arxiv.org/abs/2603.22876) | 2026 / 港中大（深圳）、Shenzhen Loop Area Institute | 实证比较多级 DR、照片级渲染、物理建模、RL 更新对 VLA sim-to-real 的影响 | 为 RoMA/SPAR 的 VLA 路线提供 sim-to-real 实证对照与评估协议 | 未发现 | 中 |

**A 类小结**：方法从“调参式对齐”（DR + SysID）走向“结构化对齐”（可微物理、3DGS、视频生成），再走向“agent 驱动的对齐”（Agentic Real2Sim、RoboSimStudio）。一个反复出现的结论是：**测量/校准比盲目加宽随机化更有效**（2606.22062、SPI-Active、RoboSimStudio 的物理参数可编辑设计都指向这一点）。

### 3.2 B 类：Agentic 数据合成 / 代码生成环境 / 自动课程 / 自改进 Agent（10 篇）

| 论文 | 链接 | 年份 / 机构 | 核心思想 | 与核心论文关系 | 开源 | 仿真复现 |
|------|------|------------|---------|--------------|------|---------|
| **Gym-Anything for Robotics** | [2610.40565](https://arxiv.org/abs/2610.40565) | 2026 / CMU | coding agent 创建仿真；“仿真创建是 coding agent 任务”；按经济价值选题 + 对抗式 creation-audit；RoboWorld 25 仿真 / 175 训练 RL 环境 | 与 RoMA 环境池直接同类；提供质量审计与 benchmark | 是（[gym-anything/robotics](https://github.com/gym-anything/robotics)） | 高 |
| **SimWorld Studio** | [2605.09423](https://arxiv.org/abs/2605.09423) | 2026 / UCSD、NYU | UE5 开源平台；SimCoder 写引擎级代码造 3D 世界，靠编译/物理/VLM 反馈自进化并扩充工具库；导出 Gym 接口 | 与 GaP/Cléo/SimEX 的“agent 造环境 + 自进化”同构，平台级实现 | 是（[SimWorld-Studio](https://github.com/SimWorld-AI/SimWorld-Studio)） | 中高 |
| **EmbodiedSmith** | [2610.07969](https://arxiv.org/abs/2610.07969) | 2026 / 港科广、小米机器人、东南、清华、浙大、西湖、北大、智源等 | 递归自我改进飞轮：统一 asset/scene/task 生成，场景预判任务、任务反向引导场景编辑；支持移动操作/人形/灵巧手/可变形体/流体 | 与 Real2Worlds2Real 的 self-improving 闭环互相呼应 | 未发现 | 中 |
| **AgenticTask** | [2611.26046](https://arxiv.org/abs/2611.26046) | 2026 / Style3D Research、湖北大学、浙工大、复旦 | agent 扩展任务集合：交互需求↔物体/部件绑定↔场景/机器人配置↔完成标准；生成 agent 造变体、执行 agent 验完成；RoboCasa 上 20,323 次尝试→16,450 任务实例（166.97 个/小时，62.26% 过物理检查） | 给出“任务数量 Scaling”的吞吐与质检口径 | 未发现 | 中（RoboCasa） |
| **Agent-World** | [2604.18292](https://arxiv.org/abs/2604.18292) | 2026 / 人大、ByteDance Seed | 通用 agent 环境合成竞技场：自主探索数据库/工具生态合成可验证任务 + 多环境 RL 与动态任务合成共进化 | “环境+任务合成→训练→能力缺口→再合成”飞轮，可迁移到机器人仿真 Scaling | 是（[RUC-NLPIR/Agent-World](https://github.com/RUC-NLPIR/Agent-World)） | 中高（偏通用工具 agent） |
| **EmbodiedGen V2** | [2607.07459](https://arxiv.org/abs/2607.07459) | 2026 / Horizon Robotics、WuwenAI | 生成式 3D 世界引擎：统一 sim-ready 表示连接资产/affordance/任务世界/多房间场景/stateful Vibe Coding；83.3% 任务世界可直接仿真；在线 RL 9.7%→79.8% 并迁移真机 | 为环境池提供可复用资产与环境生成管线 | 是（[HorizonRobotics/EmbodiedGen](https://github.com/HorizonRobotics/EmbodiedGen)） | 高 |
| **RoboSimReady** | [2612.00957](https://arxiv.org/abs/2612.00957) | 2026 / UIUC | Simulation-Ready Real2Sim 基准：Scene/Object/Demonstration 三赛道、两种引擎；可复用测试协议把“可仿真”变成可执行要求（物理检查 + articulation/grasp/replay） | 检验 RoMA/RoboExpand 式环境合成质量的上游基准 | 是（[RoboSimReady/code](https://github.com/RoboSimReady/code)、HF datasets） | 高 |
| **AURA** | [2506.02507](https://arxiv.org/abs/2506.02507) | 2025 / UCLA、UC Berkeley | LLM 作多阶段课程 RL 自主设计者：提示→YAML（奖励/DR/训练配置），执行前静态校验，检索增强反馈回环迭代 | 自动课程代表；把奖励/DR 配置作为 agent 可检索可迭代对象 | 项目页（代码未确认） | 中高 |
| **A Controlled Study ... in Agentic Robotics** | [2611.09030](https://arxiv.org/abs/2611.09030) | 2026 / Bosch、NVIDIA、UC Berkeley | 9 任务、631 配置、28K rollout 的受控研究；瓶颈常非信息不足，而是把信息解释为正确策略更新；依赖失败归因、空间几何推理、选择性重构代码 | 为 GaP/SimEX/Cléo 的自学习闭环提供机理级证据，适合回答“为什么需要 skill/feedback/课程设计” | 未发现 | 高（纯仿真） |
| **OWMM-Agent** | [2506.04217](https://arxiv.org/abs/2506.04217) | 2025 / 上海 AI Lab、NUS、港大、上交、清华 | 多模态 agent（多视角帧+状态+function calling）+ agentic 数据合成做指令微调，得到移动操作专用 OWMM-VLM | Agentic 数据合成在开放世界移动操作的早期代表；与 DaP 的组合式程序合成互补 | 是（[OWMM-Agent](https://github.com/HHYHRHY/OWMM-Agent)） | 中高 |

**B 类小结**：这一类的共同骨架已经非常清晰，可概括为 **“生成 → 验证 → 修复 → 蒸馏为可复用资产”** 四步：
- *生成*：coding agent / VLM agent 写出环境代码、任务代码、物理参数或策略程序；
- *验证*：物理检查、编译检查、VLM 批评、rollout 成败（RoboSimReady、Gym-Anything 的 audit loop、SimWorld Studio 的 verifier）；
- *修复*：把失败反馈回灌给 agent（SimEX 的 simulator 校正、Agentic Real2Sim、Real2Gym 的恢复策略）；
- *蒸馏*：把验证过的流程沉淀为 skill/工具/课程/程序库（Real2Worlds2Real 的 reusable skills、GaP 的 MORSL、SimWorld Studio 的 skill library、AURA 的向量库）。
控制实验（2611.09030）提醒：**信息够不够不是关键，能不能把反馈解释成正确的策略更新才是关键**。

### 3.3 C 类：仿真 Scaling / 环境数量 Scaling / 合成数据 Scaling / 机器人基础模型预训练（6 篇）

| 论文 | 链接 | 年份 / 机构 | 核心思想 | 与核心论文关系 | 开源 | 仿真复现 |
|------|------|------------|---------|--------------|------|---------|
| **InternData-A1** | [2511.16651](https://arxiv.org/abs/2511.16651) | 2025 / 上海 AI Lab、北大 | 首次证明纯合成数据预训练 VLA 可匹配最强 π-dataset：630k+ 轨迹、7,433 小时、4 本体、18 技能、70 任务、227 场景；π0 同架构在 49 仿真+5 真实+4 灵巧任务上匹配官方 π0 并零样本 sim-to-real | “合成数据可替代真机数据”的关键证据，是 RoMA/SPAR 结论的先声 | 是（HF 数据集 InternRobotics/InternData-A1；管线 [InternDataEngine](https://github.com/InternRobotics/InternDataEngine)） | 中（数据可下，全量预训练成本高） |
| **GraspVLA** | [2505.03233](https://arxiv.org/abs/2505.03233)（CoRL 2025） | 2025 / Galbot、北大、港大、智源 | 十亿帧合成抓取数据 SynGrasp-1B（10M 轨迹≈10 亿帧，10,680 物体/240 类，光追渲染+大规模 DR）预训练 VLA；自回归感知 + flow-matching 动作统一为 CoT；零样本 sim-to-real | 十亿帧级合成数据 Scaling 的早期里程碑 | 是（[PKU-EPIC/GraspVLA](https://github.com/PKU-EPIC/GraspVLA)，CC BY-NC） | 中 |
| **RoboTwin 2.0** | [2506.18088](https://arxiv.org/abs/2506.18088) | 2025 / 上交、港大 MMLab、上海 AI Lab 等 | 可扩展双臂数据生成器+基准：731 实例/147 类物体库；MLLM + simulation-in-the-loop 自动生成任务代码；五轴结构化 DR（杂波/光照/背景/桌面高度/语言）；50 任务、5 机器人 | 大规模 DR 数据生成器代表，常被 InternData-A1/RoMA 等用作数据来源与评测 | 是（[RoboTwin](https://github.com/robotwin-Platform/RoboTwin)、HF 数据集） | 高 |
| **SIM1** | [2604.08544](https://arxiv.org/abs/2604.08544)（ECCV 2026） | 2026 / 上海 AI Lab、复旦、上交、北大 | 可变形物体 physics-aligned real-to-sim-to-real 数据引擎：metric 一致数字孪生 + 弹性动力学校准 + 扩散轨迹生成与过滤；给出合成数据 Scaling 曲线（域内 1:15 等效比≈15 条合成抵 1 条真实；纹理偏移下约 5:1；空间/纹理/光照偏移下仿真训练策略比真实数据基线高 50%/13%/47%） | C 主题中最好的“等效倍率/Scaling 曲线”量化证据 | 是（[InternRobotics/SIM1](https://github.com/InternRobotics/SIM1)，部分资产 TODO） | 中高 |
| **RoboDojo** | [2607.04434](https://arxiv.org/abs/2607.04434) | 2026 / MMLab@HKU、UC Berkeley、清华、北大、Stanford、MIT、CMU 等 | 统一 sim-and-real 基准：42 仿真 + 18 真实任务；仿真侧评泛化/记忆/精度/长程/开放词汇五维；Isaac Sim 异构并行、RoboDojo-RealEval、XPolicyLab、leaderboard | SPAR 采用其作为双机械臂评测基准；代表“仿真规模化评测”基础设施 | 是（[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)） | 高 |
| **AutoRSR** | [2610.20336](https://arxiv.org/abs/2610.20336) | 2026 / 人大 | 高度自动化 real-to-sim-to-real：多视角观测+机器人状态+开放词汇语义查询→重建工作区、抽取物体资产、metric 尺度自动注册到基座坐标系；少量参考运动经插值+DR 扩展 | 与 RoboExpand/Real2Worlds2Real 的重建+扩增管线直接同类，强调自动化程度与剩余人工量 | 未发现 | 中 |

**C 类小结（可直接放进 PPT 的量化证据）**：
- **环境数量 Scaling**：RoMA 把环境池从 100 扩到 5,000，LIBERO-Pro 成功率从 **11.07% → 56.07%**，Spatial 达 70.8%，超过直接在 LIBERO 上 RL 训练的策略（来自 RoMA 摘要）。
- **合成数据体量**：GraspVLA 的 SynGrasp-1B 达到 **10 亿帧 / 1 万+ 物体 / 240 类**；InternData-A1 达到 **63 万+ 轨迹 / 7,433 小时 / 227 场景**，且纯合成预训练匹配最强真机数据集。
- **合成/真实等效倍率**：SIM1 报告域内 **1:15 等效比**（约 15 条合成 ≈ 1 条真实），纹理偏移下约 **5:1**；在空间/纹理/光照偏移下，仿真训练策略比真实数据训练的基线高 **50%/13%/47%**，并达到 **90% 零样本成功率**。
- **Sim-to-Real 数据引擎收益**：RoboExpand 中合成数据训练策略平均 **72.5%** vs 原始仿真渲染 **40.0%** vs 真实示教 **75.0%**；RoboExpand 附加实验在五种视觉条件下合成数据 **68.0%** vs 真实默认场景 **39.0%**。
- **任务生成吞吐**：AgenticTask 在 RoboCasa 上 **166.97 个任务实例/小时**，构造尝试 **62.26%** 通过物理检查。

---

## 4. 研究脉络

### 4.1 三个阶段

**阶段一（2025 上半年）：把仿真做真 —— DR、SysID、Real2Sim2Real 基础设施**
- Sim-to-Real 的主流仍是 Domain Randomization（RoboTwin 2.0 的五轴 DR）与系统辨识（SPI-Active 的主动探索辨识）。
- Real2Sim2Real 的基础设施化：3DGS 重建（DISCOVERSE）、可微物理 + 视频扩散（EmbodieDreamer）、自动 real-to-sim tuning（人形灵巧操作 CoRL 2025）。
- 工程共识形成：**“仿真不够真”要靠物理参数校准与视觉迁移分别解决**，而不是单一靠随机化。

**阶段二（2025 下半年–2026 上半年）：把量做大 —— 合成数据 Scaling 与生成式环境**
- 纯合成预训练第一次“追平真机数据”（GraspVLA 十亿帧、InternData-A1 63 万轨迹/7,433 小时）。
- 数据引擎开始自动化：MLLM + simulation-in-the-loop 自动生成任务代码（RoboTwin 2.0），可变形物体的物理对齐仿真器（SIM1，ECCV 2026）。
- 生成式 3D 世界与引擎级环境生成出现（EmbodiedGen V2、SimWorld Studio），但“环境质量与可执行性”开始成为独立问题（RoboSimReady）。
- LLM 进入训练配置本身：AURA 用 LLM 设计课程、奖励与 DR。

**阶段三（2026 下半年）：把闭环交给 agent —— Agentic Real2Sim2Real 与自改进**
- coding agent 从“写策略代码”扩展到“建环境→造数据→训策略→改仿真”的全栈（Cléo、RoboExpand、Real2Worlds2Real）。
- “仿真”的角色发生变化：不再只是训练数据源，而是 **agent 可以反复试验、犯错、修正的实验室**（SimEX 的 autoresearch；Real2Worlds2Real 的 self-improving harness）。
- 多 agent 编排与可复用技能库成为工程范式（GaP 的 MORSL + 计算图；Real2Worlds2Real 的 reusable skills；SimWorld Studio 的 self-evolving tool library）。
- 环境/任务数量本身被当作 Scaling 轴并开始被度量（RoMA 5,000 环境、Gym-Anything 的 RoboWorld、AgenticTask 的吞吐指标、EmbodiedSmith 的 RSI 飞轮）。

### 4.2 三条值得在 PPT 中展开的“张力”

1. **Domain Randomization vs System Identification / 物理校准**：2025 年前 DR 是默认答案；2606.22062 与 SPI-Active 一类工作表明“少量测量 + 参数辨识”往往比“更宽的随机化带”更有效；RoboSimStudio 进一步把物理参数做成 agent 可编辑的对象，让“辨识”变成闭环中的一步。
2. **“仿真够不够真” vs “仿真能否当实验室”**：SimEX 明确提出仿真不必精确复刻真实世界，只要是一个“大致正确的实验室”，让 coding agent 在其中发展出可迁移的知识与流程即可；这与 InternData-A1/SIM1 追求的“高保真数字孪生”是两种不同的哲学，但都指向 sim-to-real 成功。
3. **数据/环境“多” vs “可验证”**：RoMA 的每个合成环境自带自动验证的成功检查；Gym-Anything 有 adversarial creation-audit；RoboSimReady 把 simulation readiness 变成可执行测试；2611.09030 则指出瓶颈在于把反馈解释成正确的策略更新。**Scaling 的前提是每一步都可验证，否则只是噪声放大**。

### 4.3 开源生态（可直接作为团队选型清单）

| 类型 | 可直接复用的开源项目 |
|------|------------------|
| 仿真底座 | DISCOVERSE（3DGS+MuJoCo）、RoboSimStudio（Newton）、SimWorld Studio（UE5）、RoboTwin 2.0（SAPIEN 双臂） |
| 环境/资产生成 | EmbodiedGen V2（Horizon Robotics）、Gym-Anything（RoboWorld）、Agentic Real2Sim、Real2Gym |
| 数据生成/合成 | InternData-A1 + InternDataEngine、SIM1、GraspVLA/SynGrasp-1B、RoboExpand |
| Agent harness / 自学习 | GaP（graph-robots/gap）、Real2Worlds2Real、Cléo（未确认代码）、SimEX（未发现代码） |
| 基础模型与训练栈 | SPAR（Qwen3.5-9B 全栈：数据引擎/CPT/Co-SFT/RL/单卡部署）、RoMA（代码+HF） |
| 评测基准 | RoboDojo（42 仿真 + 18 真实）、RoboSimReady、LIBERO / LIBERO-Pro / LIBERO-Plus |

---

## 5. 对本项目的启示

1. **把“环境数量”做成第一等 Citizen 的 Scaling 轴，并配可验证的成功条件。** RoMA 的核心不是“更多任务”，而是“每个合成环境都带自动验证的成功检查”。项目若要做仿真 Scaling，应同时报告三件事：环境数量、每个环境的验证通过率、以及环境数量→策略性能的曲线（RoMA 100→5,000 的 11.07%→56.07% 是最直接的模板）。
2. **Agentic 闭环的最小可行骨架 = 生成 + 验证 + 修复 + 蒸馏。** 可对照 Real2Worlds2Real / GaP / SimEX / SimWorld Studio 的组件拆分，优先复刻“验证与修复”环节（RoboSimReady 的可执行测试协议、Gym-Anything 的 creation-audit），因为 2611.09030 的受控实验显示：信息和反馈本身不是瓶颈，能否把反馈转成正确的策略/环境更新才是。
3. **复用开源底座，降低从零造轮子的风险。** 仿真底座（DISCOVERSE / RoboSimStudio / RoboTwin 2.0）、资产与环境生成（EmbodiedGen V2）、数据引擎（RoboExpand / Real2Gym / SIM1）、训练与评测（SPAR / RoboDojo）均有公开实现；项目更适合在“agent 编排层 + 验证指标 + 新任务域”上做增量，而不是重写仿真器。
4. **物理校准的投入优先级应高于盲目加宽随机化。** 2606.22062、SPI-Active、RoboSimStudio 一致指向“少量真实测量 + 参数辨识”的高回报；若项目有真机或真机数据，应把“sim 参数校准”作为闭环的一步而不是一次性预处理。
5. **合成数据 Scaling 的结论可以引用，但要区分任务族。** InternData-A1/GraspVLA 的“纯合成可匹配真机”主要覆盖抓取/刚性操作；SIM1 的“15 合成≈1 真实 + 分布偏移下更优”来自可变形物体；两者共同点是**合成数据的多样性收益在 OOD 下放大**。项目在写 related work 或 motivation 时，建议按任务族引用并注明其设置（是否用真机数据、是否有 RL 更新、评测是否 OOD）。
6. **区分“数字孪生”与“数字表亲（digital cousins）”。** Real2Worlds2Real 提出的 twin → cousins 扩展思路，是把单条真实观测变成多样世界的关键；RoboExpand 的轨迹泛化 + 多视角视觉迁移是同一目标的数据侧实现；两者可作为项目“从少量真实数据扩出大量环境”的两种模板。
7. **Skill 化/程序化是长期复利的来源。** DaP 证明“把示教切成可组合片段 + coding agent 写程序”可以在不训练策略的情况下完成未见任务（80% vs VLA 0%）；Real2Worlds2Real 与 GaP 则把验证过的流程沉淀为 reusable skills。项目若追求跨任务复用，应在系统设计之初就加入“可复用技能/程序库”这一层。

---

## 6. 核实说明、局限与后续建议

- **编号核实**：9 篇核心中有 8 篇通过 arXiv API 逐条按 id 查询确认（返回的标题、首版日期与用户给定编号一一对应）；`SPAR` 无 arXiv 编号，已核实为美团机器人研究院 GitHub 仓库（`manyuan97/spar`）及项目页上的技术报告。
- **机构核实**：33 篇的作者单位均来自论文 PDF 首页抽取或项目页；多单位论文仅列主要机构，避免穷举。
- **开源核实**：通过项目页/论文首页中的 GitHub、HuggingFace 链接并实际请求项目页确认链接存在；“未发现 / 未确认”表示在项目页与论文首页未检到公开代码链接，不代表作者一定未开源。OpenReview / 后续 release 可能更新。
- **局限**：2026 年 9–12 月的新论文迭代极快，部分工作（如 Cléo、SimEX、DaP、EmbodiedSmith、AgenticTask）在调研时点未见公开代码，复现性判断带有主观性（“高/中/低”是相对判断，依据是是否开源、是否纯仿真、是否依赖真实机器人或大规模模型）；`RoboExpand` 等论文的附加实验数字来自摘要，未逐表核对。
- **建议的后续动作**：① 对核心 9 篇做一页纸“方法图 + 关键数字 + 开源链接”PPT 卡片；② 若项目要复现，优先从 `SPAR`（训练栈全开源）与 `RoboSimStudio`/`GaP`（环境与 harness 全开源）切入；③ 关注 `awesome-agentic-robotics`、`agent-real2sim2real` 等社区 reading list 的周更，以捕获 2026 年 12 月后的新工作。

---

*配套文件：`C:\Users\tzh03\Downloads\相关文献调研\papers.csv`*
