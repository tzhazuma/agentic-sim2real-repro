# Skydive / RUABench 类“实时具身 Benchmark”调研思路与复现方案（草稿）

日期：2026-12-16（后续实验完成后会补充真实数据）

## 1. 新笔记说了什么

来源：小红书「于超 THU」2026-12-15 发布的《skydive在实时具身benchmark表现如何？》。

- OpenAI 在 2026-12-15 发布 **Skydive**：ChatGPT macOS 桌面端的新 computer-use 界面（GPT-6.1 Terra 驱动），连续看屏幕视频/音频并直接控制鼠标键盘；媒体称 OSWorld 2.1 上约 2 分钟/任务，而旧版约 11 分钟（Paper/Verge/VentureBeat 报道）。
- 作者团队把 Skydive 用于机器人仿真，把二指夹爪控制抽象为“**点画面取点 + 敲坐标 + 开合夹爪**”，发现纯键鼠 CUA 在 **Offline（仿真暂停等待思考）** 下能完成感知、规划、闭环纠错，抓偏还能自己张开夹爪、抬高腕部视角重试。
- 切到 **灵巧手（高维自由度、多指协同、连续精细接触）** 时，离散键鼠操控抽象明显吃力。
- 关键边界是 **Offline → Real-Time**：仿真不暂停后，模型思考 + 键鼠输入的数秒延迟会直接变成控制误差，“脑子算明白了，回车刚敲下去，物体早就走了”。
- 作者预告 **RUABench** 约 3 天后（2026-12-19）发布并可提交评测；评论提到 real-time track 目前最好的是 π 类策略。
- **后续检索更新**：RUABench 官方仓库实际已于 2026-12-15/16 提前公开：`https://github.com/RLinf/RUABench`（65 任务、4 档时间机制、`RealtimeGuard`、`AT-Score`、200Hz replay；依赖 Isaac Sim 5.1.0 / Isaac Lab v2.3.2）。另有 `RLinf/RUABench-Policy`（空仓库）、`ruabench/ruabench.github.io`、`Iron-Wph/RUABench-DexHand`。

## 2. 能否直接复现

| 对象 | 当前可得性 | 结论 |
|---|---|---|
| **RUABench** | **官方仓库已公开**（`RLinf/RUABench`，65 任务/73 单元），需 Ubuntu + CUDA 12.8 GPU + Python 3.11 + Isaac Sim 5.1.0 + Isaac Lab v2.3.2 + 资产 | 我们已完成仓库拉取、官方 `ruabench list`（65 任务）与 147 项 CPU 单测；GPU/Isaac Sim 端到端待服务器 SSH 恢复后尝试 |
| OpenAI Skydive | macOS ChatGPT Pro / Business Premium 功能，专用 GPT-6.1 Terra，无公开权重/API/Windows 版 | 不能在本机/5090 直接复现；只能做协议级模拟或等 API |
| OSWorld 2.1 | 公开 benchmark，但依赖 macOS/Windows/Ubuntu 完整桌面 VM，部署重 | 可作为后续外部评测，暂不适合本地轻量复现 |
| MiniWoB++ / BrowserGym / WebArena | 公开 GUI agent benchmark，部分基于浏览器 | 可做轻量离线 GUI 对照，但默认不是连续实时物理 |
| RT-Safe / EmbodiedBench / LIBERO / MetaWorld | 公开具身 benchmark | 可借任务/环境，但默认也不是“暂停 vs 实时”的 CUA 界面 |

**可复现的替代路径**：做一个**自包含的实时 GUI/机器人操控 benchmark 原型**，保留 RUABench 的核心变量：
1. 连续运行的仿真时钟（真实墙钟推进）；
2. CUA 式离散键鼠动作接口（`click(x,y)`、`drag`、`press_key`、`gripper open/close`）；
3. Offline（思考期间暂停）vs Real-Time（思考期间继续）双模式；
4. 真实推理延迟注入或本地 VLM 实测延迟；
5. 二指夹爪式低维操作 vs 高维多指/多阶段操作难度对照。

## 3. 建议的研究/工程方案

### 3.1 第一阶段：轻量原型（本次先做）

- 2D 俯视/桌面场景（PIL/numpy 渲染），任务例如：
  - `click_grasp_moving`：点击移动目标并抓取放入 bin；
  - `drag_to_goal`：按住拖拽移动目标到目标区；
  - `multi_stage_key`：多阶段键盘/鼠标组合（模拟灵巧手高维离散控制）。
- 动作接口固定为 CUA 风格；每步渲染画面 + 返回 reward/success。
- 双模式：
  - `paused`：agent 思考/动作期间不推进物理时钟；
  - `realtime`：按真实时间推进，agent 调用延迟/网络延迟直接计入物理演化。
- 对比 agent：
  - Scripted visual servo（已知目标，测控制/延迟上限）；
  - 无延迟 vs 注入延迟（0/0.5/1/2/5s）的同一策略，画成功率退化曲线；
  - 本地 VLM（Qwen3-VL-4B 看截图出坐标，实测真实延迟）在 paused/realtime 下对比；
  - 可选 Qwen3.5-4B / Qwen4-35B-A3B 仅作文字规划对照。

### 3.2 第二阶段：可对外 benchmark 化

- 任务套件：抓取/放置/开门/按钮/拖拽/多阶段长程；每个任务有明确成功判定、初始状态分布、物体运动模型。
- 协议：
  - 统一动作 schema 与截图格式；
  - 固定实时时钟因子（1×/2×/4×）和延迟模型；
  - 同时报告 **Offline success / Real-Time success / 平均墙钟完成时间 / 动作次数 / 解析失败率 / 碰撞/超时**；
  - 记录 agent 延迟分布（P50/P95）与“思考预算”。
- 本体维度：
  - 简单二指夹爪（点击/坐标/开合）；
  - 高维灵巧手抽象（多指独立控制/多阶段键鼠序列）；
  - 观察同一 CUA 在不同动作空间维度的性能悬崖。
- 评测发布：GitHub 代码 + 任务配置 + Docker + leaderboard（待 RUABench 发布后可对接其任务/提交格式）。

### 3.3 与现有工作的关系

- 我们复现的 **RoMA** 单轮约 4.75s、**SPAR** 目标 100–200ms/步，正好对应“慢速思考式 VLA vs 实时高频控制”的张力。
- RoMA 的“先造环境再当策略”与 RUABench 的“实时具身测评”可以组合：用 Agentic Sim2Real 生成任务，再用实时 benchmark 评测策略/CUA 的实时性。
- 该方向也可以承接 SimEX/Real2Worlds2Real 的自动环境生成，把“延迟/真实时间”作为新的世界质量维度。

## 4. 已运行结果（2026-12-16）

- 官方 RUABench：已拉取 `repro/RUABench_upstream/RLinf-RUABench`；`python -m ruabench list` 输出 **65 个任务**（保存于 `复现结果/Skydive_RUABench_like/ruabench_list.txt`）；CPU 侧单测子集 Windows 147 passed/6 环境失败；WSL Linux 复跑 **174 passed / 0 failed**。Isaac Sim 端到端尚未跑（依赖未装 + 服务器 SSH 临时不可达）。
- 自研原型 `repro/agentic-sim2real-repro/skydive_ruabench_like/rt_bench.py`，真实结果见 `复现结果/Skydive_RUABench_like/report.md`：
  - 脚本像素伺服（30 episodes/格）：Paused 两任务全延迟档 100%；Real-Time 从 0s 的 96.7–100% 在 0.5s 延迟降到 0–3.3%（后续 2s/5s 少量偶然命中来自周期轨道混叠）。
  - 真实 Qwen3-VL-4B agent（148 服务器端点，每任务/模式 5 trials，平均动作延迟 0.90–0.92s）：**Paused 9/10 = 90% vs Real-Time 0/10 = 0%**；分任务为 `click_grasp_moving` 80%→0%、`dexterous_sequence` 100%→0%。
- 结论：即使单次延迟不到 1 秒，实时时钟推进也足以让原本能在暂停模式下完成的 VLM 操控任务全部失败，与笔记的核心论断一致。
- 后续：SSH 恢复后在 5090 上安装 Isaac Sim/Lab 并跑官方 offline vs realtime 单 episode，再把本地 VLM 适配为 RUABench 的 Agent policy；同时把原型用作低成本回归测试与改进基线。
