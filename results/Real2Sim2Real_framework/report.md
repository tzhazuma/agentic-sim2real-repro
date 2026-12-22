# Real2Sim2Real 框架 — Phase 0 结果报告（2026-12-23）

代码：`repro/agentic-sim2real-repro/real2sim2real/`（`r2s2r` 包）
运行：`cd real2sim2real && python -m r2s2r.pipeline --out <结果目录> --episodes 6 --rsi-gens 5`
本地环境：Python 3.14 + mujoco 4.1.0 + numpy / scipy / PIL / matplotlib
端到端墙钟：约 38 秒（含 72 个延迟评测 episode + 20 个 RSI episode）

---

## 1. 目标与定位

把手写总结 + PPT 里的"未来方向②/③"落成一条**可运行、可复现、可换后端**的最小 Real2Sim2Real 闭环：

真实参照帧 → agentic 解析（文字+场景）→ 写 MuJoCo 环境 → 验证 → 差异修订（沙盒）→ 布局扩充 → 延迟感知评测 → RSI 难度阶梯评测。

本机无 314 机械臂视频，用**隐藏真值 MuJoCo 世界**渲染的 3 帧"真实参照"（加噪声/模糊 + 名义标定扰动）作为占位；`agentic_scene_from_frames()` 对真实视频目录/帧序列接口完全相同，Phase 1 采到真机视频后直接替换输入。

## 2. 任务与环境

- 任务：抓放——把红色方块（4cm）放进绿色圆盘（半径 5.5cm，目标区可移动）
- 机器人：mocap 末端（ΔEEF 动作接口，与 SPAR 一致），抓取用 weld 约束（吸盘式），接触物理真实
- 相机：320×240，fovy 45°，名义标定相对真实相机有 26.4mm 位置误差
- 延迟任务变体：绿色圆盘沿 y 轴正弦运动（幅度 0.09m、周期 6s → 峰值速度 0.094m/s），策略必须每个控制周期重新看图定位

## 3. 复现结果

### 3.1 agentic 前端（视频 → 文字 → 场景）

规则版（无需 LLM，离线可跑）从关键帧生成场景文字描述与结构化 JSON（`scene_description.txt / .json`），例如：

> 俯视桌面场景，共 4 个物体。红色立方体（4cm）位于桌面 (+0.08, +0.03) m …… 任务候选：把红色方块放到绿色圆盘上。

`agentic_scene_from_frames(..., llm=callable)` 预留了 LLM 钩子：把观测+初始估计喂给任意 VLM/云端模型，解析其 JSON 输出为 SceneSpec（含校验与异常回退）。

### 3.2 Real2Sim：差异修订（SimEX 式）

| 指标 | 初始 | 修订后 |
|---|---|---|
| 图像残差（质心+表观尺寸，px） | 2.66 | **1.04** |
| 质心残差（px） | 1.91 | **0.25** |
| 表观尺寸残差（√面积，px） | 1.50 | 1.58 |
| 相机位置误差 vs 真值（mm） | 26.4 | **21.4** |
| 布局误差 vs 真值（mm） | 15.8 | 15.5 |
| 结构检查（边界/重叠/任务/相机） | 通过 | 通过 |

- 修订 2 步（camera fit → layout fit），沙盒均接受；残差曲线 `plots/revise_convergence.png`。
- **单目单帧存在相机-布局的 1 维不可辨识方向**：像素/尺寸一致性可收敛到 ~1px，但 3D 分解在相机与布局之间仍有 ~15mm 级残余歧义；后续用多视图/机器人已知位姿/标定板消歧。
- 关键点：初始质心残差天然很小（反投影再正投影回同一相机），**必须把表观尺寸（√面积）纳入残差**才能诊断相机标定误差——这是本框架实测得到的方法学结论。

### 3.3 场景扩充（RoboExpand 式，N=16）

| 配置 | 有效环境率 | relation anchor 一致率（均值） | 最小 |
|---|---|---|---|
| 布局重采样（σ=6cm） | 55.2%（29 次尝试） | 0.74 | 0.50 |
| 布局 + 相机抖动 | 76.2%（21 次尝试） | 0.82 | 0.50 |

### 3.4 延迟感知评测（RUABench 时间协议，n=6 paired seeds）

| 协议 ↓ / 思考延迟 → | 0.05s | 0.30s | 0.90s | 3.00s |
|---|---|---|---|---|
| offline（思考时冻结仿真） | SR 1.00 / AT 0.918 | 1.00 / 0.918 | 1.00 / 0.918 | 1.00 / 0.918 |
| realtime 0.25x | 1.00 / 0.785 | 1.00 / 0.785 | 0.83 / 0.498 | 0.00 / 0.000 |
| realtime 1.0x | 1.00 / 0.785 | 0.17 / 0.048 | 0.00 / 0.000 | 0.00 / 0.000 |

- 与已有 RUABench-lite 结论同向：冻结协议下思考延迟完全"免费"，真实时间下 0.3s 即明显掉点、0.9s 以上 0 成功。
- AT-Score = 成功 × max(0, 1 − t/T_budget)，T_budget=20s。
- 曲线：`plots/latency_curve.png`。

### 3.5 RSI 自进化评测：难度阶梯（rt_1.0, think=0.3s, n=4/代）

| 代 | 难度（period / 速度） | SR | AT | 动作 |
|---|---|---|---|---|
| 0 | 9.00s / 0.063 m/s | 1.00 | 0.395 | escalate → 7.65s |
| 1 | 7.65s / 0.076 m/s | 0.00 | 0.000 | ease → 8.80s |
| 2 | 8.80s / 0.064 m/s | 1.00 | 0.404 | escalate → 7.48s |
| 3 | 7.48s / 0.078 m/s | 0.50 | 0.232 | hold（边界） |
| 4 | 7.48s / 0.078 m/s | 0.25 | 0.116 | hold（边界） |

- 难度在 SR≈0.5 边界附近来回逼近（frontier-seeking），失败 episode 自动沉淀为 `hard_cases`（难度向量 + episode 记录，供后续难例扩充/重训）。
- 曲线：`plots/rsi_difficulty.png`。

## 4. 框架结构（`real2sim2real/r2s2r/`）

| 模块 | 作用 |
|---|---|
| `scene_spec.py` | SceneSpec / CameraSpec / TaskSpec dataclass + JSON 读写 + 投影/反投影 |
| `perception.py` | 色度（chromaticity）色块分割 → 质心 + √面积 + bbox |
| `real_frames.py` | 占位"真机参照"生成（隐藏真值世界 + 噪声/模糊）、名义标定扰动 |
| `agentic.py` | 视频关键帧 → 文字描述/JSON → SceneSpec；LLM 钩子 |
| `ingest.py` | 观测 → 初始 SceneSpec（含反投影估计） |
| `sim_world.py` | SceneSpec → MJCF（"写环境"）；SimEnv：mocap EEF / weld 抓取 / 渲染 |
| `verify.py` | 结构检查 + 图像一致性残差（质心 + 表观尺寸） |
| `revise.py` | SimEX 式 diff-revise：相机/布局拟合 + 沙盒验证（物理稳定+结构通过+残差下降才接受） |
| `expand.py` | RoboExpand 式布局重采样/相机抖动 + 质量过滤 + relation anchor |
| `policy.py` | GaP 式 typed 任务图：perceive→ground→locate→plan→act→verify，失败可归因到节点 |
| `latency_eval.py` | RUABench 式时间协议（offline / 0.125x / 0.25x / 1.0x）+ AT-Score |
| `rsi.py` | 失败分析 + 难度阶梯（frontier-seeking）+ hard cases |
| `pipeline.py` | 端到端 CLI，产出本目录全部文件 |

**换后端接口**（Phase 2 接 RoboSimStudio / Isaac Sim / RoboTwin / LIBERO-Plus / DOMINO 时只需实现）：`reset / set_eef / grasp / step / render / obj_pos / get_plate_xy / set_plate_xy`；上层（agentic/verify/revise/expand/policy/latency/RSI）不改。

## 5. 产物清单

- `real_obs/`：3 帧参照 + `real_demo.gif`
- `calibration_nominal.json`、`true_world.json`（隐藏真值，仅用于评估分析）、`observation.json`
- `scene_description.txt/.json`（agentic 文字+结构化场景）
- `scene_initial.json` → `scene_revised.json` + `scene_revised.xml`（修订后 MJCF）+ `revise_history.json`
- `expanded_envs.json`（2 配置 × 16 环境 + 统计）
- `latency_results.json`、`rsi_results.json`、`metrics.json`
- `plots/`：`overlay_before_after.png`、`revise_convergence.png`、`latency_curve.png`、`rsi_difficulty.png`

## 6. 局限与下一步

1. "真实参照"是合成占位；接入 314 真机视频后需验证真实光照/遮挡/噪声下的感知稳健性（Phase 1）。
2. 单目单帧相机-布局不可辨识 → 增加多帧（相机运动/机械臂运动）+ 已知参考点（机械臂末端、标定板）求解。
3. 当前 policy 是脚本化图（颜色 grounding + 解析几何），尚未接 VLM/LLM 节点与动作 VLM；对应方向 B3/B4（语言规划+规则引擎、流式解码）。
4. 外部基准（RoboTwin / LIBERO-Plus / DOMINO）与服务器后端（RoboSimStudio / Isaac Sim）尚未接入；RSI 的"失败归因"目前是规则统计，下一步接云端大模型读日志做归因。
5. 服务器 148/149 本轮 SSH 超时，结果已全部本地可复现，后续同步。
