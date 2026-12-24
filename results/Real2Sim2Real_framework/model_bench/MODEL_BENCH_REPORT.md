# 场景建模模型横评（R2S2R model_bench）

生成时间：2026-12-24 09:05:50　|　数据：`model_bench.json`　|　图：`plots/bench_errors.png`、`plots/bench_latency_vs_error.png`

## 1. 实验设置

- **任务**：模型充当 Real2Sim 的“场景建模 / 环境修订”前端，读取观测后输出一个 JSON：
  `objects`（name / kind / half / xy / z_rest）、`camera_delta`（相对名义相机的 `[dx,dy,dz,dlx,dly]`，米）、`target`、`goal`。
- **合成场景（有精确 3D 真值，3 个 seed）**：`real_frames.make_true_world(seed)` 生成隐藏真值世界，
  `render_real_frames` 渲染带噪声/模糊的参考帧，`ingest_reference` 用扰动后的名义标定（`make_nominal_calibration`）提取色块特征。
  真值 xy 与真值相机只用于打分，不提供给模型。真值物体：red_cube (0.070, 0.050)、blue_cube (-0.090, 0.085)、yellow_cyl (-0.035, -0.095)、green_plate (0.115, -0.065)；
  真值相机 pos ≈ (0.015, -0.600, 0.540)、lookat = (0, 0, 0.02)；名义标定相对真值偏置约 Δpos = (-14, +4, -22) mm、Δlookat = (+10, -6, 0) mm（每个 seed 另加 ~1 cm 随机扰动）。
- **真实视频场景（无 3D 真值，仅语义/合理性）**：`real_video_kitchen/openvocab_features.json` 的 bowl / cup 开放词汇特征（robot_arm、table 已排除），
  名义相机取自 real_video 默认值 (0, -0.55, 0.45) → lookat (0, 0.05, 0.02)，图像 640×360。
- **两种模式**：
  - **Text-Obs**：只给特征文本（名字、像素质心 u,v、sqrt_area、已知 kind）+ 名义相机 + 尺寸/位置约束 + 针孔相机方程；
  - **Image+Text**：同一段文本 + 参考帧（`frame_000.png` / kitchen 帧），仅对支持图像的模型运行。
- **指标**：`schema 首答` = 首次输出即通过 schema+范围校验的比例；`重试后` = 允许 1 次带错误反馈的重试后通过的比例；
  `召回率` = 真值物体名出现在输出中的比例；`布局误差` = 同名物体预测 xy 与真值 xy 的欧氏距离（mm，3 seed 均值）；
  `相机误差` = (名义相机 pos + 模型 delta) 与真值相机 pos 的距离（mm）；`仿真残差` = 用模型输出构建 SceneSpec（模板 kind/half 缺失时沿用默认，应用模型 camera_delta），
  经 MuJoCo 渲染 + 色块检测后的 `verify.residual_px`（质心 + 0.5×表观尺寸，px）；`热延迟` = 每个场景首次调用的墙钟时间均值（不含本地权重加载）。
- **规则脚本基线**：同一观测下 `ingest`（反投影）与 `ingest + revise_scene`（相机/布局最小二乘修订），覆盖相同 3 个 seed。

模型与接入方式：

| 模型 | 接入 | 图像 | 备注 |
|---|---|---|---|
| Qwen3-VL-4B-Instruct | qwen | 是 | local OpenAI-compatible server on 148 (server-resident, no per-call weight load) |
| deepseek-v4.1-flash | opencode | 是 | opencode-go chat/completions via curl.exe; reasoning model (~23k reasoning tokens, ~100-150 s per call; 4k/16k budgets returned empty content with finish_reason=length, so 32k is used) |
| Gemini Helium Medium (Antigravity CLI) | agy | 是 | Antigravity CLI in WSL (`--print`, --output-format=json); wall latency includes ~7s WSL/CLI startup |
| Gemini Helium Low (Antigravity CLI) | agy | 是 | Antigravity CLI in WSL, low effort (cheap/fast comparison) |
| muse-ember-1.1 (opencode-go, low thinking) | opencode | 否 | opencode-go chat/completions (muse-spark replacement); reasoning model: without reasoning_effort=low it exhausts 16k-32k budget on reasoning; run with reasoning_effort='low' |
| Qwen4-35B-A3B (basalt, 149) | basalt | 是 | llama-swap on 149 (GPU1), NVFP4; on-demand load from disk; vision enabled (--vision dynamic) |
| Muse-Glimmer-1.5-30B (basalt, 149) | basalt | 是 | llama-swap on 149, NVFP4; on-demand load from disk; vision enabled |
| Mistral-5-Nano (basalt, 149) | basalt | 是 | llama-swap on 149 (GPU2,3), MXFP4; on-demand load from disk; vision enabled |
| mistral-large-4 | unavailable | 是 | opencode-zen chat/completions |
| muse-spark-1.3-contributor | unavailable | 是 | opencode-go Responses API |

## 2. 总表（3 个合成 seed 均值 + 1 个真实视频场景）

| 模型 | 模式 | schema 首答 | schema 重试后 | 召回率 | 布局误差 mm | 相机误差 mm | 仿真残差 px | 热延迟 s | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| 规则脚本：ingest 反投影（初始重建） | 规则 | 3/3 | 3/3 | 100% | 15.6 | 26.4 | 2.64 | — | 基线 |
| 规则脚本：ingest + revise_scene 最小二乘 | 规则 | 3/3 | 3/3 | 100% | 15.4 | 21.6 | 1.01 | — | 基线 |
| Qwen3-VL-4B-Instruct | Text-Obs | 4/4 | 4/4 | 100% | 110.8 | 26.4 | 46.29 | 5.7 | 正常 |
| Qwen3-VL-4B-Instruct | Image+Text | 4/4 | 4/4 | 100% | 69.7 | 26.4 | 19.77 | 7.1 | 正常 |
| deepseek-v4.1-flash | Text-Obs | 4/4 | 4/4 | 100% | 10.6 | 32.0 | 1.93 | 160.6 | 正常 |
| deepseek-v4.1-flash | Image+Text | 4/4 | 4/4 | 100% | 12.0 | 34.9 | 1.93 | 174.8 | 正常 |
| Gemini Helium Medium (Antigravity CLI) | Text-Obs | 4/4 | 4/4 | 100% | 13.8 | 26.4 | 1.98 | 33.4 | 正常 |
| Gemini Helium Medium (Antigravity CLI) | Image+Text | 4/4 | 4/4 | 100% | 14.2 | 26.4 | 1.80 | 36.0 | 正常 |
| Gemini Helium Low (Antigravity CLI) | Text-Obs | 4/4 | 4/4 | 100% | 15.6 | 26.4 | 2.68 | 18.4 | 正常 |
| Gemini Helium Low (Antigravity CLI) | Image+Text | 4/4 | 4/4 | 100% | 15.5 | 26.4 | 2.48 | 18.7 | 正常 |
| muse-ember-1.1 (opencode-go, low thinking) | Text-Obs | 3/4 | 4/4 | 100% | 25.1 | 26.4 | 4.72 | 17.8 | 正常 |
| Qwen4-35B-A3B (basalt, 149) | Text-Obs | 4/4 | 4/4 | 100% | 81.8 | 26.4 | 22.07 | 3.6 | 正常 |
| Qwen4-35B-A3B (basalt, 149) | Image+Text | 4/4 | 4/4 | 100% | 54.9 | 26.4 | 16.00 | 3.7 | 正常 |
| Muse-Glimmer-1.5-30B (basalt, 149) | Text-Obs | 4/4 | 4/4 | 100% | 29.0 | 26.4 | 8.53 | 6.6 | 正常 |
| Muse-Glimmer-1.5-30B (basalt, 149) | Image+Text | 4/4 | 4/4 | 100% | 24.7 | 26.4 | 5.96 | 5.9 | 正常 |
| Mistral-5-Nano (basalt, 149) | Text-Obs | 4/4 | 4/4 | 100% | 34.0 | 26.4 | 9.95 | 10.2 | 正常 |
| Mistral-5-Nano (basalt, 149) | Image+Text | 4/4 | 4/4 | 100% | 41.0 | 26.4 | 12.81 | 10.6 | 正常 |

**无法接入的模型（已记录错误，未计入表中）**：

- `mistral-large-4`（opencode-zen chat/completions）：invalid_request_error: This model is from OpenCode API, which is billed from your balance, not your Go subscription. Your balance is empty.
- `muse-spark-1.3-contributor`（opencode-go Responses API）：ModelDeprecated: muse-spark-1.3-contributor has been deprecated. Use muse-ember-1.1 instead.

说明：`召回率 / 布局 / 相机 / 残差` 只在通过校验的合成场景输出上平均（有效数见第 7 节）；`schema` 两列的分母为 4 个场景（3 合成 + 1 真实视频）。

退化输出提示（schema 合法但无几何信息）：以下组合在有效合成场景中出现“所有物体 xy=[0,0]”：Qwen3-VL-4B-Instruct [Text-Obs] 3/3（camera_delta 全零 3/3）。

## 3. 规则脚本基线（逐 seed）

| seed | ingest 布局 mm | ingest 相机 mm | ingest 残差 px | revise 布局 mm | revise 相机 mm | revise 残差 px |
|---|---|---|---|---|---|---|
| synthetic_seed0 | 15.8 | 26.4 | 2.63 | 15.5 | 22.1 | 1.02 |
| synthetic_seed1 | 15.4 | 26.4 | 2.62 | 15.1 | 21.3 | 0.99 |
| synthetic_seed2 | 15.7 | 26.4 | 2.67 | 15.4 | 21.3 | 1.02 |

均值：ingest 布局 15.6 mm / 相机 26.4 mm / 残差 2.64 px；ingest+revise 布局 15.4 mm / 相机 21.6 mm / 残差 1.01 px。

## 4. 冷加载与热延迟

| 模型 | 冷加载 s（一次性） | text 热延迟 s | image 热延迟 s | 说明 |
|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | — | 5.7 | 7.1 | 148 上常驻服务（服务端已加载，无每次调用的权重加载）；首个请求 7.8s |
| deepseek-v4.1-flash | — | 160.6 | 174.8 | 托管 API（无本地权重加载）；首个请求 159.2s |
| Gemini Helium Medium (Antigravity CLI) | — | 33.4 | 36.0 | 托管模型；每次调用含 WSL/CLI 启动开销（约 7 s，已计入热延迟） |
| Gemini Helium Low (Antigravity CLI) | — | 18.4 | 18.7 | 托管模型；每次调用含 WSL/CLI 启动开销（约 7 s，已计入热延迟） |
| muse-ember-1.1 (opencode-go, low thinking) | — | 17.8 | — | 托管 API（无本地权重加载） |
| Qwen4-35B-A3B (basalt, 149) | 583.2 | 3.6 | 3.7 | 按需从磁盘加载（已从热延迟中剔除） |
| Muse-Glimmer-1.5-30B (basalt, 149) | 151.6 | 6.6 | 5.9 | 按需从磁盘加载（已从热延迟中剔除） |
| Mistral-5-Nano (basalt, 149) | 457.8 | 10.2 | 10.6 | 按需从磁盘加载（已从热延迟中剔除） |

注：`热延迟`为每场景首次调用的均值（含解析失败场景的首次调用；重试耗时见 `model_bench.json` 的 `latency_incl_retry_s` 与 `n_retries`）。

## 5. 真实视频场景（厨房 bowl / cup，无 3D 真值）

| 模型 | 模式 | schema | 物体名 | kind | half (m) | xy (m) | target/goal 正确 | 无重叠/在界内 | 动态残差 px |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.080, cup:0.050 | bowl:(0.000,0.000); cup:(0.000,0.000) | T✓/G✓ | ✗ | 140.91 |
| Qwen3-VL-4B-Instruct | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.080, cup:0.060 | bowl:(0.150,0.000); cup:(0.050,-0.050) | T✓/G✓ | ✗ | 106.61 |
| deepseek-v4.1-flash | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.034, cup:0.022 | bowl:(0.056,-0.131); cup:(0.068,0.111) | T✓/G✓ | ✓ | 4.12 |
| deepseek-v4.1-flash | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.050, cup:0.023 | bowl:(0.053,-0.152); cup:(0.068,0.109) | T✓/G✓ | ✓ | 13.08 |
| Gemini Helium Medium (Antigravity CLI) | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.034, cup:0.022 | bowl:(0.056,-0.131); cup:(0.068,0.111) | T✓/G✓ | ✓ | 4.09 |
| Gemini Helium Medium (Antigravity CLI) | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.047, cup:0.025 | bowl:(0.053,-0.148); cup:(0.067,0.105) | T✓/G✓ | ✓ | 12.15 |
| Gemini Helium Low (Antigravity CLI) | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.040, cup:0.024 | bowl:(0.055,-0.139); cup:(0.067,0.107) | T✓/G✓ | ✓ | 7.73 |
| Gemini Helium Low (Antigravity CLI) | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.060, cup:0.035 | bowl:(0.051,-0.166); cup:(0.065,0.085) | T✓/G✓ | ✓ | 24.35 |
| muse-ember-1.1 (opencode-go, low thinking) | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.062, cup:0.034 | bowl:(0.051,-0.169); cup:(0.065,0.087) | T✓/G✓ | ✓ | 25.18 |
| Qwen4-35B-A3B (basalt, 149) | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.062, cup:0.033 | bowl:(0.062,-0.075); cup:(0.075,0.085) | T✓/G✓ | ✓ | 38.88 |
| Qwen4-35B-A3B (basalt, 149) | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.060, cup:0.030 | bowl:(0.050,-0.170); cup:(0.040,0.060) | T✓/G✓ | ✓ | 31.85 |
| Muse-Glimmer-1.5-30B (basalt, 149) | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.090, cup:0.045 | bowl:(0.045,-0.210); cup:(0.060,0.060) | T✓/G✓ | ✓ | 45.68 |
| Muse-Glimmer-1.5-30B (basalt, 149) | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.065, cup:0.035 | bowl:(0.050,-0.170); cup:(0.065,0.085) | T✓/G✓ | ✓ | 24.87 |
| Mistral-5-Nano (basalt, 149) | Text-Obs | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.066, cup:0.047 | bowl:(0.048,-0.188); cup:(0.064,0.077) | T✓/G✓ | ✓ | 35.58 |
| Mistral-5-Nano (basalt, 149) | Image+Text | ✓ | bowl, cup | bowl:cylinder, cup:cylinder | bowl:0.042, cup:0.027 | bowl:(0.054,-0.142); cup:(0.067,0.100) | T✓/G✓ | ✓ | 10.40 |

注：真实视频没有 3D 真值，这里只检查 schema 合法性、物体命名、目标/目标区语义、布局是否合理（无重叠且在界内）；`动态残差`是用模型输出构建动态色板场景后的图像残差，仅供参照（原 real_video 规则修订为 1.99 px、初始 5.25 px）。

## 6. 失败案例与原文摘录

- **muse-ember-1.1 (opencode-go, low thinking) [Text-Obs] synthetic_seed2** —— 首答被拒后重试成功。
  - 首答错误：empty content finish_reason=length
  - 首答摘录：`(空)`

## 7. 逐 seed 明细（合成场景的最终有效输出）

### Text-Obs

| 模型 | seed | 状态 | 布局 mm | 相机 mm | 残差 px | 目标/目标区 | 零坐标 | 延迟 s |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | synthetic_seed0 | 正常 | 110.8 | 26.4 | 46.33 | T✓/G✓ | 是 | 7.8 |
| Qwen3-VL-4B-Instruct | synthetic_seed1 | 正常 | 110.8 | 26.4 | 46.14 | T✓/G✓ | 是 | 6.0 |
| Qwen3-VL-4B-Instruct | synthetic_seed2 | 正常 | 110.8 | 26.4 | 46.42 | T✓/G✓ | 是 | 5.7 |
| deepseek-v4.1-flash | synthetic_seed0 | 正常 | 6.3 | 16.7 | 1.87 | T✓/G✓ | 否 | 159.2 |
| deepseek-v4.1-flash | synthetic_seed1 | 正常 | 13.3 | 26.4 | 1.80 | T✓/G✓ | 否 | 179.1 |
| deepseek-v4.1-flash | synthetic_seed2 | 正常 | 12.4 | 53.0 | 2.14 | T✓/G✓ | 否 | 209.4 |
| Gemini Helium Medium (Antigravity CLI) | synthetic_seed0 | 正常 | 14.2 | 26.4 | 2.13 | T✓/G✓ | 否 | 31.4 |
| Gemini Helium Medium (Antigravity CLI) | synthetic_seed1 | 正常 | 13.3 | 26.4 | 1.98 | T✓/G✓ | 否 | 39.2 |
| Gemini Helium Medium (Antigravity CLI) | synthetic_seed2 | 正常 | 13.9 | 26.4 | 1.82 | T✓/G✓ | 否 | 35.5 |
| Gemini Helium Low (Antigravity CLI) | synthetic_seed0 | 正常 | 15.5 | 26.4 | 2.69 | T✓/G✓ | 否 | 20.2 |
| Gemini Helium Low (Antigravity CLI) | synthetic_seed1 | 正常 | 15.5 | 26.4 | 2.67 | T✓/G✓ | 否 | 18.4 |
| Gemini Helium Low (Antigravity CLI) | synthetic_seed2 | 正常 | 15.7 | 26.4 | 2.67 | T✓/G✓ | 否 | 19.4 |
| muse-ember-1.1 (opencode-go, low thinking) | synthetic_seed0 | 正常 | 45.5 | 26.4 | 9.15 | T✓/G✓ | 否 | 16.6 |
| muse-ember-1.1 (opencode-go, low thinking) | synthetic_seed1 | 正常 | 16.1 | 26.4 | 3.13 | T✓/G✓ | 否 | 14.6 |
| muse-ember-1.1 (opencode-go, low thinking) | synthetic_seed2 | 重试后有效 | 13.6 | 26.4 | 1.89 | T✓/G✓ | 否 | 26.8 |
| Qwen4-35B-A3B (basalt, 149) | synthetic_seed0 | 正常 | 64.0 | 26.4 | 17.03 | T✓/G✓ | 否 | 3.5 |
| Qwen4-35B-A3B (basalt, 149) | synthetic_seed1 | 正常 | 99.0 | 26.4 | 25.50 | T✓/G✓ | 否 | 3.0 |
| Qwen4-35B-A3B (basalt, 149) | synthetic_seed2 | 正常 | 82.6 | 26.4 | 23.67 | T✓/G✓ | 否 | 4.0 |
| Muse-Glimmer-1.5-30B (basalt, 149) | synthetic_seed0 | 正常 | 25.1 | 26.4 | 7.35 | T✓/G✓ | 否 | 6.0 |
| Muse-Glimmer-1.5-30B (basalt, 149) | synthetic_seed1 | 正常 | 20.4 | 26.4 | 5.64 | T✓/G✓ | 否 | 5.2 |
| Muse-Glimmer-1.5-30B (basalt, 149) | synthetic_seed2 | 正常 | 41.5 | 26.4 | 12.61 | T✓/G✓ | 否 | 8.8 |
| Mistral-5-Nano (basalt, 149) | synthetic_seed0 | 正常 | 56.6 | 26.4 | 18.40 | T✓/G✓ | 否 | 10.6 |
| Mistral-5-Nano (basalt, 149) | synthetic_seed1 | 正常 | 15.7 | 26.4 | 3.38 | T✓/G✓ | 否 | 9.9 |
| Mistral-5-Nano (basalt, 149) | synthetic_seed2 | 正常 | 29.7 | 26.4 | 8.08 | T✓/G✓ | 否 | 10.2 |

### Image+Text

| 模型 | seed | 状态 | 布局 mm | 相机 mm | 残差 px | 目标/目标区 | 零坐标 | 延迟 s |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | synthetic_seed0 | 正常 | 67.2 | 26.4 | 17.93 | T✓/G✓ | 否 | 6.3 |
| Qwen3-VL-4B-Instruct | synthetic_seed1 | 正常 | 70.9 | 26.4 | 20.74 | T✓/G✓ | 否 | 6.2 |
| Qwen3-VL-4B-Instruct | synthetic_seed2 | 正常 | 70.9 | 26.4 | 20.63 | T✓/G✓ | 否 | 9.5 |
| deepseek-v4.1-flash | synthetic_seed0 | 正常 | 16.6 | 52.4 | 1.77 | T✓/G✓ | 否 | 225.7 |
| deepseek-v4.1-flash | synthetic_seed1 | 正常 | 5.7 | 26.0 | 1.94 | T✓/G✓ | 否 | 224.8 |
| deepseek-v4.1-flash | synthetic_seed2 | 正常 | 13.5 | 26.4 | 2.08 | T✓/G✓ | 否 | 120.0 |
| Gemini Helium Medium (Antigravity CLI) | synthetic_seed0 | 正常 | 14.5 | 26.4 | 1.76 | T✓/G✓ | 否 | 37.3 |
| Gemini Helium Medium (Antigravity CLI) | synthetic_seed1 | 正常 | 13.7 | 26.4 | 1.77 | T✓/G✓ | 否 | 43.3 |
| Gemini Helium Medium (Antigravity CLI) | synthetic_seed2 | 正常 | 14.5 | 26.4 | 1.87 | T✓/G✓ | 否 | 34.9 |
| Gemini Helium Low (Antigravity CLI) | synthetic_seed0 | 正常 | 15.5 | 26.4 | 2.35 | T✓/G✓ | 否 | 20.6 |
| Gemini Helium Low (Antigravity CLI) | synthetic_seed1 | 正常 | 15.3 | 26.4 | 2.42 | T✓/G✓ | 否 | 17.8 |
| Gemini Helium Low (Antigravity CLI) | synthetic_seed2 | 正常 | 15.7 | 26.4 | 2.68 | T✓/G✓ | 否 | 18.7 |
| Qwen4-35B-A3B (basalt, 149) | synthetic_seed0 | 正常 | 31.9 | 26.4 | 9.99 | T✓/G✓ | 否 | 3.4 |
| Qwen4-35B-A3B (basalt, 149) | synthetic_seed1 | 正常 | 78.4 | 26.4 | 22.47 | T✓/G✓ | 否 | 3.7 |
| Qwen4-35B-A3B (basalt, 149) | synthetic_seed2 | 正常 | 54.4 | 26.4 | 15.54 | T✓/G✓ | 否 | 3.4 |
| Muse-Glimmer-1.5-30B (basalt, 149) | synthetic_seed0 | 正常 | 29.7 | 26.4 | 8.36 | T✓/G✓ | 否 | 5.8 |
| Muse-Glimmer-1.5-30B (basalt, 149) | synthetic_seed1 | 正常 | 21.4 | 26.4 | 4.20 | T✓/G✓ | 否 | 5.2 |
| Muse-Glimmer-1.5-30B (basalt, 149) | synthetic_seed2 | 正常 | 23.0 | 26.4 | 5.31 | T✓/G✓ | 否 | 5.6 |
| Mistral-5-Nano (basalt, 149) | synthetic_seed0 | 正常 | 32.6 | 26.4 | 8.98 | T✓/G✓ | 否 | 10.9 |
| Mistral-5-Nano (basalt, 149) | synthetic_seed1 | 正常 | 45.6 | 26.4 | 14.87 | T✓/G✓ | 否 | 10.6 |
| Mistral-5-Nano (basalt, 149) | synthetic_seed2 | 正常 | 44.6 | 26.4 | 14.60 | T✓/G✓ | 否 | 10.5 |

## 8. 建议

### (a) 语义场景解析（回答“有什么 / 谁是目标 / 谁是目标区”）

- 首选：**Qwen3-VL-4B-Instruct（Text-Obs）**。目标识别 100%、目标区识别 100%、对象召回 100%、schema 有效率 100%。
- 语义维度靠前的组合：Qwen3-VL-4B-Instruct [Text-Obs] target 100% / goal 100% / recall 100%；Qwen3-VL-4B-Instruct [Image+Text] target 100% / goal 100% / recall 100%；deepseek-v4.1-flash [Text-Obs] target 100% / goal 100% / recall 100%；deepseek-v4.1-flash [Image+Text] target 100% / goal 100% / recall 100%。

### (b) 度量级场景建模 / JSON 生成（xy + camera_delta）

- 首选：**deepseek-v4.1-flash（Text-Obs）**。布局误差 10.6 mm、相机误差 32.0 mm、仿真残差 1.93 px（对照：规则脚本 ingest 15.6 mm / 2.64 px；ingest+revise 15.4 mm / 1.01 px）。
- 布局误差排名：1) deepseek-v4.1-flash [Text-Obs] 10.6 mm（残差 1.93 px）；2) deepseek-v4.1-flash [Image+Text] 12.0 mm（残差 1.93 px）；3) Gemini Helium Medium (Antigravity CLI) [Text-Obs] 13.8 mm（残差 1.98 px）；4) Gemini Helium Medium (Antigravity CLI) [Image+Text] 14.2 mm（残差 1.80 px）；5) Gemini Helium Low (Antigravity CLI) [Image+Text] 15.5 mm（残差 2.48 px）。
- 达到或优于规则脚本 `ingest+revise` 布局误差的模型：deepseek-v4.1-flash [Text-Obs]、deepseek-v4.1-flash [Image+Text]、Gemini Helium Medium (Antigravity CLI) [Text-Obs]、Gemini Helium Medium (Antigravity CLI) [Image+Text]。

### (c) 纯本地部署（不依赖外部 API）

- 本地模型中度量最优：**Muse-Glimmer-1.5-30B (basalt, 149)（Image+Text）**，布局 24.7 mm、相机 26.4 mm、残差 5.96 px、热延迟 5.9 s。
- 本地模型中语义最优：**Qwen3-VL-4B-Instruct（Text-Obs）**，target/goal 100%/100%。
- 本地 149 basalt（llama-swap 按需加载，单模型串行）冷加载：Qwen4-35B-A3B (basalt, 149) 冷加载 583 s；Muse-Glimmer-1.5-30B (basalt, 149) 冷加载 152 s；Mistral-5-Nano (basalt, 149) 冷加载 458 s。qwen3-vl-4b 在 148 上常驻服务、无每次加载成本。
- 语义层若要低延迟且免加载，可用 148 常驻的 `qwen3-vl-4b`（但其度量建模误差 70–111 mm，不能用于几何建模）；度量建模在本地模型里优先 Muse-Glimmer-1.5（24.7 mm / 5.9 s 热延迟，冷加载 152 s）。

### 综合建议

1. **语义层**用上表语义最优的 VLM（或本地 qwen3-vl-4b）做物体/目标/目标区判断与结构化 JSON；
2. **几何层**保留规则脚本的反投影 + 最小二乘修订（相机/布局），模型输出可作为先验或沙盒候选；
3. 若必须让模型直接给出 metric 场景，选择上表布局误差最小、schema 最稳的模型，并保留 `validate_prediction` + 1 次带反馈重试 + 沙盒校验。

## 9. 方法说明与局限

- 所有模型使用同一段 prompt；文本模式提供针孔相机方程、反投影公式、质心对应高度约定（与 `ingest._vis_height` / `verify._z_vis` 一致），不给真值坐标。
- Image+Text 模式仅对声明支持图像的模型运行：qwen3-vl-4b（base64 data URL）、deepseek-v4.1-flash（图像输入已实测可用）、gemini-helium（Antigravity CLI 读取本地图像文件，已用颜色问题验证可见图）、149 basalt（`--vision dynamic`，图像结果以实际返回为准）。
- 仿真残差使用模型自身输出的 objects（映射到 red_cube / blue_cube / yellow_cyl / green_plate 模板色）与 camera_delta 构建场景；缺失物体不会被补齐，故残差仅对模型实际给出的物体集计算（`residual_n` 记录参与的物体数，见 `model_bench.json`）。
- `schema` 校验字段：objects 非空列表、name 非空且不重复、kind∈{cube,cylinder,plate}、half∈[0.003,0.2]（真实视频上限 0.15）、xy 两个有限数且在界内、z_rest∈[0,0.2]、camera_delta 为 5 个有限数且 |分量|≤0.15（真实视频 0.20）、target/goal 为已列出的物体名。
- `deepseek-v4.1-flash` 为推理模型：在 4096 / 16384 token 预算下思考耗尽预算（`finish_reason=length`、`content` 为空，单次 25–104 s），4096 / 16384 / 32768 预算都可能被思考耗尽，故使用 65536 预算（实测 reasoning 约 2.3–5 万 tokens、单次约 100–400 s；seed0 用 32768 预算完成时仅需 170 s）；`reasoning_effort=low` 无效，`thinking={"type":"disabled"}` 可关闭思考（约 2.5 s，但几何精度较低）。`muse-spark-1.3-contributor` 已被 API 标记为废弃（建议改用 `muse-ember-1.1`）；后者实测在 4096 / 16384 / 32768 `max_output_tokens` 下全部返回 `status=incomplete`（`incomplete_details.reason=max_output_tokens`，输出 token 全被 reasoning 占用、无文本），因此也无法计入结果。
- 仅 3 个合成 seed + 1 个真实场景，统计量有限；延迟受网络/服务负载影响，仅代表本次测量。结果缓存在 `model_bench_cache.json`，重跑 `--score-only` 不会重新调用 API。

