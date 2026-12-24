# Real2Sim2Real 外部基准适配层与延迟感知评测报告

日期：2026-12-24　运行环境：服务器 149（RTX 5090 × 4，本实验使用 GPU0），LIBERO-PRO 仿真 venv 为 `/data/tangzh/roma_libero_pro/sim_env`（Python 3.11、robosuite 1.4.1、mujoco 3.2.7、`MUJOCO_GL=egl`）。

## 1. 交付物与接口设计

新增模块（未改动任何既有模块）：

| 文件 | 说明 |
| --- | --- |
| `repro/agentic-sim2real-repro/real2sim2real/r2s2r/benchmarks.py` | 统一外部基准适配层：`BenchmarkAdapter` ABC、`LiberoProAdapter`（HTTP 客户端）、`ScriptedPickPlacePolicy`、`ProtocolConfig`、`run_episode` / `evaluate` / `summarize`、`at_score` |
| `repro/agentic-sim2real-repro/real2sim2real/server/bench_libero_sim_server.py` | 在 LIBERO-PRO venv 中运行的轻量 HTTP 仿真服务（`/reset` `/step` `/think` `/render` `/close`） |
| `repro/agentic-sim2real-repro/real2sim2real/server/run_libero_latency_eval.py` | 协议评测驱动，输出逐回合 JSON、汇总 JSON 与首帧 PNG |
| `复现结果/Real2Sim2Real_framework/benchmarks/{episodes.json,summary.json,initial_*.png}` | 本次真实运行结果与首帧渲染 |

`BenchmarkAdapter` 定义：`name`、`reset(seed) -> obs`、`step(action) -> obs`、`render() -> rgb uint8`、`is_success() -> bool`、`sim_time() -> float`、`set_sim_running(running)`、`simulate_think(seconds)`、`close()`。

时间协议语义（与 RUABench 在线档位同构）：

- `offline`：`simulate_think` 为空操作，策略思考期间世界冻结（经典仿真评测）。
- `rt_<rate>`：策略根据当前观测规划一个长度为 `chunk_steps` 的动作块后，仿真在“思考”期间以 `rate` 倍速推进 `think_seconds * rate` 秒（服务端 `/think` 以零位姿增量 + 保持夹爪指令推进物理步），随后执行的是基于思考前（stale）观测算出的动作块。`rt_1.0` 即世界按 1:1 实时推进。
- 指标：`SR` 为 `T_budget` 内成功；`AT-Score = success * max(0, 1 - t_success / T_budget)`（二值进度下的 RUABench anytime 积分）。本次 `T_budget = 20 s` 仿真时间，控制频率 20 Hz（`dt = 0.05 s`），每个决策执行 4 个控制步（0.2 s 动作块）。

## 2. LIBERO-PRO 实测结果

任务：`libero_object_swap/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl`（LIBERO-PRO 对象类 + swap 扰动格）。
策略：`scripted_oracle_pick_place` —— 确定性脚本化 OSC_POSE delta 抓放策略（用 `/reset` 返回的物体/篮子真值位置生成 8 个阶段的航点，不依赖视觉；夹爪采用 robosuite 约定 `+1=闭合, -1=张开`）。每条件 4 回合（seed 0–3，配对初始状态；该 `.pruned_init` 下 seeds 0–3 轨迹完全一致，故 4 回合结果相同）。

| 协议 | 思考延迟 (s/决策) | N | SR | AT-Score | 平均成功仿真时间 (s) | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| offline | 0.1（无效，世界冻结） | 4 | **1.000** | **0.682** | 6.35 | 4/4 成功，逐回合 t*=6.35 s |
| rt_1.0 | 0.1 | 4 | **1.000** | **0.525** | 9.50 | 4/4 成功；每决策额外消耗 0.1 s 仿真时间，约 28 次决策累计 +3.15 s |
| rt_1.0 | 1.0 | 4 | **0.000** | **0.000** | – | 4/4 超时；每决策消耗 1.0 s 仿真时间，约 17 次决策即耗尽 20 s 预算，而完成任务需 ~30 次决策 |

![initial frame][swap_png]

> 首帧渲染（256×256，agentview，由仿真服务 EGL 渲染）：LIBERO-PRO `libero_object_swap` 的 alphabet_soup 与 basket 位置被交换。另存 `initial_libero_object_task_alphabet_soup.png` 为 `libero_object_task` 格的首帧。

结论：在完全相同的策略与初始状态下，仅把世界时钟从“冻结”切换为“1.0 倍实时”，小延迟（0.1 s）不改变 SR 但把 AT-Score 从 0.682 拉到 0.525（成功时间 +50%）；1.0 s 的思考延迟使成功率从 100% 跌到 0%，复现了 RUABench 所强调的“推理延迟在动态/实时协议下会直接吞噬任务预算”的效应。

**第二个任务的尝试与发现**：在 `libero_object_task/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl` 上，离线 4 回合 SR=0。排查 BDDL 发现 LIBERO-PRO 的 `task` 扰动把目标谓词改成了 `(In cream_cheese_1 basket_1_contain_region)`，而语言指令仍是 “pick up the alphabet soup …” —— 这是 LIBERO-Pro 的语言/目标不一致扰动。把脚本目标改为 `cream_cheese` 后，夹爪未能抓起扁平盒状物体（仅在 can 上调过抓取高度，未针对盒体调参），离线仍为 0/4。因此该任务未纳入延迟对比，但确认了 `task` 扰动的真实语义，也说明适配层需要从 BDDL/服务端读取真实目标物体（已在服务端 `/reset` 返回 `goal_objects`）。

## 3. RUABench 官方时间协议与 AT-Score（源码核对）

核对来源：`/data/tangzh/ruabench_src`（README、`docs/source-en/protocol/index.rst`、`docs/source-en/protocol/metrics.rst`、`ruabench/runner/evaluation/metrics/anytime.py`）。

### 3.1 时钟与四档执行模式

- 物理 200 Hz（`dt_sim = 0.005 s`），控制与相机 20 Hz（`control_hz`、`camera_hz` 必须整除 `physics_hz`），每个控制 tick 10 个物理子步（`Δt_sim = 0.05 s`）。
- 在线模式下 `SimulationClock` 把仿真时间绑定到墙钟截止时间：`t_wall(t_sim) = t_0 + t_sim / ρ`（`ρ = time_scale`），并计算 `lag(t) = t_now - (t_0 + t_sim/ρ)`、`RTF = t_sim/(t_wall - t_0)`、`pace_ratio = RTF/ρ`。
- 档位（`DIFFICULTY_PRESETS` / `SPEED_ALIASES`，`docs/source-en/protocol/index.rst`）：

| 档位 | `timing_mode` | 速率 ρ | 每 1 s 仿真墙钟预算 | CLI |
| --- | --- | ---: | ---: | --- |
| offline | `offline` | 不定速（chunk 边界阻塞物理） | 无限制 | `--mode offline` / `--difficulty offline` |
| low（0.125x） | `realtime` | 0.125 | 8.0 s（400 ms/step） | `--mode realtime --time-scale 0.125` / `--speeds low` |
| medium（0.25x） | `realtime` | 0.25 | 4.0 s（200 ms/step） | `--mode realtime --time-scale 0.25` |
| realtime（1.0x） | `realtime` | 1.0 | 1.0 s（50 ms/step） | `--mode realtime --time-scale 1.0` |

- 在线模式下 chunk 边界不阻塞物理：策略推理期间沿用上一控制目标（hold），并受 `RealtimeGuard` 墙钟 SLA 约束；离线模式在 chunk 边界排空渲染器并阻塞到新动作块到达。异步 tool-use agent（`agent`/`rpent`）在首次 `env.observe` 后启动墙钟，规划与物理推进并发。

### 3.2 AT-Score 官方公式（`anytime.py` 逐行核对）

- 墙钟视野：`H = max_sim_time_s / time_scale`（`wall_horizon`）。
- 仅在 `(native_status, native_score, milestone_points)` 状态变化时记录事件 `{wall_s, sim_s, native_score (0..100 整数), points}`。
- 单调即时进度包络（0–100）：`new_height = 100`（若 `status == "success"`），否则 `new_height = max(prev_height, score, min(99, Σ_k peak_k))`，其中里程碑峰值 `peak_k` 仅当 `Σ_j p_{j,i} ≤ native_score_i` 时更新（结算不能凭空授予新里程碑）。进度 `p_i = new_height / 100 ∈ [0,1]`，初始为 0，右连续阶跃曲线。
- 面积与时序积分：

  `area_wall_s = Σ_i (p_i − p_{i−1}) · max(0, H − t_i)`，其中 `t_i = wall_s_i`、`p_0 := 0`；

  `AT-Score = area_wall_s / (100 · H) = area_wall_s / H ∈ [0, 1]`（等价于 `∫_0^H p(t) dt / H`）。
- 仅当回合有终局判定（`native_verdict` 非空且事件非空）时才计算并写出 `anytime_progress`，否则为 `null`（例如 agent 方法在 `offline` 档位省略）。排行榜的 `mean_at_score` 取三个在线档位（`low-0.125x`、`medium-0.25x`、`realtime-1.0x`）的均值。`verify_progress` 会用原始观测重算整条 trace 并做 sha256 校验。
- 我方 `benchmarks.py` 的 `at_score = success * max(0, 1 − t/T)` 是其“仅成功给 100、否则 0”的二值特例（成功发生在 t_success 时 area = 100·(H−t_success)）。

### 3.3 内置 PolicySpec 与未执行的官方在线回合

- 仓库内置 `PolicySpec`：`vla`（`pi05`、`pi05_wave01`、`gr00t`、`gr00t_wave01`）、`wam`（`fastwam`）、`agent`（`rpent`）；另有示例脚本策略 `zero_policy.py`（hold-pose `VLAAdapter`，`PolicySpec(kind="vla", name="hold-pose")`）。未发现官方随仓库发布的 scripted/demo-replay/启发式基线。
- 本次**未运行**官方 RUABench 在线回合：Isaac Sim 5.1 启动约 4–5 分钟/回合，且本次墙钟预算已超；`C-TR-01` 的离线 zero_policy 冒烟此前已通过（`/data/tangzh/ruabench/runs/ct01_hold`）。复现命令（GPU0）：

```bash
source /data/tangzh/ruabench/venv-isaac/bin/activate
cd /data/tangzh/ruabench_src
RUABENCH_USD_ASSETS=/data/tangzh/ruabench_assets/asset CUDA_VISIBLE_DEVICES=0 \
python -m ruabench eval --spec zero_policy --task C-TR-01 --scene warehouse --seed 42 \
  --mode realtime --time-scale 0.25 --output /data/tangzh/r2s2r_bench/rua_ct01_off  # 建议加 timeout
```

## 4. 其他外部基准调研与适配计划

（信息来源：官方 GitHub README / API、HuggingFace dataset API；未下载任何多 GB 数据集，未训练。）

| 基准 | 官方仓库 | 仿真后端 | 资产与规模 | 许可 | 公开性 | 接入 `BenchmarkAdapter` 的计划与工作量 |
| --- | --- | --- | --- | --- | --- | --- |
| **LIBERO-Plus** | https://github.com/sylvestf/LIBERO-plus （SII 镜像 `sii-research/LIBERO-plus`；社区分支 `odimm1128/LIBERO-plus_parc2026`） | MuJoCo + robosuite（LIBERO 分支，`pip install -e .` 直接替换原 `libero`；需独立环境，不能与 LIBERO-Pro 共存） | 10,030 任务，7 个扰动维度（layout/camera/robot init/language/light/background/noise）；HF `Sylvest/LIBERO-plus` 的 `assets.zip` 6.4 GB（数百新物体/纹理）；另有 RLDS/LeRobot 训练集（~Hy 级） | 仓库无 LICENSE 文件（GitHub API `license=null`）；HF 数据集标注 `license:mit` | 代码+资产+权重均公开 | 复用 `LiberoProAdapter` + `bench_libero_sim_server.py`，只需新建独立 venv 指向 LIBERO-Plus 资产、按 `task_classification.json` 选扰动任务；**0.5–1 人日**。阻塞：包名冲突需独立容器/venv、6.4 GB 下载 |
| **RoboTwin 2.0** | https://github.com/RoboTwin-Platform/RoboTwin （ICML 2026；XPolicyLab 子模块） | **SAPIEN**（需 Vulkan；官方评测为本地仿真器 + 远程策略服务器，`scripts/eval_policy.sh`） | 50 个双臂任务、5 种本体（Aloha-AgileX/ARX-X5/Piper/Panda/UR5-WSG）；HF `TianxingChen/RoboTwin2.0` 资产 `objects.zip` 3.74 GB + `embodiments.zip` 0.22 GB + `background_texture.zip` 10.97 GB ≈ **15 GB**；100K+ 预采集轨迹 | **MIT** | 代码/资产/数据公开 | 新写 `RoboTwinAdapter`（14 维双臂动作、SAPIEN 渲染），把 `simulate_think` 注入其仿真循环：思考期间保持上一动作并按 `rate` 步进物理；**2–4 人日**。阻塞：SAPIEN/Vulkan 容器环境、15 GB 资产、双臂 14-D 动作与 chunk 对齐、与 XPolicyLab 服务器协议适配 |
| **DOMINO** | https://github.com/H-EmbodVis/DOMINO （ECCV 2026） | SAPIEN（基于 RoboTwin 2.0 环境，WebSocket 分离仿真/策略） | 35 个**动态**任务、110K+ 专家轨迹；动态配置 `use_dynamic`/`dynamic_level`(1–3)/`dynamic_coefficient`；资产沿用 `TianxingChen/RoboTwin2.0`（~15 GB）；提供固定回合清单 `screen_episodes.py --episode_manifest` 做配对评测；另有 Manipulation Score 指标 | **Apache-2.0**（代码） | 代码/资产/数据公开 | 先落 RoboTwin 适配器，再对齐 DOMINO 的动态任务与 manifest；思考延迟在动态任务中直接产生物理后果（目标物移动），是延迟协议最理想的载体；**在 RoboTwin 基础上 +1–2 人日**。阻塞：同 RoboTwin，另需适配 WebSocket 策略服务器/动态配置 |

**推荐接入顺序**：

1. **LIBERO-Plus**（0.5–1 人日）：与已部署的 LIBERO-PRO 同一套 MuJoCo/robosuite 栈，复用现有服务端与客户端即可覆盖 7 类扰动，最快验证适配层通用性。
2. **RoboTwin 2.0**（2–4 人日）：解决 SAPIEN 容器与双臂接口，形成第二仿真后端，同时为 DOMINO 打底。
3. **DOMINO**（+1–2 人日）：继承 RoboTwin 适配器，用其动态任务与固定回合清单做严格的配对延迟评测（世界在思考时真实运动）。

## 5. 复现步骤

```bash
# 1) 启动 LIBERO-PRO 仿真服务（149，GPU0，端口 18090）
cd /data/tangzh/r2s2r_bench
LIBERO_CONFIG_PATH=/data/tangzh/roma_libero_pro/3rdparty/libero_pro/etc/libero \
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
/data/tangzh/roma_libero_pro/sim_env/bin/python -u \
  real2sim2real/server/bench_libero_sim_server.py --port 18090 > sim_server.log 2>&1 &

# 2) 运行延迟协议评测（offline vs rt_1.0，think=0.1/1.0，4 回合，T_budget=20s，chunk=4）
/data/tangzh/roma_libero_pro/sim_env/bin/python -u \
  real2sim2real/server/run_libero_latency_eval.py --port 18090 \
  --outdir /data/tangzh/r2s2r_bench/results \
  --tasks libero_object_swap/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl \
  --protocols offline,rt_1.0 --think 0.1,1.0 --n-episodes 4 --seed-base 0 \
  --budget 20 --chunk-steps 4
```

本地源码位于 `repro/agentic-sim2real-repro/real2sim2real/{r2s2r/benchmarks.py,server/bench_libero_sim_server.py,server/run_libero_latency_eval.py}`，149 上的同一份拷贝在 `/data/tangzh/r2s2r_bench/real2sim2real/`；评测结束后已停止自己启动的仿真服务进程。

## 6. 局限与说明

- 策略是使用仿真真值物体位置的脚本化 OSC 抓放基线，用来隔离“时间协议”变量；其绝对成功率不代表 VLA 能力，也不能与 LIBERO 排行榜数字直接比较。
- 思考延迟是**确定性注入的仿真时间**（每决策固定 `think_seconds`），不是实测网络/VLM 推理墙钟延迟；这样可复现且无抖动，但与真实 policy 端到端延迟仍有差异。
- 仅 1 个任务得到有效延迟对比（4 回合/条件）；第二任务因 LIBERO-Pro `task` 扰动把目标谓词换成了 `cream_cheese_1`（与语言指令不一致）而脚本基线离线 0/4，未纳入对比（详见第 2 节）。
- 除 `rt_1.0` 外，适配层也支持 `rt_0.25`、`rt_0.125`（与 RUABench 低/中档对应），本次未运行。
- RUABench 官方在线回合未执行（启动时间与墙钟预算），仅核对了源码/文档并记录了官方命令。

[swap_png]: ./initial_libero_object_swap_alphabet_soup.png
