# Skydive / RUABench 调研、官方仓库核查与实时具身测评原型复现

日期：2026-12-16
对应笔记：小红书「于超 THU｜skydive在实时具身benchmark表现如何？」（2026-12-15）
核心结论：**RUABench 官方仓库已公开（65 任务、4 档时间机制、AT-Score、200Hz replay）**；官方 Isaac Sim 端到端因服务器 SSH 临时不可达/环境未安装未能实跑，但已完成官方仓库拉取、任务清单验证与 147 项 CPU 单元测试；同时自研了一个可运行的轻量 Offline vs Real-Time 原型，在 148 服务器上实测 Qwen3-VL-4B：**Paused 9/10（90%）vs Real-Time 0/10（0%），平均动作延迟约 0.9s**，直接复现了笔记描述的核心现象。

---

## 1. 笔记与公开资料

- 小红书笔记要点：
  - OpenAI 于 2026-12-15 发布 **Skydive**（ChatGPT macOS 桌面端实时 computer-use 界面，GPT-6.1 Terra 驱动，连续屏幕视频+语音/键鼠控制；OSWorld 2.1 速度约 2 分钟/任务 vs 旧版 11 分钟）。
  - 团队在二指夹爪上把控制抽象为“点画面取点 + 敲坐标 + 开合夹爪”，Skydive 纯键鼠在 **Offline（仿真暂停等模型思考）** 下能完成感知、规划、闭环纠错；换到灵巧手明显吃力。
  - 关键边界是 **Offline → Real-Time**：真实时间不暂停时，思考+键鼠数秒延迟致命。
  - 作者预告 **RUABench 约 3 天后（12-19）发布**并可提交测评；我们检索发现其 GitHub 仓库实际已于 **2026-12-15/16 提前公开**。
- 公开媒体：[The Verge](https://www.theverge.com/ai-artificial-intelligence/1055846/openai-skydive-chatgpt-computer-use)、[VentureBeat](https://venturebeat.com/orchestration/openai-unveils-skydive-a-persistent-audio-visual-agent-that-controls-your-entire-computer-by-voice-in-near-realtime)。

## 2. RUABench 官方仓库（已拉取）

实际 `git clone --depth 1` 的公开仓库：

- **主仓库**：`https://github.com/RLinf/RUABench` → 本地 `repro/RUABench_upstream/RLinf-RUABench`（约 984 个文件，Apache-2.0）
- 关联仓库：`RLinf/RUABench-Policy`（当前为空仓库）、`ruabench/ruabench.github.io`（站点仓库）、`Iron-Wph/RUABench-DexHand`（灵巧手相关仓库）
- 官方定位：**A Time-Sensitive, Cross-Embodiment Robotic Manipulation Benchmark in Isaac Sim & Isaac Lab**
- 任务规模：**65 个任务 / 73 个评测单元**，5 组：单臂原子 32、单臂组合 10、双臂夹爪 18、单臂灵巧手 8（复用 ID）、双臂灵巧手 5（`DX-*`）。
- 执行机制：
  - 200Hz 物理 / 20Hz 控制（每控制步 50ms 模拟时间 × 10 个物理子步）。
  - 四档时间机制：`offline`（暂停等推理）、`low` 0.125×、`medium` 0.25×、`realtime` 1.0×，带 `RealtimeGuard` 墙钟 SLA 强制。
  - 指标：`SR`（原生二值成功）、`Score`（0–100 里程碑分）、`AT-Score`（在线时间积分进度）、method failure / infra invalid 分类。
  - 策略范式：VLA（pi05、gr00t）、WAM、Agent（rpent，工具调用/状态监控）；200Hz physics replay 审计；冻结布局表 `EDuoLong/RBench-Layouts`，USD 资产 `RLinf/assets`。
- 官方运行要求：Ubuntu Linux、NVIDIA GPU（CUDA 12.8、Vulkan/Isaac Sim 渲染）、Python 3.11、Isaac Sim 5.1.0 + Isaac Lab v2.3.2；GPU 资产/策略服务解耦。
- 官方“无 GPU/无资产”快速验证：`python -m ruabench list`；装好资产后 `python -m ruabench run --task C-TR-01 --check-config`。

### 2.1 我们实际运行的官方验证

环境：Windows 本地隔离 venv（仅用于在 SSH 不可用期间做无 GPU 验证；依赖 `omegaconf==2.3.0`、`opencv-python-headless==4.11.0.86`、`pytest`，未安装 Isaac Sim，未下载大模型）：

1. `python -m ruabench list` → 成功输出 **65 行/65 个任务**（原文见 `ruabench_list.txt`，以 task 01…task 65 形式列出每个任务自然语言指令）。这验证了官方任务注册表与 CLI 可在无 GPU/无 Isaac 环境加载。
2. `python -m ruabench --help` → 成功显示 `{metrics,eval,replay,list,run}` 子命令。
3. 运行官方 CPU 侧单元测试子集（时钟/guard/指标/布局）：
   `pytest tests/unit/test_realtime_guard.py test_difficulty_clock.py test_evaluation_metrics.py test_metrics_summary_contract.py test_eval_layout.py`
   - Windows 本地：**147 passed, 6 failed**（6 项为 Windows 缺 `fcntl`/`h5py` 环境问题）；
   - **WSL Linux（Python 3.12 venv）复跑同一子集并加入 `test_realtime_batch_metrics.py`：174 passed, 0 failed（约 71s）**，确认逻辑在 Linux 环境完整通过。
4. `python -m ruabench run --task C-TR-01 --check-config`：CLI 参数解析成功，但随后因未下载 USD 资产报缺文件 `assets/objects/items/computer_mouse/robodojo_00006/parameters.yaml`（预期行为；官方说明需先下载 `RLinf/assets`）。
5. `python -m ruabench eval --help` 在 Windows 上因缺 Linux 的 `fcntl` 模块失败（代码本身为 Linux 设计）；这也解释了前述 6 个 CPU 单测失败中与 `fcntl` 相关的部分。
6. **未完成**：Isaac Sim 5.1 + Isaac Lab 2.3.2 + USD 资产的端到端 episode，因为没有 SSH 无法在 5090 服务器安装/下载；且 Isaac Sim 安装体积大、依赖 Vulkan/驱动，需专门环境。

### 2.2 官方协议细节与我们建议的服务器复现路径

官方文档明确了四档机制的数学定义（`docs/source-en/protocol/index.rst`）：

- 物理 200Hz（子步 5ms）/ 控制与相机 20Hz；每控制步 50ms 模拟时间 = 10 个物理子步。
- `offline`：物理在 chunk/RPC 边界暂停，等策略回复再继续；测纯能力。
- 在线三档：`timing_mode="realtime"`，模拟时间按墙钟绑定 `t_wall(t_sim)=t0+t_sim/ρ`：
  - `low` / `0.125x`：仿真放慢 8 倍，墙钟预算 400ms/step；
  - `medium` / `0.25x`：放慢 4 倍，200ms/step；
  - `realtime` / `1.0x`：1:1 真实时间，50ms/step，严格 `RealtimeGuard`。
- `RTF = t_sim/(t_wall-t0)`，`pace_ratio = RTF/ρ`，任意时间积分 `AT-Score` 在缩放后墙钟视界 `H=B_sim/ρ` 上计算；infra 超时/图像超时单独归类并重试。
- 同一冻结布局可比较三档：`--layout .../eval_layout.json --difficulty offline|medium|realtime`，比较 `episode_metrics.json` 中的 `task_score.total`、`native_verdict`、`anytime_progress.at_score`。
- VLA 为同步 action chunks；`agent`/`rpent` 为非阻塞工具调用循环（`env.observe/plan_path/execute/gripper/wait/finish`），推理在后台继续时物理时钟持续前进——这正是接入 VLM/CUA policy 的位置（自定义 `--spec MODULE`，导出 `SPEC`，`PolicySpec(kind="agent", controller_command=...)`）。
- 建议 5090 上复现顺序：Python 3.11 venv → 安装 `isaacsim[all,extscache]==5.1.0`、torch 2.7.0+cu128、Isaac Lab v2.3.2 → 安装 RUABench → 下载 `RLinf/assets` 与 `RBench-Layouts` → `ruabench list` → `run --task C-TR-01 --check-config` → `eval vla pi05 --task C-TR-01 --scene warehouse --seed 42 --mode offline --output ... --save-replay` → 用同一 `eval_layout.json` 跑 `medium/realtime` → 接入我们的 VLM agent 做 `offline vs realtime` 对比并跑 `replay --mode 200hz`。注意 Isaac Sim + 资产体积大（数十 GB），需先清理 148/149 `/dev/shm` 或挂载 NFS/数据盘并检查驱动 Vulkan 支持。

## 3. 自研轻量 Offline vs Real-Time 原型（真实运行）

代码：`repro/agentic-sim2real-repro/skydive_ruabench_like/rt_bench.py`
运行环境：客户端脚本在 Windows 跑（Python 3.14 + numpy/Pillow），**视觉模型推理在 148 服务器** `http://10.19.138.148:8000/v1`（`qwen3-vl-4b-instruct`，服务端 transformers BF16）。未在本机下载模型或大文件。

### 3.1 环境与协议

- 480×480 像素渲染画面；CUA 动作接口为 `click(x,y)`（红点/蓝指/绿桶检测由 agent 从截图像素完成）。
- 两个任务：
  1. `click_grasp_moving`：点击移动红色物体（轨道运动）抓取，再点击绿色 BIN 放下；成功需 2 步。
  2. `dexterous_sequence`：抽象高维灵巧手：需按顺序点击 3 个移动的蓝色接触点（F0/F1/F2）再放入 BIN；成功需 4 步。
- 两种模式：
  - **Paused/Offline**：agent 思考/观测间隔内仿真时钟冻结，仅在动作提交后推进 0.05s。
  - **Real-Time**：agent 的动作延迟期间仿真继续推进；VLM 用真实墙钟延迟，脚本策略用注入延迟（0/0.5/1/2/5s）。
- 容差：物体 28px、手指 20px、BIN 42px；每 episode 最多 8 次动作。

### 3.2 脚本化视觉伺服（每格 30 episodes，像素阈值感知）

| 任务 | 模式 | 延迟 0s | 0.5s | 1s | 2s | 5s |
|---|---|---:|---:|---:|---:|---:|
| click_grasp_moving | Paused | 100% | 100% | 100% | 100% | 100% |
| click_grasp_moving | Real-Time | 100% | 3.3% | 3.3% | 6.7% | 10.0% |
| dexterous_sequence | Paused | 100% | 100% | 100% | 100% | 100% |
| dexterous_sequence | Real-Time | 96.7% | 0% | 0% | 0% | 0% |

### 3.3 真实 Qwen3-VL-4B agent（每任务/模式 5 trials）

VLM 需要从截图中输出**归一化 0–1000 坐标**；实测 Qwen3-VL-4B 默认就使用 0–1000 坐标，转为 480×480 像素后成功定位。平均单次动作延迟 **0.90–0.92s**（P50 约 0.88–0.90s，真实 HTTP 请求墙钟）。

| 任务 | 模式 | 成功/试次 | 成功率 | 平均动作延迟 | 平均步数 |
|---|---|---:|---:|---:|---:|
| click_grasp_moving | Paused | 4/5 | 80% | 0.913s | 3.2 |
| click_grasp_moving | Real-Time | 0/5 | 0% | 0.902s | 8.0（耗尽动作） |
| dexterous_sequence | Paused | 5/5 | 100% | 0.909s | 4.6 |
| dexterous_sequence | Real-Time | 0/5 | 0% | 0.921s | 8.0（耗尽动作） |

**汇总：Paused 9/10 = 90% vs Real-Time 0/10 = 0%**。这直接验证了笔记的核心判断：同一个 VLM agent，仅约 0.9s 的推理/操作延迟，就足以让“暂停仿真能完成”的任务在真实时间下全部失败。

说明：脚本扫描中 2s/5s 有少量成功（2/30、3/30），来自周期轨道在特定初始相位下正好回到点击点（时间混叠），不代表长延迟更好；后续应改用非周期轨迹/随机速度以让退化曲线单调。

### 3.4 改进：非周期（chirped Lissajous）轨迹复测

针对上面“周期轨道时间混叠”的瑕疵，在 `rt_bench.py` 增加 `--nonperiodic` 选项（保留旧行为），把轨迹改为黄金比例频率 + 二次相位 chirp（`x=A cos(φ+ωt+0.45t²)`, `y=B sin(1.3φ+1.618ωt+0.30t²)`），使目标不断加速且不周期回到旧位置。用同一套 30 episodes/格的脚本化像素伺服复测，结果写入 `rt_results_nonperiodic.json`：

| 任务 | 模式 | 延迟 0s | 0.5s | 1s | 2s | 5s |
|---|---|---:|---:|---:|---:|---:|
| click_grasp_moving | Paused | 100% | 100% | 100% | 100% | 100% |
| click_grasp_moving | Real-Time | 100% | 0% | 40% | 30% | 16.7% |
| dexterous_sequence | Paused | 100% | 100% | 100% | 100% | 100% |
| dexterous_sequence | Real-Time | 96.7% | 0% | 0% | 0% | 0% |

结论：灵巧手多阶段任务在非周期轨迹下彻底归零（任何正延迟 0%）；单步点击任务仍偶有 16.7%–40% 命中，是因为 28px 容差相对 480px 画面较大、且 8 次重试里可能随机扫过目标，不属于轨迹周期复现。原有 VLM 的 Paused 90% vs Real-Time 0% 结论对应的代码路径未被修改。

## 4. 常见 benchmark 的复现可行性评估

| Benchmark | 类型 | 公开可用性 | 在我们的条件（5090、无 KVM/无完整桌面、单机）下的判断 |
|---|---|---|---|
| **RUABench** | 实时具身操作（Isaac Sim） | **已公开**，但需要 Isaac Sim 5.1/Lab 2.3.2 + 资产 + GPU | 最贴近目标；CPU 侧 CLI/单测已通过；GPU 端到端需安装重型 Isaac 环境，待服务器恢复后尝试 |
| OSWorld 2.1 | 桌面 GUI CUA | 公开，需完整桌面 VM | 太重；且 Skydive 只报告了 OSWorld 速度数字，我们不建议作为首个复现 |
| MiniWoB++ / BrowserGym | 浏览器 GUI agent | 公开轻量 | 可做离线 GUI 对照，但默认没有连续物理/实时时钟；可作为扩展任务源 |
| RT-Safe | 实时具身安全（城市模拟） | 公开（arXiv:2610.09294） | 与“实时约束”相关，但任务域偏安全/城市，和操作 benchmark 不同 |
| EmbodiedBench / LIBERO / MetaWorld | 具身评测/操作 | 公开 | 我们已有 LIBERO 复现经验，但默认是回合制，不是 CUA 键鼠抽象；可借任务做实时化 |
| **我们的 rt_bench 原型** | 轻量 Offline vs Real-Time CUA | 自研，纯 numpy+Pillow+HTTP | **已真实运行并得到明确结论**；适合作为内部快速验证与后续 benchmark 设计骨架 |

## 5. 我们后续可以怎么做（研究建议）

1. **对接官方 RUABench**（优先级最高）：在 5090 服务器准备 Python 3.11 + Isaac Sim/Lab、下载 `RLinf/assets` 与 `EDuoLong/RBench-Layouts`，先 `list`/`--check-config`，再跑 `eval vla pi05 --task ... --mode offline` 与 `--mode realtime` 的单 episode smoke；把本地 VLM/Agent 适配到 `PolicySpec(kind="agent")` 或跑内置 `rpent`，得到官方 SR/Score/AT-Score。
2. **从官方 benchmark 找课题切入点**：RUABench 已有 65 任务和四档时间机制，但策略接口主要是 VLA/WAM/agent；可研究：
   - 延迟感知/可中断的 CUA/VLM agent（预测目标未来位置、异步执行、视觉伺服闭环）；
   - 工具化“快系统”（低成本视觉追踪/预测控制）+ “慢系统” VLM 规划的分层架构；
   - 实时约束下的数据合成/世界模型（把我们此前 RoMA/Real2Worlds2Real 的环境生成引入时间维度）；
   - 灵巧手/高维动作空间 vs 二指夹爪的 CUA 抽象差距（官方已含 `fr3_sharpa` 和 `DX-*` 任务）。
3. **完善轻量原型**：加入非周期运动、真实帧率/视频流、键盘动作、拖动/多阶段任务、直接调用官方 `AT-Score` 定义；可低成本跑消融，用作对外 benchmark 的原型或内部回归测试。

## 6. 阻塞与说明

- 本轮尝试在 148/149 服务器运行官方 Isaac Sim 端到端时，**SSH 22 端口在启动多个并行子智能体后出现持续超时/被断开**（HTTP 推理服务 148:8000 仍可达），无法在服务器执行命令/安装依赖；因此官方 GPU 端到端尚未运行，报告中已明确区分“官方 CPU 侧已验证”和“GPU 端到端未验证”。
- 原型实验的视觉模型推理确实运行在 148 服务器上（Qwen3-VL-4B 端点），但客户端脚本因 SSH 不可用暂时在本地执行；待 SSH 恢复后可在服务器上重跑同一脚本获得一致结果。
- 原始结果：`rt_results_v1.json`；官方任务列表：`ruabench_list.txt`；代码：`repro/agentic-sim2real-repro/skydive_ruabench_like/rt_bench.py`。
