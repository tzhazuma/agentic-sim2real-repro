# RoboSimStudio 更深入的 GPU vs CPU 对比复现报告

- 日期：2026-12-16
- 服务器：148（`10.19.138.148`），工作目录 `/dev/shm/tangzh_rss`，官方仓库 `/dev/shm/tangzh_rss/robosimstudio`
- GPU：物理 GPU0（`CUDA_VISIBLE_DEVICES=0`），RTX 5090 32 GB，Warp `1.18.0+cu12`（CUDA Toolkit 12.9 / Driver 12.8，通过 `PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site` 启用）
- GPU0 当时被其他用户服务占用约 11–12 GB（本任务仅在 GPU0 上共享运行，未杀任何进程）；本任务 Warp mempool 峰值约 51 MiB（256 世界批处理）
- 渲染器：`tiled`（`ovrtx` 未安装，故不是 RTX 光追）
- 说明：所有数字均来自本次 148 实测，未伪造；所有规模/吞吐都是明确标注的合成微基准，不等同于论文的 500-demos 完整流水线。

## 1. 复现环境与命令

GPU 环境：
```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site:/dev/shm/tangzh_rss/robosimstudio \
/dev/shm/tangzh_rss/robosimstudio/.venv/bin/python /dev/shm/tangzh_rss/deep_out/deep_bench.py \
  --device cuda:0 --part all --out /dev/shm/tangzh_rss/deep_out
```
CPU 环境（`CUDA_VISIBLE_DEVICES=` 隐藏 GPU，去掉 warp_cu12 PYTHONPATH）：
```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=/dev/shm/tangzh_rss/robosimstudio \
/dev/shm/tangzh_rss/robosimstudio/.venv/bin/python /dev/shm/tangzh_rss/deep_out/deep_bench.py \
  --device cpu --part all --out /dev/shm/tangzh_rss/deep_out
```
官方示例（无头运行，runner 将 `rss.view` 置为空函数，逐示例子进程 + 超时）：
```bash
# CPU
CUDA_VISIBLE_DEVICES= PYTHONPATH=/dev/shm/tangzh_rss/robosimstudio \
  .venv/bin/python deep_out/examples_sweep.py cpu 45
# GPU
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site:/dev/shm/tangzh_rss/robosimstudio \
  ROBOSIMSTUDIO_DEVICE=cuda:0 .venv/bin/python deep_out/examples_sweep.py cuda 75
```
脚本与原始数据均在 `raw/`（`deep_bench.py`、`diag_scaling.py`、`examples_sweep.py`、`run_example.py`、`deep_cpu_all.json`、`deep_cuda_0_all.json`、`examples_cpu.json`、`examples_cuda.json`、`cpu_all.log`、`gpu_all.log`、`diag_*.log`、渲染 PNG）。GPU 全部基准 `cuda:0 --part all` 用时 74.4 s（内核已基本命中缓存），CPU `--part all` 用时 47.1 s。

## 2. 单场景规模对比（CPU vs GPU）

场景：`cell="void"`、`MUJOCO_500HZ`（50 Hz 控制，10 substeps = 500 Hz 物理）、无机械臂、1/4/16/64 个 50 mm 立方体从不同高度带 yaw 落下、碰撞并落定；960×540 `tiled` 相机。每步为**控制步**（1/50 s），`run(100).sync()` 第一轮为预热后第一轮，第二轮取稳态。`build_s` 含首次遇到该场景变体的内核 JIT/缓存加载与 `warmup=True` 的 reset。

| 物体数 n | CPU build (s) | GPU build (s) | CPU ms/控制步 (第2轮) | GPU ms/控制步 (第2轮) | GPU/CPU 物理 (慢>1) |
|---:|---:|---:|---:|---:|---:|
| 1  | 1.77 | 3.11 | 0.942 | 1.995 | 2.12× 慢 |
| 4  | 0.42 | 5.35 | 1.226 | 1.894 | 1.54× 慢 |
| 16 | 0.63 | 9.02 | 2.269 | 3.520 | 1.55× 慢 |
| 64 | 1.10 | 5.97 | 6.315 | 84.70* | 13.4× 慢* |

\* n=64 的 GPU 结果受默认约束容量影响显著：`MUJOCO_500HZ` 默认 `nconmax=512, njmax=512`，64 个盒子同时落地触发 `nefc overflow - please increase njmax beyond 512`（本次日志约 1836 行相关警告），GPU 出现退化。补充诊断（同一场景）：
- GPU n=64 默认 njmax=512：69.1–75.0 ms/控制步（另一轮 84.7 ms），有 overflow 警告；
- GPU n=64 设 `njmax=nconmax=2048`：警告 0 行，**30.92 ms/控制步**，仍比 CPU（同诊断 4.14 ms/控制步）**慢约 7.5×**；
- GPU n=32 默认配置：7.09 ms/控制步，无警告；CPU n=64 默认配置：4.14 ms/控制步。
- 数值一致性：n=1/4/16/64 各规模 CPU/GPU 末态位置之和差异在 1e-5 m 量级（例如 n=64 第一个盒子末端位置 CPU/GPU 均约 -0.2625, -0.2625, 0.02499），但 n=64 的 GPU 默认 overflow 属于数值/性能异常需要调 `njmax`。

### 渲染（同一 n 场景，960×540 RGB，tiled）

| n | CPU 首帧 (s) | GPU 首帧 (s) | CPU 热帧中位数 (ms) | GPU 热帧中位数 (ms) | GPU 热帧加速 |
|---:|---:|---:|---:|---:|---:|
| 1  | 0.612 | 0.0937 | 191.6 | 1.136 | 168× |
| 4  | 0.402 | 0.0647 | 300.1 | 0.835 | 359× |
| 16 | 0.404 | 0.0800 | 299.7 | 1.180 | 254× |
| 64 | 0.498 | 0.0733 | 389.1 | 0.960 | 405× |

热帧 GPU 基本在 0.84–1.18 ms 平台，对物体数不敏感；CPU 为 192–389 ms。首帧 GPU 0.065–0.094 s（含首次渲染器构建/CUDA graph 捕获），CPU 0.40–0.61 s，GPU 约快 6–7×。

### 显存（Warp mempool，本进程）

| n | GPU mempool after run (MiB) |
|---:|---:|
| 1 | 0.16 |
| 4 | 0.36 |
| 16 | 0.71 |
| 64 | 2.44 |

`nvidia-smi` GPU0 总占用由外部基线约 11.7–12.0 GB 升到约 12.3 GB（以外部进程占用波动为主，Warp 自有分配见上表）。

## 3. 多世界批处理（`num_worlds`）与 GPU 交叉点

场景：`num_worlds` 份完全相同场景复制进一个模型，每世界 1 个 50 mm 立方体，100 控制步；`Scene(cell="void", physics=MUJOCO_500HZ).build(num_worlds=W, device=...)`。

| W（世界数） | 设备 | build (s) | 第2轮总 ms/控制步 | 每世界 ms/控制步 | 世界步/秒（第2轮） | Warp mempool (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CPU | 0.609 | 1.116 | 1.116 | 1062 | - |
| 4 | CPU | - | 拒绝 | - | - | - |
| 1 | GPU | 0.547 | 2.154 | 2.154 | 500 | 2.24 |
| 4 | GPU | 0.497 | 2.104 | 0.526 | 1968 | 2.86 |
| 16 | GPU | 0.508 | 2.179 | 0.136 | 7610 | 5.17 |
| 64 | GPU | 0.536 | 2.660 | 0.0416 | 24908 | 14.39 |
| 256 | GPU | 0.601 | 2.921 | 0.0114 | 89399 | 51.29 |

- CPU 对 `MUJOCO_500HZ` + `num_worlds=4` 直接报 `CannotReplicate: 'mujoco' steps 1 world on a CPU (MuJoCo's C library, one world), and num_worlds=4 was asked for`。CPU 只能单世界串行。
- GPU 的固定开销约 2.1 ms/控制步（CUDA graph 回放/同步 + 固定 kernel），W 从 4 到 256 总时间仅从 2.10 ms 增至 2.92 ms，吞吐近似线性扩展。
- **交叉点**：以 GPU 固定 ~2.1 ms/控制步 与 CPU 单世界 ~0.94–1.12 ms/世界/控制步 比较，按每世界成本 GPU 约 **W≥3–4 个世界**开始优于 CPU 串行（W=4 实测每世界 0.526 ms vs CPU 1.116 ms，已优约 2.1×；含构建则 W=4 时 GPU build 0.50 s vs CPU 串行 4×0.61≈2.4 s）。单世界场景（n=1…64）GPU 均未优于 CPU。
- 单场景物理结论与上次报告一致：极小场景 GPU 单步更慢（上次 hello_world 3.2 vs 1.0 ms/步；本次 n=1 2.0 vs 0.94 ms/控制步），GPU 优势在渲染和批处理。

## 4. 吞吐声明的小规模验证（合成 demo，不等同论文 500 demos）

论文/README 声明：500 demos in 4.2 min on one GPU（CPU physics + GL rendering），即平均 0.504 s/demo，包含真实任务、策略/采集与 GL 渲染。仓库中 `examples/07_policies/03_many_worlds.py` 使用 `RunnerFleet` + `num_worlds=16` 做 16 个并行世界策略评测，但本环境未安装 `[gap]`（graph-as-policy），该示例在 GPU 上以 `ImportError: the graph-as-policy runtime is not installed` 失败，无法直接复现策略级多世界；因此做了合成小规模吞吐实测：

每 demo = 单 50 mm 立方体落到地面，100 控制步（2.0 s 仿真时间），无机器人/策略/渲染/数据采集。
- CPU：每个 demo 独立 `build()` + `run(100).sync()`，串行。
- GPU：一个复制模型 `num_worlds=N`，一次 `run(100).sync()` 推进所有世界。

| N demos | 设备/模式 | build 总计 (s) | run 总计 (s) | wall 总计 (s) | wall/ demo (s) | run/ demo (s) | 世界步/秒 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10 | CPU 串行独立 | 4.462 | 0.875 | 5.338 | 0.5338 | 0.0875 | 1142 |
| 50 | CPU 串行独立 | 14.100 | 3.046 | 17.149 | 0.3430 | 0.0609 | 1642 |
| 10 | GPU 单模型批处理 | 0.981 | 0.210 | 1.192 | 0.1192 | 0.0210 | 4754 |
| 50 | GPU 单模型批处理 | 0.994 | 0.232 | 1.227 | 0.0245 | 0.00465 | 21520 |
| 100 | GPU 单模型批处理 | 1.021 | 0.268 | 1.289 | 0.0129 | 0.00268 | 37260 |

观察：
- 合成物理吞吐上，GPU 批处理比 CPU 串行 wall 快约 4.5×（10 demos）到 14×（50 demos，主要省掉 50 次重复 build）；N=100 时 CPU 未实际运行，不做等量外推断言。
- 论文 500 demos/4.2 min（0.504 s/demo）与我们的合成结果数量级差异来自工作负载不同：我们 50 个 GPU 合成 demo 仅 1.23 s（0.0245 s/demo）而且没有策略/渲染/图像保存，**不能用它验证或否定论文的 500-demo 流水线**；若仅做线性外推（未实测、假设场景/步数不变），500 个同构合成 demo GPU 约需 “0.6 s build + ~1.4 s run” 量级，但这不是论文结果。
- 与 README 描述“CPU physics + GL rendering”一致的方向是：单个简单刚体场景 CPU 物理本身很快，而 GPU 渲染极快；批处理/多世界可进一步摊薄 GPU 固定开销。

## 5. 物理参数扫描（CPU vs GPU 一致性）

设置：`cell="void"`, `MUJOCO_500HZ`, 12°（或指定坡度）固定斜面 + 50 mm 立方体，100 控制步 = 2.0 s；摩擦/质量/坡度通过 spec 构造；恢复系数通过 `Ref.tunables()` 的 `contact` writer 写入（写入均返回 True，但见下）。

### 5.1 12° 斜面摩擦扫描（静态阈值 tan 12° = 0.2126）

| mu | CPU dx (m) | GPU dx (m) | CPU 末速 (m/s) | GPU 末速 (m/s) | 定性行为 CPU/GPU |
|---:|---:|---:|---:|---:|---|
| 0.05 | 0.8037 | 0.8551 | 0.0 | 0.0 | 滑到底（落至地面）二者一致 |
| 0.10 | 0.6420 | 0.6958 | 0.0 | 0.0 | 滑到底 一致 |
| 0.15 | 0.6910 | 0.5630 | 0.0 | 0.0 | 滑到底 一致 |
| 0.20 | 0.4247 | 0.4296 | 0.4277 | 0.4583 | 正加速下滑 一致 |
| 0.25 | 0.0325 | 0.0327 | 0.0087 | 0.0153 | 基本静止 一致 |
| 0.30 | 0.0133 | 0.0144 | 0.0 | 0.0 | 静止 一致 |
| 0.50 | 0.0069 | 0.0071 | 0.0 | 0.0 | 静止 一致 |
| 0.80 | 0.0050 | 0.0050 | 0.0 | 0.0 | 静止 一致 |
| 1.00 | 0.0049 | 0.0049 | 0.0 | 0.0 | 静止 一致 |

- 分界完全一致：`mu<=0.20` 滑动，`mu>=0.25` 静止（与上次 8 组结果一致）。
- 静止区 dx CPU/GPU 差 ≤1.3 mm；滑动落到底后终点 dx 差最高 18.5%（mu=0.15），低 mu 终态对落地后碰撞/摩擦接触路径敏感（CPU 与 GPU 求解器实现差异），但物理分类相同。

### 5.2 坡度扫描（mu=0.30，静态阈值 tan θ = 0.30 → θ_c≈16.7°）

| 坡度 | CPU dx (m) | GPU dx (m) | CPU/GPU 定性 |
|---:|---:|---:|---|
| 5°  | 0.0014 | 0.0008 | 静止 / 静止 |
| 10° | 0.0069 | 0.0070 | 静止 / 静止 |
| 15° | 0.0578 | 0.0628 | 静止（小幅蠕动）/ 静止 |
| 20° | 0.6230 | 0.7674 | 滑到底 / 滑到底 |
| 25° | 0.7266 | 0.6196 | 滑到底 / 滑到底 |

分界一致；滑动终点 dx 差约 23%（20°）、15%（25°）。

### 5.3 质量扫描（12° 斜面，mu=0.20，滑动区）

| 质量 (kg) | CPU dx (m) | GPU dx (m) | CPU 末速 (m/s) | GPU 末速 (m/s) |
|---:|---:|---:|---:|---:|
| 0.02 | 0.4247 | 0.4303 | 0.4277 | 0.5071 |
| 0.10 | 0.4247 | 0.4333 | 0.4277 | 0.5150 |
| 0.50 | 0.4247 | 0.4312 | 0.4277 | 0.4947 |
| 2.00 | 0.4247 | 0.4318 | 0.4277 | 0.4865 |

CPU 结果严格质量无关（符合加速度与质量无关的期望）；GPU 出现约 1–2% 的质量相关离散（dx 0.4303–0.4333 m，末速 0.487–0.515 m/s），属于数值求解差异。

### 5.4 恢复系数扫描（球从 0.35 m 落到顶面 z=0.05 m 的 slab）

对 `restitution ∈ {0.0, 0.3, 0.6, 0.9}`，通过 `slab`/`ball` 的 `Ref.tunables()` contact `restitution` 字段写入，四个值两者 `tunable_write` 均返回 `{"slab": True, "ball": True}`。

结果：**CPU 与 GPU 在四个 restitution 下轨迹完全相同、均无弹跳**，z 每 10 步序列相同：
`[0.3478, 0.1104, 0.0750, 0.0750, ...]`，终值 CPU 0.074981794 m，GPU 0.074981779 m（差 4.5e-8 m）。说明在当前 `MUJOCO_500HZ`/Newton-MuJoCo 路径中，该 restitution tunable 写入虽然报告成功，但没有改变接触响应（两种设备一致地“无效”），不能据此声称恢复系数已正确生效；这是功能/映射层面的发现，不是 CPU/GPU 分歧。

### 5.5 GPU 数值警告

- `gpu_all.log` 中可见 **89 条** `linesearch iterations limit reached - please increase ls_iterations beyond 20`（主要来自摩擦/坡度小场景接触求解），以及 n=64 缩放场景默认 `njmax=512` 的 `nefc overflow` 大量警告；`cpu_all.log` 中警告 0 条。
- 将 n=64 GPU 场景 `njmax=nconmax=2048` 后 NEFC 警告消失（0 行）。但 GPU 求解器在这些刚性接触场景仍比 CPU 慢（见第 2 节）。

## 6. 官方示例/复杂任务实测

方法：对仓库 16 个代表性官方示例做无头(subprocess)运行（`rss.view` stub 为空，逐示例超时；CPU 45 s，GPU 首次 75 s）。`08_demos/wipe_the_bar` 首次因 runner 未加脚本目录导致 `ModuleNotFoundError: bar`，修正 runner 后 CPU 与 GPU 均通过。

| 示例 | CPU | GPU |
|---|---|---|
| 00_getting_started/00_hello_world | 通过 7.5 s | 通过 10.1 s |
| 00_getting_started/01_core_concepts | 通过 9.1 s | 通过 41.1 s |
| 01_cloth/00_towel | 通过 17.8 s | 首次 75 s 超时（冷 JIT），缓存后重试通过 |
| 02_soft/00_sponge | 通过 12.0 s | 通过 42.1 s |
| 03_materials/00_rope | 通过 9.1 s | 首次 75 s 超时（冷 JIT/CoACD），缓存后重试通过 |
| 03_materials/05_paper | 失败：CPU 需 GPU（VBD 仅 CUDA） | 通过 59.3 s |
| 03_materials/10_cutting | 通过 35.8 s | 通过 31.4 s |
| 03_materials/11_granular | 失败：CPU 需 GPU（MPM 仅 CUDA） | 通过 65.1 s |
| 03_materials/12_liquid | 失败：CPU 需 GPU（MPM 仅 CUDA） | 通过 17.5 s |
| 03_materials/13_dough | 失败：CPU 需 GPU（MPM 仅 CUDA） | 通过 19.9 s |
| 03_materials/14_water | 失败：CPU 需 GPU（Genesis 仅 CUDA） | 失败：缺 `[genesis]`（genesis-world 未安装） |
| 04_extending/00_add_a_robot | 通过 8.5 s | 通过 10.3 s |
| 04_extending/02_suction | 通过 8.1 s | 通过 71.2 s |
| 06_tasks/02_episodes | 通过 7.2 s | 通过 12.3 s |
| 07_policies/03_many_worlds | 失败：CPU 不支持 num_worlds=16（CannotReplicate） | 失败：缺 `[gap]`（graph-as-policy） |
| 08_demos/wipe_the_bar | 通过（rc=0，60 s 超时内） | 首次 90 s 超时，缓存后重试 41 s 通过 |

合计：GPU 14/16 通过（2 个真实依赖缺失：water 缺 genesis、many_worlds 缺 gap）；CPU 10/16 通过（5 个仅 GPU 后端 + 1 个 CPU 不能复制世界）。球/布/绳/软体/切割/颗粒/液体/面团等复杂任务在 GPU 上大部分可成功构建；GPU 首次运行超时主要是 Warp 内核 JIT 与 CoACD/网格预处理，缓存后可运行。

## 7. 与之前报告/论文结论对比

- 与本地已有 `复现结果/RoboSimStudio/report_cuda128.md`：
  - 一致：极小单场景 GPU 单步慢于 CPU（上次 3.2 vs 1.0 ms，本次 2.0 vs 0.94 ms/控制步）；GPU 热渲染比 CPU 快两到三个数量级（上次 ~380×，本次 168–405×，本次 CPU/GPU 相机场景略不同）；摩擦 12° 静/动分界一致（mu<=0.20 滑、>=0.25 止）；GPU 日志有 linesearch 警告。
  - 扩展/新发现：单场景物体数增加到 16 仍 CPU 更快；64 盒时 GPU 默认 `njmax=512` 出现 NEFC overflow 性能退化（84.7 ms/步），提高 `njmax=2048` 后仍 30.9 ms/步，CPU 仅 4.14 ms/步；GPU 的真正优势在**多世界复制批处理**（W=4 起每世界成本优于 CPU 串行，W=256 达 8.94 万世界步/秒）和**热渲染**（0.8–1.2 ms）。
  - 参数扫描从单一摩擦扩展到坡度/质量/恢复系数；发现 restitution 在当前 MuJoCo 路径对 CPU/GPU 均无动态效果，GPU 质量扫描有 1–2% 数值离散。
- 与论文/README 的“500 demos in 4.2 min”（CPU physics + GL rendering）：
  - 本任务未能直接复现完整 demo 采集/策略流水线（缺 `gap` 额外依赖，且未跑 GL 渲染采集）；我们的合成 50 个单立方体 demo 在 GPU 上 1.23 s（不含渲染/策略），CPU 串行 17.15 s。方向上支持“CPU 物理对单刚体场景很快、GPU 渲染/批处理摊薄开销”，但**不能拿合成数据宣称验证了 500 demos/4.2 min**。

## 8. 阻塞、限制与下一步

- **真实依赖/平台限制**：
  - `14_water`：GPU 缺少 `genesis` extra（genesis-world wheel），未安装，未运行。
  - `07_policies/03_many_worlds`：缺 `[gap]`（graph-as-policy runtime）导致 GPU 也失败；CPU 端本身 `CannotReplicate`（MuJoCo C 只支持 1 世界）。
  - CPU 缺少 VBD/MPM/Genesis 路径，paper/granular/liquid/dough/water 在 CPU 上属预期拒绝（`CompositionError`）。
  - `ovrtx` 未安装，只有 `tiled` 渲染器；没有测 RTX 光追/GL 渲染。
- **本次实现的限制**：
  - 合成 scaling 是单场景单/多世界刚体，未包含机械臂/夹爪/软体/MPM 的规模扫描；软体/颗粒任务官方示例只用“能否构建”评估，未做 CPU/GPU 步时对比（CPU 多数不支持对应后端，不能公平 CPU/GPU 对比）。
  - GPU n=64 默认配置存在 `njmax` overflow；报告中同时给出了默认与 `njmax=2048` 修复后的真实数值，修复只是诊断实验（未修改仓库代码/默认配置）。
  - 时间数据受 148 机器共享影响（GPU0 同时有外部服务，CPU 计时可能受主机负载轻微影响）；所有运行均为 nohup/单独进程串行计时，未做多次独立重复统计（仅基准内两轮）。
  - 恢复系数在 `MUJOCO_500HZ` 下通过 tunable 写入未产生动态效果，需进一步查 Newton→MuJoCo 的 restitution/contact 参数映射或改用 asset/engine 级参数，本次未改仓库。
- **下一步建议**：安装 `[gap]` 后跑 `03_many_worlds.py` 真正 16 世界策略评测（验证吞吐/成功率随 GPU 批处理扩展）；安装 `ovrtx`/`rtx` 额外依赖对比 tiled vs RTX 渲染；对单场景多物体 GPU 瓶颈调 `njmax/nconmax`、`ls_iterations` 后重新测 MuJoCo-Warp 求解器扩展性；用 `rss.Env`/`RunnerFleet` 跑真实任务小批量（如 10/50 demos）并计采集全流程。

## 9. 产物

- 报告：`report.md`
- 指标：`metrics.json`
- 幻灯片摘要：`slides_summary.json`
- 原始数据/日志/脚本/渲染图：`raw/`（`deep_cpu_all.json`、`deep_cuda_0_all.json`、`examples_cpu.json`、`examples_cuda.json`、`cpu_all.log`、`gpu_all.log`、`diag_*.log`、`ex_*.log`、`scale_cpu_*.png`、`scale_cuda_0_*.png` 等）
- 服务器保留目录：`/dev/shm/tangzh_rss/deep_out/`（未修改已有 `/dev/shm/tangzh_rss/smoke_rss.py` 与本地 `复现结果/RoboSimStudio`）
