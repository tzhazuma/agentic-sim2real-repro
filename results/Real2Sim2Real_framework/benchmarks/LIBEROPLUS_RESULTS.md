# LIBERO-Plus 实装与延迟感知协议实测

日期：2026-12-24　服务器：149（GPU0，`CUDA_VISIBLE_DEVICES=0`，`MUJOCO_GL=egl`）
仓库：`https://github.com/sylvestf/LIBERO-plus`（HF 资产 `Sylvest/LIBERO-plus`，`assets.zip` 6,395,849,578 字节）
策略与协议完全沿用 LIBERO-PRO 评测：`real2sim2real/r2s2r/benchmarks.py` 中的 `ScriptedPickPlacePolicy`（真值物体位置的脚本化 OSC 抓放）与 `run_episode`；新增服务脚本 `real2sim2real/server/bench_liberoplus_sim_server.py`（唯一新增的仓库文件，其余既有文件未改动）。

## 1. 安装结果（全部在 149 上实际完成）

| 项 | 路径 / 值 |
| --- | --- |
| 仓库 | `/data/tangzh/LIBERO-plus-main`（`main.zip` 37 MB，解压自 `sylvestf/LIBERO-plus` main 分支） |
| venv | `/data/tangzh/liberoplus_venv`（Python **3.11.18**，uv 创建） |
| 资产 | `/data/tangzh/LIBERO-plus-main/libero/libero/assets`（**9.5 GB** 解压后；README 要求解压到 `<repo>/libero/libero`） |
| 资产包 | `/data/tangzh/liberoplus_dl/assets.zip`（`unzip -t` 通过） |
| LIBERO 配置 | `/data/tangzh/r2s2r_bench/liberoplus_cfg/config.yaml`（`LIBERO_CONFIG_PATH` 指向；含 assets/bddl_files/init_states/datasets 路径） |
| 依赖 | `numpy==1.26.4`、`robosuite==1.4.1`、`mujoco==3.2.7`、`bddl==3.6.0`、`gym==0.26.2`、`opencv-python==4.11.0.86`、`Pillow`、`scipy`、`h5py`、`cloudpickle`、`easydict`、`PyYAML`、`ImageIO`、`termcolor`、`tqdm`、`hydra-core==1.2.0`、`matplotlib`、`wand==0.7.4`（见下）、`scikit-image==0.26.0`；`libero==0.1.0` 以 `uv pip install --no-deps -e /data/tangzh/LIBERO-plus-main` 安装 |
| 运行环境变量 | `LIBERO_CONFIG_PATH=/data/tangzh/r2s2r_bench/liberoplus_cfg PYTHONPATH=/data/tangzh/LIBERO-plus-main:/data/tangzh/liberoplus_dl/stubs MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0` |

实际踩到并解决的问题：

1. **包名/导入**：`setup.py` 包名同样是 `libero`，且仓库顶层 `libero/` 没有 `__init__.py`（PEP 420 命名空间包），editable finder 的 `MAPPING` 为空；因此必须设 `PYTHONPATH=/data/tangzh/LIBERO-plus-main` 才能 `import libero`，且绝不能与 LIBERO-PRO 的 `sim_env` 混用（独立 venv 已隔离）。
2. **`libero/libero/__init__.py` 交互阻塞**：`LIBERO_CONFIG_PATH` 下缺 `config.yaml` 时会调用 `input()` 询问数据集路径，无头服务会挂起；于是预先写了 `config.yaml`，并在服务端 `_ensure_libero_config()` 里自动补齐。
3. **磁盘**：`/home/tangzh` 所在根文件系统只剩 ~300 MB，uv 默认缓存把盘写满（`No space left on device`）；改 `UV_CACHE_DIR=/data/tangzh/uv_cache`（1.5 GB）后成功。pip 源改用 `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`（默认 PyPI 元数据解析卡住 >2 分钟）。
4. **assets.zip 嵌套路径**：zip 内实际路径为 `inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets/...`，直接解压到目标目录会多出一层 `inspire/`；解压后 `mv` 到 `<repo>/libero/libero/assets` 并删除空壳目录。包内同时包含 `new_objects/`、`textures/`、`scenes/`、`articulated_objects/`、`turbosquid_objects/` 等。
5. **wand / ImageMagick**：README 要求 `apt-get install libmagickwand-dev`，但本机无 root、apt 列表为空、系统无 `libMagickWand`。`env_wrapper.py` 仅在 import 时引用 `wand`（用于 Sensor Noise 的 motion blur），因此在 `/data/tangzh/liberoplus_dl/stubs/wand/` 放了一个最小 import stub（不改仓库文件），非噪声任务完全正常；**Sensor Noise 维度因缺 ImageMagick 未执行**。
6. **torch 不需要**：LIBERO-Plus 的 init 文件是 `torch.save` 的纯 numpy 数组（zip 内仅 `archive/data.pkl`，形状如 `(50,110)`），`libero.libero.envs` 不 import torch；服务端 `_load_init()` 先试 torch、失败则用 `zipfile+pickle` 读取，避免了 ~2 GB 的 CUDA 依赖（此前 torch 解析把 `nvidia-cudnn-cu13` 写入缓存导致爆盘）。
7. **init 状态映射**：严格复刻 `Benchmark.get_task_init_states` 的后缀规则：`_language_`/`_view_`/`_light_` 取前缀 base 的 `.pruned_init`，`_table_`/`_tb_` 去掉数字后缀，`_add_`/`_level` 用 `init_files/libero_newobj/<suite>/<task>.pruned_init`（仓库已带 4000 个 newobj init）。
8. **BDDL 真值目标**：服务端 `/reset` 新增从 BDDL `(:goal ...)` 中解析 `(In <obj>_1 basket_1_contain_region)` / `(On <obj>_1 plate_*)` 的 `goal_objects`（忽略 `floor_*_region` 初始摆放谓词），脚本策略按它选目标物。

## 2. 扰动维度与任务数（`libero/libero/benchmark/task_classification.json`）

4 个套件共 **10,030** 个任务：`libero_spatial` 2402、`libero_object` 2518、`libero_goal` 2591、`libero_10` 2519（另有 `libero_90` 90 个原始任务不在分类表中）。7 个扰动维度：

| 维度 | 总数 | spatial | object | goal | 10 | BDDL 文件名后缀 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Background Textures | 1,076 | 258 | 248 | 281 | 289 | `_table_N`（及 `_tb_N` 组合） |
| Robot Initial States | 1,550 | 350 | 398 | 409 | 393 | `_view_..._initstate_N`（`PandaN` 初始位姿） |
| Camera Viewpoints | 1,599 | 376 | 396 | 408 | 419 | `_view_<h>_<v>_<scale>_<rot>_<vert>_initstate_N` |
| Language Instructions | 1,537 | 390 | 354 | 410 | 383 | `_language_N` |
| Sensor Noise | 1,601 | 351 | 422 | 379 | 449 | `..._noise_N` |
| Objects Layout | 1,525 | 385 | 403 | 425 | 312 | `_add_N`（目标物移位 + 加入干扰物） |
| Light Conditions | 1,142 | 292 | 297 | 279 | 274 | `_light_N` |

此外 `bddl_files` 里还有 `_level1..5_sample1..4`（多维度组合）与 `_tb_N` 命名，均归入上表 7 类统计。

## 3. 真实延迟协议结果（实测，非估算）

配置：`offline` / `rt_1.0`，`think=0.1 s` 与 `1.0 s`，每条件 **4 回合**（seed 0–3，同任务各条件配对），`T_budget=20 s` 仿真时间，`chunk_steps=4`（0.2 s 动作块），控制频率 20 Hz。三任务并行跑在 3 个独立服务进程（端口 18091/18092/18093，GPU0）。策略为 `scripted_oracle_pick_place`（未改动）。

| 任务（`libero_object/`） | 扰动 | 协议 | think (s) | N | SR | AT-Score | 平均成功仿真时间 t* (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl` | 基线 | offline | 0.1 | 4 | **1.000** | **0.633** | 7.35 |
| 同上 | 基线 | rt_1.0 | 0.1 | 4 | **1.000** | **0.449** | 11.03 |
| 同上 | 基线 | rt_1.0 | 1.0 | 4 | **0.000** | **0.000** | – |
| `..._add_1.bddl` | Objects Layout | offline | 0.1 | 4 | **1.000** | **0.635** | 7.30 |
| 同上 | Objects Layout | rt_1.0 | 0.1 | 4 | **1.000** | **0.453** | 10.95 |
| 同上 | Objects Layout | rt_1.0 | 1.0 | 4 | **0.000** | **0.000** | – |
| `..._light_1.bddl` | Light Conditions | offline | 0.1 | 4 | **1.000** | **0.633** | 7.35 |
| 同上 | Light Conditions | rt_1.0 | 0.1 | 4 | **1.000** | **0.449** | 11.03 |
| 同上 | Light Conditions | rt_1.0 | 1.0 | 4 | **0.000** | **0.000** | – |
| **3 任务汇总** | – | offline | 0.1 | 12 | **1.000** | **0.633** | 7.33 |
| **3 任务汇总** | – | rt_1.0 | 0.1 | 12 | **1.000** | **0.450** | 11.00 |
| **3 任务汇总** | – | rt_1.0 | 1.0 | 12 | **0.000** | **0.000** | – |

逐回合细节（`liberoplus_episodes_*.json`）：离线每回合 37–38 次决策、146–150 个控制步，t*=7.3–7.5 s；`rt_1.0 think=0.1` 每回合 37–38 次决策、145–149 步，t*=10.95–11.25 s（每决策额外 0.1 s 仿真时间，约 +3.67 s）；`rt_1.0 think=1.0` 每回合 17 次决策、64 步即在 20 s 预算内耗尽（17 次决策 × 1.0 s 思考 = 17 s，加上 3.2 s 动作执行），4/4 超时。

### 与 LIBERO-PRO 基线对比（同一策略、同一协议、同 T_budget=20s）

| 协议 / think | LIBERO-PRO（`libero_object_swap`）SR / AT / t* | LIBERO-Plus（3 任务汇总）SR / AT / t* |
| --- | --- | --- |
| offline 0.1 s | 1.000 / 0.682 / 6.35 s | 1.000 / 0.633 / 7.33 s |
| rt_1.0 0.1 s | 1.000 / 0.525 / 9.50 s | 1.000 / 0.450 / 11.00 s |
| rt_1.0 1.0 s | 0.000 / 0.000 / – | 0.000 / 0.000 / – |

结论一致且可复现：仅把世界时钟从“冻结”切换为 1.0 倍实时，0.1 s 的小延迟不改变 SR，但 AT-Score 从 0.633 降到 0.450（成功时间 +50%）；1.0 s 思考延迟下 20 s 预算内仅够 17 次决策，SR 直接归零。LIBERO-Plus 的 AT 略低于 LIBERO-PRO，是因为其 base 场景的物体初始布局不同（t*=7.33 s vs 6.35 s），延迟效应本身的幅度（AT 降幅 0.183 vs 0.157；1.0 s 归零）与 LIBERO-PRO 一致。

## 4. 覆盖范围与未执行项（如实说明）

- **已做延迟扫描的扰动**：基线、Objects Layout（`_add_1`）、Light Conditions（`_light_1`）。
- **额外离线冒烟（seed 0 单回合）**：`table_1`（Background Textures）、`language_1`（Language Instructions）均 SR=1.0、t*=7.3 s，脚本从 BDDL 解析到目标物均为 `alphabet_soup`。这两个维度未纳入延迟扫描（时间预算）。
- **Camera Viewpoints / Robot Initial States 未跑通**：`_view_..._initstate_N` 是**虚拟 BDDL 名**（磁盘上没有对应 `.bddl` 文件），`env_wrapper.py` 会从传入路径字符串里解析 `_view_`/`_initstate_`/`_noise_` 并回退到 base bddl、按 `initstate_N` 选 `PandaN` 机器人。当前服务端按“文件存在”解析任务，因此 `/reset` 返回 HTTP 500 `bddl not found`（已验证）。修复只需在 `_resolve()` 中把虚拟名映射到 base bddl 并把虚拟文件名传给 `OffScreenRenderEnv`（约 5–10 行，未在本次时间窗内改动）。
- **Sensor Noise 未跑**：需要真实的 ImageMagick（`wand`），本机无 root、apt 无索引；仅留 import stub，噪声任务会报错，未纳入。
- 策略是使用真值物体位置的脚本化基线，用于隔离“时间协议”变量，绝对数值不代表 VLA 能力；思考延迟为确定性注入的仿真时间（每决策固定 `think_seconds`），非实测网络/推理墙钟延迟（与 LIBERO-PRO 报告口径一致）。
- 本文中全部数字来自本次 149 上真实运行的 `episodes_*.json` / `summary_*.json`，未做任何外推或编造。

## 5. 复现命令（149）

```bash
# 启动 LIBERO-Plus 仿真服务（端口 18091；另有 18092/18093 并行）
cd /data/tangzh/r2s2r_bench
LIBERO_CONFIG_PATH=/data/tangzh/r2s2r_bench/liberoplus_cfg \
PYTHONPATH=/data/tangzh/LIBERO-plus-main:/data/tangzh/liberoplus_dl/stubs \
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
setsid nohup /data/tangzh/liberoplus_venv/bin/python -u \
  real2sim2real/server/bench_liberoplus_sim_server.py --port 18091 > liberoplus_sim_server.log 2>&1 < /dev/null &

# 延迟协议评测（示例：Objects Layout 扰动）
/data/tangzh/liberoplus_venv/bin/python -u \
  real2sim2real/server/run_libero_latency_eval.py --port 18092 \
  --outdir results_liberoplus \
  --tasks libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_add_1.bddl \
  --protocols offline,rt_1.0 --think 0.1,1.0 --n-episodes 4 --seed-base 0 \
  --budget 20 --chunk-steps 4 --tag _add1
```

评测结束后已停止本次启动的 3 个仿真服务进程（18091/18092/18093；`pgrep -af bench_liberoplus` 为空）。

## 6. 本次产物

本地（`复现结果/Real2Sim2Real_framework/benchmarks/`）：`LIBEROPLUS_RESULTS.md`、`liberoplus_summary.json`（含安装信息、7 维统计、逐任务/汇总结果、对比）、`liberoplus_episodes_{baseline,add1,light1}.json`、`liberoplus_summary_{baseline,add1,light1}.json`、`liberoplus_initial_{baseline,add1,light1}.png`。
149：`/data/tangzh/r2s2r_bench/results_liberoplus/`、`/data/tangzh/r2s2r_bench/eval_{baseline,add1,light1}.log`、`/data/tangzh/r2s2r_bench/real2sim2real/server/bench_liberoplus_sim_server.py`、`/data/tangzh/liberoplus_dl/{assets.zip,main.zip,install*.log}`。

渲染帧（256×256，agentview，`/reset` 首帧）：

![LIBERO-Plus baseline][p_base]

![LIBERO-Plus add_1 Objects Layout][p_add]

![LIBERO-Plus light_1 Light Conditions][p_light]

> 基线场景；`add_1` 在左侧多了一个蓝盖酸奶盒干扰物（Objects Layout）；`light_1` 的整体光照呈蓝紫色偏移（Light Conditions）。

[p_base]: ./liberoplus_initial_baseline.png
[p_add]: ./liberoplus_initial_add1.png
[p_light]: ./liberoplus_initial_light1.png
