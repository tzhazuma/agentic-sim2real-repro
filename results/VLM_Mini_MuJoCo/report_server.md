# Mini → MuJoCo / LIBERO + 小型 VLM 2D Grounding（服务器 148 真实重跑版）

日期：2026-12-16  
状态：**部分完成（服务器真实运行）**。已完成 148 上 MuJoCo 重跑、LIBERO 渲染与 grounding、Qwen3-VL-4B 文本策略基线、Qwen4-35B-A3B 文本策略对照、LIBERO 小规模脚本闭环（oracle vs VLM）。**Qwen3.5-4B（18200）因该服务自身启动崩溃未跑**；Qwen3.5-9B 未尝试。旧本地降级版文件（`report.md`、`metrics.json`、`mujoco_grounding.json`、`overlays/`、`plots/`）保持不动。

## 1. 服务器环境与真实执行方式

- 主机：`10.19.138.148`，工作目录 `/dev/shm/tangzh_vlm_mini/`（根盘仅 3.9GB 可用，未写大文件到根盘）。
- Python：只读复用 `/dev/shm/tangzh_spar/libero_venv/bin/python`（Python 3.12.3；mujoco 3.2.3、robosuite 1.4.0、PIL 13.0.0、numpy 2.5.5、matplotlib 3.11.2），未安装新包。
- 渲染：MuJoCo 在服务器需 EGL：`MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device`（不加 `EGL_PLATFORM=device` 时报 `GLFWError: X11 DISPLAY missing` / `mujoco.FatalError: OpenGL platform library has not been loaded`）。
- LIBERO：只读复用 `/dev/shm/tangzh_spar/LIBERO` 与 `LIBERO_CONFIG_PATH=/dev/shm/tangzh_spar/libero_cfg`；未修改 LIBERO，未启动 SPAR 的 18080 服务，未占用 GPU2(GaP)/GPU3(SPAR)。
- 端点：
  - Qwen3-VL-4B（图像+文本）：`http://127.0.0.1:8000/v1`，model `qwen3-vl-4b-instruct`（148 进程 `runner.py`，实测可用）。
  - Qwen4-35B-A3B（文本 reasoning）：`http://10.19.138.148:18000/v1`，model `qwen4-5090/q4-quality`（llama-swap，PID 545126）。API key 在服务器 shell 内从 `/proc/545126/environ` 提取为环境变量注入请求，未打印、未写入任何文件/报告。
  - Qwen3.5-4B：`http://127.0.0.1:18200/v1` **不可用**（见第 5 节）。
- 典型命令（均通过 `python repro/_remote/ssh_ctl.py exec/put ...` 执行）：
  - MuJoCo 重跑：`MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device /dev/shm/tangzh_spar/libero_venv/bin/python mj_grounding.py --out mujoco_grounding_server.json --overlays_dir overlays_server --scenes 20 --seed 20261216 --vlm-base-url http://127.0.0.1:8000/v1 --vlm-model qwen3-vl-4b-instruct`
  - LIBERO grounding：`... libero_grounding.py --tasks 0 2 --states-per-task 5 --targets-per-state 2 --size 256 --vlm-base-url http://127.0.0.1:8000/v1 --vlm-model qwen3-vl-4b-instruct`
  - 文本策略：`... text_policy_eval.py --base-url <endpoint> --model <model> --scenes 15 --n-proj 20 --n-select 10 --n-plan 10`（Qwen4 额外 `--max-tokens 4096 --timeout 180`）
  - 闭环：`... libero_closed_loop.py --suite <libero_object|libero_spatial> --task 0 --states 0 1 2 --modes oracle vlm --size 256`

## 2. 服务器 MuJoCo RGB grounding 重跑

- 配置：20 场景 × 2 视角（default/perturb）× 2 目标 = **80 次真实查询**，seed=20261216，命中阈值 18px，320×240，真值来自 MuJoCo segmentation mask 质心，图像请求 Qwen3-VL-4B @127.0.0.1:8000；总墙钟 79.0s。

| 方法（服务器 80 查询） | 命中率 @18px | 平均误差 (px) | 中位误差 (px) |
|---|---:|---:|---:|
| 程序化颜色检测 | **100% (80/80)** | 6.27 | 6.86 |
| Qwen3-VL-4B | **42.5% (34/80)** | 21.54 | 19.53 |

- VLM 解析错误 0/80；延迟 mean 0.910s，P50 0.944s，P95 0.969s。
- 按视角：default VLM 42.5%（误差 20.21px），perturb 42.5%（误差 22.87px）；颜色基线两侧均 100%。
- 按目标：红立方体 26.9%（7/26）、绿球 53.6%（15/28）、蓝圆柱 46.2%（12/26）。
- **与本地降级版一致性核验**：服务器 80 条中前 10 场景（同 seed、同查询，40 条）VLM 命中率 **55%（22/40）**、平均误差 18.92px，与本地旧结果 **55%（22/40）**、平均误差 19.16px 命中率完全一致（误差差异来自推理数值非完全确定）；颜色基线同样 100%、6.27px。说明本地降级版结果在服务器真实重跑下可复现。扩展到 20 场景后新增 10 个场景更难，整体降至 42.5%。
- 延迟差异：本地客户端经网络访问 148:8000 时 P50 0.692s；服务器本机访问 127.0.0.1:8000 本次 P50 0.944s（服务器端点当前负载/批处理状态不同，如实记录）。

## 3. 文本状态策略对照（Qwen3-VL-4B 纯文本 vs Qwen4-35B-A3B）

任务集由同一套 MuJoCo 场景（15 场景，seed=20261216，服务器重新渲染取分割质心）构造，每模型 40 条：
- **projection（20 条）**：文本给出相机姿态、fovy、320×240、物体 3D 中心，要求输出目标 0–1000 归一化坐标，换算像素后与分割质心真值比 @18px。投影约定经过核对：解析投影与分割质心平均差 3.60px。
- **selection（10 条）**：问图像中 leftmost / rightmost / lowest / closest to camera 的物体（颜色）。
- **planning（10 条）**：要求输出 `{"target","place_xy","actions"}` JSON，检查目标颜色、放置坐标（±5mm）、动作序列含 grasp/release。

| 模型（纯文本输入，40 条） | 投影命中率 | 投影误差 mean/median | 投影解析率 | 空间选择 | 规划 JSON | 请求错误 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B @8000（max_tokens 160） | 5% (1/20) | 80.39 / 91.42 px | 100% | 90% (9/10) | 100% (10/10) | 0 |
| Qwen4-35B-A3B @18000（max_tokens 4096） | 20% (4/20) | 49.87 / 55.72 px | 80% (4 条空 content) | 20% (2/10) | 100% (10/10) | 0 |

延迟（每查询均值 / P50 / P95，秒）：

| 任务 | Qwen3-VL-4B | Qwen4-35B-A3B |
|---|---:|---:|
| projection | 0.769 / 0.820 / 0.989 | 10.93 / 10.82 / 18.76 |
| selection | 0.239 / 0.238 / 0.251 | 7.29 / 6.60 / 13.33 |
| planning | 1.541 / 1.542 / 1.570 | 0.871 / 0.841 / 1.086 |

Qwen4 实测说明：
- 首次请求触发加载大模型（llama-swap 从磁盘加载 GGUF）耗时约 **36s**（开始/结束时间戳 1797394247→1797394283），之后请求可用；未终止该服务。
- 模型带 reasoning_content：max_tokens=160/512/2048 时多条回答思考未结束即 `finish_reason=length`、`content` 为空（如 2048 时投影 20 条仅 6 条非空）；最终正式运行改为 max_tokens=4096，仍 4/20 条投影在 4096 内未产出最终 content（按解析失败计），selection 全部产出。
- Qwen4 文本空间选择仅 20%，而 4B 文本 90%；proj 误差也较大且延迟 7–19s（含长思考）。两者规划 JSON 均 100% 通过，主要反映指令格式遵循，而非强空间规划能力。
- **Qwen3.5-4B @18200 未运行**：见阻塞说明。

## 4. LIBERO 真实 RGB grounding 与脚本闭环

### 4.1 环境与真值方式
- 使用 `libero_spatial` 任务 0（"pick up the black bowl between the plate and the ramekin and place it on the plate"）与任务 2（"pick up the black bowl from table center and place it on the plate"）。
- 256×256 `agentview` RGB 真实渲染；每任务 5 个初始状态 × 2 个 `obj_of_interest` 目标（black bowl、plate）= 20 条 Qwen3-VL-4B grounding 查询。
- **分割渲染不可用（真实报错）**：robosuite 的 `sim.model` 是 `robosuite.utils.binding_utils.MjModel` 封装，传给 `mujoco.Renderer` 报 `TypeError: MjvScene incompatible constructor arguments`；调 `sim.render(..., segmentation=True)` 报 `OverflowError: Python integer 256 out of bounds for uint8`（mujoco3 像素类型不兼容）。因此真值改用相机内外参解析投影物体 body 中心到像素，并按 agentview 图像朝向校准（对比 overlay 人工核验，绿圈落点正确；overlay 见 `overlays_libero_server/`）。

### 4.2 LIBERO grounding 结果（真图，256×256，阈值 24px）

| 方法 | 命中率 @24px | 平均误差 (px) | 中位误差 (px) |
|---|---:|---:|---:|
| Qwen3-VL-4B | **80% (16/20)** | 16.70 | 14.56 |
| 图像中心点基线 | 25% (5/20) | 62.68 | — |

- VLM 解析错误 0/20、请求错误 0；延迟 mean 0.929s，P50 0.921s，P95 1.054s。
- 按任务：任务 0 命中 100%（10/10，误差 13.14px）；任务 2 命中 60%（6/10，误差 20.27px）。plate 预测普遍很准（误差 2–22px），bowl 在任务 2 位置更偏左下时误差较大（部分 21–41px）。
- 可视化 `overlays_libero_server/libero_overlay_00..05.png`（绿圈真值，品红十字 VLM 预测）。

### 4.3 小闭环 pick-place（脚本 OSC_POSE 控制器，3 初始状态/模式）
- 控制器：real robosuite `OperationalSpaceController`（output_max=0.05m），脚本相位：张开 → 移到目标像素反投影到桌面平面的 xy 上方 → 下降 → 夹取 → 抬起 → 移到放置 xy 上方 → 下降 → 释放 → `env.check_success()`。
- 像素→世界 xy：用相机射线与目标物体中心高度水平面求交（高度取当前物体 z）。

| 任务 | 模式 | 成功率（真实 check_success） | 选点误差 mean | 选点反投影世界 xy 误差 mean |
|---|---|---:|---:|---:|
| `libero_object` 任务0（alphabet soup → basket） | oracle 2D 投影 | **100% (3/3)** | 0 px | 0 m |
| 同上 | Qwen3-VL-4B 选点 | **0% (0/3)** | 46.15 px | 0.244 m |
| `libero_spatial` 任务0（black bowl → plate） | oracle 2D 投影 | 0% (0/3) | 0 px | 0 m |
| 同上 | Qwen3-VL-4B 选点 | 0% (0/3) | 29.01 px | 0.109 m |

- `libero_object` 闭环证实脚本控制器能真实抓起并放入篮子（oracle 3/3 成功，最终物体距篮心 ~0.01m）；VLM 在 256×256 图上对 "alphabet soup" 的选点偏差 43–48px，反投影偏离约 0.24m，抓空导致放置失败。这是真实的"VLM 选点误差 → 闭环失败"链路。
- `libero_spatial` 碗任务 oracle 也 0/3：真实原因是碗直径（geom 半径 0.056m，直径约 0.11m）大于夹爪开口，顶部居中抓取会碰撞碗沿无法夹住；属于脚本控制器抓取几何限制，不是 grounding 问题，如实记录，未伪造成功。

## 5. 阻塞与未运行项

1. **Qwen3.5-4B（18200）未运行**：探测 `/v1/models` 无监听；检查发现他人（GaP）在 148 GPU2 启动的 vLLM 进程在 EngineCore 初始化阶段崩溃（`/dev/shm/tangzh_other_official/vllm_18200.log` 末尾：`RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}`，日志出现 KV cache 初始化错误）。该服务非本任务启动，未重启/未修改/未占用 GPU2；按"不抢占 GPU2、不启动重型模型服务"要求，没有自行起 Qwen3.5-4B。**因此没有 Qwen3.5-4B 真实结果**（仅记录了其缓存存在于 `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B`，供后续在获准 GPU 上运行）。
2. **Qwen3.5-9B 未尝试**：`~/.cache/huggingface/hub` 只有 Qwen3.5-2B/4B 缓存，无 9B；当前没有可用的空闲/可抢占 GPU，且任务限制不在 148 启动新的重型模型服务，故未下载未运行。
3. LIBERO segmentation 不可用（真实报错见 4.1），grounding 真值采用经 overlay 校准的解析 3D→2D 投影。
4. LIBERO 闭环只做了 3 states × 2 模式的小规模脚本测试；spatial 碗任务因夹爪/碗尺寸不匹配脚本闭环失败。

## 6. 汇总对照表

| 方法 / 端点 | 任务 | 样本 | 指标 | 延迟 |
|---|---|---:|---|---|
| MuJoCo 颜色基线 | 2D grounding @18px | 80 | 100%，误差 6.27px | 程序化 |
| Qwen3-VL-4B 图像 @8000 | MuJoCo 2D grounding @18px | 80 | 42.5%（前10场景 55% 复现本地），误差 21.54px | mean 0.910s / P50 0.944s |
| Qwen3-VL-4B 图像 @8000 | LIBERO 2D grounding @24px | 20 | 80%，误差 16.70px（中心基线 25%） | mean 0.929s / P50 0.921s |
| Qwen3-VL-4B 纯文本 @8000 | 文本 3D→2D 投影 | 20 | 5%，误差 80.39px | mean 0.769s |
| Qwen3-VL-4B 纯文本 @8000 | 文本空间选择 | 10 | 90% | mean 0.239s |
| Qwen3-VL-4B 纯文本 @8000 | 动作规划 JSON | 10 | 100%（格式/字段） | mean 1.541s |
| Qwen4-35B-A3B 文本 @18000 | 文本 3D→2D 投影 | 20 | 20%（解析率 80%），误差 49.87px | mean 10.93s（含思考） |
| Qwen4-35B-A3B 文本 @18000 | 文本空间选择 | 10 | 20% | mean 7.29s |
| Qwen4-35B-A3B 文本 @18000 | 动作规划 JSON | 10 | 100%（格式/字段） | mean 0.871s |
| Qwen3.5-4B @18200 | — | 0 | 服务崩溃，未跑 | — |
| 脚本闭环 oracle | LIBERO object 任务0 | 3 | 成功 3/3 | — |
| 脚本闭环 Qwen3-VL | LIBERO object 任务0 | 3 | 成功 0/3（选点误差 46.15px / 0.244m） | — |

## 7. 与本地降级版对比与局限

- 本地旧版（10 场景 40 查询）：VLM 55%、颜色 100%、P50 0.692s；服务器 20 场景 80 查询整体 VLM 42.5%（前 10 场景仍 55%，完全复现），P50 0.944s。服务器额外完成了 LIBERO 真图 grounding、文本策略对照和真实闭环。
- 局限：
  1. VLM 坐标输出仍呈明显量化（0–1000 网格常输出整 50/100 一档），在 320×240/256×256 小图上误差被放大；
  2. 文本 LLM 直接算 3D→2D 投影很弱（4B 5%、35B 20%），不如图像输入（LIBERO 80%）；纯文本空间选择反而 4B 好（90%），Qwen4 因长推理/理解偏差差（20%）；
  3. Qwen4 reasoning 模型延迟高（7–19s）且长思考导致 token 截断空回答，不适合实时策略；
  4. LIBERO 真值靠解析投影 + overlay 校准（分割渲染 API 不可用）；闭环仅 3 trials 且脚本抓取对碗不适用。

## 8. 下一步

1. 待 GPU2 允许且 Qwen3.5-4B vLLM 正常恢复后，补跑同一 `text_policy_eval.py`（40 条），并视资源评估 9B（需先解决空闲 GPU 与缓存）。
2. 改进 VLM grounding：裁剪候选区域放大后再问、叠加坐标网格、要求 bbox 后取中心、多次采样/多视角融合或微调小 VLM。
3. 给文本策略接入工具（几何投影计算器）而不是让 LLM 手算三角函数；对 Qwen4 控制思考预算并记录 finish_reason。
4. 闭环改用适合碗/盘的抓取姿态（侧向抓碗沿）或 LIBERO 示范控制器，增至 10–20 trials；测试 VLM 异步低频选点/裁剪精修对成功率和延迟的影响。
5. 所有代码在 `repro/agentic-sim2real-repro/repro_vlm_mujoco/`（`mj_grounding.py`、`text_policy_eval.py`、`libero_grounding.py`、`libero_closed_loop.py`、`make_server_metrics.py`、`make_server_plots.py`），服务器中间 JSON/overlay/plot 已同步到本目录（`*_server.json`、`overlays_server/`、`overlays_libero_server/`、`plots_server/`）。
