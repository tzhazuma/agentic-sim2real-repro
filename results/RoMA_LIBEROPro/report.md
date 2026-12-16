# RoMA-27B LIBERO-Pro 环境安装与真实评估报告（149 服务器）

日期：2026-12-17

## 结论

1. **LIBERO-Pro 环境安装成功**：独立 Python 3.11 venv 位于 `/data/tangzh/roma_libero_pro/sim_env`，LIBERO-PRO 固定在 commit `eafdb80`，6 个 cell 的 BDDL + `.pruned_init` 共 120 个文件全部下载完成；`robosuite==1.4.1`、`mujoco==3.2.7`、`bddl==3.6.0`、`torch 2.16.0+cpu`、`numpy 1.26.4` 可导入，仓库自带 `tests/test_libero_pro.py` 8/8 通过；EGL 离屏渲染实测可用并成功渲染出非黑图像。
2. **RoMA-27B vLLM 服务成功启动**：在 GPU2+GPU3 上以 TP=2 启动，端口 18100，模型权重每卡加载 25.6 GiB，加载耗时 727 秒，总启动到 `Application startup complete` 约 14 分 22 秒（受 sshfs 分片读取慢影响）；HTTP `/v1/chat/completions` 简单验证返回 HTTP 200 且 reasoning 正常。
3. **LIBERO-Pro 真实评估跑通**：
   - 单 episode smoke（`libero_spatial_swap/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl`, seed=1）：**success，6 turns，166 个物理控制步，总耗时 260.2s**（其中 LLM 148.1s，回合 step 1.48s，首次 reset 106.5s）。
   - 6 cell × 每 cell 第 1 个任务 × seed 1（共 6 episodes，官方协议参数 `temperature=0.3 / top_p=1.0 / top_k=-1 / max_tokens=4096 / max_turns=40 / reasoning_effort=medium / prompt=c1_nodone_think`，并发 2）：**3/6 成功（50.0%），0 errors**；成功的是 spatial_swap（8 turns）、object_swap（6 turns）、object_task（7 turns）；失败的是 spatial_task、goal_swap、goal_task（均打到 40 turns 上限 `turn_budget`）。
   - 141 个有效回合全部解析成功（valid 141/141），共发出 262 条原语命令，206 条成功执行（78.6%）；单回合 LLM 平均延迟 22.49s（中位 22.14s，P90 31.36s，最大 53.78s），仿真 step 平均 1.15s（中位 0.81s）。
4. 已停止自己启动的 vLLM 与 sim server 进程，GPU2/3 显存已释放回基线（826 / 18 MiB，为他人常驻进程）；未修改原有 `/dev/shm/tangzh_roma_149` 环境和 `复现结果/RoMA_27B_vllm/`，未做 git commit/push。

> 说明：本次 6-cell 评估每 cell 只跑了 1 个任务 1 个初始状态，是流程验证规模，不能与官方 3,000 rollout（57.0%）直接比较成功率。

## 一、LIBERO-Pro 环境安装（/data/tangzh）

所有新文件都放在 `/data/tangzh/roma_libero_pro/`，缓存/临时目录按约定指向 `/data/tangzh/{tmp,pipcache,hf,uvcache,cache}`，未写 `/home`、`/` 或 `/dev/shm`。

### 1. 目录与 repo 复制

```bash
mkdir -p /data/tangzh/roma_libero_pro/{logs,work} /data/tangzh/{tmp,pipcache,hf,uvcache,cache}
cp -a /dev/shm/tangzh_roma_149/repo /data/tangzh/roma_libero_pro/repo   # 24MB，保留原 repo 不动
```

### 2. 独立 Python 3.11 venv

使用的是已有 `/data/tangzh/uv_python/cpython-3.11-linux-x86_64-gnu/bin/python3.11`（Python 3.11.18），用 uv 创建带 pip/setuptools/wheel 的 venv：

```bash
uv venv --python /data/tangzh/uv_python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 \
  --seed /data/tangzh/roma_libero_pro/sim_env
```

### 3. 执行官方安装脚本（约 00:54–01:05，约 11 分钟）

```bash
cd /data/tangzh/roma_libero_pro/repo
nohup env TMPDIR=/data/tangzh/tmp PIP_CACHE_DIR=/data/tangzh/pipcache HF_HOME=/data/tangzh/hf \
  UV_CACHE_DIR=/data/tangzh/uvcache XDG_CACHE_HOME=/data/tangzh/cache \
  HF_ENDPOINT=https://hf-mirror.com PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  PYTHON=/data/tangzh/roma_libero_pro/sim_env/bin/python \
  LIBERO_PRO_DIR=/data/tangzh/roma_libero_pro/3rdparty/libero_pro \
  bash examples/eval/libero_pro/install_libero_pro.sh \
  > /data/tangzh/roma_libero_pro/logs/install.log 2>&1 &
```

安装脚本实际完成：
- 克隆 `Zxy-MLlab/LIBERO-PRO` 并 checkout 到 `eafdb809426b13153aa1e4c42d6601844217dfec`（`3rdparty/libero_pro/src`）；
- 安装 `torch 2.16.0+cpu`、`numpy 1.26.4`、`scipy 1.17.1`、`robosuite 1.4.1`、`mujoco`（随后手动降级，见下）、`bddl 3.6.0`、`gym 0.26.2`、`matplotlib 3.11.2`、`opencv-python 4.11.0.86` 等；
- `pip install --no-deps -e` 安装 `libero 0.1.0` 和 `roma-robotics 0.1.0`；
- 从 HF 镜像 `zhouxueyang/LIBERO-Pro` revision `c86fc3b8293185a6f373677018ff3e37f8391602` 下载 6 个 cell 的 `bddl_files` + `init_files`（每个 cell 10 个 `.bddl` + 10 个 `.pruned_init`，共 120 个文件，实测每个 cell 10/10）；
- 写入 `3rdparty/libero_pro/etc/libero/config.yaml` 指向 `/data/tangzh` 下的 bddl/init/assets。

磁盘占用：`3rdparty` 1013MB、`sim_env` 2.5GB、`repo` 24MB；`/data` 仍有约 400GB 空闲。

### 4. 安装后遇到的两个真实兼容问题及修复

1. **editable 安装后 `import libero` 失败**：LIBERO-PRO 的 `src/libero` 没有顶层 `__init__.py`，`pip install -e` 生成的 editable finder 只映射子包，直接 `import libero` 报 `ModuleNotFoundError: No module named 'libero'`。修复：在自建 venv 写入 `.pth` 指向源码根目录：
   ```bash
   echo /data/tangzh/roma_libero_pro/3rdparty/libero_pro/src \
     > /data/tangzh/roma_libero_pro/sim_env/lib/python3.11/site-packages/libero_pro_src.pth
   ```
   （同时创建了 config 里引用的 `datasets` 目录以消除警告。）
2. **mujoco 版本不兼容 robosuite 1.4.1**：官方脚本 `mujoco>=3.1` 默认装了 `mujoco 4.1.0`，reset 时报 `AssertionError`（`robosuite/utils/binding_utils.py:521 get_joint_qpos_addr`）。降到 `3.17.0` 仍复现（其 `mjtJoint` 枚举与 `numpy.int32` 的相等比较行为变化，`joint_type in (mjJNT_HINGE, mjJNT_SLIDE)` 为 False）。最终固定 **`mujoco==3.2.7`** 后正常。
   ```bash
   sim_env/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "mujoco==3.2.7"
   ```
3. **渲染后端**：机器无 `libosmesa`，使用 `MUJOCO_GL=egl`（系统有 Mesa/NVIDIA EGL）并设置 `MUJOCO_EGL_DEVICE_ID=0`。128×128 实测：`env created 8.95s`，front render 0.191s、mean=119.59/std=50.29；wrist render mean=128.22/std=61.21（非黑有效图像）。`.pruned_init` 可被 `torch.load` 读取，shape `(50, 92)`。

### 5. 验证结果

- `/data/tangzh/roma_libero_pro/work/smoke_import.py`：Python 3.11.18、libero（namespace，路径经 config 指向 `/data/tangzh/.../bddl_files`）、robosuite 1.4.1、mujoco 3.2.7、torch 2.16.0+cpu、numpy 1.26.4、roma 0.1.0、`OffScreenRenderEnv ok`。
- `python -m unittest tests.test_libero_pro -v`：**Ran 8 tests in 2.289s, OK**（含协议语法、manifest/summary CLI、并发评估、server 429/keepalive/world reuse 等，日志 `logs/test_libero_pro.log`）。
- 版本清单见 `work/env_versions.txt`，安装日志见 `logs/install.log`。

## 二、RoMA-27B vLLM 服务

### 1. 第一次启动失败（如实记录）

按原参数先试 `CUDA_VISIBLE_DEVICES=1,3`，启动时 GPU1 原本只有 16MiB，但加载过程中同一用户（tangzh）另一个进程 `basalt --serve`（pid 3142601）在 GPU1 上占用约 20.9GB，导致 Worker_TP0 在初始化模型权重时报：

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 170.00 MiB.
GPU 0 has a total capacity of 31.36 GiB of which 30.69 MiB is free.
Process 3142601 has 20.45 GiB memory in use.
```

没有杀该进程；改选当时空闲的 GPU2（826MiB，他人常驻）+ GPU3（16MiB）重试。失败日志保留在 `logs/vllm.log`。

### 2. 成功启动命令（GPU2,3，TP=2）

```bash
cd /dev/shm/tangzh_roma_149/repo
nohup setsid env PATH=/dev/shm/tangzh_roma_149/vllm_env/bin:$PATH \
  CUDA_VISIBLE_DEVICES=2,3 \
  MODEL=/dev/shm/tangzh_roma_149/models/RoMA-27B_fixed \
  SERVED_MODEL=h-siyuan/RoMA-27B TP=2 PORT=18100 HOST=127.0.0.1 \
  MAX_MODEL_LEN=24576 GPU_MEM=0.92 \
  XDG_CACHE_HOME=/data/tangzh/roma_libero_pro/cache_work \
  VLLM_CACHE_ROOT=/data/tangzh/roma_libero_pro/cache_work/vllm \
  TORCHINDUCTOR_CACHE_DIR=/data/tangzh/roma_libero_pro/cache_work/inductor \
  TRITON_CACHE_DIR=/data/tangzh/roma_libero_pro/cache_work/triton \
  TMPDIR=/data/tangzh/tmp \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh \
    --reasoning-parser qwen3 --mm-encoder-attn-backend TORCH_SDPA \
    --attention-backend TRITON_ATTN --enforce-eager --max-num-seqs 8 \
  < /dev/null > /data/tangzh/roma_libero_pro/logs/vllm_23.log 2>&1 &
```

- 启动时间线（`logs/vllm_23.log`）：APIServer 01:00:09 打印参数 → 每卡 `Model loading took 25.6 GiB memory and 727.3 seconds`（约 12 分 7 秒；16 个 sshfs 分片读取慢）→ 01:13:25 `Available KV cache memory: 1.82 GiB` → 01:14:22 `GPU KV cache size: 37,809 tokens` → 01:14:31 `Application startup complete`，总耗时约 **14 分 22 秒**。服务期显存 GPU2 约 28.0–29.8GB、GPU3 约 27.2–29.0GB（总 32.6GB）。
- HTTP 验证：请求 `/v1/chat/completions`（`What is 2+2? Answer in one word.`, temperature=0, max_tokens=32）返回 HTTP 200，`usage prompt_tokens=64 completion_tokens=32`，reasoning 为连贯英文（“We need answer user... Answer: 4 or four. One word”），因限制 32 tokens 在最终答案前被 length 截断；服务链路正常。

## 三、LIBERO-Pro 评估

### 1. 启动 sim server

```bash
cd /data/tangzh/roma_libero_pro/repo
nohup setsid env TMPDIR=/data/tangzh/tmp HF_HOME=/data/tangzh/hf XDG_CACHE_HOME=/data/tangzh/cache \
  PYTHON=/data/tangzh/roma_libero_pro/sim_env/bin/python \
  LIBERO_CONFIG_PATH=/data/tangzh/roma_libero_pro/3rdparty/libero_pro/etc/libero \
  BDDL_ROOT=/data/tangzh/roma_libero_pro/3rdparty/libero_pro/src/libero/libero/bddl_files \
  PORT=8080 HOST=127.0.0.1 WORKERS=2 EPISODES_PER_WORKER=2 \
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  LOG_DIR=/data/tangzh/roma_libero_pro/logs/sim \
  bash examples/eval/libero_pro/run_sim_server.sh \
  < /dev/null > /data/tangzh/roma_libero_pro/logs/sim_server.log 2>&1 &
```

`/health` 返回 `status=ok, benchmark=libero_pro, workers=2, alive=2, capacity=4`。首次构建 MuJoCo world 的 `reset_s=106.53`（含 worker 首次 import libero/robosuite/torch 与 EGL 初始化），后续换任务 reset 5–26s，缓存命中时更快。

### 2. 单 episode smoke

任务：`libero_spatial_swap/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl`, seed=1；命令直接调用 `python -m roma.deploy.runner --spec ... --seed 1`（默认协议参数）：

- **结果：success，turns=6，outcome=success**；`total_seconds=260.216`，`llm_seconds=148.148`，物理控制步 `steps_used=166`；
- 6 个回合回复全部 `valid=true`，原文完整保存在 `work/smoke1/episode.json` 与 `logs/sim/06462492...jsonl`（首回合输出 `point down` + `move 17.1 20.6 -6.1`，末回合 `gripper open` 后 `reward=1.0`）；
- 首回合 sim step 1.48s，后续 0.4–1.2s。

### 3. 6-cell × 1 task × seed 1 评估

使用官方 `examples/eval/libero_pro/run_eval.sh`（`TASKS_FILE` 指向每 cell 排序第 1 个任务 × seed 1，共 6 条；`CONCURRENCY=2`；其余参数与脚本默认一致：`temperature=0.3, top_p=1.0, top_k=-1, max_tokens=4096, max_turns=40, reasoning_effort=medium, prompt_variant=c1_nodone_think`），完整耗时约 33 分钟（01:21–01:54）。

| Cell | 任务（seed=1） | 结果 | turns | LLM 时间 | 总耗时 | 物理步数 | 命令(成功/发出) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `libero_spatial_swap` | pick_up_the_black_bowl_between_the_plate_and_the_ramekin... | **success** | 8 | 217.8s | 244.7s | 166 | 11/11 |
| `libero_spatial_task` | pick_up_the_black_bowl_between_the_plate_and_the_ramekin... | failure (turn_budget) | 40 | 984.0s | 1033.5s | 1033 | 68/71 |
| `libero_object_swap` | pick_up_the_alphabet_soup_and_place_it_in_the_basket | **success** | 6 | 148.3s | 168.2s | 252 | 12/12 |
| `libero_object_task` | pick_up_the_alphabet_soup_and_place_it_in_the_basket | **success** | 7 | 178.3s | 191.9s | 249 | 17/18 |
| `libero_goal_swap` | open_the_middle_drawer_of_the_cabinet | failure (turn_budget) | 40 | 808.7s | 880.3s | 1093 | 58/74 |
| `libero_goal_task` | open_the_middle_drawer_of_the_cabinet | failure (turn_budget) | 40 | 833.7s | 922.5s | 2069 | 40/76 |

汇总（原始 `summary.json` / `libero_pro_report.json` / `stats.json`）：
- Overall：**3/6 = 50.0%**，0 errors，mean_turns=23.5，成功 episode 平均 7.0 turns；
- By suite：spatial 1/2 (50%)、object 2/2 (100%)、goal 0/2 (0%)；
- By perturbation：swap 2/3、task 1/3；
- 延迟（141 个有效回合）：单回合 LLM 平均 **22.488s**、中位 22.144s、P90 31.356s、最小 7.87s、最大 53.777s；单回合 sim step 平均 **1.154s**、中位 0.81s、最大 5.47s；成功 episode 总耗时平均 201.6s（168.2–244.7s），全部 6 条平均 573.5s；
- 动作解析：141/141 回合通过官方协议校验（valid rate 100%），未出现格式错误回合；262 条 primitive 命令中 206 条执行成功（78.6%），失败命令集中在 drawer 等复杂交互（goal 两个任务命令成功率较低）；goal_task 共执行 2069 物理步，可能与抽屉抓取/移动反复尝试有关。

### 4. 观察与未完成项

- 同一个 spatial_swap 任务在单 smoke 中 6 turns 成功、在 6-cell 批次中 8 turns 成功（temperature=0.3 采样随机性），均真实来自 `episodes.jsonl` / `sim` 日志，无人工修改。
- 只验证了每 cell 排序第 1 个任务的 1 个初始状态；没有跑完整 60-task smoke 或 3,000 rollout。要扩规模可复用同套环境与 `run_eval.sh`（支持 `--resume`，注意每 40-turn 失败 episode 会占用 15–25 分钟）。
- `libero_spatial_task` 与 `libero_goal_*` 失败是 `turn_budget`（40 turns），未进一步做失败原因逐回合人工分析；原始轨迹全部保留在 `episodes.jsonl` 与 `logs/sim/*.jsonl` 可供复查。
- 首次 vLLM 启动 OOM 已通过换卡规避；当前机器 GPU0/1 在本次评估期间被他人进程占用较多（GPU0 ~21.8GB、GPU1 ~22.2GB），未触碰他人进程。
- 已停止自己启动的 vLLM（pid 3148518/进程组）与 sim server（pid 3194968/进程组）；停后端口 18100/8080 释放，GPU2/3 显存回到 826/18 MiB。

## 四、产物清单

本地目录 `复现结果/RoMA_LIBEROPro/`：
- `report.md`、`metrics.json`、`slides_summary.json`
- `logs/`：`install.log`、`test_libero_pro.log`、`vllm_23.log`（成功启动）、`vllm.log`（首次换卡 OOM）、`sim_server.log`、`smoke_ep1.log`、`eval_6cells.log`、`sim/*.jsonl`（7 个 episode 的逐步 sim 日志，含 smoke 与 6-cell）
- `work/libero_pro_6cells/`：`tasks.jsonl`、`episodes.jsonl`（原始轨迹与逐回合 LLM 延迟）、`summary.json`、`libero_pro_report.json`、`stats.json`
- `work/smoke1/episode.json`（单 episode smoke 原始结果）
- `work/env_versions.txt`
- `scripts/`：`smoke_import.py`、`smoke_render.py`、`make_6cell_manifest.py`、`extract_stats.py`、`env_versions.py`、`monitor.py`、`debug_joint.py`

服务器端（149）：
- `/data/tangzh/roma_libero_pro/{sim_env,repo,3rdparty/libero_pro,logs,runs,work,cache_work}`（共约 4GB）
- 原 `/dev/shm/tangzh_roma_149/` 环境与权重未改动。
