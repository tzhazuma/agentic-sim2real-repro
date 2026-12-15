# SPAR 复现收尾报告

日期：2026-12-15
服务器：`10.19.138.148`（通过 WSL ssh，账号 tangzh），工作目录 `/dev/shm/tangzh_spar`
原始结果 JSON：`eval_libero_spatial_t0_3tr.json`（本目录），服务/评测日志：`eval_spatial_t0_3tr_and_server.log`

## 1. 环境与模型

- 官方仓库：`/dev/shm/tangzh_spar/spar`（manyuan97/spar）
- 模型：`/dev/shm/tangzh_spar/models/SPAR-9B-RL-LIBERO-Fast/`
  - `model.safetensors` = 18,819,729,424 bytes，BF16，config 架构 `Qwen3_5ForConditionalGeneration`
  - 下载日志确认 9/9 文件完整（`logs/download_model2.log`，走 hf-mirror）
- 服务：`tf_server.py`（上一子智能体已写好），使用 `~/venv314/bin/python`（torch 2.11.0+cu128, transformers 5.9.0）加载模型，提供 OpenAI 兼容 `/v1/chat/completions`。
  - 由于 148 的 8000 端口已被他人服务占用，改在 `127.0.0.1:18080` 启动；GPU 用空卡的 **GPU3**（RTX 5090 32.6GB）。
  - 加载耗时 **8.4s**，`torch.cuda.memory_allocated` = **18.82 GB**（nvidia-smi GPU3 占用约 18.6GB）。
- LIBERO 仿真：`/dev/shm/tangzh_spar/LIBERO`，运行环境 `libero_venv`（Python 3.12.3）。
  - 已有：mujoco 3.2.3、robosuite 1.4.0、bddl 1.0.1、numpy、gym 等。
  - 本次补齐/修补：
    1. termcolor：复制系统 `/usr/lib/python3/dist-packages/termcolor.py` 到 `libero_venv` 的 site-packages（PyPI 超时，uv 缓存缺 wheel）。
    2. `robosuite/macros_private.py`：从同目录 `macros.py` 复制。
    3. robosuite 日志硬编码 `/tmp/robosuite.log` 被他人占用无权限，改为 `/dev/shm/tangzh_spar/robosuite.log`。
    4. torch：PyPI 下载超时/uv 反复拉 CUDA 依赖，改为直接从 `download.pytorch.org/whl/cpu` 下载 `torch-2.5.1+cpu-cp312-cp312-linux_x86_64.whl`（174.6MB）并 `--no-deps` 安装（sympy/filelock/jinja2 从 aliyun 镜像装）。
    5. matplotlib 从 aliyun 镜像安装（触发 numpy 升级到 2.5.5，实测仿真可运行）。
  - 渲染：`MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device`，官方默认 `camera_size=512`。

## 2. 实际执行的命令

启动服务（远程脚本已上传 `/dev/shm/tangzh_spar/remote_start.sh`）：

```bash
cd /dev/shm/tangzh_spar
nohup env CUDA_VISIBLE_DEVICES=3 \
  MODEL_PATH=/dev/shm/tangzh_spar/models/SPAR-9B-RL-LIBERO-Fast \
  SERVED_NAME=spar-9b PORT=18080 HOST=127.0.0.1 PYTHONUNBUFFERED=1 \
  ~/venv314/bin/python tf_server.py > logs/tf_server_18080.log 2>&1 &
```

协议 smoke test（官方 `OpenAIVLLMActionClient`，合成状态+灰度帧，fast 模式、BPE-safe JSON prefill、temperature=0、max_tokens=160）：

```bash
PYTHONPATH=/dev/shm/tangzh_spar/spar ~/venv314/bin/python /dev/shm/tangzh_spar/remote_client_test.sh
```

结果：`wall 4.25s`, `prompt_tokens=1014`, `completion_tokens=61`，返回
```json
{"arm": {"x": 4.1, "y": 0.7, "z": -0.4, "roll": 0.01, "pitch": -0.03, "yaw": 0.01}, "gripper": {"width": 0}}
```
经官方 `parse_and_validate_action` 校验通过。

LIBERO 闭环评测（官方 `examples/eval/eval_libero.py`，经远程脚本 `remote_eval2.sh` 执行）：

```bash
cd /dev/shm/tangzh_spar
export LIBERO_CONFIG_PATH=/dev/shm/tangzh_spar/libero_cfg
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device
export PYTHONPATH=/dev/shm/tangzh_spar/spar
libero_venv/bin/python spar/examples/eval/eval_libero.py \
  --backend http --base-url http://127.0.0.1:18080/v1 --served-name spar-9b \
  --mode fast --suites libero_spatial --task-ids 0 --trials-per-task 3 \
  --max-turns 35 --temperature 0.0 --no-uuid-image-cache \
  --libero-repo /dev/shm/tangzh_spar/LIBERO \
  --out /dev/shm/tangzh_spar/eval_outputs/libero_spatial_t0_3tr.json
```

## 3. 评测协议

- 官方 `eval_libero.py` 闭环：每轮将 7-DoF Panda 状态（arm x/y/z/roll/pitch/yaw + gripper width，cm/rad）和两路相机（agentview + wrist，512×512）发给模型，模型输出相对 setpoint 动作 JSON，由 `LiberoMotionController` 用 OSC PD 执行到目标或阻塞。
- 任务：`libero_spatial` task 0 — “pick up the black bowl between the plate and the ramekin and place it on the plate”。
- `trials-per-task=3`，`max-turns=35`，`temperature=0`，`MODE=fast`（零 CoT + JSON header prefill）。
- 成功判定使用环境原生 done & reward（`done and sum(rewards)>0`），每 trial 使用 LIBERO 第 trial 个初始状态。
- 偏差：因 transformers shim 未实现 vLLM 的 uuid 图像缓存，加了 `--no-uuid-image-cache`，历史图像每轮重发，prompt tokens 随轮次从 ~1k 涨到 ~10k。

## 4. 真实结果

| trial | 成功 | 轮数 | 执行物理步 | 平均延迟 |
|---|---|---|---|---|
| 0 | ✅ | 14 | 107 | 4707 ms |
| 1 | ✅ | 14 | 118 | 4674 ms |
| 2 | ✅ | 14 | 116 | 4910 ms |

- 汇总：**3/3 成功（100%）**，42/42 轮输出合法 JSON（0 解析错误）。
- 延迟：42 轮，warm P50 **4954.19 ms**，均值 **4763.50 ms**；服务端单次生成 52–61 tokens，单请求 3.6–6.1s（无 fused fast path，标准 torch 前向）。
- 墙钟：**221.9 s**（含仿真 reset/step 与首次编译）。
- 模型加载：8.4s；显存 18.82GB。

## 5. 阻塞点与偏差说明

1. 官方 serving 栈是 vLLM + RTX 5090D megakernel（含 FP8/FP4 混合、suffix speculation、vision compaction），本机无该环境；用 transformers BF16 OpenAI 兼容 shim 完成推理路径与官方客户端的真实联调。因此延迟不是官方 5090D 数字。
2. 148 的 8000 端口被其他用户服务占用，改用 18080；服务用 GPU3（32.6GB 中占 18.6GB）。
3. 未评测完整 LIBERO-2000（4 suites × 多任务 × 50 trials），仅跑通最小真实子集 1 task × 3 trials；成功率为真实测量，但样本量小、不能与论文基准直接对比。
4. 环境修补较多（termcolor/robosuite 日志路径/torch CPU 安装/matplotlib 升级 numpy），记录在 metrics.json 中；LIBERO 官方包未 pip install，而是通过 `--libero-repo` 路径注入。
5. 服务进程仍留在 148 GPU3 / port 18080（pid 约 369780），供后续复现继续使用。

## 6. 本地文件

- `report.md`（本文件）
- `metrics.json`
- `slides_summary.json`
- `eval_libero_spatial_t0_3tr.json`（官方原始输出）
- `eval_spatial_t0_3tr_and_server.log`（评测输出 + tf_server 请求日志尾部）
- 已删除临时文件 `model_tail.bin`（6.1GB）；保留 `repo/`、`get_tail.py`、`tf_server.py`。

## 7. 扩展评测（2026-12-15 18:45–19:18）

在最小复现（第 4 节，libero_spatial task0 × 3）基础上，沿用同一 `tf_server`（18080，GPU3，PID 369780，全程未重启）与官方 `eval_libero.py`，新增 7 个任务 × 3 trials，合并 task0 后共 **3 套件 / 8 任务 / 24 episodes**，协议保持 `MODE=fast`、`temperature=0.0`、`max-turns=35`、`camera_size=512`、`--no-uuid-image-cache`，每个任务独立输出 JSON（远程 `eval_outputs/<suite>_t<id>_3tr.json`，本地归档为 `eval_libero_<suite>_t<id>_3tr.json`）。

执行脚本：`remote_extended.sh`（上传至 `/dev/shm/tangzh_spar/remote_extended.sh`），日志 `eval_extended_spatial.log`、`eval_extended_other.log`。

### 任务级结果

| 套件 | task | 成功/试次 | 每试次轮数 | 物理步 | 延迟 P50 (ms) | 延迟均值 (ms) | 墙钟 (s) |
|---|---|---|---|---|---|---|---|
| libero_spatial | 0 | 3/3 | 14,14,14 | 107,118,116 | 4864.51 | 4763.50 | 221.9 |
| libero_spatial | 1 | 3/3 | 17,17,17 | 167,165,162 | 4769.98 | 4914.14 | 278.7 |
| libero_spatial | 2 | 3/3 | 16,16,16 | 137,141,134 | 4816.55 | 4761.50 | 254.5 |
| libero_spatial | 3 | 3/3 | 14,14,14 | 110,123,114 | 4773.03 | 4768.29 | 223.7 |
| libero_object | 0 | 3/3 | 20,20,20 | 166,171,164 | 5084.51 | 5084.83 | 328.0 |
| libero_object | 1 | 3/3 | 18,18,18 | 145,145,144 | 5046.80 | 5171.65 | 299.6 |
| libero_goal | 0 | 3/3 | 25,14,13 | 181,98,95 | 5156.64 | 5277.06 | 293.2 |
| libero_goal | 1 | 3/3 | 14,14,17 | 107,108,118 | 4565.26 | 4606.97 | 223.8 |

### 套件与总体汇总

| 套件 | 成功/试次 | 成功率 | 动作轮数 | P50 (ms) | 均值 (ms) | 墙钟 (s) |
|---|---|---|---|---|---|---|
| libero_spatial | 12/12 | 100% | 183 | 4780.21 | 4806.05 | 978.8 |
| libero_object | 6/6 | 100% | 114 | 5084.51 | 5125.96 | 627.6 |
| libero_goal | 6/6 | 100% | 97 | 4736.21 | 4966.19 | 517.0 |
| **总计** | **24/24** | **100%** | **394** | **4871.91** | **4938.04** | **2123.4** |

- 成功数：**24/24**（100%），0 失败、0 提前终止（end_reason 均为 success）。
- 轮数：每 episode 13–25 轮（min 13，max 25），394 个动作轮输出全部通过官方 `parse_and_validate_action`，**解析错误 0**。
- 延迟：394 轮，P50 **4871.91 ms**，均值 **4938.04 ms**，最小 2912.01 ms，最大 8287.05 ms（随 prompt tokens 每轮增长，历史图像重发）。
- 墙钟：8 个任务累计 **2123.4 s（约 35.4 分钟）**，不含原始 task0 之前的环境准备时间。
- 服务状态：`tf_server.py` PID 369780 全程在线，评测结束后仍运行于 `127.0.0.1:18080`（GPU3，`torch.cuda` 占用约 18.8GB）。

### 扩展评测文件

- `eval_libero_spatial_t0_3tr.json`（原有最小复现）
- `eval_libero_spatial_t1_3tr.json`、`eval_libero_spatial_t2_3tr.json`、`eval_libero_spatial_t3_3tr.json`
- `eval_libero_object_t0_3tr.json`、`eval_libero_object_t1_3tr.json`
- `eval_libero_goal_t0_3tr.json`、`eval_libero_goal_t1_3tr.json`
- `eval_extended_spatial.log`、`eval_extended_other.log`、`remote_extended.sh`

说明：仍为 LIBERO 子集评测（spatial 4/10、object 2/10、goal 2/10 任务各 3 trials），成功率为真实闭环测量，样本量仍小于论文 50 trials/task 协议，不能与论文基准直接对比。
