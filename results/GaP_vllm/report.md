# GaP 端到端 quickstart + 本地 VLM 端点复现报告

- 日期：2026-12-16
- 服务器：148（`10.19.138.148`，驱动 `570.211.01`，支持 CUDA 12.8；4×RTX 5090）
- 工作目录：`/dev/shm/tangzh_other_official`（`gap`、`open-robot-skills`）
- 本地归档：`C:\Users\tzh03\Downloads\复现结果\GaP_vllm\`
- 原则：只记录真实执行结果；未伪造 API key / HF token，未杀他人进程。

## 1. 结论摘要

| 目标 | 结果 | 说明 |
|---|---|---|
| 148 GPU2 启动 Qwen3.5-4B vLLM (18200) | **失败（未保留服务）** | vLLM 0.26.0 的 C 扩展链接 `libcudart.so.13`（`/usr/local/cuda-13.0`），而本机驱动 570 最高支持 CUDA 12.8；依次暴露 `<|image_pad|>` profiling、缺少 `ninja`、CUDA 13 驱动不兼容等真实错误 |
| 替代本地 VLM 端点 | **成功** | 使用 148 已部署 `http://127.0.0.1:8000/v1`（PID `3290785`，模型 `qwen3-vl-4b-instruct`，transformers 服务），文本与图像 chat 均已验证 |
| 修复 `uv sync --extra quickstart` 的 `nvidia-curobo` / setuptools 问题 | **成功** | 在项目 `.venv` 预装 `setuptools`+`wheel`，并补 `graph-as-policy -> gap` 符号链接后，`uv sync --extra quickstart` 返回 0，装齐 240 包（含 `torch 2.9.1`、`nvidia-curobo 0.8.0`、`mujoco 3.6.0`、`viser 1.0.30`、`libero`、`robosuite`） |
| 实际运行 `gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video` | **部分执行，最终被 gated SAM3 阻塞** | SIM/LIBERO 创建、5 个 tool bundle 启动、Grounding DINO 推理、VLM 锦标赛（通过本地 8000 端点）均成功；SAM3 加载 `facebook/sam3` 时 `GatedRepoError 403` 失败并进入 abort 恢复流程；`reward=0.0000 success=False` |
| graph_planner | **未端到端运行** | 与 `graph/` 共享同一 `target_sg` 感知子图，同样受 gated SAM3 阻塞；仅 `--validate-only` 通过（0 errors, 1 warning） |
| 静态验证 | **仍通过** | `graph --validate-only`: `OK: 0 errors, 0 warning(s)`；`graph_planner --validate-only`: `OK: 0 errors, 1 warning(s)`；`gap skills check`: `43 bundle(s): 43 PASS, 0 WARN, 0 FAIL` |

## 2. 本地 vLLM 端点（18200）启动尝试与真实错误

模型快照路径（已完整缓存 8.68 GiB）：
`/home/tangzh/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

使用解释器：`/home/tangzh/agilex-experiments/qwen35-2b/venv/bin/python`（vLLM 0.26.0），`CUDA_VISIBLE_DEVICES=2`，端口 `18200`，日志 `/dev/shm/tangzh_other_official/vllm_18200.log`。

按顺序尝试的真实命令与结果：

1. 默认参数启动：
   `CUDA_VISIBLE_DEVICES=2 nohup .../python -m vllm.entrypoints.openai.api_server --model <snapshot> --served-model-name qwen3.5-4b --host 0.0.0.0 --port 18200 --gpu-memory-utilization 0.80 --max-model-len 32768 > vllm_18200.log 2>&1 &`（PID 1925008 / APIServer 1925009）
   - 失败：`ValueError: Found 1 <|image_pad|> tokens in the text but no images were passed.`（多模态 encoder cache profiling 阶段）。进程退出，无服务。
2. 加 `--skip-mm-profiling`：
   - 失败：profiling/warmup 阶段 `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`（flashinfer sampler JIT 需要 ninja）。
3. 加 `VLLM_USE_FLASHINFER_SAMPLER=0` + `--skip-mm-profiling`：
   - warmup 通过，随后在 CUDA graph memory profiling 阶段失败：
     `CUDA error (.../flash_attn/src/hardware_info.h:26): CUDA driver version is insufficient for CUDA runtime version`。
   - 检查链接：`ldd vllm/_C_stable_libtorch.abi3.so` 显示依赖 `libcudart.so.13 => /usr/local/cuda-13.0/targets/x86_64-linux/lib/libcudart.so.13`；本机 `nvidia-smi` 显示 Driver 570.211.01 / CUDA Version 12.8，故 CUDA 13 运行时无法在该驱动运行。
4. 加 `--enforce-eager`（去掉 CUDA graph）重试：
   - 失败：模型 dummy forward 调用 vLLM 自定义算子时：
     `RuntimeError: do_init_device_vectors, /workspace/csrc/libtorch_stable/torch_utils.h:32, cudaGetDeviceCount failed: CUDA driver version is insufficient for CUDA runtime version`。

结论：该 venv 中的 vLLM 0.26.0 为 CUDA 13 构建，与 148 当前驱动 570.211.01（CUDA 12.8）不兼容，**未能保留可用的 18200 vLLM 服务**；最终一次失败日志见 `vllm_18200.log`。该 venv 中 `torch`（2.11.0+cu128）本身可用（`torch.cuda.is_available() == True`），问题在 vLLM 的 CUDA 13 扩展。

### 替代本地端点（实际用于 GaP）

- 端点：`http://127.0.0.1:8000/v1`，模型 `qwen3-vl-4b-instruct`，监听进程 PID `3290785`（`/home/tangzh/venv314/bin/python`；为 transformers 服务，不是 vLLM）。
- `curl /v1/models` 返回 `qwen3-vl-4b-instruct`；文本 chat 返回 `OK`；上传 1×1 PNG 的 image_url chat 返回 `Red yes`。
- GaP 环境变量：
  - `GAP_VLM_BASE_URL=http://127.0.0.1:8000/v1`
  - `GAP_VLM_MODEL=qwen3-vl-4b-instruct`
  - `GAP_VLM_API_KEY=local`（vlm bundle 仅在非空时发 Authorization 头；服务不需要真实 key）
- `gap check` 显示：`vlm: ... base_url=http://127.0.0.1:8000/v1, model=qwen3-vl-4b-instruct`（OK）。

## 3. 修复 `uv sync --extra quickstart`

### 问题与修复步骤
1. 原报错：`Failed to build nvidia-curobo ... setuptools.build_meta.prepare_metadata_for_build_wheel failed ... ModuleNotFoundError: No module named 'setuptools'`。原因：`gap/pyproject.toml` 设置了 `[tool.uv] no-build-isolation-package = ["nvidia-curobo"]`，uv 用项目 venv 构建 cuRobo，但 venv 内没有 setuptools。
2. 在项目 `.venv` 中预装 setuptools/wheel：
   `uv pip install --python .venv/bin/python setuptools wheel`（安装 setuptools 84.2.1、wheel 0.48.0、packaging 26.4；后续 `uv sync` 将 setuptools 调整到 82.0.1）。
3. 补目录名符号链接：`ln -sfn gap /dev/shm/tangzh_other_official/graph-as-policy`。原因：`open-robot-skills/pyproject.toml` 的 `[tool.uv.sources] graph-as-policy = { path = "../graph-as-policy" }`，而本目录 clone 名为 `gap`；不建链接时报 `error: Distribution not found at: file:///dev/shm/tangzh_other_official/graph-as-policy`。
4. 执行（缓存放 `/dev/shm`，清华镜像）：
   `cd /dev/shm/tangzh_other_official/gap && UV_CACHE_DIR=/dev/shm/tangzh_gap_uv UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync --extra quickstart`
   - 结果：**rc=0**，`Resolved 240 packages`，安装完成。关键包：`torch 2.9.1`、`nvidia-curobo 0.8.0`、`mujoco 3.6.0`、`viser 1.0.30`、`libero 0.2.0`、`robosuite 1.4.0`、`cuda-core 1.0.1`。`.venv` 约 8.3G。未修改 `pyproject.toml`。

### 各 tool bundle venv
执行 `gap skills install geometry grounding-dino sam3 vlm`：
- geometry：open3d / sklearn / cv2 可用。
- vlm：httpx / PIL 可用。
- grounding-dino 与 sam3：uv 默认解析到 `torch 2.12.0+cu130`（CUDA 13），验证 `torch.cuda.is_available() == False`；随后在两者 venv 中降级重装 `torch==2.9.1 torchvision==0.24.1`（+cu128），验证 `torch.cuda.is_available() == True`、`device_count()==4`。
- curobo bundle：将 `open-robot-skills/tools/curobo/.venv` 软链到 `gap/.venv`（已含 `nvidia-curobo 0.8.0`/torch 2.9.1+cu128）；验证 `uv run --project tools/curobo` 可 import torch/gap_core/trimesh。
- 运行时设置 `UV_NO_SYNC=1`、`UV_CACHE_DIR=/dev/shm/tangzh_gap_uv`，避免 `gap run` 在起 bundle 时重新 uv sync 下载新 cu13 包（首次未设置导致向 `/home/tangzh/.cache/uv` 下载，已清理本次新增缓存，根盘剩余约 2.7GB）。
- 需注意 `gap run` 默认会启动 curobo/geometry/grounding-dino/sam3/vlm 5 个 tool bundle（实测 5 个均成功注册工具：curobo 11、geometry 22、grounding-dino 1、sam3 6、vlm 2）。

### 环境小补丁
- `/tmp/robosuite.log` 属于其他用户（`qinbolin`），robosuite 导入时 `PermissionError`。已在本仓库 `third_party/robosuite/robosuite/utils/log_utils.py` 将硬编码路径改为 `f"/tmp/robosuite_{os.getuid()}.log"`（仅本地工作副本）。
- 下载 Grounding DINO 权重：直连 huggingface.co 超时（HTTP 000），改 `HF_ENDPOINT=https://hf-mirror.com` 成功下载 `IDEA-Research/grounding-dino-base`（1.8G）到 HF 缓存。
- 本地已有 `/home/tangzh/.cache/huggingface/token`，但 `facebook/sam3` 为 `gated: manual`，该 token 未获授权：带/不带 token 访问 `config.json` 均返回 403。

## 4. GaP quickstart 真实运行

公共环境：
```bash
cd /dev/shm/tangzh_other_official/gap
export UV_CACHE_DIR=/dev/shm/tangzh_gap_uv UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_NO_SYNC=1
export GAP_SKILLS_PATH=/dev/shm/tangzh_other_official/open-robot-skills
export GAP_VLM_BASE_URL=http://127.0.0.1:8000/v1 GAP_VLM_MODEL=qwen3-vl-4b-instruct GAP_VLM_API_KEY=local
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2
```

### 运行 1（run3，DINO 默认 cuda）
命令：
`timeout 180 .venv/bin/gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video --trace-dir /dev/shm/tangzh_other_official/gap_trace_run3`
- 日志：`gap_quickstart_run3.log`
- 真实过程：LIBERO 环境创建 → 5 个 tool bundle 启动 → `target_sg.observe` 成功 → `perceive_dino_vlm.py` 加载 Grounding DINO 权重 → DINO 推理 OOM：
  `OutOfMemoryError: CUDA out of memory ... GPU 0 has a total capacity of 31.37 GiB of which 6.19 MiB is free. Process 1965327 has 29.15 GiB memory in use.`（GPU2 被其他任务的 llama-server PID 1965327 占用；开始时 GPU2 空闲 2MiB，运行前已被占用，未杀该进程）。
- 结果：`FAILURE (exit=failure, 24.7s)`，`reward: 0.0000 success=False`，触发 abort 恢复动作 `robot.open_gripper`、`robot.go_home` 均 OK。

### 运行 2（run4，感知改 CPU 以绕过 GPU2 占用）
命令：
`GAP_DINO_DEVICE=cpu GAP_SAM3_DEVICE=cpu HF_HUB_OFFLINE=0 timeout 180 .venv/bin/gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video --trace-dir /dev/shm/tangzh_other_official/gap_trace_run4`
- 日志：`gap_quickstart_run4.log`；trace：`gap_trace_run4/`（`dag_trace.json` 25 nodes / 65 events，含 6 次 VLM query 的 request/response 与图像）。
- 真实过程：
  - LIBERO 环境创建成功（`libero_object_all_variance task=0`，robosuite 正常导入）；
  - 5 个 tool bundle 全部注册工具；
  - Grounding DINO 在 CPU 检测成功：原始 8 个框，containment-NMS 保留 7 个；
  - VLM 锦标赛通过本地端点完成：日志 `VLM tournament selected box 0 for 'blue and yellow alphabet soup can' from 7 detections`；trace 中 `target_sg.perceive/calls/001_query..006_query` 记录 A/B 比较（例如 response `{"text": "A"}`），证明实际调用了 OpenAI 兼容的 `vlm.query`；
  - 随后 SAM3 `sam3.segment_box` 加载模型失败：
    `GatedRepoError: 403 Client Error ... Cannot access gated repo for url https://hf-mirror.com/facebook/sam3/resolve/main/config.json. Access to model facebook/sam3 is restricted and you are not in the authorized list.`
    回退 `segment_text` 同样报 403，子图进入 `not_found` 路由 → abort。
  - 恢复动作 `robot.open_gripper`、`robot.go_home` 均成功；`FAILURE (exit=failure, 59.7s)`，`reward: 0.0000 success=False`。

### 静态验证（新完整环境复测）
日志：`gap_static_after_env.log`
- `gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --validate-only` → `OK: 0 errors, 0 warning(s)`，rc=0
- `gap run examples/libero_quickstart/graph_planner --validate-only` → `OK: 0 errors, 1 warning(s)`（同之前：union type hint 警告），rc=0
- `gap skills check` → `43 bundle(s): 43 PASS, 0 WARN, 0 FAIL`

### 与之前静态验证对比
- 之前（最小 venv）：仅能跑静态 CLI/validate/skills check；实际 sim 报 `ModuleNotFoundError: No module named 'viser'`。
- 现在：完整 `quickstart` 环境已装齐（包括 cuRobo），真实运行已推进到 **LIBERO sim + Grounding DINO + 本地 VLM 推理**，唯一未通过点是 gated SAM3 权重无法下载（403），以及运行时 GPU2 被其他任务占满导致 DINO 在 GPU 上 OOM（已用 CPU 绕开验证后续路径）。静态验证结果保持一致。

## 5. 阻塞点
1. **gated SAM3**：`facebook/sam3` 为 manual gated repo；本地 HF token 未获授权，`hf-mirror.com` 也返回 403，且本机/缓存中未发现 SAM3 权重。需要申请 `facebook/sam3` 访问权限或提供已授权 `HF_TOKEN` 后重新运行。
2. **vLLM CUDA 13 / 驱动 12.8 不兼容**：`/home/tangzh/agilex-experiments/qwen35-2b/venv` 的 vLLM 0.26.0 链接 CUDA 13 运行时，驱动 570 无法运行；需安装 CUDA 12.8 兼容的 vLLM wheel（或升级驱动）才能启动 18200 的 Qwen3.5-4B vLLM。本次用已部署的 8000 Qwen3-VL-4B 端点完成感知验证。
3. **GPU2 被其他进程占用**：运行期间 GPU2 被 PID 1965327（llama-server）占用约 29.15 GiB；未杀他人进程，改用 CPU 跑 DINO/SAM3 继续验证（SAM3 若获权重也需 GPU 空闲或 CPU 慢跑）。
4. `graph_planner` 依赖同一 `target_sg` 感知链路，受同一 SAM3 阻塞，未端到端运行。

## 6. 下一步
1. 获取 `facebook/sam3` 授权 token 后：`gap skills check --download`（或运行 quickstart 自动下载）预取 SAM3 权重，然后在 GPU2 空闲时重跑：
   `MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 UV_NO_SYNC=1 .venv/bin/gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video`
2. 若需 18200 vLLM：在独立 venv 安装与 CUDA 12.8 匹配的 vLLM 版本（例如 cu128 wheel）后，用 `--skip-mm-profiling`、`VLLM_USE_FLASHINFER_SAMPLER=0`（本环境无 ninja）重试；或直接复用 8000 端点。
3. 后续 `graph_planner`：SAM3 可用后按 README 用 `CUDA_HOME=/usr/local/cuda uv sync --extra grocery`/现有 venv（curobo 已安装）运行。

## 7. 归档文件
- `report.md`（本报告）
- `metrics.json`
- `slides_summary.json`
- `vllm_18200.log`（vLLM 18200 最后一次启动失败日志）
- `gap_quickstart_run3.log`（GPU2 OOM 运行日志）
- `gap_quickstart_run4.log`（SAM3 403 阻塞运行日志）
- `gap_static_after_env.log`（新环境静态验证日志）
- `gap_trace_run4/`（完整 DAG trace，含 VLM query 请求/响应图像）
- `gap_vllm_artifacts.tar.gz`（以上日志与 trace 打包）
