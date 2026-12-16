# SPAR 扩展真实评测 + 5090D megakernel 调研报告

日期：2026-12-16
服务器：`10.19.138.148`（通过 Windows Bash + `ssh_ctl.py`），工作目录 `/dev/shm/tangzh_spar`
本次结果目录：本地 `复现结果\SPAR_extended\`；旧目录 `复现结果\SPAR\` 未修改。

## 1. 服务与环境

- 模型：`/dev/shm/tangzh_spar/models/SPAR-9B-RL-LIBERO-Fast`（`model.safetensors` 18,819,729,424 bytes，BF16，Qwen3_5ForConditionalGeneration）
- 服务：`/dev/shm/tangzh_spar/tf_server.py`，使用 `~/venv314/bin/python`（Python 3.14.8，torch 2.11.0+cu128，transformers 5.9.0）加载 BF16 模型并提供 OpenAI 兼容 `/v1/chat/completions`
- GPU：**148 GPU3**（NVIDIA GeForce RTX 5090，32607 MiB，空闲 2 MiB），未触碰 GPU0/1/2 上的其他进程
- 端口：`18080` 启动前确认空闲，无需换端口
- 启动命令：

```bash
cd /dev/shm/tangzh_spar
CUDA_VISIBLE_DEVICES=3 \
  MODEL_PATH=/dev/shm/tangzh_spar/models/SPAR-9B-RL-LIBERO-Fast \
  SERVED_NAME=spar-9b PORT=18080 HOST=127.0.0.1 PYTHONUNBUFFERED=1 \
  nohup ~/venv314/bin/python /dev/shm/tangzh_spar/tf_server.py \
  > /dev/shm/tangzh_spar/logs/tf_server_18080_new.log 2>&1 &
```

- 实测加载：**10.1s**，`torch.cuda.memory_allocated = 18.82 GB`；服务 PID `1923828`；`/v1/models` 返回 `spar-9b`。
- 评测环境：`/dev/shm/tangzh_spar/libero_venv/bin/python`，环境变量：
  `LIBERO_CONFIG_PATH=/dev/shm/tangzh_spar/libero_cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device PYTHONPATH=/dev/shm/tangzh_spar/spar`
- 协议保持：官方 `examples/eval/eval_libero.py`，`--backend http --mode fast --temperature 0.0 --max-turns 35 --no-uuid-image-cache`，`camera_size=512`。

## 2. 闭环 smoke（1 task × 1 trial）

先对 `libero_spatial` task 4 跑 1 trial 官方 `eval_libero.py`：

```bash
libero_venv/bin/python spar/examples/eval/eval_libero.py \
  --backend http --base-url http://127.0.0.1:18080/v1 --served-name spar-9b \
  --mode fast --suites libero_spatial --task-ids 4 --trials-per-task 1 \
  --max-turns 35 --temperature 0.0 --no-uuid-image-cache \
  --libero-repo /dev/shm/tangzh_spar/LIBERO \
  --out /dev/shm/tangzh_spar/eval_outputs/smoke_t4_1tr.json
```

结果：**success=True**，17 轮，执行 153 物理步，warm P50 **4635.94 ms**，墙钟 **90.0 s**（官方 summary wall）。据此估算 50 episodes 约 75 分钟，可在合理时间内跑完，因此直接执行目标上限 10 任务 × 5 trials。

（该 task/trial 后来在正式 5-trial 中重复运行，结果同为 17 轮 / 153 步 / success，仅延迟 p50 受并发负载影响为 5174.7 ms。）

## 3. 扩展评测：libero_spatial 全 10 任务 × 5 trials

脚本：`/dev/shm/tangzh_spar/remote_spatial5.sh`（本地副本 `remote_spatial5.sh`），串行跑 task 0–9，每任务 5 trials，每任务独立输出 `spatial5_t{id}.json`。运行时间 **2026-12-16 11:58:41 → 13:09:17**，实际墙钟 **4236 s（70.6 分钟）**。

### 任务级结果

| task | 成功/试次 | 每试次轮数 | 每试次物理步 | 动作轮数 | 延迟 P50 (ms) | 延迟 P95 (ms) | 延迟均值 (ms) | 墙钟 (s) | 解析错误 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 5/5 | 14,14,14,14,14 | 107,118,116,110,115 | 70 | 4931.39 | 6383.59 | 5005.86 | 387.2 | 0 |
| 1 | 5/5 | 17,17,17,17,19 | 167,165,162,165,170 | 87 | 4976.67 | 6785.27 | 5072.51 | 489.9 | 0 |
| 2 | 5/5 | 16,16,16,15,15 | 137,141,134,134,130 | 78 | 4182.43 | 6236.37 | 4339.93 | 379.8 | 0 |
| 3 | 5/5 | 14,14,14,14,14 | 110,123,114,113,116 | 70 | 4346.02 | 5508.52 | 4336.63 | 341.3 | 0 |
| 4 | 5/5 | 17,18,16,18,18 | 153,165,136,164,160 | 87 | 4618.51 | 5973.68 | 4611.08 | 447.9 | 0 |
| 5 | 5/5 | 15,15,15,15,15 | 121,139,128,132,131 | 75 | 4129.54 | 5747.30 | 4255.59 | 362.0 | 0 |
| 6 | 5/5 | 19,18,18,18,17 | 180,172,158,176,153 | 90 | 4547.35 | 6286.90 | 4586.83 | 463.0 | 0 |
| 7 | 5/5 | 16,17,17,17,17 | 158,172,162,163,174 | 84 | 4229.97 | 6253.07 | 4470.76 | 426.3 | 0 |
| 8 | 5/5 | 16,16,15,16,16 | 130,125,120,125,125 | 79 | 4544.77 | 6277.63 | 4555.03 | 399.4 | 0 |
| 9 | 5/5 | 20,20,20,19,20 | 178,179,174,169,171 | 99 | 4621.16 | 6183.91 | 4587.17 | 504.8 | 0 |

### 汇总

| 指标 | 数值 |
|---|---|
| 评测范围 | libero_spatial 全 10 任务 × 5 trials = **50 episodes** |
| 成功 | **50/50（100%）**，end_reason 均为 `success` |
| 动作轮 | 819（每 episode 14–20 轮） |
| 解析错误 | **0**（819/819 轮通过官方 `parse_and_validate_action`） |
| 物理执行步 | 7240 |
| 单轮延迟（819 轮池化） | P50 **4537.65 ms**，P95 **6318.98 ms**，均值 4586.65 ms，min 2775.51 ms，max 8433.00 ms |
| episode 平均延迟分布 | P50 4514.3 ms，P95 5207.8 ms |
| 墙钟 | 10 任务 JSON 墙钟合计 4201.6 s；实际运行 4236 s（70.6 分钟） |

## 4. 与之前 24/24 的对比

- 之前（2026-12-15）：3 套件 8 任务 × 3 trials = **24/24（100%）**，spatial 12/12（task 0–3），394 轮 P50 4871.91 ms，墙钟 2123.4 s；同样使用 transformers BF16 shim、同协议。
- 本次（2026-12-16）：libero_spatial 全 10 任务 × 5 trials = **50/50（100%）**，819 轮 P50 4537.65 ms，墙钟 4236 s。
- 重叠部分一致性检查：之前 spatial task 0–3 的 trials 0–2（12 episodes）与本次同 task/trial 相比，**success、轮数、物理步逐项完全相同**（temperature=0 下可复现）。
- 两次合计为真实闭环测量，但仍非论文完整 LIBERO-2000/每任务 50 trials 协议，不可直接与论文基准对齐。

## 5. 官方推理栈 / 5090D megakernel 调研

### 5.1 定位与实现

| 环节 | 位置 | 说明 |
|---|---|---|
| 边缘配置 | `spar/configs/edge_5090d_9b.yaml` | 1× RTX 5090D 24GB，显存 7.8 GiB；state_protected_mixed：24 层 GatedDeltaNet + 8 层 full attention 为 FP8/BF16，67% 无状态 SwiGLU MLP 为 FP4，ViT BF16 CUDA graph；anchored vision compaction M=8/W=6/keep turn0/max 15000 tokens；zero-weight suffix speculation max_context 12 / max_draft_tokens 8；宣称 LIBERO P50 **92.0 ms**、3-suite mean 148.7 ms（仅仓库声明，本次未复现） |
| 启动脚本 | `examples/serving/serve_5090d.sh` | `vllm serve`，支持 `PRECISION=bf16/fp8/nvfp4/mixed_nvfp4_fp8/megakernel_9b/megakernel_27b`；megakernel_9b 使用 `--quantization modelopt_mixed --kv-cache-dtype fp8_e4m3 --kv-cache-memory-bytes 6442450944 --worker-extension-cls spar.edge_5090d.kernels.nvfp4_9b.worker_ext.Megakernel9BWorkerExtension`，并设 `VLLM_USE_V2_MODEL_RUNNER=1`、`--mamba-cache-mode align`、`--compilation-config` FULL_AND_PIECEWISE、`--kernel-config {"enable_flashinfer_autotune":false}`、suffix speculation（megakernel 下 `SPEC_TOKENS` 上限 7） |
| 进程内引擎 | `spar/edge_5090d/fast_action_engine.py` | `Rtx5090DFastActionEngine`：`vllm.LLM`，多种精度配置、BPE-safe JSON header prefill、suffix speculation、`AnchoredCompactionConfig` 周期视觉压缩 |
| Megakernel CUDA 源 | `spar/edge_5090d/kernels/nvfp4_9b/csrc/*.cu/*.cuh`（27B 有对应 `nvfp4_27b/csrc`） | 170-SM `sm_120a` persistent decode megakernel；由 `spar/edge_5090d/cuda_extension.py` 在首次使用 `torch.utils.cpp_extension.load` 编译为 `torch.ops.spar_edge_5090d_nvfp4_9b`，自动设置 `TORCH_CUDA_ARCH_LIST=<major>.<minor>a`（本机 12.0a），需 nvcc |
| worker/runner 补丁 | `.../nvfp4_9b/worker_ext.py`、`runner.py`、`draft.py`、`schedule.py`、`step.py` | worker extension 设置 `vllm_config.kernel_config.linear_backend="flashinfer_cutlass"` 并安装 kernel；runner/draft 依赖 vLLM V1 内部模块（`vllm.v1.worker.gpu.model_runner.GPUModelRunner`、`model_states.mamba_hybrid`、`sample.states`、`DFlash2Speculator`、`SpecSampler` 等） |
| Checkpoint 导出 | `spar/edge_5090d/build_9b.py --mode mixed` + `export_nvfp4.py` | 导出 `*_mixed_megakernel`（quant_method=modelopt，producer modelopt 0.25.0；MLP+lm_head NVFP4、Attn/GDN FP8、ViT/embed BF16），需要激活校准（可用 episodes 或合成前向） |
| benchmark 工具 | `examples/serving/bench_5090d.py`、`bench_long_horizon.py` | 支持 endpoint / http / inproc，`--megakernel-9b/--megakernel-27b`，测量端到端延迟与 JSON 合法率 |

### 5.2 硬件评估（RTX 5090 非 5090D）

- 本机 GPU（`torch.cuda.get_device_properties`）：**NVIDIA GeForce RTX 5090，compute capability 12.0，170 SM，33.7 GB**；驱动 570.211.01；CUDA 12.8 nvcc 位于 `/usr/local/cuda-12.8/bin/nvcc`（V12.8.93）。
- 5090D 目标要求同为 SM120（`sm_120a`）、170 SM、24GB；因此 **RTX 5090 硬件本身满足 megakernel 的架构/SM/显存要求**（甚至显存更大）。瓶颈在软件与环境。

### 5.3 实际尝试与阻塞证据

1. **本地无 vLLM**：`~/venv314` 中 `importlib.util.find_spec('vllm')` 为 `None`，无 `vllm` 可执行文件；当前 torch 2.11.0+cu128、transformers 5.9.0、未装 ninja。
2. **下载并检查 upstream vllm 0.35.0 wheel**（`vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl`，214.9 MB，检查后已删除）：
   - wheel 内确实有 `modelopt_mixed` 量化与 `vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator`；
   - 但整个 wheel **不存在 `mamba_cache_mode` 配置或 `--mamba-cache-mode` CLI 参数**，而 `serve_5090d.sh` 和 `fast_action_engine.py` 都要求 `--mamba-cache-mode align` / `mamba_cache_mode="align"`（推理栈强依赖 `mamba_cache_mode` 混合 GDN+Attention 前缀缓存）；
   - 仓库未固定 vLLM commit/版本，也未提供 vLLM patch 系列（`NOTICE` 只提及其代码衍生）。说明官方栈需要与 SPAR 内部匹配的特定 vLLM 版本/分支，PyPI 通用 wheel 不能直接替代。
3. **依赖与安装受阻**：wheel metadata 要求 `torch==2.14.0`、`torchvision==0.29.2`、`transformers>=5.16.1`、`flashinfer-python==0.7.6.post1`、`nvidia-cutlass-dsl[cu13]==4.8.0`、`tilelang==0.1.12` 等（本机 torch 2.11.0 / transformers 5.9.0 不满足）。在 `/dev/shm` 新建隔离 venv 尝试安装：默认 PyPI 无法访问（依赖 `regex` 找不到），阿里云镜像可用但速度仅约 0.1–0.3 MB/s（约 2 分钟只下载 32 MB/214.9 MB 的 vllm wheel），完整依赖栈数 GB 不可行；根盘仅剩 3.7 GB。已终止安装并清理临时 venv/probe 目录，保留尝试日志 `vllm_install_probe.log`。
4. **无 megakernel 专用 checkpoint**：148 上仅有 BF16 HF 权重，没有 `*_mixed_megakernel` 导出权重；需先跑 `build_9b.py --mode mixed`（占用 GPU 校准/导出）。在缺乏可运行的 SPAR 版 vLLM 前，导出也无法用于 benchmark。

### 5.4 延迟对比结论

- 本次实测（transformers BF16 shim，无 FP8/FP4/投机/压缩、每轮重发全部历史图像）：**P50 4537.65 ms / P95 6318.98 ms / 均值 4586.65 ms**（819 轮）；上次实测 P50 4871.91 ms。
- 官方配置声称 5090D megakernel P50 **92.0 ms**（LIBERO），约快 50 倍；**本次未在该机实跑官方 vLLM/megakernel benchmark，因此 92 ms 未经本地验证，也没有伪造成实测延迟**。

## 6. 收尾状态

- 已 `kill` 本次在 148 GPU3 启动的 `tf_server.py`（PID 1923828）；`nvidia-smi` 确认 **GPU3 显存回到 2 MiB**，GPU0/1/2 未受影响。
- 日志保留：`/dev/shm/tangzh_spar/logs/tf_server_18080_new.log`（836 条请求 = 819 评测轮 + 17 smoke 轮）、`eval_spatial5.log`；旧结果文件未修改，无 git push。
- 远程新增文件：`remote_spatial5.sh`、`eval_outputs/smoke_t4_1tr.json`、`eval_outputs/spatial5_t0..t9.json`、`logs/eval_spatial5.log`、`logs/tf_server_18080_new.log`、`logs/vllm_install_probe.log`。

## 7. 本地交付文件

`复现结果\SPAR_extended\`：
- `report.md`（本文件）
- `metrics.json`（结构化完整指标/命令/调研/阻塞）
- `slides_summary.json`
- `spatial5_t0.json` … `spatial5_t9.json`（官方原始输出，每任务 5 trials）
- `smoke_t4_1tr.json`
- `eval_spatial5.log`、`tf_server_18080_new.log`、`remote_spatial5.sh`、`vllm_install_probe.log`

## 8. 下一步建议

1. 获取与 SPAR 匹配的 vLLM 版本/代码（向作者确认 commit 或 fork，需支持 `--mamba-cache-mode`、`modelopt_mixed`、DFlash2/runner 内部 API）。
2. 在具备该 vLLM 环境后，运行 `build_9b.py --mode mixed` 导出 `mixed_megakernel` 权重，再按 `serve_5090d.sh` 的 `PRECISION=megakernel_9b` 启动并执行 `bench_5090d.py --mode endpoint`，与本次 4.54 s P50 做同机对比。
3. 若要继续扩大评测，可沿用同一协议补跑 libero_object / libero_goal 全 10 任务。
