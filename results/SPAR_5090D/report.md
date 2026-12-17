# SPAR 5090D（149 节点）vLLM 0.34.0 BF16 服务与 NVFP4/Megakernel 导出复现报告

- 日期：2026-12-17
- 节点：10.19.138.149（主机名 `user-MD72-HB3-00`），GPU3 = NVIDIA GeForce RTX 5090（32607 MiB，SM120 / 170 SM）
- 工作目录：`/data/tangzh/spar_5090d`
- 本地归档：`复现结果/SPAR_5090D/`（关键日志在 `logs/`）

## 1. 结论摘要

1. 在 149 节点 GPU3 上用 **vLLM 0.34.0** 成功启动 `SPAR-9B-RL-LIBERO-Fast` 的 **BF16** 服务（端口 18400，`served_model_name=spar-9b`），`/v1/models` 返回 `spar-9b`。
2. 官方 `bench_5090d.py` 实测（endpoint 模式，8 次调用）：
   - Turn1（cold）均值 **1114.47 ms**
   - Turn2+（warm）均值 **1090.54 ms**，P50 **1088.89 ms**
   - Overall 均值 **1096.52 ms**
   - JSON 有效率 **100%**
   - 分场景 warm：LIBERO 786.48 ms（均值）/ 795.29 ms（P50），RoboDojo 1394.61 ms（均值）/ 1396.17 ms（P50）
3. 成功导出两份混合量化 checkpoint：
   - `SPAR-9B-RL-LIBERO-Fast_mixed_nvfp4_fp8`：9.12 GiB（模型文件 9,793,648,040 bytes）
   - `SPAR-9B-RL-LIBERO-Fast_mixed_megakernel`：7.76 GiB（模型文件 8,331,540,136 bytes），`fp4_lm=True`
4. Megakernel 启动失败，根因已定位：**自定义 CUDA 扩展 `spar_edge_5090d_nvfp4_9b` 的 JIT 编译（ninja + nvcc）失败**，nvcc 报错 `#error "CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths"`，最终导致 `Engine core initialization failed`。未在剩余时间内修复重试，如实记录。

## 2. 环境与版本

- Python venv：`/data/tangzh/spar_5090d/venv`（Python 3.12.3，uv 安装）
- 关键版本（实查）：
  - `vllm==0.34.0`（来自本地 wheel `vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl`）
  - `torch==2.14.0+cu130`
  - `transformers==5.22.2`
  - `triton==3.8.0`
- 仓库：`/data/tangzh/spar_5090d/repo`，git HEAD `5739060 docs(paper): update report with 9B 99.55%/80.25% OOD, SPAR-27B scaling, and OpenETA-27B audit`
- 模型原权重：`/data/tangzh/spar_5090d/models/SPAR-9B-RL-LIBERO-Fast`
- 安装耗时（`logs/install_vllm.log`）：
  - Resolved 199 packages in 41.15s
  - Prepared 199 packages in 3m 39s
  - Installed 199 packages in 55.70s
  - `vllm 0.34.0 import` 首次探测 207.3s（`logs/check_spar_import.log`，含冷启动/磁盘 IO 影响）

## 3. 服务启动与 benchmark

### 3.1 BF16 服务

- 启动方式：官方 launcher `repo/examples/serving/serve_5090d.sh`（已复制到 `logs/serve_5090d.sh`），`PRECISION=bf16`，`CUDA_VISIBLE_DEVICES=3`，`BASE_PORT=18400`，`MODEL_DIR=/data/tangzh/spar_5090d/models/SPAR-9B-RL-LIBERO-Fast`，`SERVED_NAME=spar-9b`，`VLLM_BIN=/data/tangzh/spar_5090d/venv/bin/vllm`。
- 生效参数（与 launcher 默认值一致，benchmark JSON 记录）：`model=spar-9b`、`base_url=http://127.0.0.1:18400/v1`、`tp=1`、`quantization=none`、`kv_cache_dtype=auto`、`mamba_cache_mode=align`、`dtype=bfloat16`、`max_model_len=24576`、`enable_prefix_caching=true`。
- 验证：`/v1/models` 返回 `spar-9b`；benchmark 8 次调用全部返回合法动作 JSON。
- 启动耗时：**现存日志中无 BF16 服务的独立启动日志**（该日志文件 `logs/vllm_spar-9b_gpu3_p18400.log` 在 02:56 的 megakernel 重试中被覆盖）。可确认的时间线为：vLLM 0.34.0 安装完成于 01:09 左右，benchmark 结果落盘于 02:55；无法给出可信的 BF16 冷启动秒数，故不臆造。

### 3.2 Benchmark（`logs/bench_bf16.log` / `logs/bench_bf16_5090.json`）

命令（使用官方脚本 `repo/examples/serving/bench_5090d.py` 的 endpoint 模式，对已运行的 18400 服务发请求）：

```bash
/data/tangzh/spar_5090d/venv/bin/python /data/tangzh/spar_5090d/repo/examples/serving/bench_5090d.py \
  --mode endpoint --base-url http://127.0.0.1:18400/v1 --model spar-9b \
  --tag bf16_5090 --out /data/tangzh/spar_5090d/bench_bf16_5090.json
```

结果：

| 指标 | 数值 |
|---|---|
| Turn1 (Cold) Mean | 1114.47 ms |
| Turn2+ (Warm) Mean | 1090.54 ms |
| Turn2+ (Warm) P50 | 1088.89 ms |
| Overall Mean (8 calls) | 1096.52 ms |
| JSON Validity | 100.00% |
| LIBERO warm mean / P50 | 786.48 / 795.29 ms |
| LIBERO avg completion tokens | 54.0 |
| RoboDojo warm mean / P50 | 1394.61 / 1396.17 ms |
| RoboDojo avg completion tokens | 105.2 |

说明：该数字为 BF16、无量化、vLLM 0.34.0、TP=1 在 149 GPU3（RTX 5090）上的实测；benchmark 使用内置合成多域 episode（LIBERO + RoboDojo）。

## 4. 混合量化 checkpoint 导出

- 导出脚本/入口：`repo` 内 9B 混合导出链路（`build_9b.log` 记录 `[MIXED] No calibration episodes provided; using synthetic multimodal forward pass...`）
- 导出结果（`logs/build_9b.log`）：
  - `[MIXED] Exported SPAR-9B-RL-LIBERO-Fast_mixed_nvfp4_fp8 (LLM=32L, ViT=27V, fp4_lm=False, 9.12 GiB) in 344.4s`
  - `[MIXED] Exported SPAR-9B-RL-LIBERO-Fast_mixed_megakernel (LLM=32L, ViT=27V, fp4_lm=True, 7.76 GiB) in 954.6s`
- 磁盘占用：`du -sh` 分别为 9.2G 与 7.8G，均位于 `/data/tangzh/spar_5090d/exported_models/`。
- 两份 checkpoint 的 `hf_quant_config.json` 存在，`config.json` 中 `quantization_config` 含 `quant_method/quant_algo/exclude_modules/quantized_layers`。

## 5. Megakernel 启动失败与根因

### 5.1 启动命令与参数

使用官方 `serve_5090d.sh` 的 `PRECISION=megakernel_9b`（`VLLM_BIN=/data/tangzh/spar_5090d/venv/bin/vllm`，GPU3，端口 18400，模型为 `exported_models/SPAR-9B-RL-LIBERO-Fast_mixed_megakernel`）。日志中的实际非默认参数（`logs/vllm_spar-9b_gpu3_p18400.log`）：

```
model=/data/tangzh/spar_5090d/exported_models/SPAR-9B-RL-LIBERO-Fast_mixed_megakernel
host=127.0.0.1 port=18400 served_model_name=spar-9b
trust_remote_code=True dtype=bfloat16 max_model_len=24576
quantization=modelopt_mixed
worker_extension_cls=spar.edge_5090d.kernels.nvfp4_9b.worker_ext.Megakernel9BWorkerExtension
gpu_memory_utilization=0.88 kv_cache_memory_bytes=6442450944 kv_cache_dtype=fp8_e4m3
enable_prefix_caching=True mamba_cache_mode=align limit_mm_per_prompt={'image': 96} max_num_seqs=1
speculative_config={'method': 'suffix', 'num_speculative_tokens': 7}
```

### 5.2 失败证据（原始日志摘录）

- 02:56:05 启动 APIServer，02:56:33 打印 vLLM `version 0.34.0` 与模型路径；02:57:10 EngineCore 初始化；02:57:16 多模态 warmup 完成（16.310s）。
- 02:59:11 EngineCore 报错退出：

```
(EngineCore pid=3495831) ERROR 12-17 02:59:11 [core.py:1757] /data/tangzh/spar_5090d/venv/lib/python3.12/site-packages/nvidia/cu13/include/cccl/cuda/std/__cccl/cuda_toolkit.h:41:8: error: #error "CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths"
...
ninja: build stopped: subcommand failed.
...
File ".../spar/edge_5090d/cuda_extension.py", line 36, in load
  ... torch/utils/cpp_extension.py ... _jit_compile ...
RuntimeError: Error building extension 'spar_edge_5090d_nvfp4_9b': [1/2] .../nvidia/cu13/bin/nvcc ...
  -gencode=arch=compute_120a,code=sm_120a ... -std=c++20 \
  -c .../spar/edge_5090d/kernels/nvfp4_9b/csrc/megakernel.cu -o megakernel.cuda.o
...
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

### 5.3 根因判断

`Megakernel9BWorkerExtension` 在 worker 初始化时通过 `spar.edge_5090d.cuda_extension.load()` 用 `torch.utils.cpp_extension` JIT 编译 `csrc/megakernel.cu`；该编译使用 venv 内 `nvidia/cu13/bin/nvcc` 与 `nvidia/cu13/include` 头文件，但 CCCL 头文件检查 `CUDA compiler and CUDA toolkit headers are incompatible` 直接 `#error`，ninja 构建失败（`megakernel.cuda.o` 未生成），导致 EngineCore 启动失败。属于 CUDA 编译器版本与头文件路径/版本不匹配问题（nvcc 与 cu13 CCCL/CUDA toolkit 头文件组合不兼容，可能混用了系统 CUDA 或路径顺序问题），未在时限内修复。

## 6. 磁盘 IO 影响记录

该主机 `/data` 为 1.8T 共享盘（当前使用 82%，剩余 323G），同时有其他用户的重 IO/GPU 任务运行（如 `basalt` 21GB 显存服务、其他用户 python 进程等）。可观察到的明显 IO 拖慢：

1. 导出阶段读取 760 个权重分片：`build_9b.log` 显示 `Loading weights: 1/760 [02:24<30:31:03, 144.75s/it]`，首个分片加载耗时约 2 分 24 秒，前 3 个权重即耗时 3 分 14 秒，之后才加速；整次权重加载约 3 分 48 秒。
2. 两次混合导出耗时分别为 344.4s（9.12 GiB）与 954.6s（7.76 GiB，含第二次加载权重）；megakernel checkpoint 单模型文件 8.33 GB 的落盘时间使导出总时长接近 16 分钟。
3. vLLM 安装阶段 `Prepared 199 packages in 3m 39s`（含大 wheel 解包/落盘），首次 `import vllm` 耗时 207.3s，均受共享磁盘 IO 争用影响。
4. megakernel 启动期间 02:56:05 -> 02:57:16 的加载/多模态 warmup 也偏慢（warmup 16.31s），但该次失败直接原因是编译错误而非 IO。

## 7. 进程清理与最终状态

- 已检查 149 节点：无残留的 `spar_5090d/venv` vLLM 进程；18400 端口无监听（`ss -ltnp | grep 18400` 为空）。
- GPU3 显存占用 18 MiB / 32607 MiB，利用率 0%，已释放；未触碰其他用户的进程（GPU0/1 上的 `yuyichuan`、`basalt`、`yuhang` 进程保持运行；GPU3 当前无其他计算进程）。
- 148 节点上的 ssh 检查会话已结束，无本地残留后台任务。

## 8. 未完成/后续建议

- Megakernel 失败于 JIT 编译的头文件兼容性；后续可尝试：统一 nvcc 与 CUDA toolkit/CCCL 头文件来源（例如使用系统匹配版本 CUDA、调整 include 顺序或升级/对齐 `nvidia-cuda-cccl` 与 nvcc 版本），确认 `megakernel.cu` 能以 `sm_120a` 独立编译后再重启 `PRECISION=megakernel_9b`。
- 若需保留 BF16 精确启动耗时，下次启动前把 stdout 重定向到独立日志文件（不要复用 `vllm_spar-9b_gpu3_p18400.log`）。
- 本次未做端到端 LIBERO 闭环评测，仅完成服务启动与延迟/JSON 有效性 benchmark；`mixed_nvfp4_fp8` checkpoint 已导出但未启动验证。

## 6. 后续修复与 megakernel 成功（2026-12-17 下午）

### 6.1 根因定位

第 5 节的 JIT 编译失败不是 SPAR 代码问题，而是 venv 内 **CUDA 13 pip 包版本混装**：

| 包 | 原版本 | 问题 |
|---|---|---|
| nvidia-cuda-nvcc / nvrtc | 13.0.88 | 正常 |
| nvidia-nvvm（cicc） | **13.5.79** | 生成 PTX 9.5，而 ptxas 13.0 只支持 9.0 |
| nvidia-cuda-cccl | **13.3.5.0.6** | 与 nvcc 13.0 头文件检查冲突 |
| nvidia-cuda-crt / nvjitlink | **13.5.79** | 与 13.0 系列不一致 |

另外 pip 包目录只有带版本号的 `libcudart.so.13`、`libcublas.so.13` 等，缺少链接器需要的无版本号 `libcudart.so`、`libcublas.so`、`libcublasLt.so` 与 `lib64` 目录，导致 `-lcudart` / `-lcublas` 链接失败。

### 6.2 修复步骤

```bash
# 1) 对齐 CUDA 13 工具链到 13.0 系列
uv pip install --python /data/tangzh/spar_5090d/venv/bin/python \
  "nvidia-nvvm==13.0.88" "nvidia-cuda-cccl==13.0.85" \
  "nvidia-nvjitlink==13.0.88" "nvidia-cuda-crt==13.0.88"

# 2) 补链接器软链（nvidia/cu13/lib 下）
ln -sf libcudart.so.13 libcudart.so
ln -sf /usr/lib/x86_64-linux-gnu/libcuda.so libcuda.so
ln -sfn lib lib64
# 并为所有 lib*.so.N 生成无版本号软链（libcublas.so、libcublasLt.so 等）
```

未修改 SPAR 仓库任何代码；启动脚本额外设置 `CUDA_HOME=<venv>/nvidia/cu13` 与 `PATH` 前置 venv/bin、cu13/bin。

### 6.3 修复后结果

- `megakernel.cu` 以 `-gencode=arch=compute_120a,code=sm_120a` 编译通过；模型加载 **7.79 GiB / 6.76 s**；FlashInfer JIT（gemm、fp4_gemm_cutlass_sm120、sampling、xqa 等）与 CUDA graph 捕获完成；`Application startup complete`，`/v1/models` 返回 `spar-9b`（root 为 `mixed_megakernel` checkpoint）。
- 官方 `bench_5090d.py --mode endpoint`（12 次调用，合成 LIBERO+RoboDojo episode）：

| 指标 | BF16（第 3 节） | Megakernel（本次） |
|---|---:|---:|
| Turn1 Cold 均值 | 1114.47 ms | **338.39 ms** |
| Turn2+ Warm 均值 / P50 | 1090.54 / 1088.89 ms | **336.24 / 337.63 ms** |
| Overall 均值 | 1096.52 ms | **336.60 ms** |
| JSON 有效率 | 100% | **100%** |
| LIBERO warm P50 | 795.29 ms | **305.82 ms** |
| RoboDojo warm P50 | 1396.17 ms | **366.32 ms** |

同机同协议下 megakernel 比 BF16 快约 **3.3×**。官方声称的 5090D 92 ms P50 未在本机复现（本机为 RTX 5090 非 5090D，且使用合成 episode、未启用全部优化）。

### 6.4 清理

benchmark 完成后已停止 vLLM 服务：端口 18400 释放，GPU3 显存回到 16 MiB，未影响其他用户进程。原始日志与结果：`logs/bench_megakernel.log`、`logs/bench_megakernel_5090.json`、`logs/vllm_spar-9b_gpu3_p18400.log`（修复后启动日志）。
