# RoMA-27B 官方 vLLM BF16 张量并行复现与 LIBERO-Pro smoke 报告

日期：2026-12-16（149 服务器）

## 结论（真实结果）

1. **根因已定位：本地 148→149 共享的 RoMA-27B 权重有 4 个分片损坏（sha256 与 Hugging Face 元数据不符）**，16/20 分片正确。这解释了此前 148 上 bitsandbytes 4/8-bit 退化，以及本次 vLLM BF16 复测时同样出现 `is is is...` / `1word.1word...` 退化。
2. **重新下载并校验 4 个坏分片后，修复目录 `models/RoMA-27B_fixed` 20/20 分片 sha256 全部通过**。
3. **修复权重后，官方 vLLM BF16 推理链路复现成功**：
   - 简单 prompt “What is 2+2? Answer in one word.” → 推理过程正常，最终答案 `Four`（HTTP 200，4.82s，prompt 64 / completion 56 tokens）。
   - 官方 `roma.deploy.client` 发送官方 2 图样例（front + wrist）→ HTTP 200，输出连贯的 thinking + NOTES + COMMANDS，命令 `point down` / `move 0.5 0.3 -1.3` 符合官方动作语法（temp=0，22.17s，1836 prompt / ~335 completion tokens，约 15.3 tok/s）。
   - 官方默认采样 `temperature=0.3` 再次请求：输出 `move -1.6 0.3 0`，同样连贯合法（1836 prompt / 448 completion tokens，29.66s，约 15.1 tok/s）。
4. **关于“合法动作 JSON”**：RoMA 官方协议**不是 JSON**。官方 system prompt 明确写 `No JSON`，回复格式为 `thinking` 推理块 + `NOTES:` + `COMMANDS:` 文本命令（每行一条，1–4 条）。两次输出均含完整三段结构、命令行可被官方语法合法解析（`validate_reply.py` 校验 `ALL_VALID True`，`JSON_PARSE False`）。
5. **TP=3 在官方 vLLM 0.35.0 下不可行**（模型维度限制，见下），最终使用允许的 **GPU0,1，TP=2**。GPU2 未被使用，GPU3 未触碰。
6. **LIBERO-Pro 最小评估未运行（依赖缺失 + 时间/磁盘限制）**，未伪造任何成功率：仓库 `3rdparty/libero_pro` 未安装，环境缺 `robosuite`（`ModuleNotFoundError: No module named 'robosuite'`），需要运行 `install_libero_pro.sh`（git clone LIBERO-PRO、下载 6 cell HF 数据集、安装 robosuite==1.4.1/mujoco/OSMesa 等独立 Python 3.10–3.11 环境）。当前 `/dev/shm` 仅剩 ~11GB、根盘 ~9GB，且本轮剩余时间不足。

## 环境与安装

- 149 主机：`user-MD72-HB3-00`，4× RTX 5090 32GB（driver 580.95.05，CUDA 13.0）。
  - GPU0 有他人进程占 1.2GB；GPU2 有他人进程占 0.8GB；GPU3 留给他人，全程未用。
- venv：`/dev/shm/tangzh_roma_149/vllm_env`
  - `vllm 0.35.0`（满足 `>=0.27.1`）
  - `torch 2.14.0+cu130`，CUDA 13.0，torch.cuda.get_device_capability = (12,0)（sm_120）
  - `transformers 5.25.1`（满足 `>=5.16.1`），`accelerate 1.16.0`
  - 安装命令：`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv pip install --no-cache --python .../vllm_env/bin/python "vllm>=0.27.1"`；venv 约 8.9GB。
- 官方 repo：`/dev/shm/tangzh_roma_149/repo`（commit `4512f8a`），按官方 `examples/models/qwen3_8_27b_roma/deploy/run_server.sh` 与 `qwen3_8_27b.sh` 启动。

## 权重校验与修复（根因）

- 原始模型目录：`/dev/shm/tangzh_roma_mnt/models/RoMA-27B`（sshfs，从 148 挂载），与 HF API（`https://hf-mirror.com/api/models/h-siyuan/RoMA-27B?blobs=true`）逐文件对比：
  - 所有文件大小一致；`tokenizer.json` sha256 一致；config/generation_config/tokenizer_config/chat_template/preprocessor/processor 与 HF main 内容逐字节一致。
  - 20 个 safetensors 全量 sha256 校验：**16 个 OK，4 个 BAD**：

| 分片 | 本地 sha256（坏） | HF 期望 sha256 |
|---|---|---|
| model-00001-of-00020 | `5ff08a0b...` | `4b58858c6713e04b806b99a6fc1874b2739a9b5dc6a37f9697ab3d0dd49a44ef` |
| model-00002-of-00020 | `fc67ebce...` | `26bf817bd809285d9009f752fdb6c832c71f15bc0bb290035ed1d5836c7b2062` |
| model-00003-of-00020 | `b0e3cf14...` | `fffa1dc2b95945f777f04fbb8c2c9e4407025da1cf72ce86f98f17ebf5c201f7` |
| model-00004-of-00020 | `651f3d20...` | `591d84a5b9b25cd2618bfd28965e24412bfac0e861c25ce8d66a06a27fafc8a9` |

  - 原目录 `.cache/huggingface/download/` 中还留有对应这批 hash 的 `.incomplete` 残留（约 3.6GB），佐证下载未正确完成。
- 修复：新建 `/dev/shm/tangzh_roma_149/models/RoMA-27B_fixed`，16 个正确分片及配置/tokenizer 软链到原挂载目录；4 个坏分片用 `huggingface_hub.hf_hub_download`（`HF_ENDPOINT=https://hf-mirror.com`）重新下载到本地 `/dev/shm`，逐个计算 sha256 与 HF 期望一致（见 `logs/dl_bad_shards.log`、`work/fixed_shards_verification.json`）：**20/20 通过**。
- 判定权重问题是根因的直接证据：
  1. 修复前 vLLM BF16 原始 completion `The capital of France is` → `is is is ...`；HF transformers BF16 参考实现 `The capital of France is` → `1ell1l1...`、`What is 2+2?` → `4++++...`；两者都退化。
  2. 同一环境中 transformers BF16 跑小模型 `Qwen/Qwen2.5-0.5B-Instruct` → `Paris.` / `Two.`，证明 5090 + torch cu130 数值环境正常。
  3. 修复权重后同一 vLLM 参数与同一 transformers 环境不再退化。

## vLLM 启动过程与真实问题记录

1. **TP=3（GPU0,1,2）失败**：
   - 直接启动：`AssertionError: 16 is not divisible by 3`（视觉编码器 attention heads=16 不能被 3 整除）。
   - 加 `--mm-encoder-tp-mode data`：`AssertionError: 248320 is not divisible by 3`（vocab_size=248320 不能被 3 整除），stock vLLM 不支持该模型 TP=3。
2. **PTX 工具链不兼容**：driver 580.95.05 下 vLLM 预编译 `vllm_flash_attn`（fa2/fa4）在视觉与文本 attention 均报 `CUDA error: the provided PTX was compiled with an unsupported toolchain`（`cudaErrorUnsupportedPtxVersion`）。
   - 解决：视觉 `--mm-encoder-attn-backend TORCH_SDPA`，文本 `--attention-backend TRITON_ATTN`。
3. **32GB 显存紧张（TP=2）**：GPU0 被他人进程占 1.2GB，官方 `max_num_seqs=64` + CUDA graph 时 KV cache 仅 1.78GiB 且被激活/CUDA graph 挤到 0 块；加 `--enforce-eager --max-num-seqs 8` 后 GPU0 可用 KV 1.12GiB，官方 `max_model_len=32768` 需要 1.24GiB（vLLM 估算最大 29120），降到 **`MAX_MODEL_LEN=24576`** 后成功（GPU KV cache 28,356 tokens，可用 1.82GiB）。
4. 最终成功启动命令（`logs/vllm_fixed.log` 中 `non-default args` 一致）：

```bash
cd /dev/shm/tangzh_roma_149/repo
nohup env PATH=/dev/shm/tangzh_roma_149/vllm_env/bin:$PATH \
  CUDA_VISIBLE_DEVICES=0,1 \
  MODEL=/dev/shm/tangzh_roma_149/models/RoMA-27B_fixed \
  SERVED_MODEL=h-siyuan/RoMA-27B TP=2 PORT=18100 HOST=127.0.0.1 \
  MAX_MODEL_LEN=24576 GPU_MEM=0.92 \
  XDG_CACHE_HOME=/dev/shm/tangzh_roma_149/cache_work \
  VLLM_CACHE_ROOT=/dev/shm/tangzh_roma_149/cache_work/vllm \
  TORCHINDUCTOR_CACHE_DIR=/dev/shm/tangzh_roma_149/cache_work/inductor \
  TRITON_CACHE_DIR=/dev/shm/tangzh_roma_149/cache_work/triton \
  TMPDIR=/dev/shm/tangzh_roma_149/cache_work \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh \
    --reasoning-parser qwen3 \
    --mm-encoder-attn-backend TORCH_SDPA \
    --attention-backend TRITON_ATTN \
    --enforce-eager --max-num-seqs 8 \
  > /dev/shm/tangzh_roma_149/logs/vllm_fixed.log 2>&1 &
```

- 启动耗时：APIServer banner 14:03:49 → `Application startup complete` 14:11:26，约 **7 分 37 秒**（其中每卡加载权重 `Model loading took 25.6 GiB memory and 403.9 seconds`，4 个本地 tmpfs 分片快，16 个 sshfs 分片约 24s/片）。
- 服务期显存：GPU0 `29,785 MiB / 32,607 MiB`，GPU1 `28,596 MiB / 32,607 MiB`（权重 25.6GiB/卡 + KV 1.82GiB + 激活/预留）。

## 功能 smoke 结果

### 1) 简单 prompt（`/v1/chat/completions`）

- 请求：`What is 2+2? Answer in one word.`，temperature=0，max_tokens=64
- HTTP 200，延迟 **4.821s**；usage：prompt 64 tokens，completion 56 tokens（reasoning 52）
- reasoning：`We need answer user: "What is 2+2? Answer in one word." Need final one word. Answer: 4 or four. ...`
- content：`\n\nFour`

### 2) 官方 `roma.deploy.client` 官方样例（front_sample.jpg + wrist_sample.jpg，temperature=0）

命令（在 repo 下）：
```bash
PYTHONPATH=. python -m roma.deploy.client \
  --base-url http://127.0.0.1:18100/v1 --model h-siyuan/RoMA-27B \
  --system-file examples/data/sample_system.txt \
  --observation @examples/data/sample_observation.txt \
  --image examples/data/front_sample.jpg --image examples/data/wrist_sample.jpg \
  --temperature 0 --top-p 1.0 --top-k -1 --max-tokens 4096
```
- HTTP 200，rc=0，墙钟 22.17s；回复 786 字符；由 `/metrics` 差值：prompt 1836 tokens，completion 335 tokens，e2e 约 21.94s，约 15.3 tok/s。
- 输出原文（完整见 `work/client_sample_reply.txt`）：

```text
 thinking
The wrist now shows the whole ball centred near (191,307), about 116 pixels across. Its ray is (0.231,0.019,-0.973)+(-1/346.7)(0.023,-1,-0.014)+(116.3/346.7)(-0.973,-0.019,-0.231)=(-0.096,0.014,-1.050). At centre z4.75, t=(25.9-4.75)/1.050=20.2, giving (40.8,9.2,4.75). The apparent diameter gives 116*20.2/346.7=6.75 cm, consistent with a tennis ball. I will point straight down and move the open fingers to (40.8,9.2,11.5). This is 3 cm above the estimated ball top, leaving room to check the final alignment before entering its sides.
</think>

NOTES:
Ball centre refined from wrist to (40.8,9.2,4.75), diameter about 6.75 cm. Can remains upright. Moving open hand above ball to z11.5, straight down; next inspect and descend to grasp.
COMMANDS:
point down
move 0.5 0.3 -1.3
```
- 校验（`work/validate_sample.txt`）：`HAS_THINK True`、`HAS_NOTES True`、`COMMANDS_LIST ['point down', 'move 0.5 0.3 -1.3']`、`ALL_VALID True`、`JSON_PARSE False`（官方协议为文本命令，非 JSON）。

### 3) 官方默认采样（temperature=0.3，max_tokens=4096）

- HTTP 200，rc=0；由 `/metrics` 差值：prompt 1836 tokens，completion 448 tokens，e2e **29.66s**，TTFT 0.217s，decode 29.44s，**15.1 tok/s**。
- 输出原文（完整见 `work/client_sample_defaultT03.txt`）：

```text
</think>

NOTES:
Ball centre refined from wrist to (40.9,9.2,4.75), diameter about 6.75 cm, uncertainty roughly 0.7 cm. Hand (40.3,8.9,12.8), down15, open. Shift to pregrasp (38.7,9.2,12.8) so the tilted descent ends at the ball centre.
COMMANDS:
move -1.6 0.3 0
```
- 校验（`work/validate_default.txt`）：`HAS_THINK True`、`HAS_NOTES True`、`COMMANDS_LIST ['move -1.6 0.3 0']`、`ALL_VALID True`。
- 服务累计指标（3 次成功请求）：`prompt_tokens_total=3736`，`generation_tokens_total=839`，`request_success_total{finished_reason="stop"}=3`。

## 与官方硬件/延迟对比

| 项 | 官方（模型卡/repo） | 本机实测（149） |
|---|---|---|
| GPU | 2× H100 80GB，TP=2（单 80GB 可 TP=1） | 2× RTX 5090 32GB（GPU0,1），TP=2；显存紧张需 eager、`max_model_len=24576`、`max_num_seqs=8` |
| 精度 | BF16 | BF16 |
| 单回合延迟 | 论文 4.75 s/turn（60 LIBERO-Pro tasks，BS=1） | 官方样例 22.2s（temp=0，335 tok）/ 29.7s（temp=0.3，448 tok）；约 15.1 tok/s |
| 说明 | — | 官方 4.75s 应为较短输出/不同 prompt 预算，本机 eager 无 CUDA graph 且为消费级 PCIe 卡，不能直接等价比较；但输出质量已正常 |

## LIBERO-Pro 最小评估尝试 / 阻塞

- 已阅读 `examples/eval/libero_pro/README.md`、`run_eval.sh`、`install_libero_pro.sh`、`run_sim_server.sh`：流程需要独立 Python 3.10–3.11 环境 + `robosuite==1.4.1` + MuJoCo + OSMesa/EGL + LIBERO-PRO 仓库（commit `eafdb809...`）+ 6 个 cell 的 HF 数据集（`zhouxueyang/LIBERO-Pro`），再起多 worker HTTP simulator，最后跑 60-task smoke（seed=1）。
- 实测阻塞：
  - `/dev/shm/tangzh_roma_149/repo/3rdparty/libero_pro` 不存在（`ls: cannot access ... No such file or directory`；`3rdparty/` 仅有 `verl`）。
  - 在当前 venv `python -c "import robosuite"` → `ModuleNotFoundError: No module named 'robosuite'`。
  - `roma.sim.libero_pro.server --help` 可运行（模块本身在 repo 里），但无 LIBERO-PRO 资产/robosuite 无法启动 simulator。
  - 磁盘/时间：`/dev/shm` 已用 96%，剩余约 11GB；根盘剩余约 9GB；本轮剩余时间不足以完整安装并跑 60-task。
- 因此**未得到任何 LIBERO-Pro 成功率**，不伪造。

## 与前次 148 bitsandbytes 结果对比（重要修正）

- 前次报告结论为“量化加载/服务链路跑通、生成退化；疑为量化或 transformers 兼容问题”。
- 本次证据表明该退化更可能来自**同一份损坏权重分片**（148 原目录即该 4 个坏分片来源，149 通过 sshfs 读同一份数据）：修复后 BF16 vLLM 输出正常；因此前次 bnb 4/8-bit 退化不能归因于量化本身。前次结果目录未改动。

## 清理与复现

- 已 `kill 1551365` 停止本次 vLLM server，并确认 149 GPU0-2 显存回到基线（GPU0 1205MiB / GPU1 15MiB / GPU2 826MiB，均为他人常驻进程），GPU3 未触碰。
- 保留：修复模型目录 `/dev/shm/tangzh_roma_149/models/RoMA-27B_fixed`（4 个新分片 + 16 个软链）、venv `/dev/shm/tangzh_roma_149/vllm_env`、日志 `/dev/shm/tangzh_roma_149/logs/`、脚本与结果 `/dev/shm/tangzh_roma_149/work/`、`smoke_vllm.py`。
- 重启命令见上“最终成功启动命令”；验证脚本 `work/smoke_vllm.py`（已复制到本地 `scripts/`）。

## 下一步建议

1. 修复共享模型：将 4 个正确分片（`logs/dl_bad_shards.log` 对应文件）同步回 148/共享目录，或后续统一使用 `RoMA-27B_fixed`，并更新下载校验流程（下载后强制 sha256 对比 HF LFS 元数据）。
2. 有 2×80GB 或更空闲 GPU 时，可用官方默认 `max_model_len=32768`、`max_num_seqs=64`、CUDA graph（去掉 `--enforce-eager`）测更接近官方的延迟。
3. 如需 LIBERO-Pro：先在空闲磁盘/时间下执行 `bash examples/eval/libero_pro/install_libero_pro.sh`（独立 py3.10/3.11 环境 + OSMesa），再启动 `run_sim_server.sh` 并跑 `SEEDS=1` 60-task smoke；建议换到磁盘充足的机器或清理 `/dev/shm` 的 venv 缓存。
4. 若要严格“TP=3”，需用 GPU0,1,2,3 的 4 卡或等待 vLLM 支持非整除 head/vocab 的切分；stock vLLM 0.35.0 不支持该模型 TP=3。

## 产物清单

- 本地：`C:\Users\tzh03\Downloads\复现结果\RoMA_27B_vllm\`
  - `report.md`、`metrics.json`、`slides_summary.json`
  - `logs/`：`vllm_fixed.log`（含启动参数/加载耗时/KV/metrics）、`smoke_fixed.log`、`dl_bad_shards.log`、`hf_bf16_nokernel.log`
  - `work/`：`client_sample_reply.txt`、`client_sample_defaultT03.txt`、`smoke_results.json`、`validate_sample.txt`、`validate_default.txt`、`shards_sha256.txt`（原始坏权重 16 OK/4 BAD 记录）、`fixed_shards_verification.json`、`hf_bf16_result.json`（修复前 HF 退化输出）
  - `scripts/`：`smoke_vllm.py`、`validate_reply.py`、`hf_bf16_check.py`
- 服务器：`/dev/shm/tangzh_roma_149/{models/RoMA-27B_fixed,vllm_env,logs,work,repo}`
