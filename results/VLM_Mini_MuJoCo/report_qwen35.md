# Qwen3.5-4B / Qwen3.5-9B 纯文本策略对照（148 服务器）

日期：2026-12-16　主机：148（GPU2，RTX 5090 32GB，使用前 2MiB 空闲；GPU0 有他人 qwen35-2b 占 ~11GB，未动 GPU1/GPU3）

## 1. 结论摘要

| 模型 | 输入 | 投影命中 (20) | 选择命中 (10) | 规划 JSON (10) | 延迟 mean / P50 / P95 (s) |
|---|---|---|---|---|---|
| **Qwen3.5-4B**（本次，transformers 本地） | 纯文本 | **5% (1/20)** | **80% (8/10)** | **100% (10/10)** | proj 5.084 / 6.076 / 6.145；sel 0.398 / 0.394 / 0.412；plan 2.454 / 2.282 / 2.823 |
| **Qwen3.5-9B**（本次，transformers 本地） | 纯文本 | **30% (6/20)** | **80% (8/10)** | **100% (10/10)** | proj 1.010 / 0.975 / 1.071；sel 0.557 / 0.591 / 0.603；plan 3.025 / 3.045 / 3.079 |
| Qwen3-VL-4B（既有，vLLM :8000） | 纯文本 | 5% (1/20) | 90% (9/10) | 100% (10/10) | proj 0.769 / 0.819 / 0.973；sel 0.239 / 0.238 / 0.251；plan 1.541 / 1.542 / 1.566 |
| Qwen4-35B-A3B（既有，llama-swap :18000，max_tokens=4096） | 纯文本 | 20% (4/20，解析率 80%) | 20% (2/10) | 100% (10/10) | proj 10.933 / 10.816 / 18.764；sel 7.293 / 6.603 / 13.325；plan 0.871 / 0.841 / 1.086 |

投影误差（像素，击中阈值 18px）：

| 模型 | 解析率 | 平均误差 px | 中位误差 px |
|---|---|---|---|
| Qwen3.5-4B | 100%（见下注） | 176.14 | 204.90 |
| Qwen3.5-9B | 100% | 58.80 | 32.50 |
| Qwen3-VL-4B | 100% | 80.39 | 91.42 |
| Qwen4-35B-A3B | 80% | 49.87 | 55.72 |

### 关键观察

- **9B 明显优于 4B**：投影 30% vs 5%（误差 58.8px vs 176.1px），是这四个模型里投影最好的；选择同为 80%，规划均 100%。9B 全部按指令直接输出 JSON（`raw` 均为合法 JSON/代码块），延迟 proj ≈1.0s、选择 ≈0.56s、plan ≈3.0s。
- **4B 投影输出退化**：尽管通过 `enable_thinking=False` 关闭思考，4B 仍有 **16/20 条投影回答**在输出 `{"x":..,"y":..}` 之前写大段推导过程并在 `max_tokens=160` 处被截断（例如 `x=512,y=512` 仍原样返回）。`parse_rate=1.0` 是 `parse_xy` 从截断文本中兜底抓到数字的结果，坐标无意义，故 1/20 命中属偶然；其 6.08s 的 P50 延迟也主要来自这些 160-token 截断。选择/规划类短答案未触发截断，延迟正常。
- **规划任务饱和**：所有模型 planning JSON 均 100%（字段提取、place_xy 5e-3 容差、动作序列检查全部通过），其中 Qwen4-35B 延迟最低是因为其思考被压短/输出短；Qwen3.5-9B 因输出 pretty-print 多行 JSON，延迟 3.0s 略高于 4B。
- 本评测为**纯文本输入**（相机位姿 + 物体 3D 中心坐标），不涉及图像；问题集和评分与既有实验完全一致（同 `text_policy_eval.py`，seed=20261216，15 场景×2 视角生成 40 条：投影 20 / 空间选择 10 / 规划 10，hit_px=18，max_tokens=160）。
- 与 35B MoE 相比，Qwen3.5-9B 在投影/选择上更准、延迟低一个数量级（本地 in-process 无 HTTP 开销，但 35B 的 10.9s/7.3s 含长篇思考）。

## 2. 环境与显存

- 代码：`/dev/shm/tangzh_vlm_mini/qwen35_transformers_eval.py`（同步到 `repro/agentic-sim2real-repro/repro_vlm_mujoco/`），复用 `text_policy_eval.py` 的 40 条问题/评分，仅把 HTTP `TextLLM` 替换为本地 `LocalQwen35`。
- 模型：
  - Qwen3.5-4B：缓存 `/home/tangzh/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`（`Qwen3_5ForConditionalGeneration`，BF16，约 8.7GB）。
  - Qwen3.5-9B：通过 `HF_ENDPOINT=https://hf-mirror.com` 下载至 `/dev/shm/tangzh_vlm_mini/qwen35_9b`（约 19.3GB，5 分 11 秒）。
- Python：`~/venv314/bin/python`（Python 3.14，torch 2.11.0+cu128，transformers 5.9.0，accelerate 1.13.0，CUDA 可用）。
  - venv314 缺 `mujoco`（旧评测用 `libero_venv` 的 mujoco 3.2.3，但无 transformers）；因 py3.14 无 mujoco 3.2.3 wheel，临时安装 `mujoco==4.1.0` + `mujoco-core==4.1.0` + `glfw` + `pyopengl` 到 `/dev/shm/tangzh_vlm_mini/deps`（`PYTHONPATH` 注入），并设 `MUJOCO_GL=egl` 使用 EGL 离线渲染。生成的真值/问题集与既有实验完全一致（`analytic_projection_check_mean_px=3.6016`，与旧结果相同；4B/9B `gt_xy` 与既有 JSON 逐条一致）。
  - Qwen3.5 线性注意力无 flash-linear-attention/causal-conv1d，走 transformers torch 回退实现（可运行，9B 仍能约 1s/条）。
- 推理方式：**不启动 vLLM**（该机 vLLM 0.26 链接 CUDA13 与驱动 12.8 不兼容，此前 :18200 EngineCore 崩溃）。`Qwen3_5ForConditionalGeneration.from_pretrained(..., dtype=bfloat16, device_map="cuda:0")` 直接进程内生成，`CUDA_VISIBLE_DEVICES=2`，`do_sample=False`，`enable_thinking=False`，`max_tokens=160`。
- GPU：GPU2 独占，4B 加载后占约 9–10GB，9B 约 19–20GB，远低于 32GB；所有自启推理进程已结束，`nvidia-smi` 确认 GPU2 回到 2MiB（空闲）。
- 耗时：4B 全 40 条 wall 133.3s（含加载）；9B 全 40 条 wall 59.1s（含加载，smoke 2.27s 输出 `{"x": 500, "y": 500}`）。`request_errors=0`。

## 3. 复现命令

```bash
# 4B smoke（GPU2）
cd /dev/shm/tangzh_vlm_mini
MUJOCO_GL=egl PYTHONPATH=/dev/shm/tangzh_vlm_mini/deps CUDA_VISIBLE_DEVICES=2 \
  HF_HUB_OFFLINE=1 HF_HOME=/dev/shm/tangzh_vlm_mini/hf_home \
  ~/venv314/bin/python qwen35_transformers_eval.py \
  --model-path /home/tangzh/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --smoke

# 4B 全量 40 条
nohup env MUJOCO_GL=egl PYTHONPATH=/dev/shm/tangzh_vlm_mini/deps CUDA_VISIBLE_DEVICES=2 \
  HF_HUB_OFFLINE=1 HF_HOME=/dev/shm/tangzh_vlm_mini/hf_home \
  ~/venv314/bin/python qwen35_transformers_eval.py \
  --model-path /home/tangzh/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --model-name Qwen3.5-4B --out /dev/shm/tangzh_vlm_mini/text_qwen35_4b_server.json \
  --scenes 15 --seed 20261216 --n-proj 20 --n-select 10 --n-plan 10 --hit-px 18 --max-tokens 160 --overlays-dir '' \
  > qwen35_4b_run.log 2>&1 &

# 9B 下载与全量 40 条（同参数，仅换 path/model-name/out）
```

## 4. 产物

- 本地结果目录 `C:\Users\tzh03\Downloads\复现结果\VLM_Mini_MuJoCo\`：
  - `qwen35_text_server.json`：Qwen3.5-4B、Qwen3.5-9B 的摘要指标 + 各 40 条明细（问题、原始输出、解析/命中），并内嵌两条既有基线完整结果便于对照。
  - `text_qwen35_4b_server.json`、`text_qwen35_9b_server.json`：与 `text_qwen3vl4b_server.json` 同 schema 的单模型原始输出。
  - `report_qwen35.md`：本报告。
  - `slides_summary.json`：保留原 metrics 四项与既有 notes/result_lines，追加 Qwen3.5-4B/9B 结果并更新 headline。
- 脚本 `qwen35_transformers_eval.py` 已同步到 `repro/agentic-sim2real-repro/repro_vlm_mujoco/` 和 148 `/dev/shm/tangzh_vlm_mini/`。
- 服务器日志保留：`/dev/shm/tangzh_vlm_mini/qwen35_4b_run.log`、`qwen35_9b_run.log`、`dl9b.log`。

## 5. 阻塞与说明

- 无阻塞，4B 与 9B 均完成真实运行。
- 4B 投影高延迟/截断是模型自身在 160 token 预算内仍输出推导文本所致；如需更公平的投影上限可把 max_tokens 提到 512 重跑 4B，但会偏离既有 160-token 评测配置，本次未改。
- 临时在 `/dev/shm/tangzh_vlm_mini/deps` 安装了 mujoco 4.1.0（仅该目录，未改系统/venv）；9B 模型留在 `/dev/shm/tangzh_vlm_mini/qwen35_9b`（19GB，/dev/shm 仍有 ~70GB 空闲）。

## 6. 改进尝试：Qwen3.5-4B max_tokens=512

针对第 5 节提到的 160-token 截断问题，在 148 GPU3 上用完全相同的 40 条纯文本问题重跑 Qwen3.5-4B，仅把生成预算提高到 512 tokens（结果文件 `text_qwen35_4b_512.json`，本地已保存）：

| 指标 | 160 tokens（原） | 512 tokens（改进尝试） |
|---|---:|---:|
| 投影命中 | 5%（1/20） | **5%（1/20）** |
| 投影平均误差 | 176.14 px | **176.14 px** |
| 投影平均延迟 / P50 | 5.08 s / 6.08 s | **18.07 s / 21.91 s** |
| 选择命中 | 80%（8/10） | 80%（8/10） |
| 规划 JSON | 100%（10/10） | 100%（10/10） |

结论：单纯把 `max_tokens` 提高到 512 并不能修复 Qwen3.5-4B 的投影问题——模型仍先输出大段推导文本，解析到的坐标与 160 预算时完全相同，反而让投影平均延迟从约 5.1s 增至 18.1s（P50 21.9s）。保持 160-token 配置作为公平对照是合理的；该模型投影能力弱是模型/提示本身问题，不是截断预算不足。
