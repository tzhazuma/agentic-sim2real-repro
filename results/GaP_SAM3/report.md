# GaP SAM3 非 gated 权重下载 + quickstart 端到端复现

日期：2026-12-17
服务器：148（`10.19.138.148`）
GPU：`CUDA_VISIBLE_DEVICES=3`（运行前占用 4907 MiB / 32607 MiB，剩余约 27 GiB；运行后 5415 MiB）
已有 8000 VLM 服务（PID 3290785）全程未动，结束时仍正常。

## 结论

- 通过公开非 gated 的 **ModelScope `facebook/sam3`** 下载到官方同哈希 `sam3.pt`（3.45 GB），绕开 HF gated 403。
- 在 148 上 patch `sam3/model_builder.py` 与 `tools/sam3/tools.py`，让 GaP 直接加载本地权重；备份与 diff 均已保留。
- **`gap run examples/libero_quickstart/graph` 端到端成功**：DINO（7 框）+ 本地 VLM 锦标赛 + SAM3 `segment_box`（3 次，mask score 0.980 / 0.969）+ cuRobo 抓取放置，**reward = 1.0000，success = True，140.5 s**。
- `graph_planner` validate-only 通过（0 errors / 1 warning）；真实运行感知缓存命中后卡在 `grasp_sg.plan`（CuRobo 0/8 候选可达），属抓取规划问题而非感知问题。

## 1. 权重来源与校验

先通过 API 查了各候选仓库的文件大小和 sha256：

| 仓库 | 文件 | 大小 | sha256 | 说明 |
|---|---|---|---|---|
| ModelScope `facebook/sam3` | `sam3.pt` | 3450062241 | `9999e234...8c9e` | 公开非 gated，实测 50 MB/s |
| hf-mirror `1038lab/sam3` | `sam3.pt` | 3450062241 | `9999e234...8c9e` | 同上，同哈希 |
| hf-mirror `1038lab/sam3` / `AEmotionStudio/sam3` | `sam3.safetensors` | 3449860632 | `127037a7...7026` | 官方 sam3.pt 转存 |
| ModelScope `facebook/sam3` | `config.json` | 25843 | `4616385e...160f` | 与 AEmotionStudio 同哈希 |

最终选择从 ModelScope 下载 `sam3.pt`（保留原始 .pt 格式，无需转换）：

```bash
mkdir -p /dev/shm/tangzh_sam3_hf
cd /dev/shm/tangzh_sam3_hf
curl -sL -o sam3.pt.part https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt
curl -sL -o config.json https://modelscope.cn/models/facebook/sam3/resolve/master/config.json
mv sam3.pt.part sam3.pt
sha256sum sam3.pt config.json
```

校验结果：

```
9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e  sam3.pt
4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f  config.json
```

下载耗时约 63 s（3.45 GB，约 50 MB/s），文件保存在 `/dev/shm/tangzh_sam3_hf/sam3.pt`（未写入根分区，/dev/shm 剩余充足）。

## 2. 本地权重加载改造

修改了两个文件（原文件备份在 `backup/`，差异在 `sam3_patch.diff`）：

1. `/dev/shm/tangzh_other_official/open-robot-skills/tools/sam3/.venv/lib/python3.11/site-packages/sam3/model_builder.py`
   - `download_ckpt_from_hf()`：优先检查 `GAP_SAM3_CKPT`（默认 `/dev/shm/tangzh_sam3_hf/sam3.pt`），存在则直接返回本地路径，不再访问 gated HF。
   - `_load_checkpoint()`：增加 `.safetensors` 分支（`safetensors.torch.load_file` + 原有 `detector.*`/`tracker.*` key 前缀逻辑不变）；`.pt` 路径保持原有 `torch.load(weights_only=True)`。
2. `/dev/shm/tangzh_other_official/open-robot-skills/tools/sam3/tools.py`
   - `weights_cached()`：本地 checkpoint 存在时直接返回 `True`（`gap skills check` 显示 `[tool] sam3: PASS (venv-ready)`）。

SAM3 加载冒烟测试（GPU3）：

```bash
CUDA_VISIBLE_DEVICES=3 GAP_SAM3_CKPT=/dev/shm/tangzh_sam3_hf/sam3.pt \
  /dev/shm/tangzh_other_official/open-robot-skills/tools/sam3/.venv/bin/python -c \
  "from sam3.model_builder import build_sam3_image_model; m=build_sam3_image_model(enable_inst_interactivity=True); print('LOAD_OK')"
```

结果：`LOAD_OK 19.8 s 860.055224 M params`，未打印 missing keys。

## 3. Quickstart 端到端实跑

命令（脚本 `/dev/shm/tangzh_other_official/run_gap_sam3.sh`）：

```bash
cd /dev/shm/tangzh_other_official/gap
export UV_CACHE_DIR=/dev/shm/tangzh_gap_uv \
       UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
       UV_NO_SYNC=1 \
       GAP_SKILLS_PATH=/dev/shm/tangzh_other_official/open-robot-skills \
       GAP_VLM_BASE_URL=http://127.0.0.1:8000/v1 \
       GAP_VLM_MODEL=qwen3-vl-4b-instruct \
       GAP_VLM_API_KEY=local \
       HF_ENDPOINT=https://hf-mirror.com \
       MUJOCO_GL=egl \
       CUDA_VISIBLE_DEVICES=3 \
       GAP_SAM3_CKPT=/dev/shm/tangzh_sam3_hf/sam3.pt
.venv/bin/gap run examples/libero_quickstart/graph \
  --sim libero_object_all_variance/0 --no-video \
  --trace-dir /dev/shm/tangzh_other_official/gap_trace_sam3
```

关键日志（完整见 `logs/gap_quickstart_sam3.log`）：

```
00:57:38 target_sg.perceive 开始 perceive_dino_vlm.py
00:57:59 containment-NMS kept 7/8
00:58:02 VLM tournament selected box 0 for 'blue and yellow alphabet soup can' from 7 detections
00:58:31 verify_pick=False（blue and yellow alphabet soup can），safe gate 走 exterior fallback
00:58:37 [target_sg.perceive] script completed with keys: ['found', 'cloud', 'mask', 'score']
00:58:43 container_sg.perceive 开始
00:58:46 VLM tournament selected box 3 for 'basket' from 7 detections
00:58:49 verify_pick('basket') answer=True
00:58:50 wrist-support fusing 5246/12855 points (score=0.416)
00:58:50 [container_sg.perceive] script completed with keys: ['found', 'cloud', 'mask', 'score']
00:58:50 grasp_sg 开始：open -> compute_grasp -> rotate_align -> descend -> close
00:59:40 rotate_align completed
00:59:52 Workflow terminated at end node 'done' (success)
SUCCESS (exit=success, 140.5s)
reward: 1.0000  success=True
checkpoint: CheckpointResult(name='target_held', subgraph='grasp_sg', passed=True,
  diagnostics={'resolved_body': 'alphabet_soup', 'contacts': ['gripper0_finger_joint1_tip','gripper0_finger_joint2_tip'],
               'held_body': 'alphabet_soup', 'gripper_open_fraction': 0.774, 'body_z': 0.0385})
```

SAM3 实际调用（从 trace 的 `node_data/*/perceive/calls/*_segment_box` 提取）：

| 节点 | box | 返回 scores | 选中 mask | 前景像素 | 点云 |
|---|---|---|---|---|---|
| `target_sg.perceive` | [526.0, 251.5, 573.1, 311.1] | 0.980 / 0.969 / 0.836 | 0.980 | 2049 (0.5%) | 2049 点 |
| `target_sg.perceive`（wrist） | [32.3, 78.0, 183.1, 180.4] | 0.988 / 0.977 / 0.891 | — | 9821 (2.4%) | — |
| `container_sg.perceive` | [180.4, 238.3, 313.7, 370.5] | 0.969 / 0.961 / 0.855 | 0.969 | 14659 (3.6%) | 19905 点 |

时间拆分：首次 SAM3 调用（含模型加载 19.8 s）约 29 s；第二次 `container_sg.perceive` 复用已加载模型约 6.5 s；其余为 DINO/VLM 与 cuRobo 规划执行。

与之前（`复现结果/GaP_vllm`）对比：

| 项 | 之前 | 本次 |
|---|---|---|
| SAM3 | gated 403，perceive 失败 | 本地 `sam3.pt` 加载成功，segment_box 返回 mask |
| quickstart 结果 | FAILURE，reward 0，59.7 s | **SUCCESS，reward 1.0，140.5 s** |
| 失败点 | `target_sg.perceive`（SAM3 403） | 无（完整跑到 `done` + `target_held` checkpoint） |

## 4. graph_planner

validate-only：

```bash
.venv/bin/gap run examples/libero_quickstart/graph_planner --validate-only
# OK: 0 errors, 1 warning(s)
# warning: subgraphs.grasp_sg.nodes.plan: union type hint for 'grasp_poses' must be T | None
```

真实运行（脚本 `/dev/shm/tangzh_other_official/run_gap_planner_sam3.sh`，日志 `logs/gap_planner_sam3.log`）：

- 感知：`perceive_dino_vlm` 命中上一轮缓存（target `found=True score=0.980`，container `found=True score=0.969`），说明上一轮 SAM3 感知结果已进入技能缓存。
- 失败：`grasp_sg.plan` —— `PlanningFailed: plan_grasp: 0/8 candidate grasps had a feasible CuRobo plan over 1 retries each (per-pose plan_to_grasp_poses, num_ik_seeds=128, target_name='target')`；报错明确指出是 grasp-generation/reachability 问题而非感知（target OBB 正确）。
- 结果：`FAILURE, reward 0.0000, sim wallclock 131.09 s`。

## 5. 服务器残留与清理

- 保留：`/dev/shm/tangzh_sam3_hf/sam3.pt`（3.3G）、`config.json`；日志 `gap_quickstart_sam3.log`、`gap_planner_sam3.log`；trace 目录 `gap_trace_sam3`、`gap_trace_planner_sam3`；run 脚本。
- 删除：临时 `dl_pt.log`；下载用的 `.part` 已改名为 `sam3.pt`。
- 未改动 GaP 仓库、环境、已有 `复现结果/GaP_vllm/`、README、PPT，未 git commit/push。

## 6. 本地文件

- `复现结果/GaP_SAM3/report.md`（本文件）
- `复现结果/GaP_SAM3/metrics.json`
- `复现结果/GaP_SAM3/slides_summary.json`
- `复现结果/GaP_SAM3/sam3_patch.diff`（两处改动对比）
- `复现结果/GaP_SAM3/backup/model_builder.py.orig`、`tools.py.orig`
- `复现结果/GaP_SAM3/patched/model_builder.py`、`tools.py`
- `复现结果/GaP_SAM3/logs/gap_quickstart_sam3.log`、`gap_planner_sam3.log`
- `复现结果/GaP_SAM3/trace/gap_trace_sam3_slim.tar.gz`（16 MB，去掉 npy/点云）
- `复现结果/GaP_SAM3/trace/gap_trace_planner_sam3_slim.tar.gz`（7.3 MB）

## 剩余问题

- `graph_planner` 真实运行在 `grasp_sg.plan` 失败（0/8 抓取候选 CuRobo 不可达），与 SAM3 权重无关，本次未修改抓取生成/规划策略。
- `sam3.tracker_*`（视频跟踪）本次 quickstart 未用到；权重本身包含 tracker 权重，patch 对它是透明的，但未单独验证。
