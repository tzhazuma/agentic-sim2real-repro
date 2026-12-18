# RUABench Isaac Sim 5.1.0 / Isaac Lab v2.3.2 环境安装报告

日期：2026-12-17
服务器：`10.19.138.149`，工作目录 `/data/tangzh/ruabench`、`/data/tangzh/ruabench_src`、`/data/tangzh/IsaacLab`
结果目录：`复现结果/RUABench_IsaacSim/`（`logs/step1.log`、`logs/step2.log`、`logs/check_outputs.txt`）

## 1. 环境安装与版本

- Python：3.11.18（uv 独立 CPython，venv `/data/tangzh/ruabench/venv-isaac`）
- Isaac Sim：`isaacsim 5.1.0.0`（`isaacsim[all,extscache]==5.1.0`，`--extra-index-url https://pypi.nvidia.com`）
- PyTorch：`2.7.0+cu128`，`torchvision 0.22.0+cu128`
- Isaac Lab：clone 于 `/data/tangzh/IsaacLab`，tag `v2.3.2`，commit `37ddf62`（Bumps version to v2.3.2），`isaaclab 0.54.2`，6 个扩展（isaaclab / assets / contrib / mimic / rl / tasks）全部 editable 安装
- RUABench：`/data/tangzh/ruabench_src`，`ruabench-robotics 0.2.0` editable 安装
- huggingface_hub：0.36.2（`<1.0`）
- step1：`STEP1_DONE`（`logs/step1.log`）
- step2：03:01 启动，03:14 自然结束，日志尾部 `ISAACLAB_RC=0`、`RUABENCH_RC=0`、`HFHUB_RC=0`、`STEP2_DONE`（`logs/step2.log`）。耗时约 13 分钟，主要卡在 `isaaclab_rl` 的依赖下载（imageio-ffmpeg 64.8MB）。

## 2. 实际命令与输出

激活环境：

```bash
source /data/tangzh/ruabench/venv-isaac/bin/activate
export TMPDIR=/data/tangzh/tmp PIP_CACHE_DIR=/data/tangzh/pipcache HF_HOME=/data/tangzh/hf \
  UV_CACHE_DIR=/data/tangzh/uvcache XDG_CACHE_HOME=/data/tangzh/cache \
  OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
```

### 2.1 任务列表

```bash
python -m ruabench list
```

输出 65 条任务（task 01 … task 65），例如 `task 01: Pick the parcel from the conveyor and place it in the wire basket.`。CLI 与任务注册表可用。

### 2.2 C-TR-01 配置检查（真实报错）

```bash
python -m ruabench run --task C-TR-01 --check-config
```

真实报错：

```
__main__.py: error: [Errno 2] No such file or directory:
'/data/tangzh/ruabench_src/assets/objects/items/computer_mouse/robodojo_00006/parameters.yaml'
```

原因：`/data/tangzh/ruabench_src/` 下没有 `assets/` 目录。官方安装文档（`docs/source-en/start/installation.rst` 第 3 节）要求：

```bash
huggingface-cli download RLinf/assets --repo-type dataset --revision main --include "assets/**" --local-dir .
```

### 2.3 资产 gated 证据

- 此前检查已确认 HF `RLinf/assets`(dataset) 与 `RLinf/RUABench` 均返回 **401 gated**，需申请权限，资产未下载。
- 本次在 149 复测：
  - `curl https://huggingface.co/api/models/RLinf/RUABench` → `HF_API=000`；`curl .../datasets/RLinf/assets` → `HF_ASSETS=000`（当前机器无法直连 huggingface.co）
  - `huggingface_hub.snapshot_download("RLinf/RUABench", allow_patterns=["README.md"])` → `LocalEntryNotFoundError`（本地缓存无快照且无法联网）

因此没有可用的 USD 资产与冻结 layout 数据，无法进行任何需要场景资产的冒烟或端到端评测，也未伪造端到端成功。

### 2.4 无需资产的 CPU 测试

```bash
cd /data/tangzh/ruabench_src
python -m pytest tests/unit/test_architecture_ratchet.py -q
```

结果：`19 passed, 1 warning in 12.76s`。说明纯 Python 单测链路可用。

## 3. 进程清理

确认 `step2_isaaclab.sh` / `isaaclab.sh` 进程自然结束，残留数量为 0；未启动常驻服务或 GPU 任务。

## 4. 后续步骤

1. 申请 HF `RLinf/assets`（及可选 `EDuoLong/RBench-Layouts`）访问权限，在可联网机器下载：

   ```bash
   pip install "huggingface_hub<1.0"
   huggingface-cli download RLinf/assets --repo-type dataset --revision main --include "assets/**" --local-dir /data/tangzh/ruabench_src
   ```

   或放到独立卷并设置 `RUABENCH_USD_ASSETS=/path/to/assets`。
2. 校验资产：`cat "${RUABENCH_USD_ASSETS:-assets}/ASSET_VERSION.json"`。
3. 重跑 `python -m ruabench run --task C-TR-01 --check-config`（零 GPU），确认 YAML 组合通过。
4. 再验证 Isaac Sim 无头启动（接受 EULA）并跑 `zero_policy.py` 单 episode 冒烟（需 GPU 与资产）。


## 5. 资产下载与 Isaac Sim 真实 episode 成功（2026-12-19 更新）

### 5.1 权限核查与资产下载

- 重新核查 Hugging Face：`RLinf/RUABench` 数据集实际为 **公开（gated=false，private=false）**，CC-BY-NC-4.0；`RLinf/assets` 是 404（旧文档名称），真实资产在 `RLinf/RUABench` 的 `asset/**` 下，共 9343 个文件、10.9GB（data/** 为 7.8TB 演示轨迹，未下载）。因此无需申请权限。
- 通过 hf-mirror 用直接 curl + 文件列表缓存（3 workers、失败重试）把 `asset/**` 全部下载到 `/data/tangzh/ruabench_assets/asset`，最终 9343 个文件（`ASSET_VERSION.json`、licenses、materials、objects、scenes、tasks、robots 齐全）。
- `python -m ruabench run --task C-TR-01 --check-config` 通过（解析出 workcell/room/object 等 YAML 路径，无缺失文件）。

### 5.2 真实 Isaac Sim episode（C-TR-01，seed 42，offline）

命令（149 服务器，GPU2，`RUABENCH_USD_ASSETS=/data/tangzh/ruabench_assets/asset`，`OMNI_KIT_ACCEPT_EULA=YES`）：

```bash
cd /data/tangzh/ruabench_src
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/data/tangzh/ruabench_src   python -m ruabench eval --spec zero_policy --task C-TR-01 --scene warehouse --seed 42   --mode offline --output /data/tangzh/ruabench/runs/ct01_hold
```

实际结果（`ct01_hold_result_summary.json` / `ct01_hold_result.json`）：

- **Isaac Sim 5.1.0 + Isaac Lab v2.3.2 成功启动并完成 1 个 episode**：`valid=true`、`infrastructure_error=null`、`outcome=failure`（零策略 hold-pose 未移动，按预期在步数预算耗尽时失败）；`reason=task_step_budget_exhausted`，score=0。
- 协议参数实测：physics 200Hz / control 20Hz / camera 20Hz；双相机 `external` + `wrist`，640×480；物理步数 32000（max_env_steps=32000）；仿真时间 160.0s；wall_time 209.20s；RTF 0.7648；启动+执行总耗时 440.49s。
- 渲染在 GPU2（renderer role RTX GPU index 2），物理动力学 device=cpu（`gpu_dynamics_enabled=false`）；图像年龄 mean 0.0460s / p95 0.0568s；产出 initial.png、final.png、review.mp4、wrist.mp4、events.jsonl 等。
- 结束后服务已退出，GPU2 显存回到约 827MiB（他人常驻进程），未残留自有进程。

> 说明：本次是“环境/渲染/控制/评测链路真实跑通”的零策略冒烟（零策略不是强策略），非任务成功或 Policy 能力评测；需要可行动策略（VLA/脚本策略等）才能评估成功率。
