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
