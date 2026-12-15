# RoboSimStudio 官方冒烟复现报告

- 日期：2026-12-15
- 服务器：148（`tangzh@10.19.138.148`），工作目录 `/dev/shm/tangzh_rss`
- 仓库：`https://github.com/robosimstudio/robosimstudio`（浅克隆 main）
- 运行模式：**CPU 与 GPU 均跑通**（GPU 通过官方 `warp-lang 1.18.0+cu12` 兼容 wheel 在 CUDA 12.8 驱动上实现，详见 `report_cuda128.md`）

## 结论

| 项目 | 结果 |
|---|---|
| 官方 `examples/00_getting_started/00_hello_world.py` | **成功**（打印 `the cube came to rest at z=0.775 m, on a bench whose top is at 0.750 m`，随后启动 viser studio `:8081`；40 s 超时终止） |
| 无头复现（同场景，去掉 `rss.view`） | **成功**，`cube start z=0.850 → rest z=0.775 m`，`sim.time=3.00 s`（CPU 与 GPU 均成功） |
| GPU 兼容修复 | 用 GitHub Releases `warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl`（CUDA 12.9 构建）替代 PyPI 的 CUDA 13.4 构建；Warp 识别 `cuda:0`（RTX 5090, sm_120, CUDA Toolkit 12.9 / Driver 12.8） |
| 场景编译 `build()` | CPU **4.52 s**；GPU 冷启动 **154.83 s**（含 CUDA kernel JIT），热缓存 **6.75 s** |
| 150 控制步 `sim.run(150)` | CPU **0.149 s** ≈ 1.0 ms/步（~20× 实时）；GPU 热缓存 **0.484 s** ≈ 3.2 ms/步（极小场景下固定开销占主导） |
| 渲染 `sim.render()` | tiled 渲染器，`540×960×3` RGB；CPU 首帧 3.87 s / 热帧 0.67 s（`hello_world.png`）；GPU 冷首帧 6.96 s / 热首帧 0.077 s / 第二帧 **1.76 ms**（`hello_world_gpu.png`） |
| 额外刚体实验 | 12° 斜面摩擦扫描 8 组，CPU 与 GPU 均满足 `mu≤0.20` 滑动、`mu≥0.25` 静止，阈值与 `tan(12°)=0.2126` 吻合 |
| 安装耗时 | `uv pip install` + 清华镜像 **37.2 s**（`uv sync --frozen` 直连 pypi 超时）；`+cu12` wheel 下载解包约 40 s |

## 详细过程与真实数值

### 1. 环境安装

- `uv sync --frozen --extra cpu` 通过 `files.pythonhosted.org` 下载 1.5 GB 依赖非常慢（实测速度约 150 KB/s，多次 240–280 s 超时，`shapely` 等报 network timeout）。
- 改用：
  ```bash
  uv export --frozen --extra cpu --no-group rtx --no-emit-project --no-hashes > req.txt
  uv pip install --python .venv/bin/python -r req.txt \
      --index-url https://pypi.tuna.tsinghua.edu.cn/simple
  ```
  37.2 s 完成全部依赖安装（newton 1.7.0、mujoco 3.15.0、mujoco-warp 3.15.0、warp-lang 1.18.0、superdex-physics 1.0.0、viser 1.1.1 等）。
- 运行需 `PYTHONPATH=/dev/shm/tangzh_rss/robosimstudio`（未以 editable 方式安装工程本身）。
- `python -m robosimstudio.machine` 输出：
  `cpu (no CUDA device) · CUDA graphs off · renderer tiled (cpu is not a CUDA device)`

### 2. Hello World

同官方脚本场景：`cell="bench_075"`, `physics=rss.MUJOCO_500HZ`，50 mm 立方体置于 `(-0.143, -0.115, 0.1)`（相对桌面），Panda 机械臂。

- 初始 z = 0.850 m（世界系），150 步后 z = 0.774995 m（桌面顶 0.750 + 半边长 0.025，完全正确）。
- `sim.names()` = `['cube', 'panda', 'table']`。
- 首次进程整体 wall time 约 37 s（含 Warp/Newton kernel 首次 JIT 编译 ~20 s）；第二次进程 14 s（含后续 8 个扫描场景与渲染）。

### 3. 无头渲染

- 渲染器：`tiled`（CPU 上仅绘制碰撞体），输出 `hello_world.png`（960×540 RGB，可见 Panda 机械臂、桌面、棕色立方体）。
- 首帧 3.87 s（含编译），同进程第二帧 0.67 s。

### 4. 刚体摩擦参数扫描（12° 斜面）

场景：`cell="void"`, `physics=rss.MUJOCO_500HZ`，固定斜面 `half=(0.25,0.15,0.01)` 绕 y 轴倾斜 12°，50 mm 立方体从局部 x=-0.16 m 处释放，跑 100 控制步（2.0 s）。

**关键观察**：MuJoCo 接触模型对两个几何的滑动摩擦取 `max(mu_a, mu_b)`；只改立方体 `friction` 而斜面保持默认 1.0 时，结果完全不变。把斜面与立方体都设为同一 `mu` 后：

| mu | 末位置 x (m) | 位移 dx (m) | 末速度 (m/s) | 行为 |
|---|---|---|---|---|
| 0.05 | 0.6437 | +0.8037 | 0.000 | 滑到底（落至 void 地面） |
| 0.10 | 0.4820 | +0.6420 | 0.000 | 滑到底 |
| 0.15 | 0.5310 | +0.6910 | 0.000 | 滑到底（滑离斜面后落点不同） |
| 0.20 | 0.2647 | +0.4247 | 0.428 | 正加速下滑中 |
| 0.25 | -0.1275 | +0.0325 | 0.009 | 基本静止 |
| 0.30 | -0.1467 | +0.0133 | 0.000 | 静止 |
| 0.50 | -0.1531 | +0.0069 | 0.000 | 静止 |
| 1.00 | -0.1551 | +0.0049 | 0.000 | 静止 |

理论静摩擦阈值 `tan(12°)=0.2126`，实测 mu≤0.20 滑动、mu≥0.25 静止，与库仑模型一致（高 mu 下 5–13 mm 的微小位移来自初始 5 mm 下落接触松弛）。

## 阻塞点 / 限制（已部分解决）

1. **GPU 已启用（原阻塞已解决）**：PyPI `warp-lang 1.18.0` 用 CUDA Toolkit 13.4 构建，要求 R580+ 驱动（driver ≥13.0）；服务器驱动 `570.211.01`（CUDA 12.8）无法加载。改用 NVIDIA 官方 GitHub Releases 的 `warp_lang-1.18.0+cu12` wheel（CUDA Toolkit 12.9 构建）后，`cuda:0` RTX 5090（sm_120）可用，GPU 冒烟、摩擦扫描与渲染全部跑通。详见 `report_cuda128.md`。原 PyPI wheel 仍留在 venv 中，通过 `PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site` 覆盖。
2. 服务器 4 张 RTX 5090 中 GPU3 空闲（约 32 GB），其余被其他用户任务占用；GPU 运行全程使用 `CUDA_VISIBLE_DEVICES=3`，未抢占或终止任何进程。
3. `rss.view()` 是阻塞式浏览器 studio（viser :8081），官方脚本会停在服务循环中，因此无头数值/渲染用等价脚本验证，并额外用 `timeout 40` 跑了原样官方脚本确认其正常启动。
4. 直连 pypi 下载极慢导致 `uv sync` 超时，需用镜像或预缓存；GitHub Releases 直连服务器仅约 160 KB/s，改用本地下载后 `scp` 上传。
5. GPU 上极小场景（1 cube + Panda + table）的单步耗时（3.2 ms）高于 CPU（1.0 ms），属 kernel/图回放开销占主导；MuJoCo-Warp 在 GPU 上会打印 `linesearch iterations limit reached` 警告，但结果与 CPU 阈值一致。

GPU 对比数据与修复过程见 `report_cuda128.md`。

## 产物文件

- `report.md`（本文件）
- `metrics.json`
- `slides_summary.json`
- `smoke_run.log`、`official_hello.log`、`hello_world.png`
- 复现脚本与原始数据：`C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro\robosimstudio_smoke\smoke_rss.py`、`smoke_raw.json`
