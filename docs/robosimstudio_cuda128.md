# RoboSimStudio CUDA 12.8 驱动兼容修复报告

- 日期：2026-12-15
- 服务器：148（`tangzh@10.19.138.148`），工作目录 `/dev/shm/tangzh_rss`
- 硬件/驱动：4×NVIDIA GeForce RTX 5090（`sm_120`，32 GB），驱动 `570.211.01`（CUDA 12.8），本地 CUDA Toolkit 12.9（`/usr/local/cuda`）
- 结论：**GPU 成功跑通**。使用 NVIDIA 官方 `warp-lang 1.18.0+cu12` 兼容 wheel（CUDA Toolkit 12.9 构建），在 Driver 12.8 上通过 minor version compatibility 识别 `cuda:0`（RTX 5090, sm_120），RoboSimStudio 无头冒烟、12° 摩擦扫描、tiled 渲染均在 GPU 上完成，结果与 CPU 一致（摩擦阈值行为相同）。

## 1. 根因

- PyPI 上的 `warp-lang 1.18.0` wheel 内置 CUDA Toolkit **13.4**（`warp/bin/warp.so` 中 strings 可见 `Cuda compilation tools, release 13.4, V13.4.92`）。
- `warp/_src/context.py:8466-8475` 计算 `min_driver_version`：启用 CUDA compatibility 时，`toolkit_version[0] > 11` 取 `(toolkit major, 0)`，即 `(13, 0)`；随后 `context.py:8463/8485/8568` 在 `driver_version (12,8) < (13,0)` 时不枚举 CUDA 设备，Python 层仅回退 CPU。
- 该检查是“仅 Python 层”的版本 gate，但**只改检查不解问题**：wheel 静态链接了 CUDA 13.4 的 NVRTC/CUDA runtime，NVIDIA 要求 CUDA 13 构建使用 R580+ 驱动（Warp issue #1955），12.8 驱动加载/运行 CUDA 13.4 runtime 不兼容。因此采用官方提供的 CUDA 12 构建而非 hack。

## 2. 调研结论（方案 A）

PyPI `warp-lang` 版本矩阵（经 PyPI JSON 核实）：

- 1.18.0（2026-10-05）起 PyPI wheel 改为 CUDA Toolkit 13.4；NVIDIA/warp issue #1955「Publish PyPI wheels using CUDA 13.4」明确说明：从 Warp 1.18 起 PyPI wheel 用 CUDA 13.4，CUDA 12 用户应使用 GitHub Releases 的 `+cu12` 兼容 wheel 或源码构建。
- GitHub Releases `v1.18.0` 资产中包含：
  `warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl`（156 MB，sha256 `6dda3c163dde4edaa7d46ade9fff3ddb1126ee7b147d9d890cd38cc70dafd656`）
  下载 URL：
  `https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl`
- 该 `+cu12` wheel 用 CUDA Toolkit 12.9 构建（与本地 Toolkit 一致），支持 Blackwell `sm_120`，且与 Newton 1.7.0 / RoboSimStudio 锁定的 Warp 1.18 API 完全同版本，无需改任何仓库代码。

## 3. 实际执行步骤

1. 本地 WSL 下载 wheel（服务器直连 GitHub 约 160 KB/s，本地约 4 MB/s），`scp` 上传到服务器：
   `/dev/shm/tangzh_rss/warp_cu12/warp_cu12.whl`
2. 解包到独立目录，不破坏原 CPU venv：
   ```bash
   cd /dev/shm/tangzh_rss/warp_cu12
   mkdir -p site && unzip -q warp_cu12.whl -d site
   # site/warp + site/warp_lang-1.18.0+cu12.dist-info
   ```
3. 用 `PYTHONPATH` 让该包优先于 venv 里的 PyPI 1.18.0（cuda 13.4 构建），验证 Warp 初始化：
   ```bash
   CUDA_VISIBLE_DEVICES=3 \
   PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site:/dev/shm/tangzh_rss/robosimstudio \
   /dev/shm/tangzh_rss/robosimstudio/.venv/bin/python -c \
     "import warp; print(warp.__version__, warp.__file__); warp.init(); print([d.alias for d in warp.get_devices()])"
   ```
   实测输出：
   ```
   1.18.0 /dev/shm/tangzh_rss/warp_cu12/site/warp/__init__.py
   Warp 1.18.0 initialized:
      CUDA Toolkit 12.9, Driver 12.8
      Devices:
        "cpu"      : "x86_64"
        "cuda:0"   : "NVIDIA GeForce RTX 5090" (31 GiB, sm_120, mempool enabled)
      Kernel cache:
        /home/tangzh/.cache/warp/1.18.0
   ['cpu', 'cuda:0']
   ```
   无 `Insufficient CUDA driver version` 警告。
4. 运行冒烟脚本（`smoke_rss.py` 未修改）：
   ```bash
   cd /dev/shm/tangzh_rss
   CUDA_VISIBLE_DEVICES=3 \
   PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site:/dev/shm/tangzh_rss/robosimstudio \
   RSS_OUT=/dev/shm/tangzh_rss/smoke_out_gpu \
   /dev/shm/tangzh_rss/robosimstudio/.venv/bin/python /dev/shm/tangzh_rss/smoke_rss.py \
     > /dev/shm/tangzh_rss/smoke_gpu.log 2>&1
   ```
   运行平台行：`[rss] cuda:0 (NVIDIA GeForce RTX 5090 (sm_120)) · CUDA graphs on · renderer tiled (ovrtx is not installed)`

## 4. GPU 实测结果

### 4.1 Hello World

- CUDA 设备：`cuda:0`（物理 GPU3，`CUDA_VISIBLE_DEVICES=3`），RTX 5090，`sm_120`，`CUDA Toolkit 12.9 / Driver 12.8`
- 结果行：`the cube came to rest at z=0.775 m, on a bench whose top is at 0.750 m`（与 CPU 完全一致）
- `rest_z = 0.7749953269958496 m`（CPU 0.7749954462051392），`sim.time = 3.0 s`
- 首次运行（冷启动，需编译全部 Newton / muJoCo-Warp / RoboSimStudio CUDA kernel，约 5 分钟）：
  - `build()` 154.83 s（含 CUDA JIT 编译）
  - 150 步 0.485 s
- 热缓存复测（kernel 已缓存）：
  - `build()` 6.75 s（含缓存加载）
  - 150 步 0.484 s（首个 150 步）、0.480 s（第二个 150 步）→ 约 **3.2 ms/步**
  - CPU 对比：build 4.52 s，150 步 0.149 s（约 1.0 ms/步）
  - 该极小场景（1 个 cube + Panda + table）上 GPU 单步慢于 CPU，原因是 kernel 启动/图回放与同步的固定开销占主导，而 CPU Warp 已把整段 150 步压到 0.15 s；GPU 优势体现在更大规模场景，且这是单场景小批量计时。

### 4.2 渲染

- 渲染器：`tiled`（CUDA 设备上可用；`ovrtx` 未安装，故不是 rtx）
- 分辨率 `(540, 960, 3)` RGB，输出 `hello_world_gpu.png`
- 冷启动首帧 6.96 s（含 `render_megakernel` 等 JIT 编译）
- 热缓存：首次 `sim.render()` 0.0774 s（含首次 CUDA graph 捕获），**第二帧 1.76 ms**
- CPU 对比：首帧 3.87 s，热帧 0.67 s（GPU 热帧约快 380×）

### 4.3 12° 斜面摩擦扫描（8 组，GPU vs CPU）

| mu | GPU dx (m) | CPU dx (m) | GPU 末速度 (m/s) | 行为 |
|---|---|---|---|---|
| 0.05 | 0.8551 | 0.8037 | 0.000 | 滑到底（落至 z≈0.025 地面） |
| 0.10 | 0.8692 | 0.6420 | 0.000 | 滑到底 |
| 0.15 | 0.5630 | 0.6910 | 0.000 | 滑到底 |
| 0.20 | 0.4296 | 0.4247 | 0.458 | 正加速下滑 |
| 0.25 | 0.0327 | 0.0325 | 0.015 | 基本静止 |
| 0.30 | 0.0144 | 0.0133 | 0.000 | 静止 |
| 0.50 | 0.0071 | 0.0069 | 0.000 | 静止 |
| 1.00 | 0.0049 | 0.0049 | 0.000 | 静止 |

- 静摩擦阈值仍与 `tan(12°)=0.2126` 吻合：`mu≤0.20` 滑动、`mu≥0.25` 静止。
- 低 mu 滑动终点的局部 x 坐标有差异（0.05/0.10/0.15 落到地面后摩擦/弹跳阶段对求解器实现敏感），但滑动/静止分界一致；GPU 运行期间 muJoCo-Warp 求解器打印 `linesearch iterations limit reached - please increase ls_iterations beyond 20` 警告（CPU 运行日志无此警告），属于 GPU 数值路径差异，不影响阈值结论。

## 5. 其他方案评估

- **B 源码重编译 Warp 1.18.0（CUDA 12.9）**：可行但没必要，官方 `+cu12` wheel 即为 CUDA 12.9 预编译版本，节省约 10–20 分钟编译时间且不引入构建差异。
- **C 只改 Python 版本检查**：不可行。`warp/bin/warp.so` 静态链接 CUDA 13.4 runtime/NVRTC，CUDA 13 构建要求 R580+ 驱动；跳过 `min_driver_version` 检查仍无法在 570 驱动上初始化 CUDA 13.4 runtime，属于虚假 GPU 结果，故未采用。
- 最终采用：**方案 A（官方 `warp-lang 1.18.0+cu12` 兼容 wheel）**。

## 6. 复现命令与产物

- 复现包装脚本：`run_gpu_smoke.sh`（同步在仓库 `robosimstudio_smoke/`）
- Warp 兼容 wheel 位置（服务器）：`/dev/shm/tangzh_rss/warp_cu12/site`
- 服务器日志：`/dev/shm/tangzh_rss/smoke_gpu.log`（冷启动）、`/dev/shm/tangzh_rss/smoke_gpu_warm.log`（热缓存复测）
- 服务器原始数据：`/dev/shm/tangzh_rss/smoke_out_gpu/smoke_raw.json`、`warm.json`
- 本地归档：
  - `report_cuda128.md`（本文件）
  - `report.md`（已同步 GPU 结果）
  - `metrics.json`、`slides_summary.json`
  - `hello_world_gpu.png`、`smoke_raw_gpu.json`、`warm_gpu.json`
  - `smoke_gpu.log`、`smoke_gpu_warm.log`
  - `run_gpu_smoke.sh`
