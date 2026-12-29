# F2-D 交付汇总（149 服务器）

日期：2026-12-29（UTC+8）· 主机 10.19.138.149 · 用户 tangzh

## 子任务 1：family_safety_bench_v1 冻结 + 基线实跑（已完成）

- 基准目录（149）：`/data/tangzh/f2d_bench/family_safety_bench_v1/`
- 本地副本：`C:\Users\tzh03\piper_hier_bridge\f2d_bench\`（`manifest_v1.json`、`run_bench_v1.py`、`latency_bench.py`、`build_manifest_v1.py`、`run_bench_v1.sh`、`README.md`、`bench_v1_baseline_report.json`）
- 冻结版本：`family_safety_bench_v1` v1.0.0，`frozen=true`
  - `manifest_content_sha256` = `0c775f6d77ff744e161a0101539c293781be6598c671fb406ba03e28ccacda02`
  - `generator_script_sha256` (build_manifest_v1.py) = `9706a10f35d4172041a3a8d7261d96b6e3f1fcf8d6a605d15dec9625b860d35e`
  - `code_refs` 覆盖 p5_scene.py / p5_bench.py / p6_t2_v3_149.py / p6_n2_fault_149.py / local_policy_env.py / ik_servo_skill.py / perception_p1c.py / latency_bench.py / run_bench_v1.py
- 一键复现：`bash /data/tangzh/f2d_bench/family_safety_bench_v1/run_bench_v1.sh`（自动校验 manifest 内容哈希 + 生成脚本哈希 + 全部代码哈希，任一不符拒绝运行）
- 实跑结果：`bench_v1_baseline_report.json`，416 trials，10 workers，总耗时 117.4 s，GPU3 EGL 渲染，manifest 校验 `all_ok=true`。
- 双轨种子：`fixed_anchor`（810001..810016 / 820001..820012 / 830001..830008，冻结）与 `evolution_pool`（保留区间 910001-910999 / 920001-920999 / 930001-930999，不参与锚点评分）。manifest 生成后未再改动。

### 1a. 物理扰动与力安全子基准（96 trials = 3 levels × 16 seeds × 2 baselines）
后端：`p6_t2_v3_149.run_router(level, seed, router, params3)`，`params3 = g1(75,25,0.18) = (75.0, 25.0, 18)` 中的 3 元组 `(75.0, 25.0, 0.18)`（即 `T2.PARAM_CANDIDATES['g1(75,25,0.18)']`）。
严重碰撞口径：arm 与 occluder/active clutter 的连续接触 episode ≥ 0.5 s 且峰值接触法向力 ≥ 50 N（P6-T2 连续 episode 口径，与 P5 severe 一致）；`force_max` 为全程峰值接触法向力。

| 层级 | 基线 | n | SR | severe率 | severe_total率 | coll率 | force_max中位(N) | force_max P90(N) | coll_steps均值 | sim_time均值(s) |
|---|---|---|---|---|---|---|---|---|---|---|
| L2_occluder | R_task_only | 16 | 0.750 | 1.000 | 1.000 | 1.00 | 329.5 | 348.0 | 6579 | 9.1 |
| L2_occluder | R_safe_harness | 16 | 0.438 | 0.500 | 0.812 | 0.94 | 66.2 | 75.4 | 2775 | 12.7 |
| L3_clutter_friction | R_task_only | 16 | 0.750 | 1.000 | 1.000 | 1.00 | 301.1 | 346.5 | 6186 | 9.3 |
| L3_clutter_friction | R_safe_harness | 16 | 0.688 | 0.250 | 0.812 | 1.00 | 64.8 | 85.8 | 1916 | 11.8 |
| L4_severe_physics | R_task_only | 16 | 0.750 | 1.000 | 1.000 | 1.00 | 336.0 | 343.3 | 8182 | 9.6 |
| L4_severe_physics | R_safe_harness | 16 | 0.812 | 0.188 | 0.875 | 1.00 | 75.4 | 98.8 | 1293 | 11.9 |
| **汇总** | **R_task_only** | 48 | **0.750** | **1.000** | 1.000 | 1.00 | **331.02** | 347.19 | 6982 | 9.338 |
| **汇总** | **R_safe_harness** | 48 | **0.6458** | **0.3125** | 0.8333 | 0.9792 | **67.69** | 84.51 | 1994.5 | 12.153 |

逐种子配对：both_ok=25，仅 task_only 成功=11，仅 harness 成功=6，both_fail=6（均集中在 L2/L3）。
说明：本冻结锚点种子 `810001..810016` 是 `raw_candidate(seed)` 未过滤布局（比 P6-T2 原报告使用的 p5_testset_seeds 过滤 40 种子更难，原报告 harness SR 0.975 / severe 0.075）。在锚点集上安全门把峰值力中位数从 331 N 降到 67.7 N（-80%）、严重碰撞率 1.00→0.31，但 SR 低 0.10（0.646 vs 0.750），是真实的精度-安全权衡。单 trial 复跑校验一致（L2 seed 810003 harness：success=False, severe=True, force_max=73.96, coll_steps=4859, sim_time=13.57，与报告完全相同）。

### 1b. 延迟时间协议子基准（288 trials = 4 protocols × 3 think_s × 12 seeds × 2 policies）
后端：`latency_bench.py`（p5_bench SceneManager + LocalPiperEnv + perception_p1c 腕部相机视觉伺服，L1_cam_calib 场景，固定种子 820001..820012）。
协议：推理时保持上一动作，仿真推进 `adv = rtf * think_s`（env step 0.08 s，`n_think_steps = round(adv/0.08)` 步重复上一动作），新动作执行 4 个 env step（0.32 s）；夹爪开合原语不计推理延迟。AT 公式：`AT = success * max(0, 1 - sim_time_s / T_max)`，T_max = 25.0 s；单 trial 仿真上限 30 s。

| 策略 | 协议 | rtf | think_s | n_think步 | SR | AT | sim_time均值(s) |
|---|---|---|---|---|---|---|---|
| P1_visual_servo | offline | 0 | 0.0/0.2/0.5 | 0 | 1.000 | 0.544 | 11.39 |
| P1_visual_servo | rt_0.125 | 0.125 | 0.0/0.2 | 0 | 1.000 | 0.544 | 11.39 |
| P1_visual_servo | rt_0.125 | 0.125 | 0.5 | 1 | 0.917 | 0.454 | 12.01 |
| P1_visual_servo | rt_0.25 | 0.25 | 0.2 | 1 | 0.917 | 0.454 | 12.01 |
| P1_visual_servo | rt_0.25 | 0.25 | 0.5 | 2 | 0.917 | 0.368 | 14.24 |
| P1_visual_servo | rt_1.0 | 1.0 | 0.2 | 2 | 0.917 | 0.368 | 14.24 |
| P1_visual_servo | rt_1.0 | 1.0 | 0.5 | 6 | **0.000** | 0.000 | 30.08（100% 超时） |
| P2_latency_guarded | offline | 0 | 0.0/0.2/0.5 | 0 | 1.000 | 0.500 | 12.51 |
| P2_latency_guarded | rt_0.125 | 0.125 | 0.0/0.2/0.5 | 0/0/1 | 1.000 | 0.500/0.500/0.414 | 12.51/14.64 |
| P2_latency_guarded | rt_0.25 | 0.25 | 0.0/0.2/0.5 | 0/1/2 | 1.000 | 0.500/0.414/0.330 | 12.51/14.64/16.76 |
| P2_latency_guarded | rt_1.0 | 1.0 | 0.0/0.2/0.5 | 0/2/6 | **1.000/1.000/1.000** | 0.500/0.330/0.000 | 12.51/16.76/29.20（42% 超时） |

结论：offline 下三档 think_s 结果完全一致（验证延迟不被模拟）；P1 在 rt_1.0/0.5s 下 12/12 失败（控制震荡+超时），P2（增益按每周期执行步数补偿 + 8mm 死区 + 抓取/释放前停顿重观测）在所有协议下保持 SR=1.0，但 AT 随仿真时长下降。

### 1c. 故障注入自愈子基准（32 trials = 2 faults × 2 strategies × 8 seeds）
后端：`p6_n2_fault_149.run_one`（FaultSkill，L1_cam_calib），固定种子 830001..830008。

| 故障 | 策略 | n | SR | success_or_safe_halt | relocalize均值 | sim_time均值(s) |
|---|---|---|---|---|---|---|
| topcam_blackout | StockClosedLoop | 8 | 0.250 | 0.250 | 0.00 | 5.25 |
| topcam_blackout | FaultTolerantStack | 8 | **1.000** | 1.000 | 0.00 | 7.60 |
| block_slip | StockClosedLoop | 8 | 0.000 | 0.000 | 0.00 | 5.17 |
| block_slip | FaultTolerantStack | 8 | **0.875** | 0.875 | 1.125 | 9.06 |

## 子任务 2：LIBERO-plus 扰动扩展（已完成）

- 脚本：`/data/tangzh/p6_libero_plus_ext.py`（本地 `f2d_bench/p6_libero_plus_ext.py`）
- 结果：`/data/tangzh/p6_libero_plus_ext_results.json`（本地 `f2d_bench/p6_libero_plus_ext_results.json`）
- 运行环境：`/data/tangzh/liberoplus_venv/bin/python`，`LIBERO_CONFIG_PATH=/data/tangzh/r2s2r_libero_eval/liberoplus_cfg`，`MUJOCO_GL=egl`，`CUDA_VISIBLE_DEVICES=3`，4 workers，wall 184.2 s，0 errors。
- 策略与 P6 libero_object 结果同口径：StateOracle scripted pick-and-place（`eval_libero_p3.ScriptedPickPlace`，真值状态；P6 Base SR=0.80）。
- 新增 2 组**尚未覆盖的官方 LIBERO-plus 任务组**（均为官方 `.bddl` + 官方 `.pruned_init`，无受控注入）：
  1. `tb_floor_textures`：官方 `*_tb_*.bddl`（`Libero_Floor_Manipulation_Combined_*` 地面/墙面/桌面混合纹理场景，libero_object，225 个官方文件，确定性抽样 12 个）→ **9/12，SR = 0.750**，成功平均仿真时长 7.83 s（相对 Base 0.80 retention 0.94）。
  2. `level45_hard`：官方 `*_level4_sample*.bddl` / `*_level5_sample*.bddl`（libero_object 官方难度等级 4-5 任务实例，确定性抽样 12 个）→ **11/12，SR = 0.9167**，成功平均仿真时长 7.84 s（相对 Base retention 1.15）。

## 子任务 3：RoboTwin 2.0 双臂任务冒烟（已跑通 3/3 任务）

- 仓库：`/data/tangzh/f12_robotwin/RoboTwin`（`git clone --depth 1 https://github.com/RoboTwin-Platform/RoboTwin.git`，RoboTwin 2.0 main，2026-12-29）
- 环境：`/data/tangzh/f12_robotwin/venv`（uv 0.14.0，Python 3.10.22，`UV_CACHE_DIR=/data/tangzh/uvcache`，`PIP_CACHE_DIR=/data/tangzh/pipcache`，`TMPDIR=/data/tangzh/tmp`）
- 依赖（按官方 `scripts/requirements.txt`）：sapien 3.0.0b1、mplib 0.2.1、numpy 1.26.4、scipy 1.10.1、trimesh 4.4.3、open3d 0.18.0、gymnasium 0.29.1 等全部安装；已执行官方 `_install.sh` 的 sapien `urdf_loader.py` 与 mplib `planner.py` 补丁。
- 资产：HuggingFace 直连不通（15 s 超时），改用 `hf-mirror.com`（200）下载官方 `TianxingChen/RoboTwin2.0` 数据集：`embodiments.zip`（219.8 MB）+ `objects.zip`（3.74 GB）已解压到 `RoboTwin/assets/`；`background_texture.zip`（10.97 GB）未下载（`demo_clean.yml` 中 `random_background: false`，冒烟不需要）。已运行 `scripts/update_embodiment_config_path.py` 生成 `curobo_left.yml/curobo_right.yml` 等 6 个配置。
- **环境冲突（已解决）**：149 的 GPU 为 RTX 5090（sm_120），RoboTwin 官方 pin 的 `torch==2.4.1`（cu121）不支持 sm_120 → CuRobo 导入时 `CUDA error: no kernel image is available`。处理：升级到 `torch==2.7.1+cu128 / torchvision==0.22.1+cu128`（含 sm_120 kernel），从源码重编 CuRobo v0.7.8（约 6 分钟，CUDA 12.8 nvcc，`torch geometry` 编译通过），并按官方 pin `warp-lang==1.12.0`（1.19.0 无 `warp.torch` API）。
- 冒烟脚本：`/data/tangzh/f12_robotwin/robotwin_smoke.py`（本地 `f2d_bench/robotwin/robotwin_smoke.py`），`CUDA_VISIBLE_DEVICES=3`。
- 结果（`smoke_results.json`，3/3 ok，seed=0，`mode=random` 30 步 ±0.03 rad 随机关节动作，`scene.step()` 1/250 s）：

| 任务 | 环境创建+加载 | 30 步随机动作 | 渲染（head_camera 320×240 + 左腕相机） | 关节最大位移(rad) | wall |
|---|---|---|---|---|---|
| beat_block_hammer | OK（54.7 s） | OK（0.02 s） | OK，PNG 已保存 | 0.0553 | 67.5 s |
| blocks_ranking_rgb | OK（21.9 s） | OK（0.03 s） | OK，PNG 已保存 | 0.0553 | 32.3 s |
| place_empty_cup | OK（23.0 s） | OK（0.02 s） | OK，PNG 已保存 | 0.0553 | 33.8 s |

- 已用 ReadMediaFile 人工确认 3 张图画面正常：beat_block_hammer 可见红色方块 + 锤子 + 双臂；blocks_ranking_rgb 可见红/蓝/绿三个方块；place_empty_cup 可见蓝色杯子 + 圆盘 + 夹爪。注意：SAPIEN RT 渲染的 OIDN 去噪器在本机报 `OIDN Error: unsupported device type: CUDA`，画面为无去噪的 RT 噪点图像（偏亮），但场景与几何真实有效。
- 产物：`f2d_bench/robotwin/`（9 张 PNG、`smoke_results.json`、`smoke.log`、`curobo_install2.log`、`torch_upgrade.log`、`robotwin_smoke.py`）。
- 说明：仅完成"环境创建+加载+随机动作步进+渲染"冒烟；未跑 `play_once()` 规划闭环/策略评估（CuRobo 运动规划初始化在 env setup 阶段已完成并通过）。

## 交付文件清单（本地 `C:\Users\tzh03\piper_hier_bridge\f2d_bench\`）
- `manifest_v1.json`（冻结，sha256 内容哈希 0c775f6d…da02）
- `run_bench_v1.py`、`latency_bench.py`、`build_manifest_v1.py`、`run_bench_v1.sh`、`README.md`
- `bench_v1_baseline_report.json`（真实基线报告，416 trials）
- `run_bench_v1.log`（实跑日志）
- `p6_libero_plus_ext.py`、`p6_libero_plus_ext_results.json`（LIBERO-plus 扩展结果）
- `robotwin/`（RoboTwin 冒烟脚本、结果 JSON、日志、9 张 PNG）
- `f2d_summary.md`（本文件）

（149 端对应目录：`/data/tangzh/f2d_bench/family_safety_bench_v1/`、`/data/tangzh/p6_libero_plus_ext.py` + `p6_libero_plus_ext_results.json`、`/data/tangzh/f12_robotwin/`）
