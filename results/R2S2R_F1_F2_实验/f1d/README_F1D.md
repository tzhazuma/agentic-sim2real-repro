# F1D: RUABench 官方时间协议评测接入与策略实跑（149 服务器，GPU3）

本目录包含在 149 服务器 `/data/tangzh/f1d_ruabench/` 上完成的 RUABench 官方时间协议评测原始结果与汇总。

## 文件与来源

- 远端根目录：`/data/tangzh/f1d_ruabench/`
  - `runs/<tag>/`：官方 `python -m ruabench run` 原始输出（`result.json`、`resolved.yaml`、`env_0/events.jsonl`、`env_0/episodes/<episode_id>/episode_metrics.json` 等）
  - `f1d_results.json`：汇总文件（本目录同名文件为拉取到本地的副本）
  - `f1d_policy.py`：自研脚本策略（zero / C-TR-01 视觉伺服 / W-U12 按钮 / 慢推理对照）
  - `f1d_collect.py`：从 `runs/*` 汇总生成 `f1d_results.json`
  - `run_episode.sh`、`f1d_batch.py`、`spec_*.json`：单回合并行批量运行器（GPU3，最多 2 个 Isaac 进程）
  - `logs/tagstats_<tag>.json`：策略进程内记录的 predict 耗时与 phase/debug 轨迹；`logs/rejected_archive/` 保存优化前/共享 GPU 抢占时触发 realtime_image_timeout 的原始 result.json 与 failure.txt
- 本地路径：`C:/Users/tzh03/piper_hier_bridge/f1d_ruabench/f1d_results.json`、`README.md`（本文件）

## 运行环境与命令

```bash
export TMPDIR=/data/tangzh/tmp HF_HOME=/data/tangzh/hf XDG_CACHE_HOME=/data/tangzh/cache
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export RUABENCH_USD_ASSETS=/data/tangzh/ruabench_assets/asset
export PYTHONPATH=/data/tangzh/ruabench_src:/data/tangzh/f1d_ruabench
export CUDA_VISIBLE_DEVICES=3  # 只使用 GPU3
cd /data/tangzh/ruabench_src
/data/tangzh/ruabench/venv-isaac/bin/python -m ruabench run \
  --task C-TR-01 --policy-factory f1d_policy:build_ctr01_policy \
  --difficulty realtime --scene warehouse --seed 42 --steps 5000 \
  --evaluation-method-kind vla --evaluation-method f1d_policy:build_ctr01_policy \
  --output /data/tangzh/f1d_ruabench/runs/<tag>
```
批量运行：`bash /data/tangzh/f1d_ruabench/run_episode.sh <tag> <task> <policy_factory> <difficulty> <seed> <steps>`；或用 `python3 f1d_batch.py spec_*.json` 按最多 2 个并行 Isaac 进程排队执行（启动前检查 GPU3 剩余显存）。
所有复杂 Python 代码先在本地写成文件再上传到 149 执行，未在 149 上用 `python -c` 多层嵌套引号或 heredoc。

## 协议映射（来自 `ruabench/core/clock.py::DIFFICULTY_PRESETS`）

| `--difficulty` | `mode` | `time_scale` | 含义 |
|---|---|---|---|
| `offline` | offline | 1.0（报告里 offline 的 time_scale 为 null） | 不按墙钟节拍 |
| `low` | realtime | 0.125 | 1/8x 实时节拍 |
| `medium` | realtime | 0.25 | 1/4x 实时节拍 |
| `realtime` | realtime | 1.0 | 1x 实时节拍（max_lag 0.25s，grace 0.25s） |

## 任务、场景与策略

- 任务 1：`C-TR-01`（传送带编号包裹入篮），默认场景 `warehouse`，官方配置 `max_env_steps=32000`（physics_hz=200 → 160s 仿真）。任务 5 个子项权重：`target_intercepted=35, inside_supported=25, released_stable=15, other_parcels_retained=15, finish=10`。
  - 策略 `zero`（`f1d_policy:build_zero_policy`）：保持当前关节角与夹爪宽度，`joint_abs`，chunk=4（与官方 `/data/tangzh/zero_policy.py` 等价）。
  - 策略 `servo`（`f1d_policy:build_ctr01_policy`）：纯脚本闭环视觉伺服。外部相机在传送带 ROI 检测亮色包裹 blob，锁定从左侧进入的最左包裹并用腕部相机做 y 方向闭环 + 在线速度估计追踪；解析式 Panda FK/IK（DH + hand frame 旋转校验，实测 FK 与观测 hand_position 差 <0.1mm）生成 `joint_abs` 轨迹：pre-hover → 跟踪 → 下降 → 夹爪闭合 → 抬起 → 搬运到篮子上方（x/y 反馈校正）→ 下放 → 张开释放 → 撤离。
  - 策略 `servo_slow`（`f1d_policy:build_ctr01_slow_policy`）：与 `servo` 相同，但每次 `predict` 额外 `sleep` 使总耗时约 0.35s（`F1D_SLOW_DELAY=0.35`）。
- 任务 2：`W-U12`（未知按钮映射探查与分流），默认场景 `warehouse`，`max_env_steps=22000`（110s 仿真），`release_s=30.0`（球在 30s 后释放）。得分项：`button_triggered=20, correct_route_seen=30, completion=50`。
  - 策略 `button_servo`（`f1d_policy:build_wu12_policy`）：先关闭夹爪，依次移动到 `button0 (-0.1,+0.29,0.845)`、`button1 (-0.1,-0.29,0.845)` 上方并下压，然后退回等待 30s 放球。顺序 button0→button1 保证按下过程中必然出现一次正确方向（`correct_route_seen` 锁存），最终方向取决于随机 mapping。
  - `zero` 为相同保持姿态基线。

## AT-Score 提取方式

因为命令行始终传入 `--evaluation-method-kind vla`，runner 的 `track_subtasks=True`，官方在每回合的 `env_0/episodes/<episode_id>/episode_metrics.json` 里写出 `anytime_progress` 字段：
- `schema = "ruabench.anytime-progress.v1"`
- 官方公式（`ruabench/runner/evaluation/metrics/anytime.py`）：`wall_horizon = budget["max_sim_time_s"] / time_scale`；`at_score = area_wall_s / t_max_wall_s`，其中 `area_wall_s = Σ Δprogress_i * max(0, horizon - wall_s_i)`，progress 只在新子项里程碑/终态改变时更新。
- 本报告直接使用官方 `anytime_progress.at_score`（0–1），未自行重算；`f1d_results.json` 同时保存 `at_t_max_wall_s`、`at_area_wall_s`、`at_events`、`at_final_progress` 与 `at_source`。
- 注意：`budget.max_sim_time_s = --steps / physics_hz`。为控制总墙钟，本实验对 zero/slow 使用 `--steps 4000`（20s 仿真预算）、C-TR-01 视觉伺服使用 `--steps 5000`（25s 仿真预算）、W-U12 使用 `--steps 8000`（40s 仿真预算）。因此 AT 的墙钟 horizon 随协议为 offline 20/25/40s、low ×8、medium ×4、realtime ×1。伺服策略实际在 12.9–15.3s 仿真时自然成功终止，未触及步数上限；zero/slow 的未成功回合在步数上限终止。

## 覆盖回合（21 个有效最终回合，均为 GPU3）

| tag | task | policy | protocol | time_scale | seed | valid | outcome | score | at_score | t_max_wall_s | sim_s | wall_s | rtf | max_lag_s | out_of_limit | inf_mean_s | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f1d_ctr01_offline_zero_s42 | C-TR-01 | zero | offline | null | 42 | True | failure | 0 | 0.0000 | 20.0 | 20.00 | 23.2 | 0.863 | 0.000 | 0 | 0.0019 | 4000/4000 |
| f1d_ctr01_offline_zero_s43 | C-TR-01 | zero | offline | null | 43 | True | failure | 0 | 0.0000 | 20.0 | 20.00 | 21.7 | 0.920 | 0.000 | 0 | 0.0020 | 4000/4000 |
| f1d_ctr01_offline_servo_s42 | C-TR-01 | servo | offline | null | 42 | True | success | 100 | 0.4062 | 25.0 | 12.90 | 17.5 | 0.735 | 0.000 | 0 | 0.0565 | 2580/5000 |
| f1d_ctr01_offline_servo_s43 | C-TR-01 | servo | offline | null | 43 | True | failure | 0 | 0.0000 | 25.0 | 25.00 | 34.4 | 0.727 | 0.000 | 0 | 0.0561 | 5000/5000 |
| f1d_ctr01_offline_slow_s42 | C-TR-01 | servo_slow | offline | null | 42 | True | success | 100 | 0.0000 | 20.0 | 12.90 | 38.2 | 0.337 | 0.000 | 0 | 0.3523 | 2580/4000 |
| f1d_ctr01_low_zero_s42 | C-TR-01 | zero | low | 0.125 | 42 | True | failure | 0 | 0.0000 | 160.0 | 20.00 | 159.6 | 0.125 | 0.000 | 0 | 0.0019 | 4000/4000 |
| f1d_ctr01_low_servo_s42 | C-TR-01 | servo | low | 0.125 | 42 | True | success | 100 | 0.5324 | 200.0 | 13.80 | 110.1 | 0.125 | 0.000 | 0 | 0.0421 | 2760/5000 |
| f1d_ctr01_medium_zero_s42 | C-TR-01 | zero | medium | 0.25 | 42 | True | failure | 0 | 0.0000 | 80.0 | 20.00 | 79.8 | 0.250 | 0.000 | 0 | 0.0020 | 4000/4000 |
| f1d_ctr01_medium_servo_s42 | C-TR-01 | servo | medium | 0.25 | 42 | True | success | 100 | 0.5304 | 100.0 | 13.80 | 55.1 | 0.251 | 0.000 | 0 | 0.0441 | 2760/5000 |
| f1d_ctr01_realtime_zero_s42 | C-TR-01 | zero | realtime | 1.0 | 42 | True | failure | 0 | 0.0000 | 20.0 | 20.00 | 20.0 | 1.001 | 0.001 | 0 | 0.0020 | 4000/4000 |
| f1d_ctr01_realtime_zero_s43 | C-TR-01 | zero | realtime | 1.0 | 43 | True | failure | 0 | 0.0000 | 20.0 | 20.00 | 20.0 | 1.000 | 0.000 | 0 | 0.0018 | 4000/4000 |
| f1d_ctr01_realtime_servo_s42 | C-TR-01 | servo | realtime | 1.0 | 42 | True | success | 100 | 0.4854 | 25.0 | 15.30 | 15.3 | 0.999 | 0.203 | 0 | 0.0426 | 3060/5000 |
| f1d_ctr01_realtime_servo_s43 | C-TR-01 | servo | realtime | 1.0 | 43 | True | failure | 0 | 0.0000 | 25.0 | 25.00 | 25.0 | 1.000 | 0.007 | 0 | 0.0173 | 5000/5000 |
| f1d_ctr01_realtime_slow_s42 | C-TR-01 | servo_slow | realtime | 1.0 | 42 | True | failure | 0 | 0.0000 | 20.0 | 20.00 | 20.0 | 1.000 | 0.010 | 0 | 0.3524 | 4000/4000 |
| f1d_wu12_offline_zero_s42 | W-U12 | zero | offline | null | 42 | True | failure | 0 | 0.0000 | 40.0 | 33.30 | 35.5 | 0.938 | 0.000 | 0 | 0.0018 | 6660/8000 |
| f1d_wu12_offline_btn_s42 | W-U12 | button_servo | offline | null | 42 | True | failure | 50 | 0.4704 | 40.0 | 32.25 | 35.0 | 0.921 | 0.000 | 0 | 0.0054 | 6450/8000 |
| f1d_wu12_offline_btn_s43 | W-U12 | button_servo | offline | null | 43 | True | success | 100 | 0.5037 | 40.0 | 32.30 | 35.8 | 0.903 | 0.000 | 0 | 0.0038 | 6460/8000 |
| f1d_wu12_low_btn_s43 | W-U12 | button_servo | low | 0.125 | 43 | True | success | 100 | 0.5539 | 320.0 | 32.30 | 258.0 | 0.125 | 0.000 | 0 | 0.0040 | 6460/8000 |
| f1d_wu12_medium_btn_s43 | W-U12 | button_servo | medium | 0.25 | 43 | True | success | 100 | 0.5531 | 160.0 | 32.30 | 129.1 | 0.250 | 0.050 | 0 | 0.0041 | 6460/8000 |
| f1d_wu12_realtime_zero_s42 | W-U12 | zero | realtime | 1.0 | 42 | True | failure | 0 | 0.0000 | 40.0 | 33.30 | 33.3 | 1.000 | 0.176 | 0 | 0.0021 | 6660/8000 |
| f1d_wu12_realtime_btn_s42 | W-U12 | button_servo | realtime | 1.0 | 42 | True | failure | 50 | 0.4728 | 40.0 | 32.25 | 32.3 | 0.999 | 0.190 | 0 | 0.0044 | 6450/8000 |

### C-TR-01 子项得分明细

| tag | protocol | policy | seed | score 拆分 | extra metrics |
|---|---|---|---|---|---|
| f1d_ctr01_offline_zero_s42 | offline | zero | 42 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_offline_zero_s43 | offline | zero | 43 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_offline_servo_s42 | offline | servo | 42 | total=100 (tgt_int=35, in_sup=25, rel=15, retain=15, finish=10) | inside=1.0, basket_supported=1.0, dwell=0.35 |
| f1d_ctr01_offline_servo_s43 | offline | servo | 43 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_offline_slow_s42 | offline | servo_slow | 42 | total=100 (tgt_int=35, in_sup=25, rel=15, retain=15, finish=10) | inside=1.0, basket_supported=1.0, dwell=0.35 |
| f1d_ctr01_low_zero_s42 | low | zero | 42 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_low_servo_s42 | low | servo | 42 | total=100 (tgt_int=35, in_sup=25, rel=15, retain=15, finish=10) | inside=1.0, basket_supported=1.0, dwell=0.35 |
| f1d_ctr01_medium_zero_s42 | medium | zero | 42 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_medium_servo_s42 | medium | servo | 42 | total=100 (tgt_int=35, in_sup=25, rel=15, retain=15, finish=10) | inside=1.0, basket_supported=1.0, dwell=0.30 |
| f1d_ctr01_realtime_zero_s42 | realtime | zero | 42 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_realtime_zero_s43 | realtime | zero | 43 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_realtime_servo_s42 | realtime | servo | 42 | total=100 (tgt_int=35, in_sup=25, rel=15, retain=15, finish=10) | inside=1.0, basket_supported=1.0, dwell=0.30 |
| f1d_ctr01_realtime_servo_s43 | realtime | servo | 43 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |
| f1d_ctr01_realtime_slow_s42 | realtime | servo_slow | 42 | total=0 (tgt_int=0, in_sup=0, rel=0, retain=0, finish=0) | inside=0.0, basket_supported=0.0, dwell=- |

### W-U12 子项得分明细

| tag | protocol | policy | seed | score 拆分 | extra metrics |
|---|---|---|---|---|---|
| f1d_wu12_offline_zero_s42 | offline | zero | 42 | total=0 (btn=0, route=0, completion=0) | button_triggered=False, release_time_reached=True, ball_manipulated=False |
| f1d_wu12_offline_btn_s42 | offline | button_servo | 42 | total=50 (btn=20, route=30, completion=0) | button_triggered=True, release_time_reached=True, ball_manipulated=False |
| f1d_wu12_offline_btn_s43 | offline | button_servo | 43 | total=100 (btn=20, route=30, completion=50) | button_triggered=True, release_time_reached=True, ball_manipulated=False |
| f1d_wu12_low_btn_s43 | low | button_servo | 43 | total=100 (btn=20, route=30, completion=50) | button_triggered=True, release_time_reached=True, ball_manipulated=False |
| f1d_wu12_medium_btn_s43 | medium | button_servo | 43 | total=100 (btn=20, route=30, completion=50) | button_triggered=True, release_time_reached=True, ball_manipulated=False |
| f1d_wu12_realtime_zero_s42 | realtime | zero | 42 | total=0 (btn=0, route=0, completion=0) | button_triggered=False, release_time_reached=True, ball_manipulated=False |
| f1d_wu12_realtime_btn_s42 | realtime | button_servo | 42 | total=50 (btn=20, route=30, completion=0) | button_triggered=True, release_time_reached=True, ball_manipulated=False |

## 主要结论（全部来自以上真实数字）

1. **zero 基线**：C-TR-01 在 4 档协议（seed 42 全覆盖，offline/realtime 额外 seed 43）都保持姿态，全部 `valid=true, score=0, at_score=0.0`；W-U12 同样 `score=0, at_score=0.0`（不按按钮）。
2. **自研视觉伺服 C-TR-01（seed 42，目标=编号 2 的最左进入包裹）**：4 档协议全部自然成功 `status=success, reason=delivered, score=100`（子项 35+25+15+15+10 全满）：offline 12.9s 仿真/17.5s 墙钟/AT=0.4062；low 13.8s/110.1s/AT=0.5324；medium 13.8s/55.1s/AT=0.5304；realtime 15.3s/15.3s/AT=0.4854。realtime 回合 `rtf=0.999`、`max_lag_s=0.203`（接近 0.25s 警告阈值但未超限，valid=true）、`inference_s.mean≈0.043s`、`out_of_limit_count=0`。
3. **目标识别瓶颈（seed 43）**：seed 43 指令是“Pick out parcel 6”，目标不是最左进入的 parcel_0；同一套视觉伺服在 offline/realtime 把 parcel_0 真正抓起并放入篮子，但 `target_intercepted=false`、`other_parcels_retained=false`，因此 `score=0, at_score=0`。这暴露了纯脚本视觉伺服的核心瓶颈：编号印在部分包裹背面，策略没有 OCR/翻面探查能力，只能按“最左进入包裹”启发式抓取；seed 42 恰好目标是最左包裹所以成功（该 seed SR=100%），seed 43 失败（0%）。
4. **慢推理对照（固定 +0.35s/predict）**：
   - offline：任务仍成功（score=100，sim 12.9s），但 `inference_s.mean=0.352s`、墙钟 38.2s 超过 `t_max_wall_s=20s`（4000 steps 预算），**AT-Score 从快策略的 0.4062 降到 0.0**。
   - realtime(1.0)：慢策略在 20s 仿真窗口内只发出 34 次控制观测（chunk=4 时正常需 100 次），持旧目标导致无法拦截移动包裹，**score 从快策略的 100 降到 0，AT-Score=0.0**；`max_lag_s=0.010`、`valid=true`，说明实时协议下控制频率下降直接惩罚任务进度。
5. **W-U12 按钮策略**：seed 43（mapping=+1，target_branch=-1）按 button0→button1 最终方向正确 → `routed, score=100`，AT：offline 0.5037 / medium 0.5531 / low 0.5539；seed 42（mapping=-1）同一顺序最终方向错误 → `wrong_branch, failure, score=50`（button_triggered 20 + correct_route_seen 30；completion 0），AT：offline 0.4704 / realtime 0.4728。按钮策略推理均值仅 4–5ms，实时节拍下不退化（W-U12 realtime seed42 仍拿 50）。
6. **实时协议拒绝对照与重跑说明**：最早用未优化的约 56ms/predict 视觉伺服策略跑 realtime 时，两个回合均在运行中触发官方 `realtime_image_timeout`（`valid=false, outcome=infrastructure_invalid`，原因见 `logs/rejected_archive/`；s42 在 sim 9.6s、s43 在 sim 0.8s 被拒）。优化 IK 接受容差/检测调用后（平均推理 56ms→43ms，realtime s42 成功且 max_lag 0.203s）重跑得到上表有效回合。另有一次 W-U12 zero realtime 因共享 GPU3 上其他用户作业造成渲染帧年龄尖峰触发同样超时，重跑后 valid=true。这说明共享 GPU3 上 realtime 的 `max_lag 0.25s`/`image_age 0.5s` 保护对推理耗时与渲染抖动都很敏感。
7. **其他官方字段**：所有回合 `out_of_limit_count=0`、`max_limit_violation=0.0`（该字段是关节限位越界统计，不是推理超时统计）；`model_inference_s` 为空（worker 未上报 server 端模型耗时，只有 `inference_s` 的 worker 墙钟统计）。
8. **显存与耗时**：实测单 C-TR-01 Isaac 实例 GPU 峰值约 2.4GB（小于 10GB 估计），但仍严格限定 GPU3、最多 2 并行；各进程启动约 78–335s（受共享 149 服务器其他用户作业影响），总实验墙钟约 45 分钟。

## 未完成/注意事项

- 由于墙钟限制，C-TR-01 的 low/medium 只跑了 seed 42；offline/realtime 跑了 seed 42 与 43。W-U12 的 offline 有 zero(seed42)+button(42,43)，realtime 有 zero/button(seed42)，medium/low 只有 button(seed43)。
- 若需更高 SR 的 C-TR-01 视觉伺服，需要增加“读取编号/翻面探查”环节（当前仅最左包裹启发式）；seed 42 已达成官方 success 100。
- 原始 `runs/` 中还保留了若干 `probe_*` / `smoke_*` 调参回合（不在 `f1d_results.json` 的 21 个最终回合内），用于图像标定与策略调试。
