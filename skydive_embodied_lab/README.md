# Skydive Embodied Lab (`skydive_embodied_lab`)

**Date:** 2026-12-17  
**Remote Workspace (`10.19.138.149`):** `/data/tangzh/skydive_lab/`  
**Local Results Mirror:** [`Skydive_Embodied_Lab/SUMMARY.md`](file:///C:/Users/tzh03/Downloads/%E5%A4%8D%E7%8E%B0%E7%BB%93%E6%9E%9C/Skydive_Embodied_Lab/SUMMARY.md)  
**Kimi Collaboration Handoff:** [`KIMI_COLLAB_HANDOFF.md`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/KIMI_COLLAB_HANDOFF.md)

---

## 1. Overview (Phase 1 + Phase 2 `v2/`)

`skydive_embodied_lab` houses self-contained MuJoCo 4.1 (`MUJOCO_GL=egl`) and 2D real-time embodied benchmark suites extending our Skydive / RUABench investigation without touching Kimi Code's `skydive_ruabench_like/rt_bench.py` or `RUABench_IsaacSim` work.

Both Phase 1 and Phase 2 (`v2/`) tracks were executed against live endpoints (`10.19.138.148:8000` `qwen3-vl-4b-instruct`, `127.0.0.1:18080` `qwen4-basalt`) and verified (`PASS` across all tracks, `0` leaked secrets, `0` modified Kimi files).

### Phase 2 (`v2/`) Headline Breakthroughs

1. **`p0_async_dual/v2/` — Heterogeneous Async Dual-System & `RUABench` PolicySpec**
   - Combines `qwen3-vl-4b-instruct` (step-0 semantic anchor) with `qwen4-basalt` (`0.146 s` median P50 text-only replanner via Visual-to-Text descriptor) over the `0.60 s`-cooldown Kalman-lead System 1 servo (`hetero_backends.py`, `controllers_v2.py`).
   - **P1 Cross-Suite Rescue (`Online 1.0x`, `n=20`/row):** Lifts `sync_vlm` (`20.00% SR / 0.1783 (17.83) AT-Score`) -> `full_async_dual` (`80.00% SR / 0.3608 (36.08) AT-Score`) -> **`hetero_async_dual` (`90.00% SR / 91.25 Score / 0.4267 (42.67) AT-Score`)**, tripling `t04_thermal_anneal_deadline` (`20% -> 60% SR`).
   - **High-Speed `2.4x` (`1.0x` RT, `n=8` macro):** Rescues `conveyor_intercept (2.4x)` from **`0.00% -> 100.00% SR / 0.4534 (45.34) AT-Score`** and lifts macro from `37.50% SR / 0.2066 (20.66) AT-Score` to **`100.00% SR / 100.00 Score / 0.3862 (38.62) AT-Score`** (`8.7x` lower S2 latency: `2.371 s -> 0.273 s`).
   - **`ruabench_async_policy.py`:** Implements `PolicySpec` (`p0-hetero-async-dual`) + `VLAAdapter` matching Kimi's [`zero_policy.py`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/results/RUABench_IsaacSim/zero_policy.py) (`--test` verified: `40` steps, `[4, 8]` output, `P50 = 1.814 ms` standalone / `2.461 ms` with live S2).
2. **`p1_agentic_timebench/v2/` — Hardened Agentic TimeBench (12 Archetypes)**
   - Adds Typed MJCF Helper API (`0` `mocap_pos` `IndexError`s), Stage-1 Camera Self-Occlusion Gate (`2` catches on `t06` at `32.33 px` -> repaired to `221.38 px`), and Closed-Loop Stage-2 `TemporalGuard` Feedback Repair.
   - Achieves **`Pass@4 = 12/12 (100.0%)`** (up from `70.0%`), **`5/5 (100.0%)` Stage-1 repair**, and **`10/10 (100.0%)` Stage-2 real-task acceptance** (after `t08` repair; negative stress controls `t11`/`t12` kept rejected), with pooled Spearman **$\rho_{\text{SR}} = -0.7762$**, **$\rho_{\text{AT}} = -0.8127$** ($p < 10^{-8}$).
   - Live `qwen3-vl-4b-instruct` 10-task evaluation (`357` calls, `0.0%` parse fail): `Offline` **`30.0% SR / 56.67 Score / 0.5125 (51.25) AT-Score`** vs `Online 1.0x` **`3.3% SR / 22.27 Score / 0.1535 (15.35) AT-Score`**.
3. **`p3_multi_backend/v2/` — Sub-5 ms Pre-Gate & Non-Destructive `NanoSkydive` Multi-Backend**
   - `PreGateClassifier` (`pregate_router.py`) removes v1's synchronous `T_4B + T_35B` cascade in `3.3–4.7 ms`, routing clean frames straight to `qwen4-basalt` (`ALREADY_NORMALIZED_0_1000` + `lead_norm`), ambiguous/step-0 frames to `qwen3-vl-4b` (`UITARSAdapter`), and settled duplicates to zero-token `SKIP`.
   - **`rt_bench_v2` (`64` eps/config):** **`pregate_hetero`** reaches **`45.31% SR / 46.64 Score / 0.4099 (40.99) AT-Score`** at **`P50 = 0.1796 s`** (**`9.8x` faster** than v1 sync `1.7626 s`), achieving **`100.0% SR / 0.8475 (84.75) AT-Score`** at `offline` and **`75.0% SR / 0.7623 (76.23) AT-Score`** at `0.25x` (vs **`0.0% SR`** for both baselines).
   - **`nanoskydive_multibackend.py` (`oss/NanoSkydive` untouched):** Fixes upstream `self.grid` bug (`0.0% SR / 0.0000 (0.00) AT-Score` -> `33.33% SR / 0.2222 (22.22) AT-Score` via `gridfix_rcr`) and boosts core aggregate (`put`, `sort`, `put_realtime`) to **`83.33% SR / 86.67 Score / 0.7290 (72.90) AT-Score`** (`put_realtime 1.0x`: **`100.0% SR / 0.8282 (82.81) AT-Score`**).

---

## 2. Directory Structure (Phase 1 + Phase 2 `v2/`)

| Local Path (`agentic-sim2real-repro/skydive_embodied_lab/`) | Remote Path (`10.19.138.149:/data/tangzh/skydive_lab/`) | Purpose |
| :--- | :--- | :--- |
| `p0_async_dual/` (`mjcf_env.py`, `vlm_perception.py`, `controllers.py`, `run_benchmark.py`, `results*.json`, `*.log`) | `/data/tangzh/skydive_lab/p0_async_dual/` | Phase 1 Async Dual-System MuJoCo benchmark (`104` episodes) |
| [`p0_async_dual/v2/`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p0_async_dual/v2/results_p0_v2.json) (`controllers_v2.py`, `hetero_backends.py`, `ruabench_async_policy.py`, `run_p0_v2_suite.py`, `results_p0_v2.json`, `run_v2.log`) | `/data/tangzh/skydive_lab/p0_async_dual/v2/` | Phase 2 Hetero Async Dual (`4B + Basalt`), P1 rescue, `2.4x` head-to-head, `PolicySpec` adapter |
| `p1_agentic_timebench/` (`sim_engine.py`, `synthesizer.py`, `temporal_guard.py`, `eval_vlm.py`, `tasks/`, `sample_frames/`, `*.json`) | `/data/tangzh/skydive_lab/p1_agentic_timebench/` | Phase 1 Agentic MJCF synthesis & `TemporalGuard` |
| [`p1_agentic_timebench/v2/`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p1_agentic_timebench/v2/results_p1_v2.json) (`sim_engine_v2.py`, `synthesizer_v2.py`, `temporal_guard_v2.py`, `eval_vlm_v2.py`, `results_p1_v2.json`, `calibration_results.json`, `synthesis_report.json`, `vlm_eval_results.json`, `tasks/`, `sample_frames/`) | `/data/tangzh/skydive_lab/p1_agentic_timebench/v2/` | Phase 2 Typed MJCF API, occlusion gate, closed-loop Stage-2 repair, 12-archetype suite |
| `p3_multi_backend/` (`rt_bench_v2.py`, `backend_router.py`, `mujoco_skydive_env.py`, `run_ablation_suite.py`, `results.json`, `run.log`) | `/data/tangzh/skydive_lab/p3_multi_backend/` | Phase 1 `rt_bench_v2`, multi-backend router, RCR & Frame-Diff ablations |
| [`p3_multi_backend/v2/`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p3_multi_backend/v2/results_p3_v2.json) (`pregate_router.py`, `nanoskydive_multibackend.py`, `run_v2_suite.py`, `results_p3_v2.json`, `run_v2.log`) | `/data/tangzh/skydive_lab/p3_multi_backend/v2/` | Phase 2 `<5 ms` Pre-Gate router & non-destructive `NanoSkydive` multi-backend |
| *(Remote only — large git clones & venvs)* | `/data/tangzh/skydive_lab/oss/`, `venv_sim/`, `env_safe.sh` | 7 cloned Skydive OSS repos, Python 3.12 EGL venv, disk-safe env wrapper |

---

## 3. Running & Drop-In `RUABench` Usage on Host 149

Always source `env_safe.sh` first so `/` and `/dev/shm` remain untouched:

```bash
source /data/tangzh/skydive_lab/env_safe.sh

# Compile-check all Phase 2 v2 scripts
/data/tangzh/skydive_lab/venv_sim/bin/python -m py_compile \
  /data/tangzh/skydive_lab/p0_async_dual/v2/*.py \
  /data/tangzh/skydive_lab/p1_agentic_timebench/v2/*.py \
  /data/tangzh/skydive_lab/p3_multi_backend/v2/*.py

# Verify RUABench PolicySpec adapter (40 steps, [4, 8] output)
/data/tangzh/skydive_lab/venv_sim/bin/python \
  /data/tangzh/skydive_lab/p0_async_dual/v2/ruabench_async_policy.py --test

# Drop-in RUABench execution once ruabench + isaacsim + RLinf/assets are ready:
export PYTHONPATH="/data/tangzh/skydive_lab/p0_async_dual/v2:${PYTHONPATH}"
python -m ruabench eval --spec ruabench_async_policy --task C-TR-01 --scene warehouse \
  --seed 42 --mode online --output /data/tangzh/ruabench/runs/ct01_p0_hetero
```

---

## 4. Safe Git Commit Instructions (Zero Conflict)

Stages **only** `skydive_embodied_lab/`, leaving pre-existing local edits in `skydive_ruabench_like/rt_bench.py` untouched:

```powershell
cd C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro
git status -sb
Get-ChildItem -Path .\skydive_embodied_lab -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
git add skydive_embodied_lab/
git diff --cached --stat
git commit -m "Add skydive_embodied_lab Phase 1 & Phase 2 v2 (hetero async dual, P1 v2, P3 Pre-Gate, NanoSkydive) and Kimi handoff"
```

See [`KIMI_COLLAB_HANDOFF.md`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/KIMI_COLLAB_HANDOFF.md) for full `PolicySpec` details, endpoint inventory, and joint next steps.
