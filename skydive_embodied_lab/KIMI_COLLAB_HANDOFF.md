# Kimi Code Collaboration Handoff (`skydive_embodied_lab` <-> `skydive_lab`)

**Date:** 2026-12-17  
**Status:** Phase 1 & Phase 2 Verified (`PASS` across all tracks, `0` leaked secrets)  
**Remote Host:** `tangzh@10.19.138.149` (`/data/tangzh/skydive_lab/`)  
**Local Repo Subfolder:** [`skydive_embodied_lab`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/)  
**Local Results Summary:** [`Skydive_Embodied_Lab/SUMMARY.md`](file:///C:/Users/tzh03/Downloads/%E5%A4%8D%E7%8E%B0%E7%BB%93%E6%9E%9C/Skydive_Embodied_Lab/SUMMARY.md)

---

## 1. Safety & Co-Existence Guarantees Verified

1. **Zero interference with Kimi Code's workspaces & processes:**
   - `skydive_ruabench_like/rt_bench.py` (pre-existing `--nonperiodic` working-tree diff) was left **100% untouched** (`git status -sb` shows only `?? skydive_embodied_lab/`).
   - Kimi's active processes and mounts on 149 (`qwen4-basalt` on `127.0.0.1:18080`, `pip install isaacsim[all,extscache]==5.1.0`, `/dev/shm/tangzh_spar` + `/dev/shm/tangzh_roma_mnt` `sshfs` mounts) were undisturbed.
   - Upstream `/data/tangzh/skydive_lab/oss/NanoSkydive` was verified clean (`git status --short` empty).
   - Phase-1 parent files in `p0_async_dual/`, `p1_agentic_timebench/`, and `p3_multi_backend/` remain intact; all Phase 2 extensions live under `v2/` subdirectories.
   - No `git commit` or `git push` was executed on `agentic-sim2real-repro`.
2. **Disk Isolation on 149 (Critical Operational Rule):**
   - Root `/` (`2.2G` avail, `100%` reported due to 5% root reserve) and `/dev/shm` (`11G` avail, `96%`) remain tight from pre-existing host/Isaac Sim/sshfs usage.
   - `/data` has `322G` free (`82%`). All Skydive OSS repos, `venv_sim`, caches, temp dirs, Phase 1, and Phase 2 `v2/` artifacts live strictly under `/data/tangzh/skydive_lab/`.
   - **Never write to `/` (`/tmp`, `~/.cache`) or `/dev/shm`**; always `source /data/tangzh/skydive_lab/env_safe.sh`.

---

## 2. Three-Way Directory & Asset Mapping (Phase 1 + Phase 2 `v2/`)

| Role / Content | Remote (`10.19.138.149`) | Local Repo (`agentic-sim2real-repro`) | Local Results (`复现结果`) |
| :--- | :--- | :--- | :--- |
| **Collaboration Handoff** | `/data/tangzh/skydive_lab/KIMI_HANDOFF.md` | [`KIMI_COLLAB_HANDOFF.md`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/KIMI_COLLAB_HANDOFF.md), [`README.md`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/README.md) | [`SUMMARY.md`](file:///C:/Users/tzh03/Downloads/%E5%A4%8D%E7%8E%B0%E7%BB%93%E6%9E%9C/Skydive_Embodied_Lab/SUMMARY.md) |
| **Safe Env & EGL Venv** | `/data/tangzh/skydive_lab/env_safe.sh`, `venv_sim/` (Python `3.12.3`, `mujoco 4.1.0`, `MUJOCO_GL=egl`) | — *(149 runtime only)* | — |
| **7 Cloned OSS Alternatives** | `/data/tangzh/skydive_lab/oss/` (`NanoSkydive`, `DeskDive`, `freefall`, `icode-dive`, `localdive`, `opensky`, `PyRUA-Lean`) | — *(OSS clones kept on 149)* | Summarized in `SUMMARY.md` |
| **P0 Phase 1 & Phase 2 (`v2/`)** | `/data/tangzh/skydive_lab/p0_async_dual/` & `v2/` (`controllers_v2.py`, `hetero_backends.py`, `ruabench_async_policy.py`, `run_p0_v2_suite.py`, `results_p0_v2.json`, `run_v2.log`) | `skydive_embodied_lab/p0_async_dual/` & [`v2/results_p0_v2.json`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p0_async_dual/v2/results_p0_v2.json) | Summarized in `SUMMARY.md` |
| **P1 Phase 1 & Phase 2 (`v2/`)** | `/data/tangzh/skydive_lab/p1_agentic_timebench/` & `v2/` (`sim_engine_v2.py`, `synthesizer_v2.py`, `temporal_guard_v2.py`, `eval_vlm_v2.py`, `results_p1_v2.json`, `calibration_results.json`, `synthesis_report.json`, `vlm_eval_results.json`, `tasks/`, `sample_frames/`) | `skydive_embodied_lab/p1_agentic_timebench/` & [`v2/results_p1_v2.json`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p1_agentic_timebench/v2/results_p1_v2.json) | Summarized in `SUMMARY.md` |
| **P3 Phase 1 & Phase 2 (`v2/`)** | `/data/tangzh/skydive_lab/p3_multi_backend/` & `v2/` (`pregate_router.py`, `nanoskydive_multibackend.py`, `run_v2_suite.py`, `results_p3_v2.json`, `run_v2.log`) | `skydive_embodied_lab/p3_multi_backend/` & [`v2/results_p3_v2.json`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p3_multi_backend/v2/results_p3_v2.json) | Summarized in `SUMMARY.md` |
| **Kimi's Existing Prototypes** | `/data/tangzh/ruabench/`, `/data/tangzh/spar_5090d/` | `skydive_ruabench_like/rt_bench.py`, `results/RUABench_IsaacSim/zero_policy.py` | `Skydive_RUABench_like/`, `RUABench_IsaacSim/` |

---

## 3. Phase 2 Headline Breakthroughs

1. **P0 v2 (`p0_async_dual/v2/` — Heterogeneous Async Dual-System):**
   - **Architecture:** `qwen3-vl-4b-instruct` (`10.19.138.148:8000`) handles step-0 semantic anchoring (plus ambiguity fallback), while `qwen4-basalt` (`127.0.0.1:18080`, `Qwen4-35B-A3B-NVFP4`, `--vision off`, `0.146 s` median P50) runs fast async System 2 replanning via a strictly public Visual-to-Text descriptor, driving the `200 Hz` / `20 Hz` `0.60 s`-cooldown Kalman-lead System 1 servo (`controllers_v2.py`).
   - **Cross-Suite Rescue on P1 `Online 1.0x` (`n=20`/row):** Lifts `sync_vlm` **`20.00% SR / 0.1783 (17.83) AT-Score`** -> `full_async_dual` **`80.00% SR / 0.3608 (36.08) AT-Score`** -> **`hetero_async_dual` `90.00% SR / 91.25 Score / 0.4267 (42.67) AT-Score`** (cutting mean S2 latency `2.861 s -> 0.985 s`, and tripling `t04_thermal_anneal_deadline` SR from `20%` to `60%`).
   - **High-Speed `2.4x` Head-to-Head (`1.0x` RT, `n=8` macro):** Rescues `conveyor_intercept (2.4x)` from **`0.00% -> 100.00% SR / 0.4534 (45.34) AT-Score`** and lifts macro from `37.50% SR / 0.2066 (20.66) AT-Score` to **`100.00% SR / 100.00 Score / 0.3862 (38.62) AT-Score`** (`8.7x` S2 latency cut: `2.371 s -> 0.273 s`).
2. **P1 v2 (`p1_agentic_timebench/v2/` — Hardened Agentic TimeBench):**
   - **Three Fixes Landed:** Typed MJCF Helper API (`set_mocap_pos`, `set_freejoint_pos`, etc. -> `0` `mocap_pos` `IndexError`s), Stage-1 Camera Self-Occlusion Gate (`check_camera_occlusion` caught `t06` `32.33 px < 45 px` twice and guided repair to `221.38 px`), and Closed-Loop Stage-2 `TemporalGuard` Feedback Repair.
   - **Calibration Results (12 archetypes = 10 real + 2 negative stress controls):** `Stage-1 Pass@1 = 7/12 (58.3%)`, **`Pass@4 = 12/12 (100.0%)`**, **`Stage-1 repair = 5/5 (100.0%)`**, **`Stage-2 real-task acceptance = 10/10 (100.0%)`** (after 1-round `t08` repair; `t11`/`t12` kept rejected), pooled Spearman **$\rho_{\text{SR}} = -0.7762$** and **$\rho_{\text{AT}} = -0.8127$** ($p < 10^{-8}$).
   - **Live `qwen3-vl-4b-instruct` 10-Task Eval (`357` calls, `0.0%` parse fail):** Drops from **`30.0% SR / 56.67 Score / 0.5125 (51.25) AT-Score`** (`Offline`) to **`3.3% SR / 22.27 Score / 0.1535 (15.35) AT-Score`** (`Online 1.0x`), confirming the real-time latency cliff across all 10 tasks.
3. **P3 v2 (`p3_multi_backend/v2/` — Sub-5 ms Pre-Gate & Non-Destructive NanoSkydive):**
   - **`PreGateClassifier` (`pregate_router.py`):** Eliminates P3 v1's synchronous retry-after-miss (`T_4B + T_35B`) in **`3.3–4.7 ms`** before any LLM call, routing clean dynamic frames directly to `qwen4-basalt` (`0–1000` `ALREADY_NORMALIZED_0_1000` + pre-computed `lead_norm`), step-0/stage-switch/ambiguity frames to `qwen3-vl-4b-instruct` (`UITARSAdapter`), and settled duplicates to zero-token `SKIP`.
   - **`rt_bench_v2` (`64` eps/config):** **`pregate_hetero`** achieves **`45.31% SR / 46.64 Score / 0.4099 (40.99) AT-Score`** at **`P50 = 0.1796 s`** (**`9.8x` faster** than v1 `sync_retry_after_miss` `1.7626 s`, `mean_pregate_ms = 4.731 ms`, `-21.3%` tokens/ep), hitting **`100.0% SR / 0.8475 (84.75) AT-Score`** in `offline` and **`75.0% SR / 0.7623 (76.23) AT-Score`** at `0.25x` (where both `4B_rcr` and `sync_retry_after_miss` collapse to **`0.0% SR`**).
   - **`nanoskydive_multibackend.py` (MuJoCo 4.1.0, `oss/NanoSkydive` untouched):** Fixes upstream `self.grid = 'gemini' in self.name` (`0.0% SR` / `34.17%` parse fail -> `33.33% SR / 0.2222 (22.22) AT-Score` with `gridfix_rcr`) and pushes core aggregate (`put`, `sort`, `put_realtime`) to **`83.33% SR / 86.67 Score / 0.7290 (72.90) AT-Score`** (`-73.5%` tokens/ep vs unfixed), with **`put_realtime (1.0x)` reaching `100.0% SR / 0.8282 (82.81) AT-Score`**.

---

## 4. Drop-In `PolicySpec` Integration for `RLinf/RUABench` (`ruabench_async_policy.py`)

[`ruabench_async_policy.py`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/skydive_embodied_lab/p0_async_dual/v2/ruabench_async_policy.py) implements Kimi's [`RUABench_IsaacSim/zero_policy.py`](file:///C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/results/RUABench_IsaacSim/zero_policy.py) `PolicySpec` / `VLAAdapter` contract on `20 Hz` RGB-D + proprioception:
- **Exported Contract:**
  - `SPEC = PolicySpec(kind="vla", name="p0-hetero-async-dual", entries={"default": "ruabench_async_policy:build_async_dual_policy"}, control_hz=20, chunk_size=4, reports_model_timing=True)`
  - `build_async_dual_policy(env_index=0, enable_live_s2=True) -> VLAAdapter(RuabenchHeteroAsyncPolicy(...), action_kind="joint_abs", max_chunk_actions=256)`
  - `RuabenchHeteroAsyncPolicy` exposes `reset()`, `act(obs)`, and `predict(obs)` returning `[chunk=4, D]` joint/gripper actions per arm (`arm_0`, etc.) in `< 5 ms` P50 without blocking the `20 Hz` loop on System 2.
- **Verified Unit Test on 149:**
  ```bash
  source /data/tangzh/skydive_lab/env_safe.sh
  /data/tangzh/skydive_lab/venv_sim/bin/python /data/tangzh/skydive_lab/p0_async_dual/v2/ruabench_async_policy.py --test
  # Also supports --live-s2 (verified in results_p0_v2.json: 40 steps, shape [4, 8], P50=2.461 ms, P95=6.341 ms)
  ```
- **Drop-In Usage Once Kimi Finishes `RUABench` / `isaacsim` + `RLinf/assets` Setup:**
  1. Ensure `qwen3-vl-4b-instruct` (`10.19.138.148:8000/v1`) and `qwen4-basalt` (`127.0.0.1:18080/v1`) are running, and `ruabench` is importable (note: `ruabench_async_policy.py` auto-prepends `/data/tangzh/ruabench_src` if present).
  2. Add `/data/tangzh/skydive_lab/p0_async_dual/v2` to `PYTHONPATH` (or symlink `ruabench_async_policy.py` next to `zero_policy.py`) and invoke with the exact same `ruabench` CLI pattern as `zero_policy.py`:
     ```bash
     export PYTHONPATH="/data/tangzh/skydive_lab/p0_async_dual/v2:${PYTHONPATH}"
     python -m ruabench eval --spec ruabench_async_policy --task C-TR-01 --scene warehouse \
         --seed 42 --mode online --output /data/tangzh/ruabench/runs/ct01_p0_hetero
     # Or via policy-factory directly:
     python -m ruabench run --task C-TR-01 \
         --policy-factory ruabench_async_policy:build_async_dual_policy \
         --output /data/tangzh/ruabench/runs/ct01_p0_hetero
     ```

---

## 5. Joint Next-Step Integration Ideas

1. **Test Kimi's `SPAR-9B-RL-LIBERO-Fast` (`127.0.0.1:18400`) when server is up:** Note `127.0.0.1:18400` was down during Phase 2 (`probe_endpoint` fell back cleanly). Once Kimi re-launches it, plug it into `hetero_backends.py` / `pregate_router.py` as an alternative System 2 or fast visual System 1 candidate on P0 `2.4x` and P1 `t04_thermal_anneal_deadline`.
2. **Evaluate `hetero_async_dual` across all 10 P1 v2 calibrated tasks:** Run `controllers_v2.py` across `t01`–`t10` (`Online 1.0x`) to see how much of the `30.0% -> 3.3%` VLM collapse is recovered beyond the 4-task subset (`20% -> 90%`).
3. **Wire `ruabench_async_policy.py` into `RUABench_IsaacSim`:** Once `isaacsim==5.1.0` and `RLinf/assets` permissions are ready on `/data`, benchmark `SPEC` (`p0-hetero-async-dual`) against `zero_policy` and Kimi's `SPAR` policies on dynamic RUABench tasks.

---

## 6. Copy-Pasteable Zero-Conflict Git Commit Commands

Run in PowerShell on Windows (stages **only** `skydive_embodied_lab/`, keeping `skydive_ruabench_like/rt_bench.py` and tracked Kimi files untouched):

```powershell
cd C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro
git status -sb
Get-ChildItem -Path .\skydive_embodied_lab -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
git add skydive_embodied_lab/
git status -sb
git commit -m "Add skydive_embodied_lab Phase 1 & Phase 2 v2 (hetero async dual, P1 v2, P3 Pre-Gate, NanoSkydive) and Kimi handoff"
```
