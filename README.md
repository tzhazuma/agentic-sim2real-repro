# Agentic Sim2Real Study

Paper study, Chinese translations, literature review and simulation reproduction for:

- **Baseline**: **RoMA: VLM as Universal Robot Policy via Environment Scaling** (arXiv:2611.41797)
- Real2Worlds2Real (arXiv:2611.31098)
- RoboExpand (arXiv:2611.36418)
- Dataset as Policy (DaP, arXiv:2612.14378)
- SPAR (Meituan Robotics, `manyuan97/spar`)
- SimEX (arXiv:2609.38982)
- Cléo (arXiv:2612.07934)
- GaP (arXiv:2607.05369)
- RoboSimStudio (arXiv:2610.18835)

Date: 2026-12-16

## Contents

- `repro_mini/` — lightweight 2.5D tabletop simulation benchmark reproducing RoMA (verified environment scaling, verifier filtering, camera-geometry closed-loop policy) and RoboExpand (single-demo -> layout/camera/visual expansion)
- `repro_mini_v2/` — v2 improvement: multi-scale counterexample verifier + N=800 scaling point
- `repro_mini_v3/` — mechanism experiments for SimEX (failure-mode-driven revision + sandbox verification) and Real2Worlds2Real (world quality/diversity scaling + skill library)
- `skydive_ruabench_like/` — lightweight Offline-vs-RealTime CUA benchmark prototype (`rt_bench.py`) inspired by Skydive/RUABench
- `results/` — reproduction reports, metrics and plots (mirrored under `C:\Users\tzh03\Downloads\复现结果\`)
- `docs/` — Xiaohongshu notes, paper analysis (Markdown + JSON), literature review (33 papers) and translation index
- `robosimstudio_smoke/` — official RoboSimStudio hello_world/friction-sweep smoke scripts (CPU & GPU)
- `official_others/` — GaP / RoboExpand / Real2Worlds2Real verification outputs
- `roma_official/` — RoMA-27B quantization/serving/diagnostic scripts
- `slides/` — PPTX, PDF and generator scripts

## Reproduction 1 — RoMA / RoboExpand mini benchmark

Actual run on one NVIDIA GeForce RTX 5090 (CUDA, 3 seeds, 220 epochs, 100 held-out tasks, wall time ~424 s).

### Environment scaling (GeomPolicy, 1 demo/env)

| Envs N | Default success | OOD success | Anchor acc | Train time |
|---|---|---|---|---|
| 20 | 12.7% ± 0.5% | 12.3% ± 0.5% | 27.3% | 1.7 s |
| 100 | 17.7% ± 1.2% | 18.3% ± 1.2% | 38.0% | 2.9 s |
| 400 | 45.0% ± 1.6% | 40.7% ± 2.6% | 84.0% | 9.6 s |

- Verifier on 1,000 candidates (`bug_prob=0.4`): overall pass 70.6% (706/1000), clean pass 100%, buggy check catch 71.2%; `loose_mild` (1.2x tolerance) passes as a false negative.
- Camera geometry vs pixel baseline (OOD): N=400 **40.7% vs 5.7%**; N=100 **18.3% vs 1.7%**.
- Verifier filtering vs unfiltered: label error drops from ~21% to ~2–5%, but success gain is small/mixed at N=100 and only directionally positive at N=400 (45.0% vs 42.7%).
- RoboExpand-style expansion (N=100, K=8): OOD **18.3% (1-demo) -> 18.7% (repeat x8) -> 51.3% (layout only) -> 55.0% (layout+camera) -> 51.7% (layout+visual) -> 48.7% (full)**. Diversity (new layouts), not data volume, drives the gain; extra camera/visual perturbations gave no additional gain in this simulation (negative result).

### Mini v2 improvement (multi-scale verifier)

- Multi-scale + random counterexample probes catch **100% of buggy checks (413/413)**, including 100% of `loose_mild` (v1 0%), with clean pass still 100% and training label error **0.0%**.
- Scaling with v2: N=20/100/400/800 default **9.3% / 17.7% / 45.3% / 56.0%**, OOD **9.3% / 17.3% / 41.0% / 51.7%**, anchor **27.3% / 36.7% / 88.0% / 94.3%**.
- Negative result: fixing `loose_mild` improves verifier properties but N=100/400 success differences vs fixed verifier are within seed variance.

Details: `repro_mini/report.md`, `repro_mini_v2/report.md`, `repro_mini_v2/SUMMARY.md`, metrics/plots.

## Reproduction 2 — SPAR official eval (5090, real runs)

Official `manyuan97/spar` code + `SPAR-9B-RL-LIBERO-Fast` BF16 weights (18.82 GB, load 8.4 s) on RTX 5090 GPU3, with a transformers OpenAI-compatible shim and official `examples/eval/eval_libero.py` in closed loop against LIBERO:

- Evaluated **8 tasks x 3 trials = 24 episodes** across `libero_spatial` (tasks 0-3), `libero_object` (0-1), `libero_goal` (0-1): **24/24 success (100%)**: spatial 12/12, object 6/6, goal 6/6.
- 394 action turns, **394/394 valid JSON**; per-step latency P50 **4.87 s**, mean 4.94 s; total wall time ~35 min.
- Scope: subset, not full LIBERO-2000; transformers BF16 shim instead of official vLLM + 5090D megakernel, so latency is not comparable to the paper's 92 ms/step.

Details: `results/SPAR/report.md`, `metrics.json`, `eval_libero_*.json`.

## Reproduction 3 — RoboSimStudio official smoke (CPU + GPU, CUDA 12.8 fix)

- Official `robosimstudio/robosimstudio` + `examples/00_getting_started/00_hello_world.py` and equivalent headless script + 12° friction sweep.
- **CUDA 13.0 vs driver 12.8 fix**: PyPI `warp-lang 1.18.0` is built with CUDA 13.4 and requires driver 13.0; the official GitHub Releases **`warp_lang-1.18.0+cu12`** wheel (CUDA Toolkit 12.9 build, sm_120 support) works with driver 12.8 via minor-version compatibility, no code edits or driver upgrade needed.
- GPU: `cuda:0` NVIDIA RTX 5090 (sm_120), CUDA Toolkit 12.9 / Driver 12.8.
- hello_world rest z = 0.775 m (CPU & GPU both); CPU build 4.52 s, 150 steps 0.149 s (1.0 ms/step); GPU warm build 6.75 s, 150 steps 0.484 s (3.2 ms/step; cold build 154.8 s incl. CUDA JIT); tiled render warm frame CPU 0.67 s vs GPU **1.76 ms** (~380x); friction threshold matches `tan(12°)=0.2126` on both CPU and GPU.

Details: `results/RoboSimStudio/report_cuda128.md`, `report.md`, `slides_summary.json`, `robosimstudio_smoke/`.

## Reproduction 4 — GaP / RoboExpand / Real2Worlds2Real official repo checks

- **GaP**: cloned with submodules + open-robot-skills; `gap --help`, `gap registry list` (8 tools / 33 skills), `gap skills check` (43 PASS), `gap run examples/libero_quickstart/graph --validate-only` (**0 errors**) and `graph_planner --validate-only` (0 errors, 1 warning) ran; full quickstart blocked by `nvidia-curobo` build (`setuptools` missing in build isolation) and missing `OPENROUTER_API_KEY` + HF token for gated SAM3.
- **RoboExpand**: official repo only contains README/LICENSE/one asset (placeholder commit); no code released.
- **Real2Worlds2Real**: installed local packages; `real2sim-harness`, `astra-station`, `astra-e2e schemas`, `chain/oversight/harness schemas` all ran; `doctor` reports task_execution_ready=true, blender=null, openai_api_key_set=false; full reconstruction requires Blender 4.5 + Isaac Sim 5.1 + ASTRA credentials + task directory.

Details: `results/Official_Others/report.md`, `official_others/`.

## Reproduction 5 — RoMA-27B official weights (partial)

- Official repo cloned and all 20 safetensors shards (~56 GB) downloaded.
- 4-bit bitsandbytes load on RTX 5090 GPU3: 17.0 s, allocated 17.92 GB; OpenAI-compatible server ran and official client got HTTP 200 (1836 prompt tokens, 2 images, 1200 tokens, 164.1 s, 7.31 tok/s).
- **Output was degenerate repetition/gibberish**, not valid action JSON; 8-bit (71.4 s, 29.95 GB) and manual `2+2` test degraded similarly. Functional smoke not passed; no LIBERO-Pro run.

Details: `results/RoMA_27B/report.md`, `metrics`/`slides_summary.json`, scripts in `roma_official/`.

## Reproduction 6 — Mini v3: SimEX / Real2Worlds2Real mechanisms

Mechanism-level experiments on top of mini v2, run on **local Windows CPU** (Python 3.14, torch 2.13.0+cpu; epochs=150, hidden=96, 3 seeds) while the 5090 servers were temporarily unreachable; same code can be re-run with `repro_mini_v3/run.sh --device cuda` after SSH recovers.

- **SimEX-style revision**: baseline 19.3% default (OOD 18.3%); diff-driven revision + sandbox 19.7% (OOD 19.0%); random revision + sandbox 22.3%; no-sandbox 26.0% (confounded by 220 vs 161 envs). Sandbox verification reduced training-label error from **13.3% to 0.0%**, but in this small mini setting did not improve success beyond random revision (honest negative result).
- **World quality / diversity (R2W2R)**: at N=100, filtered worlds 19.3% vs unfiltered 12.3% (label error 0% vs 18.0%); N=50/100/200 filtered 9.3/19.3/29.3%. Camera/visual perturbation diversity gave no gain over filtered alone.
- **Skill library**: single 10.9%, three 10.4%, five_balanced 14.0%, five_failure_weighted 17.0% default; worst-skill remained 0% (orientation), so failure-weighted addition improved overall but not the weakest skill.

Details: `results/Mini_SimEX_R2W2R/report.md`, `metrics.json`, `slides_summary.json`, `plots/`.

## New work — Skydive / RUABench real-time embodied benchmark

- **Official RUABench is public**: `https://github.com/RLinf/RUABench` (65 tasks / 73 units, 4 timing regimes `offline`/`0.125x`/`0.25x`/`1.0x`, `RealtimeGuard`, `SR`/`Score`/`AT-Score`, 200 Hz physics / 20 Hz control, 200 Hz replay; requires Python 3.11 + Isaac Sim 5.1.0 + Isaac Lab v2.3.2). We cloned it, verified `python -m ruabench list` -> **65 tasks**, ran CPU tests (Windows subset 147 passed + 6 env failures; **WSL Linux 174 passed / 0 failed**). Full Isaac Sim end-to-end not yet run (SSH outage + Isaac Sim/assets not installed).
- **Lightweight Offline vs Real-Time prototype** (`skydive_ruabench_like/rt_bench.py`): 480×480 pixel CUA interface with `click_grasp_moving` (2-finger style) and `dexterous_sequence` (3 sequential moving contact points) tasks; paused vs real-time modes.
  - Scripted pixel servo (30 episodes/point): paused **100%** at every latency; real-time drops from 100% at 0 s to **3.3%/0%** at 0.5 s for the two tasks.
  - Real **Qwen3-VL-4B** (148 server endpoint, 5 trials/task/mode, ~0.90–0.92 s per action): **Paused 9/10 = 90% vs Real-Time 0/10 = 0%** (click_grasp 80%→0%, dexterous 100%→0%). This reproduces the Xiaohongshu note's main observation: <1 s latency destroys otherwise successful offline manipulation.
- Details: `results/Skydive_RUABench_like/report.md`, `metrics.json`, `slides_summary.json`, `plots/`, `docs/skydive_ruabench_approach.md`.

**In progress / blocked by temporary SSH outage**: server-side reruns/expansions of RoMA-27B vLLM BF16 TP, RoboSimStudio deeper CPU/GPU comparison, GaP quickstart with local vLLM, SPAR extended spatial evaluation + megakernel research, MuJoCo/LIBERO small-VLM grounding, and official RUABench Isaac Sim evaluation. These will be added once the 5090 hosts are reachable again.

## Partial fallback — MuJoCo RGB + small VLM 2D grounding

Because SSH was unavailable, a local MuJoCo 4.1 fallback was run (simulation client local, VLM inference on the 148 server endpoint `qwen3-vl-4b-instruct`):

- 10 randomized MuJoCo scenes x 2 camera views (`default`/`perturb`) x 2 targets = **40 RGB grounding queries** (320x240), ground truth from segmentation-mask centroids, hit threshold 18 px.
- **Qwen3-VL-4B**: 55% hit (22/40), mean error 19.2 px, median 15.6 px, 0 parse errors; latency mean 0.765 s / P50 0.692 s / P95 0.930 s.
- **Programmatic color detector baseline**: 100% hit (40/40), mean error 6.3 px. By target: red cube 28.6%, green sphere 71.4%, blue cylinder 66.7%.
- Not run: Qwen4-35B-A3B / Qwen3.5-4B/9B comparison and LIBERO closed loop (blocked by SSH outage). Details: `results/VLM_Mini_MuJoCo/report.md`, `metrics.json`, `slides_summary.json`, `overlays/`, `plots/`; code `repro_vlm_mujoco/mj_grounding.py`.

## Docs

- `docs/xiaohongshu_notes.md` — original notes for the 7 Xiaohongshu posts
- `docs/paper_analysis.md` / `docs/paper_analysis.json` — methods, experiment designs, numbers, limitations and reproduction feasibility for all 9 papers
- `docs/literature_review.md` / `docs/papers.csv` — 33-paper literature survey (Sim2Real, agentic data synthesis, simulation scaling)
- `docs/translation_index.md` — index of the 9 Chinese full-paper translations (kept in `C:\Users\tzh03\Downloads\论文中文翻译\`)

## Notes

- The mini benchmark is a **mechanism-level lightweight reproduction**, not a full reproduction of LIBERO/Isaac/SAPIEN experiments, VLM/VLA training or real-robot results. Absolute success rates are not comparable to the papers; trends and ablations are the focus.
- The Chinese translations keep full method/experiment sections and key numbers; reference lists are indexed rather than translated item-by-item.
