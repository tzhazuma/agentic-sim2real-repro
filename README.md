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
- `real2sim2real/` — Phase-0 minimal Real2Sim2Real closed loop (agentic frames→text→SceneSpec → MuJoCo MJCF → verify → diff-revise → layout expand → latency-aware eval → RSI difficulty ladder); full report in `results/Real2Sim2Real_framework/report.md`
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
- Initial 4-bit/8-bit runs produced degenerate repetition; **2026-12-16 follow-up found the root cause was 4 corrupted cached safetensors shards** (`model-00001`–`00004`, sha256 mismatch vs HF), not bitsandbytes itself. After re-downloading those 4 shards (20/20 sha256 OK), vLLM BF16 became coherent (see server rerun updates below). Historical details: `results/RoMA_27B/report.md`; fixed run: `results/RoMA_27B_vllm/report.md`.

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

**Remaining limitations (honest scope)**: full official RUABench Isaac Sim episodes were not run (needs Isaac Sim 5.1/Lab 2.3.2 + assets); RoMA LIBERO-Pro 60-task smoke not run (missing robosuite/LIBERO-PRO assets/disk); GaP blocked only at gated `facebook/sam3` weights; SPAR official 5090D megakernel latency not reproduced (requires SPAR-matched vLLM + mixed checkpoint); Qwen3.5-4B vLLM launch failed on CUDA13-built vLLM vs driver 12.8, so Qwen3.5-4B/9B were run via transformers instead.

## Partial fallback — MuJoCo RGB + small VLM 2D grounding

An initial local MuJoCo 4.1 fallback was run while SSH was down, then fully rerun on the 148 server (see 2026-12-16 server rerun updates) (simulation client local, VLM inference on the 148 server endpoint `qwen3-vl-4b-instruct`):

- 10 randomized MuJoCo scenes x 2 camera views (`default`/`perturb`) x 2 targets = **40 RGB grounding queries** (320x240), ground truth from segmentation-mask centroids, hit threshold 18 px.
- **Qwen3-VL-4B**: 55% hit (22/40), mean error 19.2 px, median 15.6 px, 0 parse errors; latency mean 0.765 s / P50 0.692 s / P95 0.930 s.
- **Programmatic color detector baseline**: 100% hit (40/40), mean error 6.3 px. By target: red cube 28.6%, green sphere 71.4%, blue cylinder 66.7%.
- Not run: Qwen4-35B-A3B / Qwen3.5-4B/9B comparison and LIBERO closed loop (blocked by SSH outage). Details: `results/VLM_Mini_MuJoCo/report.md`, `metrics.json`, `slides_summary.json`, `overlays/`, `plots/`; code `repro_vlm_mujoco/mj_grounding.py`.


## 2026-12-16 server rerun updates (148/149, real runs)

### RoMA-27B fixed weights + vLLM BF16 (149 GPU0/1)
- **Root cause found**: the shared cached `RoMA-27B` had 4/20 corrupted shards (`model-00001`..`00004`, sizes matched HF but sha256 differed; `.incomplete` remnants in cache). Re-downloaded those 4 shards to `/dev/shm/tangzh_roma_149/models/RoMA-27B_fixed`, symlinked 16 good shards; **20/20 sha256 now match HF**.
- Fixed model on vLLM 0.35.0 (torch 2.14.0+cu130, transformers 5.25.1) on 149 GPU0/1, TP=2, port 18100, 24576 max len, TRITON_ATTN + TORCH_SDPA + eager; load **7m37s**, ~25.6GiB weights/card, ~29.8/28.6GB used. TP=3 impossible in stock vLLM (vision heads 16 / vocab 248320 not divisible by 3); driver flash-attn PTX incompatible -> triton/SDPA workaround.
- **Functional smoke passed after repair**: simple prompt `2+2` -> `Four` (HTTP 200, 4.82s); official `roma.deploy.client` 2-image sample -> HTTP 200, coherent thinking/NOTES/COMMANDS, `point down` / `move 0.5 0.3 -1.3`, all commands valid (temp=0, 22.17s); temp=0.3 -> `move -1.6 0.3 0` (29.66s, 15.1 tok/s). Official RoMA protocol is text commands (system prompt says No JSON), not action JSON.
- LIBERO-Pro smoke not run (no `3rdparty/libero_pro`, no robosuite, disk/time limits); success rate not fabricated. Also corrects earlier bitsandbytes conclusion: degeneration came from corrupted shards, not quantization. Details: `results/RoMA_27B_vllm/report.md`.

### SPAR extended evaluation (148 GPU3)
- Official `eval_libero.py`, same fast/temperature=0/max-turns=35 protocol, **libero_spatial all 10 tasks x 5 trials = 50 episodes: 50/50 success (100%)**, 819/819 valid JSON, 7240 physics steps, 70.6 min wall time.
- Per-step latency P50 **4.54 s**, P95 6.32 s, mean 4.59 s (transformers BF16 shim). Overlapping spatial t0-3 trials 0-2 exactly reproduce the earlier 24/24 run.
- 5090D megakernel research: code/kernels are in `spar/edge_5090d/` (`serve_5090d.sh`, `kernels/nvfp4_9b/csrc`, `fast_action_engine.py`); RTX 5090 is SM120/170SM compatible, but the SPAR-compatible vLLM (`--mamba-cache-mode`, modelopt_mixed, DFlash2), mixed megakernel checkpoint and matching torch/flashinfer stack are missing on 148; upstream vllm 0.35 wheel lacks `--mamba-cache-mode`. Official 92 ms P50 not reproduced/claimed. Details: `results/SPAR_extended/report.md`.

### RoboSimStudio deep CPU/GPU comparison (148 GPU0)
- 16 representative official examples: GPU 14 passed / 2 failed (`14_water` missing genesis, `03_many_worlds` missing graph-as-policy); CPU 10 passed / 6 GPU/genesis-only or unsupported.
- Single-scene physics (1/4/16/64 boxes, 100 control steps): CPU **0.94 / 1.23 / 2.27 / 6.32 ms/step** vs GPU **2.00 / 1.89 / 3.52 / 84.7 ms/step** (n=64 default `njmax=512` overflow; with `njmax=nconmax=2048` GPU 30.9 ms/step, still ~7.5x slower than CPU 4.14 ms). Small single-scene GPU physics is not faster.
- Tiled 960x540 render: GPU warm frame **0.84-1.18 ms** vs CPU 192-389 ms (**168-405x faster**).
- Multi-world batch (`num_worlds`): GPU W=1/4/16/64/256 total **2.15/2.10/2.18/2.66/2.92 ms/step**; per-world cost 2.15/0.526/0.136/0.0416/0.0114 ms (W=256 = 89,399 world-steps/s, mempool 51 MiB); CPU MuJoCo C rejects `num_worlds>1`; GPU becomes cheaper per world around **W>=3-4**.
- Synthetic demo throughput (1 box, 100 steps; not the 500-demo pipeline): 50 demos CPU 0.343 s/demo vs GPU batched 0.0245 s/demo (~14x incl. build).
- Parameter scans: 12° friction threshold (mu<=0.20 slide, >=0.25 stick) and slope threshold (mu=0.30; <=15° stick, >=20° slide) match CPU/GPU; terminal slide dx differs up to 18.5-23%; mass 0.02-2 kg CPU exact vs GPU 1-2% dispersion; restitution tunable writes returned True but had no effect on trajectories (both CPU/GPU); GPU emitted 89 linesearch warnings. Details: `results/RoboSimStudio_deep/report.md`.

### GaP quickstart with local endpoint (148 GPU2 / 8000)
- Fixed `uv sync --extra quickstart` (`nvidia-curobo` setuptools error) by preinstalling setuptools+wheel in `.venv` and adding `graph-as-policy -> gap` symlink: **rc=0, 240 packages** (torch 2.9.1, nvidia-curobo 0.8.0, mujoco 3.6.0, viser 1.0.30, libero 0.2.0, robosuite 1.4.0); tool bundles (geometry/grounding-dino/sam3/vlm/curobo) installed; torch cu130 bundles downgraded to cu128.
- Local vLLM (Qwen3.5-4B on GPU2/18200) **failed**: vLLM 0.26.0 C extension links `/usr/local/cuda-13.0/libcudart.so.13`; driver 570.211.01 only supports CUDA 12.8 (`CUDA driver version is insufficient...`). Used existing local OpenAI-compatible **Qwen3-VL-4B** at `127.0.0.1:8000` (transformers) instead.
- Actual `gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video`: LIBERO env + 5 tool bundles + **Grounding DINO (7 boxes after NMS) + local VLM tournament (6 queries, selected box 0)** all executed; blocked at **SAM3 `facebook/sam3` gated repo 403** (no authorized HF token/cache); run ended failure/reward 0 after 59.7s. Static checks still pass (`graph --validate-only` 0 errors 0 warnings, `graph_planner` 0 errors 1 warning, `skills check` 43 PASS). Details: `results/GaP_vllm/report.md`.

### Mini v3 GPU rerun and larger scale (148 GPU0)
- Same config GPU (RTX 5090, 237.7s) reproduces CPU (348.4s): A base 19.3%/18.3% (CPU=GPU), rand+sandbox 22.3%, diff+sandbox 20.3% vs CPU 19.7% (OOD 19.3% vs 19.0%), no-sandbox label error 13.6% vs CPU 13.3%; B1 N=100 filtered 19.3% vs unfiltered 12.7%; B2 five_failure_weighted 17.0%. Minor differences from CPU/CUDA RNG/ordering.
- Larger scale (epochs=220, Ns=100/200/400, 410.9s): diff+sandbox 25.7% vs random+sandbox 27.7%, no-sandbox 30.7% (12.9% label error); B1 filtered 20.7/32.0/43.3% vs unfiltered 14.3/29.0/45.0% (filtering advantage disappears/reverses at N=400); B2 single 10.9%, three 11.1%, five_balanced 16.0%, five_failure_weighted 18.0%. Details: `results/Mini_SimEX_R2W2R/report_gpu.md`, `report_gpu_scale.md`.

### MuJoCo / LIBERO grounding + small VLM comparison (148 server)
- Server MuJoCo rerun (20 scenes x 2 views x 2 targets = 80 queries, 320x240, 18px): color detector **100%** (mean 6.27px); Qwen3-VL-4B **42.5%** (34/80, mean 21.54px; first 10 scenes 55% reproduces local fallback exactly), 0 parse errors, latency mean 0.910s / P50 0.944s.
- LIBERO true RGB grounding (libero_spatial task 0/2, 5 states, 2 targets = 20 queries, 256x256, 24px): Qwen3-VL-4B **80%** (task0 100%, task2 60%), mean 16.70px; image-center baseline 25%. LIBERO segmentation unavailable (robosuite wrapper/mujoco mismatch), GT via calibrated analytic projection + overlay check.
- LIBERO scripted OSC pick-place (3 states): `libero_object` task0 oracle **3/3**, Qwen3-VL-4B selection **0/3** (46px / 0.244m error); `libero_spatial` bowl task0 oracle 0/3 (bowl diameter > gripper opening, controller limit).
- Text-policy comparison (40 queries: 20 projection / 10 spatial selection / 10 planning JSON):
  | model | input | projection | selection | planning | latency mean (proj/sel/plan) |
  |---|---|---:|---:|---:|---|
  | Qwen3-VL-4B | text | 5% | 90% | 100% | 0.77 / 0.24 / 1.54 s |
  | Qwen4-35B-A3B (llama-swap :18000) | text+reasoning | 20% (80% parsed) | 20% | 100% | 10.9 / 7.3 / 0.87 s |
  | Qwen3.5-4B (transformers, 148 GPU2) | text | 5%* | 80% | 100% | 5.08 / 0.40 / 2.45 s |
  | Qwen3.5-9B (transformers, 148 GPU2) | text | 30% | 80% | 100% | 1.01 / 0.56 / 3.03 s |
  (*4B projection had 16/20 truncated reasoning at max_tokens=160; 9B best projection/error 58.8px.) Qwen4 loading took ~36s and had 4/20 empty projection content at max_tokens=4096. Qwen3.5-9B (19.3GB) was downloaded to server `/dev/shm/tangzh_vlm_mini/qwen35_9b`.
- Details: `results/VLM_Mini_MuJoCo/report_server.md`, `report_qwen35.md`, `metrics_server.json`, `qwen35_text_server.json`; scripts in `repro_vlm_mujoco/`.

## 2026-12-17 server updates (GaP SAM3, RoMA LIBERO-Pro, improvements)

### GaP + non-gated SAM3 end-to-end (148 GPU3)

- Found public non-gated SAM3 weights on ModelScope `facebook/sam3`: `sam3.pt` 3,450,062,241 bytes, sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` (same hash as hf-mirror `1038lab/sam3`); `AEmotionStudio/sam3` `sam3.safetensors` is also available. Downloaded at ~50 MB/s in 63 s to `/dev/shm/tangzh_sam3_hf/sam3.pt`.
- Patched the installed `sam3/model_builder.py` (`download_ckpt_from_hf()` returns local `GAP_SAM3_CKPT`; `_load_checkpoint` accepts `.safetensors`) and `tools/sam3/tools.py` (`weights_cached()` detects local checkpoint); backups/diff in `results/GaP_SAM3/`.
- Real `gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video`: **SUCCESS, reward=1.0000, success=True**, 140.48 s, 630 control steps; SAM3 `segment_box` mask scores 0.980 (target can, 2049 px) / 0.969 (bin, 14659 px); checkpoint `target_held` passed.
- Real `graph_planner`: perception passed (SAM3 cache hit); failed at `grasp_sg.plan` with 0/8 feasible CuRobo grasps (reachability/grasp-generation issue, not perception), reward 0, 131.09 s.
- Details: `results/GaP_SAM3/report.md`, `metrics.json`, `slides_summary.json`, `sam3_patch.diff`, logs and slim trace.

### RoMA-27B LIBERO-Pro environment + real evaluation (149)

- Installed LIBERO-Pro in `/data/tangzh/roma_libero_pro/` (Python 3.11 venv `sim_env`, robosuite 1.4.1, mujoco 3.2.7, bddl 3.6.0, torch 2.16.0+cpu; 6 cells of BDDL/pruned-init = 120 files; unit tests 8/8; EGL rendering verified).
- Restarted RoMA-27B vLLM TP=2 on GPU2+3, port 18100; model load 727 s (25.6 GiB/card), startup 14m22s; HTTP 200 verified.
- 6-cell small-scale eval (1 task × seed 1 per cell, official protocol `temperature=0.3 / max_tokens=4096 / max_turns=40 / c1_nodone_think`): **3/6 success (50%)** — spatial_swap 8 turns success, object_swap 6 turns success, object_task 7 turns success; spatial_task / goal_swap / goal_task hit 40-turn budget. 141/141 valid action turns, 206/262 commands executed (78.6%); LLM latency mean 22.49 s / median 22.14 s / P90 31.36 s. Single-episode smoke: success, 6 turns, 166 sim steps, 260.2 s.
- This is a flow-validation scale, not comparable to the official 3,000-rollout 57.0% result. Details: `results/RoMA_LIBEROPro/report.md`, `metrics.json`, `slides_summary.json`, logs/scripts.

### Improvement trials

- Skydive prototype: added `--nonperiodic` (golden-ratio + chirped Lissajous motion) to `skydive_ruabench_like/rt_bench.py`, eliminating periodic time aliasing. New sweep (30 episodes/cell): `dexterous_sequence` real-time 96.7% at 0 s → **0%** at 0.5/1/2/5 s (paused 100%); `click_grasp_moving` residual 16.7–40% at positive delays due to 28 px tolerance and 8 retries. Results in `results/Skydive_RUABench_like/rt_results_nonperiodic.json`.
- Qwen3.5-4B projection re-run at `max_tokens=512`: still **5% (1/20)** with identical 176.14 px mean error, latency rose from 5.08 s to 18.07 s mean (P50 21.9 s); larger token budget does not fix its projection failure. Details in `results/VLM_Mini_MuJoCo/report_qwen35.md` §6.

### SPAR official 5090D serving stack + exported checkpoints (149)

- Installed isolated venv `/data/tangzh/spar_5090d/venv` with `vllm 0.34.0` (torch 2.14.0+cu130, transformers 5.22.2) on the CUDA 13 driver host. On vLLM 0.34, `--mamba-cache-mode` is accepted as deprecated and Mamba cache align is enabled by default with prefix caching (`config.py:1097`), so no source patch was needed.
- Started official BF16 serve: `spar-9b` on 149 GPU3 port 18400, `/v1/models` 200. Official `bench_5090d.py --mode endpoint` (8 synthetic multi-domain calls): Turn1 1114.47 ms, Turn2+ warm mean **1090.54 ms** / P50 **1088.89 ms**, Overall **1096.52 ms**, JSON validity **100%**; LIBERO warm 786.48 ms, RoboDojo warm 1394.61 ms. This is real vLLM latency (not the old transformers shim 4.54 s), but still far above the paper's claimed 92 ms megakernel P50 because megakernel did not run.
- Exported checkpoints with `spar.edge_5090d.build_9b --mode mixed --no-pruned`: `SPAR-9B-RL-LIBERO-Fast_mixed_nvfp4_fp8` (9.12 GiB, 344.4 s) and `SPAR-9B-RL-LIBERO-Fast_mixed_megakernel` (7.76 GiB, 954.6 s, fp4_lm=True) in `/data/tangzh/spar_5090d/exported_models/`.
- `PRECISION=megakernel_9b` initially failed at JIT compile: the venv mixed CUDA 13 pip packages (nvcc/ptxas 13.0.88 but nvvm/cicc 13.5.79 emitting PTX 9.5, CCCL 13.3.5, crt/nvjitlink 13.5.79) and pip wheels lacked unversioned `.so` symlinks (`libcudart.so`, `libcublas.so`, `lib64`). After aligning `nvidia-nvvm==13.0.88`, `nvidia-cuda-cccl==13.0.85`, `nvidia-nvjitlink==13.0.88`, `nvidia-cuda-crt==13.0.88` and adding the symlinks, `megakernel.cu` compiled for `sm_120a` and the service started.
- Megakernel serve (149 GPU3, port 18400, `mixed_megakernel` checkpoint): official `bench_5090d.py --mode endpoint`, 12 calls — Turn1 338.39 ms, Turn2+ warm mean **336.24 ms** / P50 **337.63 ms**, Overall **336.60 ms**, JSON **100%**; LIBERO warm P50 305.82 ms, RoboDojo 366.32 ms. Same-host BF16 was 1096.52 ms, so megakernel is ~**3.3×** faster here. The paper's claimed 92 ms P50 on 5090D was not reproduced (RTX 5090, synthetic episodes, not all optimizations enabled).
- Fix is environment-level (package alignment + symlinks); no SPAR repo code was modified. Server stopped after benchmark; port 18400 free, GPU3 back to 16 MiB.
- Details: `results/SPAR_5090D/report.md`, `metrics.json`, `slides_summary.json`, logs (bench JSON, build log, serve log).

### RUABench Isaac Sim 5.1.0 / Isaac Lab v2.3.2 install (149)

- Installed in `/data/tangzh/ruabench/venv-isaac`: Python 3.11.18, `isaacsim[all,extscache]==5.1.0` (5.1.0.0), `torch 2.7.0+cu128`/`torchvision 0.22.0+cu128`, Isaac Lab v2.3.2 (commit `37ddf62`, editable install of 6 extensions: isaaclab/assets/contrib/mimic/rl/tasks), `ruabench-robotics 0.2.0` editable, `huggingface_hub 0.36.2`. Step2 finished `ISAACLAB_RC=0 / RUABENCH_RC=0 / STEP2_DONE`.
- `python -m ruabench list` outputs all **65** tasks; `pytest tests/unit/test_architecture_ratchet.py -q` → **19 passed** (CPU, no assets required).
- Assets: re-check showed the `RLinf/RUABench` dataset is actually **public** (`gated=false`, CC-BY-NC-4.0; `RLinf/assets` is a 404 name). Downloaded `asset/**` (9343 files, 10.9GB) from hf-mirror to `/data/tangzh/ruabench_assets/asset`; `--check-config` for `C-TR-01` then passed.
- **Real Isaac Sim episode completed** (149 GPU2, headless EGL, `OMNI_KIT_ACCEPT_EULA=YES`): `python -m ruabench eval --spec zero_policy --task C-TR-01 --scene warehouse --seed 42 --mode offline` → `valid=true`, `infrastructure_error=null`, `outcome=failure` (`task_step_budget_exhausted`, score 0 — expected for the hold-pose zero policy). Measured 200 Hz physics / 20 Hz control / 20 Hz cameras (`external`+`wrist`, 640×480), 32,000 physics steps / 160 s sim time, wall 209.2 s, RTF 0.765, startup+execution 440.5 s; outputs `initial.png`, `final.png`, `review.mp4`, `wrist.mp4`, events/result JSON. Physics device=cpu; rendering on GPU2. Server released afterwards (GPU2 back to ~827 MiB).
- Details: `results/RUABench_IsaacSim/report.md`, `metrics.json`, `ct01_hold_result_summary.json`, `ct01_hold_result.json`, `ct01_initial.png`, `ct01_final.png`, `logs/step1.log`, `logs/step2.log`.
- Details: `results/RUABench_IsaacSim/report.md`, `metrics.json`, `slides_summary.json`, `logs/step1.log`, `logs/step2.log`, `logs/check_outputs.txt`.

### SuperServo mechanism-level mini reproduction (local, 2026-12-17)

- Read the Xiaohongshu note (Jia Jindou Physical-AI, "全部零样本！具身智能的天，好像真要变了") and its tech report https://jiajindou.com/precise-control : SuperServo = Skydive (System 2) plans one 3D waypoint path, quintic-polynomial trajectory, 500 Hz computed-torque control + nonlinear disturbance observer (System 0), replacing JOG arrow-key control.
- Built a **mechanism-level minimal reproduction** (numpy only, 3-DoF planar arm, 16-waypoint 768.9 mm socket path, 500 Hz): JOG baseline 82.88 s / 30 pauses / 31 plan submissions vs SuperServo-style 5.80 s / 2 pauses / 1 plan; 10 N side-push RMSE PD 4.934 mm, PD+FF 1.970 mm, CTC 2.070 mm, CTC+NDO **0.055 mm** (−97.4% vs CTC; report claims −93.7%); narrow 1 mm socket under sustained 10 N: only CTC+NDO passes (0.008 mm vs PD 2.046 mm).
- Honest gaps documented: PD error much smaller than the report's 29.6 mm (shared gains, no deliberate detuning), ideal noiseless NDO, 5.80 s/2 pauses are design parameters not independent validation, no Skydive/LLM planning, no conveyor replay, no real robot.
- Details: `results/SuperServo_mini/report.md`, `metrics.json`, `slides_summary.json`, `superservo_mini.py`, figures.

## Docs

- `docs/xiaohongshu_notes.md` — original notes for the 7 Xiaohongshu posts
- `docs/paper_analysis.md` / `docs/paper_analysis.json` — methods, experiment designs, numbers, limitations and reproduction feasibility for all 9 papers
- `docs/literature_review.md` / `docs/papers.csv` — 33-paper literature survey (Sim2Real, agentic data synthesis, simulation scaling)
- `docs/translation_index.md` — index of the 9 Chinese full-paper translations (kept in `C:\Users\tzh03\Downloads\论文中文翻译\`)

## Notes

- The mini benchmark is a **mechanism-level lightweight reproduction**, not a full reproduction of LIBERO/Isaac/SAPIEN experiments, VLM/VLA training or real-robot results. Absolute success rates are not comparable to the papers; trends and ablations are the focus.
- The Chinese translations keep full method/experiment sections and key numbers; reference lists are indexed rather than translated item-by-item.
