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

Date: 2026-12-15

## Contents

- `repro_mini/` — lightweight 2.5D tabletop simulation benchmark reproducing RoMA (verified environment scaling, verifier filtering, camera-geometry closed-loop policy) and RoboExpand (single-demo -> layout/camera/visual expansion)
- `repro_mini_v2/` — v2 improvement: multi-scale counterexample verifier + N=800 scaling point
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

## Docs

- `docs/xiaohongshu_notes.md` — original notes for the 7 Xiaohongshu posts
- `docs/paper_analysis.md` / `docs/paper_analysis.json` — methods, experiment designs, numbers, limitations and reproduction feasibility for all 9 papers
- `docs/literature_review.md` / `docs/papers.csv` — 33-paper literature survey (Sim2Real, agentic data synthesis, simulation scaling)
- `docs/translation_index.md` — index of the 9 Chinese full-paper translations (kept in `C:\Users\tzh03\Downloads\论文中文翻译\`)

## Notes

- The mini benchmark is a **mechanism-level lightweight reproduction**, not a full reproduction of LIBERO/Isaac/SAPIEN experiments, VLM/VLA training or real-robot results. Absolute success rates are not comparable to the papers; trends and ablations are the focus.
- The Chinese translations keep full method/experiment sections and key numbers; reference lists are indexed rather than translated item-by-item.
