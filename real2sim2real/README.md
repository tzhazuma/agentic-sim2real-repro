# real2sim2real — Phase 0 minimal Real2Sim2Real closed loop

A small, dependency-light (numpy + scipy + PIL + mujoco) implementation of the
loop planned from the weekly summary / roadmap (see
`docs/实验规划_Real2Sim2Real_2026-12-23.md`):

```
real frames ──agentic.py──► text description + SceneSpec
                 │
                 ▼
   sim_world.py (SceneSpec → MJCF, mocap EEF, weld grasp, render)
                 │
   verify.py ──► revise.py  (SimEX-style render→diff→revise→sandbox accept)
                 │
   expand.py  (RoboExpand-style layout resampling + quality filter + anchors)
                 │
   policy.py  (GaP-style typed task graph: perceive→ground→locate→plan→act→verify)
                 │
   latency_eval.py (RUABench-style time protocols + AT-Score)
   rsi.py     (self-evolving difficulty ladder + hard-case mining)
```

## Run

```bash
cd real2sim2real
python -m r2s2r.pipeline --out ../../复现结果/Real2Sim2Real_framework --episodes 6 --rsi-gens 5
# quick smoke (skip the latency/RSI evaluation):
python -m r2s2r.pipeline --out /tmp/r2s2r_smoke --skip-eval
```

Local env used: Python 3.14, mujoco 4.1.0, numpy, scipy, pillow, matplotlib.
Full run ≈ 38 s on a laptop CPU (72 latency episodes + 20 RSI episodes).

## Outputs

`real_obs/` frames+gif · `scene_description.txt/json` · `scene_initial.json`
`scene_revised.json/xml` · `revise_history.json` · `expanded_envs.json` ·
`latency_results.json` · `rsi_results.json` · `metrics.json` · `plots/*.png` ·
`report.md` (in the results dir).

## Key measured numbers (2026-12-23 run)

- Real2Sim revise: image residual 2.66 → 1.04 px (centroid 1.91 → 0.25 px),
  camera error 26.4 → 21.4 mm; sandbox accepted both steps.
- Apparent size (sqrt-area) was required in the residual: centroid-only
  residuals are ~0 by back/forward-projection construction and cannot diagnose
  a calibration error.
- Expand N=16: layout-only valid rate 55.2% (anchor 0.74); layout+camera 76.2% (anchor 0.82).
- Latency (SR): offline 1.00 at all think latencies; rt_1.0 1.00 → 0.17 → 0.00
  at think = 0.05 / 0.30 / 0.90 s; rt_0.25 1.00 → 1.00 → 0.83 → 0.00.
- RSI ladder (rt_1.0, think=0.3s): frontier-seeking near SR≈0.5, hard cases saved.

## Extending (Phase 1/2/3 hooks)

- **Real video**: drop frames (png/jpg) into a folder; call
  `agentic_scene_from_frames(frames_dir, cam_nominal, llm=None)`. Any LLM/VLM
  callable `llm(prompt)->str` returning scene JSON plugs in directly.
- **New backends**: implement a SimEnv-like class
  (`reset/set_eef/grasp/step/render/obj_pos/get_plate_xy/set_plate_xy`) for
  RoboSimStudio (Newton/warp), Isaac Sim/RUABench, RoboTwin, LIBERO-Plus, DOMINO.
- **Policy nodes**: replace `policy._node_ground` / `_node_locate` with a VLM
  grounding node and an LLM planner node; the graph records per-node failure.
- **Self-evolution (RSI)**: `rsi.run_rsi` produces difficulty vectors and hard
  cases; feed hard cases back into `expand.py` and the training set.

## v2 / v3 additions (2026-12-23/24)

- **Open-vocabulary perception**: `r2s2r/open_vocab.py` + `server/openvocab_*.{py,sh}` drives Grounding DINO + SAM3 on 148 (via ssh). `perceive_candidates` + `assign_prompts` disambiguate top-K candidates with prompt-colour consistency and IoU de-duplication (prevents multiple prompts collapsing onto one box).
- **VLM semantic front-end**: `r2s2r/vlm_front.py` (pure-VLM vs hybrid modes, schema check + repair + rule fallback).
- **Real-video chain**: `r2s2r/real_video.py` (dynamic-palette SceneSpec + diff-revise), `r2s2r/real_video_policy.py` (dynamic grounding policy + latency protocols), `r2s2r/real_video_v2.py` (occlusion-aware keyframe selection, multi-frame fusion, expansion & RSI on real scenes).
- **Ablations**: `r2s2r/ablations_real2sim.py`, `r2s2r/ablations_policy.py`.
- **Multi-model scene modeling benchmark**: `r2s2r/model_bench.py` (`--score-only` recomputes from cache) — compares rule script, Qwen3-VL-4B, DeepSeek-V4.1-Flash, Gemini Helium (low/medium via Antigravity CLI), Muse-Ember-1.1, and local basalt Qwen4-35B-A3B / Muse-Glimmer-1.5-30B / Mistral-5-Nano on 149 llama-swap.
- **External benchmarks**: `r2s2r/benchmarks.py` + `server/bench_libero_sim_server.py` / `server/run_libero_latency_eval.py` (LIBERO-PRO) and `server/bench_liberoplus_sim_server.py` (LIBERO-Plus), evaluated under offline vs rt_1.0 protocols.
- Reports and real results are mirrored under `results/Real2Sim2Real_framework/` (`REPORT_v2_2026-12-23.md`, `model_bench/MODEL_BENCH_REPORT.md`, `real_video_v2/REAL_VIDEO_V2_REPORT.md`, `bilibili_videos/BILIBILI_REPORT.md`, `benchmarks/BENCHMARKS_REPORT.md`, `benchmarks/LIBEROPLUS_RESULTS.md`).
