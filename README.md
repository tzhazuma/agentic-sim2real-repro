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
- `docs/` — Xiaohongshu notes, paper analysis (Markdown + JSON), literature review (33 papers) and translation index
- `results/` — reproduction reports, metrics and plots (also mirrored under `C:\Users\tzh03\Downloads\复现结果\`)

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

Full details: `repro_mini/report.md`, `repro_mini/SUMMARY.md`, `repro_mini/RESULTS.md`, `repro_mini/metrics.json`, `repro_mini/plots/`.

### Run

```bash
cd repro_mini
PYTHON=/home/tangzh/venv314/bin/python bash run.sh /dev/shm/tangzh_agentic_mini/results
# or quick smoke:
python experiments.py --out_dir results_quick --quick --epochs 30 --device cpu
```

## Reproduction 2 — SPAR official eval (5090, real run)

Official `manyuan97/spar` code + `SPAR-9B-RL-LIBERO-Fast` BF16 weights (18.82 GB) loaded on RTX 5090 GPU3 (8.4 s) with a transformers OpenAI-compatible shim; official `examples/eval/eval_libero.py` was run in closed loop with the LIBERO simulator:

- Task: `libero_spatial` task 0, 3 trials, max 35 turns, `temperature=0`, `MODE=fast`
- Result: **3/3 trials succeeded (100%)**, 14 turns / ~107-118 physics steps per trial
- **42/42** turns produced valid action JSON; latency P50 **4.95 s**, mean 4.76 s per turn; wall clock 221.9 s
- Scope: minimal real subset (1 task x 3 trials), not full LIBERO-2000; transformers BF16 shim instead of official vLLM + 5090D megakernel, so latency is not comparable to the paper's 92 ms/step

Details and logs: `results/SPAR/report.md`, `results/SPAR/metrics.json`, `results/SPAR/eval_libero_spatial_t0_3tr.json`.

## Docs

- `docs/xiaohongshu_notes.md` — original notes for the 7 Xiaohongshu posts
- `docs/paper_analysis.md` / `docs/paper_analysis.json` — methods, experiment designs, numbers, limitations and reproduction feasibility for all 9 papers
- `docs/literature_review.md` / `docs/papers.csv` — 33-paper literature survey (Sim2Real, agentic data synthesis, simulation scaling)
- `docs/translation_index.md` — index of the 9 Chinese full-paper translations (kept in `C:\Users\tzh03\Downloads\论文中文翻译\`)

## Notes

- The mini benchmark is a **mechanism-level lightweight reproduction**, not a full reproduction of LIBERO/Isaac/SAPIEN experiments, VLM/VLA training or real-robot results. Absolute success rates are not comparable to the papers; trends and ablations are the focus.
- The Chinese translations keep full method/experiment sections and key numbers; reference lists are indexed rather than translated item-by-item.
