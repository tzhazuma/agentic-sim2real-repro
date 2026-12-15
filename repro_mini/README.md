# RoMA / RoboExpand lightweight mechanism reproduction (`repro_mini`)

Self-contained, lightweight benchmark reproducing core mechanisms of RoMA (environment scaling, verifier filtering, camera-geometry action parameterization) and RoboExpand (single demo -> layout/visual expansion). **This is a mechanism-level reproduction, not a full paper reproduction.**

- `sim.py` — 2.5D tabletop simulator, pinhole camera, 5 relations, success checkers, near-miss counterexamples, verifier, scripted expert, expansion.
- `models.py` — `GeomPolicy` (anchor pixel -> analytic ray-plane unprojection -> metric residual) and `PixelPolicy` (same structure, no camera vector, fixed nominal calibration); behavior cloning and evaluation.
- `experiments.py` — verification stats, N∈{20,100,400} scaling (3 seeds), verifier/geometry/expansion ablations, plots, `metrics.json`.
- `make_report.py` — renders `report.md` from `metrics.json`.
- `run.sh` — full reproduction entry point.

## Run

```bash
# Full run (GPU recommended; used RTX 5090 GPU3, ~7 min):
PYTHON=/home/tangzh/venv314/bin/python bash run.sh results

# Quick smoke run (single seed, N=20/100, fewer epochs; works on CPU):
python experiments.py --out_dir results_quick --quick --epochs 30 --device cpu
python make_report.py --metrics results_quick/metrics.json --out_dir results_quick
```

Requirements: `numpy`, `torch`, `matplotlib` (see `requirements.txt`).

Result artifacts in this directory: `report.md` (full main run), `RESULTS.md` (6 core conclusions and their sources in `metrics.json`), `metrics.json`, `quick_report.md` (quick smoke configuration only, not a result source), `plots/*.png`, `logs/run.log`.
