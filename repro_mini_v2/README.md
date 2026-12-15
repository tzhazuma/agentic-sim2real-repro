# repro_mini_v2

Improvement over `../repro_mini` (original kept untouched): the verifier now runs a
multi-scale counterexample / target-perturbation search in addition to the original
start/goal/fixed-near-miss checks.

- `sim.py`: adds `multiscale_probes()` and `verify_env(program, mode="fixed"|"multiscale")`;
  probes sweep 1.02–2.8×tol in 8 directions, yaw at 1.02–2.2×yaw_tol (±), plus 12 random
  target perturbations (all strictly outside true tolerance ⇒ zero false rejections of
  clean envs, catches tolerance-inflated checkers such as `loose_mild` at 1.2×tol).
- `experiments.py`: compares fixed vs multi-scale verifier on 1000 candidates and runs
  scaling for N=20/100/400/800 (3 seeds, 220 epochs), plus fixed-verifier control at
  N=100/400. Writes `metrics.json` and `plots/`.
- `make_report.py`: writes `report.md` from `metrics.json` (optionally compared to the
  original `repro_mini` metrics).
- Results: `../../复现结果/RoMA_RoboExpand_mini_v2/`.
