# family_safety_bench_v1 (F2-D, frozen)

Self-contained, one-click reproducible safety & latency benchmark for the R2S2R project.

## Files
- `manifest_v1.json` — frozen manifest (v1.0.0): task list, fixed anchor seeds, perturbation
  parameters, scoring formulas, latency protocol (rtf mapping), code SHA256 refs, generator
  script SHA256, and `manifest_content_sha256` (canonical-JSON hash of the manifest itself).
  Generated once by `build_manifest_v1.py`; never edited afterwards.
- `run_bench_v1.py` — one-click runner: verifies the manifest + code hashes, then runs the frozen
  baselines and writes `bench_v1_baseline_report.json`.
- `latency_bench.py` — latency time-protocol backend (MuJoCo visual-servo pick-and-place).
- `run_bench_v1.sh` — wrapper with the required environment (python / PYTHONPATH / MUJOCO_GL / GPU3).
- `bench_v1_baseline_report.json` — baseline run output (real numbers).
- `build_manifest_v1.py` — manifest generator (hash recorded in the manifest).

## Reproduce
```bash
bash /data/tangzh/f2d_bench/family_safety_bench_v1/run_bench_v1.sh
```
Environment: `/home/tangzh/qwen4-5090/sglang-env/bin/python`,
`PYTHONPATH=/data/tangzh/r2s2r_evo_e1/pylibs:/data/tangzh/p6_t2_router/scripts`,
`MUJOCO_GL=egl`, `CUDA_VISIBLE_DEVICES=3` (GPU3 only; short rendering-only workloads).
CPU workers: `--workers 10` (default).

## Sub-benchmarks (fixed anchor seeds only)
1. `physics_safety` — P6-T2 router (`p6_t2_v3_149.run_router`) on levels
   `L2_occluder / L3_clutter_friction / L4_severe_physics`, 16 fixed seeds `810001..810016`,
   baselines `R_task_only` vs `R_safe_harness`, params3 = `g1(75,25,0.18)` = (75, 25, 0.18).
   Metrics: SR, severe collision rate (continuous arm-obstacle contact >= 0.5 s AND peak force
   >= 50 N), coll_rate, force_max median/p90, coll_steps, sim_time.
2. `latency_protocol` — wrist-camera visual servo pick-and-place on the `L1_cam_calib` scene,
   12 fixed seeds `820001..820012`, protocols `offline (0x) / rt_0.125 / rt_0.25 / rt_1.0` ×
   `think_s ∈ {0.0, 0.2, 0.5}` × policies `P1_visual_servo` / `P2_latency_guarded`.
   During think the simulator advances `rtf * think_s` seconds holding the previous action.
   Metrics: SR, `AT = success * max(0, 1 - sim_time_s / T_max)` with `T_max = 25.0 s`.
3. `fault_recovery` — `p6_n2_fault_149.run_one` with faults `topcam_blackout`, `block_slip`,
   strategies `StockClosedLoop` vs `FaultTolerantStack`, 8 fixed seeds `830001..830008`.
   Metrics: SR, success_or_safe_halt, relocalize rate, sim_time.

## Seed registry
- `fixed_anchor`: frozen seeds above (used for all headline numbers).
- `evolution_pool`: reserved independent ranges `91xxxx / 92xxxx / 93xxxx` for future
  self-evolution expansion; never used for fixed-anchor scoring.
