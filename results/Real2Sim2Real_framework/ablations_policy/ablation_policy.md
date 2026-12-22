# Policy / latency ablations — Real2Sim2Real (R2S2R)

- Scene: `C:\Users\tzh03\Downloads\复现结果\Real2Sim2Real_framework\scene_revised.json` (revised scene, loaded with `SceneSpec.load`)
- Paired seeds: [0, 1, 2, 3, 4, 5] (n=6 per cell condition), T_budget=20s
- Moving-goal task: amp=0.09 m, period=6.0 s (peak speed 0.094 m/s); initial jitter sigma=6 mm
- Control dt=0.05 s, vmax=0.45 m/s; decision latencies are simulated model-side; world-side latency = decision latency x protocol rate
- Decision-latency definition: batch / single = think time; streaming = t_think/k (time-to-first-action; the full chunk completes at t_think); open-loop after the first plan = 4 ms act-only; dual fast path = 4 ms gate
- Fast-slow pre-gate: 4 ms, threshold 1.0 px centroid shift (red + green blobs), act-only fast path latency 4 ms
- Baseline runner matches `latency_eval.run_episode`: **True**
- Total runtime: 102.2 s

## Decision summary

| Method | Adopt? | Key evidence |
|---|---|---|
| Closed-loop re-grounding every cycle | **Yes (default)** | SR 0.17 vs 0.00 (rt_1.0/0.3s) and 1.00 vs 0.00 (rt_0.25/0.3s) over open-loop |
| Open-loop single plan | No | SR 0.00 in both tested conditions; never tracks the moving plate |
| Streaming decode k=4 | Optional (latency margin only) | SR 0.17 vs 0.17 at 0.3s (tie), 0.00 vs 0.00 at 0.9s; error 130 vs 174 mm at 0.9s; time-to-first-action 4x lower |
| Batch decode | Default when SR/AT is the criterion | same SR/AT as streaming in both conditions |
| Single model (closed-loop) | **Yes (default)** for moving goals | SR 0.17 vs 0.00 at rt_1.0/0.3s; ΔAT -0.048 at rt_1.0/0.3s, at most +0.012 elsewhere on moving goal |
| Fast-slow dual + <1 px pre-gate | Only for ~static scenes | gate skip 6–14% on moving goal; static-goal AT 0.61 vs 0.39 (time 7.8 vs 12.2 s) |
| Offline protocol for acceptance | No | SR 1.00 at every think latency; hides the rt_1.0 collapse |
| rt_1.0 + think=0.3 s as acceptance regime | **Yes** | separates latency-robust from latency-fragile policies |
| RSI difficulty ladder | Yes, for hard-case mining | 5 gens mine hard cases; single-gen SR noisy at n=6 |

### 1. Loop: open-loop single plan vs closed-loop re-grounding

| Condition | Variant | SR | AT | Mean time (s) | Latency P50/P90 (ms) | Final err (mm) | Release | Gate skip |
|---|---|---|---|---|---|---|---|---|
| rt_1.0 / think=0.30s | closed_loop | 0.17 | 0.048 | 19.03 | 300 / 300 | 85.4 | 1.00 | – |
| rt_1.0 / think=0.30s | open_loop | 0.00 | 0.000 | 20.00 | 4 / 4 | 71.2 | 1.00 | – |
| rt_0.25 / think=0.30s | closed_loop | 1.00 | 0.755 | 4.91 | 300 / 300 | 12.0 | 1.00 | – |
| rt_0.25 / think=0.30s | open_loop | 0.00 | 0.000 | 20.00 | 4 / 4 | 81.6 | 1.00 | – |

### 2. Decoding: batch vs streaming (k=4 chunks released during think time)

| Condition | Variant | SR | AT | Mean time (s) | Latency P50/P90 (ms) | Final err (mm) | Release | Gate skip |
|---|---|---|---|---|---|---|---|---|
| rt_1.0 / think=0.30s | batch | 0.17 | 0.048 | 19.03 | 300 / 300 | 85.4 | 1.00 | – |
| rt_1.0 / think=0.30s | streaming_k4 | 0.17 | 0.048 | 19.03 | 75 / 75 | 84.9 | 1.00 | – |
| rt_1.0 / think=0.90s | batch | 0.00 | 0.000 | 20.00 | 900 / 900 | 174.1 | 0.00 | – |
| rt_1.0 / think=0.90s | streaming_k4 | 0.00 | 0.000 | 20.00 | 225 / 225 | 130.3 | 0.00 | – |

### 3. Architecture: single model vs fast-slow dual model + pre-gate

| Condition | Variant | SR | AT | Mean time (s) | Latency P50/P90 (ms) | Final err (mm) | Release | Gate skip |
|---|---|---|---|---|---|---|---|---|
| rt_1.0 / think=0.05s | single | 1.00 | 0.785 | 4.30 | 50 / 50 | 13.0 | 1.00 | – |
| rt_1.0 / think=0.05s | dual_gate | 1.00 | 0.797 | 4.06 | 50 / 50 | 18.2 | 1.00 | 0.09 |
| rt_1.0 / think=0.30s | single | 0.17 | 0.048 | 19.03 | 300 / 300 | 85.4 | 1.00 | – |
| rt_1.0 / think=0.30s | dual_gate | 0.00 | 0.000 | 20.00 | 300 / 300 | 80.0 | 1.00 | 0.06 |
| rt_0.25 / think=0.30s | single | 1.00 | 0.755 | 4.91 | 300 / 300 | 12.0 | 1.00 | – |
| rt_0.25 / think=0.30s | dual_gate | 1.00 | 0.766 | 4.68 | 300 / 300 | 1.9 | 1.00 | 0.14 |
| rt_1.0 / think=0.30s / static_goal (amp=0.00) | single | 1.00 | 0.392 | 12.16 | 300 / 300 | 1.4 | 1.00 | – |
| rt_1.0 / think=0.30s / static_goal (amp=0.00) | dual_gate | 1.00 | 0.609 | 7.82 | 300 / 300 | 1.3 | 1.00 | 0.43 |

### 4. Time protocol: offline / rt_0.25 / rt_1.0 x think {0.05, 0.3, 0.9} s

| Protocol | Think (s) | SR | AT | Mean time (s) | Latency P50/P90 (ms) | Final err (mm) | Release |
|---|---|---|---|---|---|---|---|
| offline | 0.05 | 1.00 | 0.918 | 1.63 | 50 / 50 | 3.5 | 1.00 |
| offline | 0.30 | 1.00 | 0.918 | 1.63 | 300 / 300 | 3.5 | 1.00 |
| offline | 0.90 | 1.00 | 0.918 | 1.63 | 900 / 900 | 3.5 | 1.00 |
| rt_0.25 | 0.05 | 1.00 | 0.899 | 2.02 | 50 / 50 | 8.6 | 1.00 |
| rt_0.25 | 0.30 | 1.00 | 0.755 | 4.91 | 300 / 300 | 12.0 | 1.00 |
| rt_0.25 | 0.90 | 0.67 | 0.385 | 12.30 | 900 / 900 | 45.8 | 1.00 |
| rt_1.0 | 0.05 | 1.00 | 0.785 | 4.30 | 50 / 50 | 13.0 | 1.00 |
| rt_1.0 | 0.30 | 0.17 | 0.048 | 19.03 | 300 / 300 | 85.4 | 1.00 |
| rt_1.0 | 0.90 | 0.00 | 0.000 | 20.00 | 900 / 900 | 174.1 | 0.00 |

### 5. RSI difficulty ladder (5 generations, rt_1.0, think=0.3 s)

| Gen | Period (s) | Speed (m/s) | SR | AT | Action |
|---|---|---|---|---|---|
| 0 | 9.00 | 0.063 | 1.00 | 0.383 | escalate: period 9.00->7.65s, speed 0.063->0.076m/s |
| 1 | 7.65 | 0.076 | 0.00 | 0.000 | ease: period 7.65->8.80s (frontier back-off) |
| 2 | 8.80 | 0.064 | 1.00 | 0.404 | escalate: period 8.80->7.48s, speed 0.064->0.078m/s |
| 3 | 7.48 | 0.078 | 0.50 | 0.232 | hold (near frontier) |
| 4 | 7.48 | 0.078 | 0.17 | 0.077 | ease: period 7.48->8.60s (frontier back-off) |

Frontier stability (target SR=0.5):

- SR per generation: 1.00, 0.00, 1.00, 0.50, 0.17
- Mean |SR-0.5| = 0.37, RMSE = 0.41, max = 0.50, SR std = 0.41
- Generations within ±0.25 of target: 20% (2 escalate / 2 ease / 1 hold); hard cases mined: 14
- Final difficulty: period 8.60 s, speed 0.066 m/s

## Recommended defaults

- **Closed-loop re-grounding every control cycle** (loop=closed): open-loop single plan never tracks the moving goal; closed-loop is >= open-loop in SR/AT across tested protocols (rt_1.0/0.30: ΔSR +0.17 / ΔAT +0.048, rt_0.25/0.30: ΔSR +1.00 / ΔAT +0.755). Avoid open-loop for any moving-target task.
- **Report latency-sensitive metrics under rt_1.0 (real-time) and pair them with think latency**: offline protocol shows SR=1.00–1.00 at every think latency (free thinking), while rt_1.0 drops to SR=[(0.05, 1.0), (0.3, 0.16666666666666666), (0.9, 0.0)]. Offline-only evaluation overstates real deployment readiness; use rt_1.0 with t_think=0.3 s as the default acceptance regime.
- **RSI difficulty ladder for hard-case mining and frontier probing** (not as a tightly controlled benchmark): with 5 generations at n=6 and target SR=0.5, mean |SR-0.5|=0.37, 20% of generations within ±0.25, 2 escalations / 2 eases / 1 holds, 14 hard cases mined. Use it to mine failures, but treat single-generation SR as noisy (n=6 -> SR granularity 0.17).

## Negative results / caveats

- **Streaming decode (k=4) did not improve SR/AT over batch** at the tested think latencies (think, SR_batch/SR_stream, AT_batch/AT_stream, err_batch→err_stream mm, latency P50 ms: [(0.3, 0.16666666666666666, 0.16666666666666666, 0.048333333333332784, 0.04833333333333262, 85.4, 84.9, 300.0, 75.0), (0.9, 0.0, 0.0, 0.0, 0.0, 174.1, 130.3, 900.0, 225.0)]). It does cut simulated time-to-first-action 4x and reduces final placement error at long latency (174→130 mm at think=0.9 s), but the dominant error is the stale observation used for the plan, which streaming release timing does not refresh. Use streaming only as a latency-margin option; it is not an SR win here.
- **Fast-slow dual model + <1 px pre-gate did not help on the moving-goal task**: gate skip rate is only 6–14% because the goal plate moves >1 px per think window, so almost every cycle falls back to the slow path. ΔSR/ΔAT vs single: [('rt_1.0/0.05/amp=0.09', 0.0, 0.012), ('rt_1.0/0.30/amp=0.09', -0.17, -0.048), ('rt_0.25/0.30/amp=0.09', 0.0, 0.012)] — SR changes are within one paired episode (|ΔSR|≤0.17, granularity 1/6) and the largest AT gain is +0.012. The gate ignores motion direction and pays off only when blobs are nearly static. On the static-goal check (amp=0) the gate skips 43% of cycles and clearly improves AT/time (ΔSR/ΔAT: [('rt_1.0/0.30/static_goal/amp=0.00', 0.0, 0.217)]), yet even there ~57% of cycles still miss the gate because the red target blob moves with the gripper during pick/carry, and P50 decision latency stays at the slow-path think time. Recommendation: keep the single model as default for moving goals; adopt the gate only for predominantly static scenes, or replace it with a motion-prediction gate.
- Offline protocol measures task skill with frozen time; it is not a valid proxy for latency robustness. Decision latency P50/P90 in real-time protocols is simulated model-side; effective world delay is decision latency x protocol rate.
- RSI frontier oscillates: mean |SR-0.5| > 0.25, so the ladder is not tightly tracking the frontier at this sample size; consider more episodes per generation or damped step size.
- Mean final placement error is measured when the episode ends, so it is confounded by when a failure happens (e.g. open-loop reaches release earlier and accumulates less plate drift than a late closed-loop failure at rt_1.0/0.3 s: 71 vs 85 mm despite SR 0.00 vs 0.17). Use SR and AT-score as primary outcomes; read error alongside release rate and time.
- All variants use the rule-based scripted policy graph (colour grounding + analytic geometry) with simulated think time; absolute SR at rt_1.0/think=0.3 is low, so paired-seed differences of 1 episode are within binomial noise (n=6 per condition).

## Plots

- `plots/overview_loop_decoding_arch.png` — SR/AT bars for cells 1–3
- `plots/time_protocol.png` — SR/AT vs think latency per protocol
- `plots/rsi_frontier.png` — RSI SR per generation vs target 0.5 and goal speed
- `plots/latency_error_summary.png` — simulated decision latency P50/P90 and final placement error
