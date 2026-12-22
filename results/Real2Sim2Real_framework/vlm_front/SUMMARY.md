# VLM front-end (vlm_front.py) — multi-seed run summary

- time: 2026-12-23 01:23:03
- scenes: 4 synthetic scenes (make_true_world seeds, 3 frames each, 2 images per request)
- endpoint: `http://10.19.138.148:8000/v1` model `qwen3-vl-4b-instruct` (repair budget 3)
- baseline: `ingest_reference` color-blob backprojection with the nominal calibration; truth: hidden `true_world` used to render the frames

| metric | pure-VLM | hybrid |
|---|---|---|
| schema valid rate | 1.00 | 1.00 |
| first-try valid rate (0 repairs) | 1.00 | 1.00 |
| fallback-to-rule rate | 0.00 | 0.00 |
| repair attempts mean / max | 0.00 / 0 | 0.00 / 0 |
| object count == baseline rate | 1.00 | 1.00 |
| object recall / precision | 1.00 / 1.00 | 1.00 / 1.00 |
| task agreement rate | 1.00 | 1.00 |
| pos delta vs color baseline, mean (mm) | 64.6 | 0.0 |
| pos delta vs color baseline, worst (mm) | 125.5 | 0.0 |
| centroid delta vs observed blob, mean (px) | 18.3 | 0.0 |
| centroid delta vs observed blob, worst (px) | 35.1 | 0.0 |
| vs truth layout error, mean (mm) | 59.3 | 15.8 |
| vs truth layout error, worst (mm) | 132.1 | 23.6 |
| vs truth task ok rate | 1.00 | 1.00 |
| VLM relation accuracy | — | 1.00 |
| LLM wall time, mean (s) | 8.50 | 6.64 |

## Per-scene numbers

| seed | mode | valid | repairs | objs | pos delta mean (mm) | centroid mean (px) | truth err mean (mm) | task ok | wall (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | pure | yes | 0 | 4 | 64.8 | 18.2 | 59.6 | yes | 11.37 |
| 0 | hybrid | yes | 0 | 4 | 0.0 | 0.0 | 15.8 | yes | 5.71 |
| 1 | pure | yes | 0 | 4 | 65.0 | 18.2 | 59.6 | yes | 7.04 |
| 1 | hybrid | yes | 0 | 4 | 0.0 | 0.0 | 15.4 | yes | 8.99 |
| 2 | pure | yes | 0 | 4 | 64.8 | 18.2 | 59.6 | yes | 7.82 |
| 2 | hybrid | yes | 0 | 4 | 0.0 | 0.0 | 15.8 | yes | 6.15 |
| 3 | pure | yes | 0 | 4 | 63.8 | 18.6 | 58.2 | yes | 7.76 |
| 3 | hybrid | yes | 0 | 4 | 0.0 | 0.0 | 16.5 | yes | 5.71 |

Per-object position deltas vs color baseline (mm), all seeds:

- seed 0 pure: blue=20.2, green=97.2, red=21.7, yellow=120.0
- seed 0 hybrid: blue=0.0, green=0.0, red=0.0, yellow=0.0
- seed 1 pure: blue=21.4, green=97.0, red=21.7, yellow=119.9
- seed 1 hybrid: blue=0.0, green=0.0, red=0.0, yellow=0.0
- seed 2 pure: blue=20.2, green=97.1, red=21.7, yellow=120.1
- seed 2 hybrid: blue=0.0, green=0.0, red=0.0, yellow=0.0
- seed 3 pure: blue=31.9, green=141.9, red=23.6, yellow=57.8
- seed 3 hybrid: blue=0.0, green=0.0, red=0.0, yellow=0.0

## Offline contract test (mock llm)

- 19/19 checks passed (all_passed=True)


## Observed failure modes of the VLM JSON (qwen3-vl-4b-instruct)

No parse/schema failures occurred on the 8 real requests (4 seeds × 2 modes): every
reply was a single strict JSON object, valid on the first try (0 repairs, 0 fallbacks).
The failure modes that did show up are semantic/geometric:

1. **Pure-VLM xy is a language prior, not a measurement.** The model emits round,
   lattice-like coordinates (`±0.07, ±0.05, ±0.07, 0.01`) that are nearly identical
   across the 4 seeds (whose object layouts are the same but camera calibration
   differs), giving ~60 mm mean / 132 mm worst error vs truth and 18.3 px mean
   centroid residual. Probe A (objects swapped to each other's old positions) still
   returns mostly the canonical layout: 130 mm error vs truth. A 4B VLM does not
   backproject pixels to world coordinates from a camera description.
2. **Coordinate collapse when the scene changes.** Probe B (red_cube moved out of
   view): pure-VLM correctly drops it and re-targets `blue_cube` (good semantics),
   but assigns all three remaining objects the same xy `[0.07, 0.05]` — overlapping
   objects in the resulting scene (155 mm error vs truth).
3. **Naming drift in hybrid mode.** Hybrid returned `yellow_cylinder` where the
   template/rule baseline uses `yellow_cyl` (also `green_plate`/`red_cube` order is
   the model's own). Matching is therefore done by color, not by name; task names
   resolve by name-then-color.
4. **Relation wording is coarse but consistent.** Hybrid claimed 4 pairwise
   image-space relations per scene (`left`/`right`/`above`/`below` between object
   centers); 16/16 (100%) agreed with the detected blob centroids in the 4-seed run.
   Axis ambiguity (`above` vs `left`) is avoided by grading the claimed axis only.

Probe summary (`probe_failure_modes.json`, out-of-distribution scenes):

| probe | pure vs truth (mm) | hybrid vs truth (mm) | pure note | hybrid note |
|---|---|---|---|---|
| A swapped layout | 130.1 | 15.9 | lattice prior, misses swap | same as color baseline |
| B missing target | 155.4 | 13.8 | drops object, xy collapse to one point | re-targets `blue_cube`, layout intact |

Hybrid's 15.8 mm error vs truth is the nominal-calibration residual of the
color-blob baseline itself (the same 15.8 mm reported for the initial
reconstruction in `report.md`), not a VLM error.

## Rerun

```bash
cd repro/agentic-sim2real-repro/real2sim2real
# offline contract test (mock llm, no network)
PYTHONIOENCODING=utf-8 python -m r2s2r.vlm_front --frames <smoke>/real_obs \
    --out <results>/vlm_front/selftest.json --self-test
# real run, 4 synthetic seeds, both modes
PYTHONIOENCODING=utf-8 python -m r2s2r.vlm_front --frames <smoke>/real_obs \
    --out <results>/vlm_front/vlm_front_results.json \
    --summary <results>/vlm_front/SUMMARY.md \
    --endpoint http://10.19.138.148:8000/v1 --model qwen3-vl-4b-instruct \
    --mode both --seeds 4 --selftest <results>/vlm_front/selftest.json
```
