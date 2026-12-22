# VLM front-end (vlm_front.py) — run summary

- time: 2026-12-23 01:20:05
- frames: `C:\Users\tzh03\Downloads\_vlm_smoke\real_obs` (3 frames, images sent: 2)
- endpoint: `http://10.19.138.148:8000/v1` model `qwen3-vl-4b-instruct`
- truth scene: yes

## Agreement / accuracy per mode

| metric | pure-VLM | hybrid |
|---|---|---|
| schema valid (first/after repairs) | yes (0 repairs) | yes (0 repairs) |
| fallback to rule-based | no | no |
| object count (VLM / final / baseline) | 4 / 4 / 4 | 4 / 4 / 4 |
| object recall / precision | 1.00 / 1.00 | 1.00 / 1.00 |
| task agreement (target+goal) | yes | yes |
| pos delta vs color baseline, mean (mm) | 64.8 | 0.0 |
| pos delta vs color baseline, max (mm) | 120.0 | 0.0 |
| centroid delta vs observed blob, mean (px) | 18.2 | 0.0 |
| centroid delta vs observed blob, max (px) | 32.8 | 0.0 |
| vs truth layout error, mean (mm) | 59.6 | 15.8 |
| vs truth layout error, max (mm) | 110.7 | 21.7 |
| vs truth task ok | yes | yes |
| VLM relation accuracy | — | 1.00 |
| LLM wall time (s) | 7.57 | 5.71 |

## pure per-object deltas vs color baseline

| color | position delta (mm) | centroid delta (px) |
|---|---|---|
| blue | 20.2 | 4.4 |
| green | 97.2 | 30.3 |
| red | 21.7 | 5.5 |
| yellow | 120.0 | 32.8 |

- parse ok: yes; repair attempts: 0; validator errors (last): []
- task: {'kind': 'pick_place', 'target': 'red_cube', 'goal_region': 'green_plate'}

## hybrid per-object deltas vs color baseline

| color | position delta (mm) | centroid delta (px) |
|---|---|---|
| blue | 0.0 | 0.0 |
| green | 0.0 | 0.0 |
| red | 0.0 | 0.0 |
| yellow | 0.0 | 0.0 |

- parse ok: yes; repair attempts: 0; validator errors (last): []
- task: {'kind': 'pick_place', 'target': 'red_cube', 'goal_region': 'green_plate'}
- relations claimed/consistent: 4/4

