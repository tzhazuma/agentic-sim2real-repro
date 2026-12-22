# Real2Sim Ablations

Seeds: [0, 1, 2] · downstream protocol: offline, n=4 episodes/env · expansion: 8 envs/method/seed · wall time 526.6 s

Definitions: image/centroid/size residuals are measured against the cell's observation (standard combined residual uses w_size=0.5 over shared colours); camera and layout error are against the hidden true world; valid env = structural checks pass + physics stable; SR = scripted policy offline success rate in the reconstructed/expanded env.

## 1. Perception: chromaticity vs noisy VLM-grounding placeholder

| method | sigma (px) | dropout | grounding err (px) | image resid (px) | centroid resid (px) | size resid (px) | cam err (mm) | layout err (mm) | acc/rej steps | valid env | SR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chromaticity | 0 | 0% | 0.00 | 1.02 | 0.21 | 1.61 | 21.3 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |
| chromaticity | 0 | 10% | 0.00 | 1.01 | 0.21 | 1.61 | 20.7 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |
| chromaticity | 2 | 0% | 2.91 | 1.21 | 0.27 | 1.89 | 36.2 | 15.9 | 2.0/2.0 | 1.00 | 1.00 |
| chromaticity | 2 | 10% | 1.68 | 1.25 | 0.24 | 2.01 | 29.7 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |
| chromaticity | 5 | 0% | 5.42 | 1.53 | 0.29 | 2.47 | 95.9 | 16.9 | 2.0/2.0 | 1.00 | 1.00 |
| chromaticity | 5 | 10% | 7.06 | 1.47 | 0.42 | 2.11 | 109.6 | 19.6 | 2.3/3.7 | 1.00 | 1.00 |
| chromaticity | 10 | 0% | 13.55 | 3.84 | 2.42 | 2.84 | 158.3 | 25.6 | 2.0/4.0 | 1.00 | 1.00 |
| chromaticity | 10 | 10% | 11.76 | 4.61 | 2.58 | 4.07 | 136.5 | 29.1 | 2.0/6.0 | 1.00 | 1.00 |
| vlm_placeholder | 0 | 0% | 2.07 | 1.22 | 0.27 | 1.91 | 50.5 | 15.5 | 2.7/0.0 | 1.00 | 1.00 |
| vlm_placeholder | 0 | 10% | 2.13 | 1.16 | 0.22 | 1.88 | 47.0 | 15.6 | 2.7/0.0 | 1.00 | 1.00 |
| vlm_placeholder | 2 | 0% | 3.78 | 1.38 | 0.36 | 2.04 | 58.9 | 15.7 | 2.0/4.0 | 1.00 | 1.00 |
| vlm_placeholder | 2 | 10% | 2.17 | 1.52 | 0.28 | 2.48 | 46.8 | 15.4 | 2.0/2.0 | 1.00 | 1.00 |
| vlm_placeholder | 5 | 0% | 5.35 | 1.49 | 0.23 | 2.50 | 85.6 | 17.3 | 2.0/2.0 | 1.00 | 1.00 |
| vlm_placeholder | 5 | 10% | 7.58 | 1.74 | 0.46 | 2.56 | 115.7 | 20.2 | 2.3/5.7 | 1.00 | 1.00 |
| vlm_placeholder | 10 | 0% | 13.27 | 3.72 | 2.28 | 2.88 | 170.9 | 25.9 | 2.0/4.0 | 1.00 | 1.00 |
| vlm_placeholder | 10 | 10% | 12.17 | 5.09 | 2.68 | 4.81 | 188.7 | 26.3 | 2.0/6.0 | 1.00 | 1.00 |

## 2. Residual: centroid-only vs centroid + apparent size

| residual mode | image resid (px) | centroid resid (px) | size resid (px) | cam err (mm) | layout err (mm) | acc/rej steps | valid env | SR |
|---|---|---|---|---|---|---|---|---|
| centroid_only | 1.06 | 0.18 | 1.76 | 24.8 | 15.6 | 2.0/0.0 | 1.00 | 1.00 |
| centroid_size | 1.02 | 0.21 | 1.61 | 21.3 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |

## 3. Revision strategy

| strategy | image resid (px) | centroid resid (px) | size resid (px) | cam err (mm) | layout err (mm) | acc/rej steps | valid env | SR |
|---|---|---|---|---|---|---|---|---|
| none | 2.64 | 1.89 | 1.49 | 26.4 | 15.7 | 0.0/0.0 | 1.00 | 1.00 |
| camera_only | 1.31 | 0.56 | 1.51 | 21.3 | 15.7 | 1.0/0.0 | 1.00 | 1.00 |
| layout_only | 0.92 | 0.21 | 1.42 | 26.4 | 11.1 | 1.0/0.0 | 1.00 | 1.00 |
| alternating | 1.02 | 0.21 | 1.61 | 21.3 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |
| joint | 0.53 | 0.26 | 0.54 | 19.8 | 12.9 | 1.0/0.0 | 1.00 | 1.00 |

## 4. Sandbox: accept-all vs validated-accept

Run on clean perception and on noisy VLM-placeholder grounding (sigma=5 px, 10% dropout).

| condition | sandbox | image resid (px) | centroid resid (px) | cam err (mm) | layout err (mm) | acc/rej steps | valid env | SR |
|---|---|---|---|---|---|---|---|---|
| clean | accept_all | 1.02 | 0.21 | 21.3 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |
| clean | validated | 1.02 | 0.21 | 21.3 | 15.4 | 2.0/0.0 | 1.00 | 1.00 |
| noisy_vlm_s5_d10 | accept_all | 1.63 | 0.49 | 120.6 | 19.9 | 6.7/0.0 | 1.00 | 1.00 |
| noisy_vlm_s5_d10 | validated | 1.74 | 0.46 | 115.7 | 20.2 | 2.3/5.7 | 1.00 | 1.00 |

## 5. Expansion

| method | filter yield | valid env rate | anchor mean | anchor min | downstream SR | episodes |
|---|---|---|---|---|---|---|
| repeat | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 96 |
| layout | 0.65 | 1.00 | 0.76 | 0.50 | 1.00 | 96 |
| layout_camera | 0.69 | 1.00 | 0.77 | 0.50 | 0.99 | 96 |
| layout_visual | 0.65 | 1.00 | 0.76 | 0.50 | 1.00 | 96 |
| full | 0.69 | 1.00 | 0.77 | 0.50 | 0.99 | 96 |

## 6. Real clip (separate)

Palette-chromaticity detection scan over available real clips (frames sampled every 10):

| clip | frames | detections per colour | persistent colours |
|---|---|---|---|
| aloha_static_open_cup_front | 36 | none | none |
| aloha_static_prep_tape_front | 60 | none | none |
| aloha_unleashed_gear_insert | 60 | red:1, blue:6, yellow:4 | blue, yellow |
| aloha_unleashed_kitchen_stack | 60 | red:2, yellow:6 | yellow |
| mobile_aloha_cook_shrimp | 60 | red:6, yellow:6 | red, yellow |

Clip `mobile_aloha_cook_shrimp` (60 frames, detected ['red', 'yellow']). real clip: no hidden true world -> camera/layout truth error unavailable; residual is vs observed blobs and cam_delta is drift from declared nominal; colours not detected are placed at the default prior so structural checks can run.

| method | sigma | dropout | grounding err (px) | residual (px) | cam drift (mm) | acc/rej | valid env |
|---|---|---|---|---|---|---|---|
| chromaticity | 0 | 0% | 0.00 | 3.43 | 47.0 | 2.0/6.0 | 1.00 |
| chromaticity | 0 | 10% | 0.00 | 3.43 | 47.0 | 2.0/6.0 | 1.00 |
| chromaticity | 2 | 0% | 2.41 | 2.90 | 96.8 | 3.7/4.3 | 1.00 |
| chromaticity | 2 | 10% | 1.81 | 3.05 | 100.9 | 2.7/5.3 | 1.00 |
| chromaticity | 5 | 0% | 5.49 | 4.04 | 134.4 | 4.0/4.0 | 1.00 |
| chromaticity | 5 | 10% | 7.14 | 3.75 | 162.1 | 5.7/2.3 | 1.00 |
| chromaticity | 10 | 0% | 11.93 | 2.40 | 142.7 | 3.7/2.3 | 1.00 |
| chromaticity | 10 | 10% | 8.98 | 4.63 | 177.1 | 3.0/5.0 | 1.00 |
| vlm_placeholder | 0 | 0% | 1.96 | 2.33 | 148.7 | 7.7/0.3 | 1.00 |
| vlm_placeholder | 0 | 10% | 1.96 | 2.33 | 148.7 | 7.7/0.3 | 1.00 |
| vlm_placeholder | 2 | 0% | 3.38 | 2.64 | 114.5 | 4.7/3.3 | 1.00 |
| vlm_placeholder | 2 | 10% | 2.74 | 2.49 | 117.0 | 4.0/4.0 | 1.00 |
| vlm_placeholder | 5 | 0% | 5.37 | 3.91 | 124.8 | 4.0/4.0 | 1.00 |
| vlm_placeholder | 5 | 10% | 6.84 | 3.72 | 167.9 | 5.7/2.3 | 1.00 |
| vlm_placeholder | 10 | 0% | 11.19 | 2.49 | 136.3 | 3.7/4.3 | 1.00 |
| vlm_placeholder | 10 | 10% | 8.91 | 4.52 | 187.1 | 3.0/5.0 | 1.00 |

## 7. Conclusions and recommended defaults

- Perception: chromaticity stays at ~1.02 px residual at sigma=0 and degrades to ~3.84 px at sigma=10 px, while the noisy VLM placeholder is at ~1.22 px (sigma=0) -> ~3.72 px (sigma=10). Camera error vs truth: chroma 21.3 mm (sigma=0) -> 36.2 -> 95.9 -> 158.3 mm (sigma=2/5/10); VLM placeholder 50.5 mm at sigma=0 (systematic 1.5 px offset). With 10% dropout the residual is 1.01 px (chroma) vs 1.16 px (placeholder). Residual is measured against the cell's own (noisy) observation, so it has a noise floor; camera/layout error against the hidden world is the cleaner discriminator. Grounding pixel noise is amplified ~7-15x into camera-position error by the monocular fit, and at sigma>=5 px the systematic VLM bias is swamped by the random noise. Recommendation: keep chromaticity as the default; a real VLM should only be adopted if it stays below ~2 px centroid error, because the revise fit propagates grounding noise directly into camera/layout error.
- Residual: centroid-only gives image residual 1.06 px (centroid 0.18, size 1.76), camera error 24.8 mm, layout error 15.6 mm; centroid+size gives 1.02 px (centroid 0.21, size 1.61), camera error 21.3 mm, layout error 15.4 mm. The gain is modest in this 4-object scene (8 centroid equations already constrain 5 camera params), but it is consistent across seeds and on both the size residual and camera error: centroid-only is near-degenerate for camera vs layout (centroid residuals are small by back/forward-projection construction and the layout fit can absorb pixel error by moving objects), while sqrt-area adds the depth cue that separates the two. Recommendation: centroid + apparent size (w_size=0.5) as default; expect the gap to widen with fewer objects or stronger camera-layout ambiguity.
- Revision strategy: lowest image residual = joint (0.53 px), lowest camera error = joint (19.8 mm), lowest layout error = layout_only (11.1 mm). none leaves the ingest error intact (2.64 px, cam 26.4 mm); camera_only fixes the camera (21.3 mm) but leaves layout at 15.7 mm; layout_only has the best layout error but never moves the camera (26.4 mm stays at the nominal error); alternating (1.02 px / 21.3 mm / 15.4 mm) stops after one camera+layout pass on the tolerance; joint pools camera and layout in one least-squares problem and uses the size cue to split the camera-layout ambiguity simultaneously, giving the best residual and camera error in a single accepted step. Recommendation: joint as the default; keep alternating as a fallback and layout_only only when the camera is trusted (it will not correct calibration).
- Sandbox: clean/accept_all: resid 1.02 px, cam 21.3 mm, layout 15.4 mm, acc/rej 2.0/0.0, valid 1.00, SR 1.00; clean/validated: resid 1.02 px, cam 21.3 mm, layout 15.4 mm, acc/rej 2.0/0.0, valid 1.00, SR 1.00; noisy_vlm_s5_d10/accept_all: resid 1.63 px, cam 120.6 mm, layout 19.9 mm, acc/rej 6.7/0.0, valid 1.00, SR 1.00; noisy_vlm_s5_d10/validated: resid 1.74 px, cam 115.7 mm, layout 20.2 mm, acc/rej 2.3/5.7, valid 1.00, SR 1.00. On clean perception candidates improve monotonically, so accept-all and validated coincide (validation only adds guardrails). Under noisy VLM grounding, validated-accept rejects the non-improving candidates (acc/rej 2.3/5.7) and keeps the residual trajectory monotone, while accept-all takes every step (acc/rej 6.7/0.0) and drifts; in this synthetic world both still end valid (valid env rate 1.00 vs 1.00), and accept-all happens to land on a marginally lower render residual by over-fitting the noise at a worse camera error (120.6 vs 115.7 mm). That is the negative result for accept-all: the stopping rule matters less for the final rendered residual than for keeping 3D parameters from drifting. Recommendation: validated-accept as default (structural + physics + residual must drop); accept-all is only useful as a diagnostic.
- Expansion: repeat yield 1.00 valid 1.00 anchor 1.00 SR 1.00; layout yield 0.65 valid 1.00 anchor 0.76 SR 1.00; layout_camera yield 0.69 valid 1.00 anchor 0.77 SR 0.99; layout_visual yield 0.65 valid 1.00 anchor 0.76 SR 1.00; full yield 0.69 valid 1.00 anchor 0.77 SR 0.99. Best non-degenerate anchor agreement = layout_camera; best combined validity/yield = layout_camera; repeat is the degenerate control (anchor 1.0 by construction, zero diversity). Filter yield is 0.65 for layout/layout+visual and 0.69 for layout+camera/full (camera jitter slightly changes which resampled layouts pass the structural filter). Post-hoc valid env rate is 1.00 for every method: the tested lighting/table-albedo jitter does not break chromaticity detection, so visual randomization adds diversity at zero validity/SR cost here, and anchor agreement is unchanged by visual jitter (geometry identical) and slightly higher with camera jitter. Downstream SR is 0.99-1.00 for all non-repeat methods (camera-jitter variants lose one episode out of 96). Recommendation: full (layout+camera+visual) as default with the structural/physics/visibility filter; layout+visual when camera pose must stay fixed; revisit visual-jitter strength when perception is a VLM.
- Downstream policy SR (offline, scripted) is measured inside each reconstructed/expanded env, where the policy uses the env's own camera to backproject. It therefore mostly reflects env validity (visibility, bounds, physics) and is insensitive to hidden-truth calibration error; residual/camera/layout error remain the discriminating Real2Sim metrics.
