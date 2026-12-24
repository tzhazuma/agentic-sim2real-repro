# Real2Sim2Real 真实视频 v2：关键帧选择 / 多帧聚合 / 扩充与 RSI（2026-12-24）

本模块 `r2s2r/real_video_v2.py` 在既有真实视频链路之上新增三部分：(1) 遮挡感知关键帧选择；(2) 单帧 vs 多帧（中位数聚合）对比与跨帧一致性度量；(3) 真实修订场景上的布局扩充（`expand_layout`）与脚本策略延迟评测 / RSI 难度阶梯。感知为 148 上 Grounding DINO + SAM3（`open_vocab.perceive_remote`，GPU 3，10 帧/片段，全部缓存）。

## 0. 片段与任务角色配置

| 片段 | 候选帧 | 提示词（对象 + robot_arm） | target → goal | 相机 |
|---|---|---|---|---|
| aloha_unleashed_kitchen_stack | 10 帧 (0..54) | bowl="bowl.", cup="cup.", plate="plate.", robot_arm="robot arm." | cup → bowl | handheld-ish |
| aloha_unleashed_gear_insert | 10 帧 (0..54) | gear="white gear.", socket="socket.", blue_part="blue object.", robot_arm="robot arm." | gear → socket | handheld-ish |
| aloha_static_prep_tape_front | 10 帧 (0..54) | dispenser="tape dispenser.", robot_arm="robot arm." | dispenser → dispenser | fixed |
| aloha_static_open_cup_front | 10 帧 (0..35) | cup="cup.", marker="marker.", robot_arm="robot arm." | marker → cup | fixed |
| bilibili_mobile_aloha_pickplace_demo | 10 帧 (0..54) | red_tray="red tray.", robot_arm="robot arm." | red_tray → red_tray | fixed overhead (new clip v2) |
| bilibili_ultraarm_dualarm_sort | 10 帧 (0..54) | red_block="red block.", green_block="teal block.", robot_arm="robot arm." | red_block → green_block | fixed close-up (new clip v2) |
| mobile_aloha_cook_shrimp | 10 帧 (0..54) | pan="pan.", plate="orange plate.", bottle="bottle.", robot_arm="robot arm." | plate → pan | mobile/panning |

- `aloha_unleashed_kitchen_stack`：ALOHA Unleashed kitchen cleanup (4x). bowl/cup/plate are manipulated during the clip; target cup -> goal bowl as in v2. 'plate' is detected but excluded from modelling: its mean RGB is grey-green and aliases with the simulator's light-grey table.
- `aloha_unleashed_gear_insert`：Close-up gear insertion on fixture board. 'blue object.' sometimes latches the whole dark board (large area) and 'socket' sometimes latches the white gear; selection penalises low-confidence / oversized masks only via occlusion + missing, so check areas in features.
- `aloha_static_prep_tape_front`：Fixed front camera. Only the tape dispenser segments reliably (tape/roll prompts return the same mask); one object -> keyframe/multi-frame analysis only, no pick-place task.
- `aloha_static_open_cup_front`：Fixed front camera, 36 frames. cup = round white object, marker = horizontal white bar; target marker -> goal cup.
- `bilibili_mobile_aloha_pickplace_demo`：NEW clip from r2s2r_data_v2. Overhead view of a green tabletop with a red tray and tiny purple/yellow blocks; DINO+SAM3 reliably segments only the red tray (tiny blocks latch the tray or the green table: yellow_block/green_table area ~30k-85k) -> 1 object, keyframe/multi-frame analysis only.
- `bilibili_ultraarm_dualarm_sort`：NEW clip from r2s2r_data_v2. White conveyor + red block + teal/green block; 'teal block.' segments the green block cleanly (the phrase 'green block.' latched a 30k-px background region). target red_block -> goal green_block.
- `mobile_aloha_cook_shrimp`：Camera mounted on mobile base -> strong panning; pan on stove + orange plate + bottle. target plate -> goal pan.

## 1. 遮挡感知关键帧选择是否有效？

指标：机械臂 bbox 与物体 bbox 的交叠面积 / 物体 bbox 面积（逐对象，取均值）；帧间运动 = 相邻视频帧灰度平均绝对差；相机稳定性 = 相邻帧相位相关平移（px）。clean score 越低越干净（含漏检/低置信度/机械臂未检出惩罚）。

| 片段 | 相机类型 | 相机平移中位/最大 (px) | 选中 clean K 帧 | 随机 K 帧 | 选中帧平均遮挡 | 全体平均遮挡 | 选中帧平均帧间差 | 全体平均帧间差 |
|---|---|---|---|---|---|---|---|---|
| aloha_unleashed_kitchen_stack | handheld-ish | 1.83 / 6.08 | [6, 18, 36, 30] | [0, 6, 30, 36] | 0.03 | 0.23 | 10.26 | 15.69 |
| aloha_unleashed_gear_insert | handheld-ish | 2.24 / 12.08 | [18, 48, 54, 42] | [0, 6, 30, 36] | 0.00 | 0.03 | 6.54 | 11.28 |
| aloha_static_prep_tape_front | fixed | 0.00 / 0.00 | [42, 54, 24, 48] | [0, 6, 30, 36] | 0.02 | 0.50 | 10.62 | 9.87 |
| aloha_static_open_cup_front | fixed | 0.00 / 6.08 | [27, 4, 19, 15] | [0, 4, 19, 23] | 0.61 | 0.63 | 8.54 | 7.44 |
| bilibili_mobile_aloha_pickplace_demo | fixed overhead (new clip v2) | 3.00 / 105.55 | [30, 18, 24, 36] | [0, 6, 30, 36] | 0.00 | 0.12 | 14.34 | 28.19 |
| bilibili_ultraarm_dualarm_sort | fixed close-up (new clip v2) | 0.00 / 0.00 | [30, 36, 54, 18] | [0, 6, 30, 36] | 0.37 | 0.53 | 5.00 | 7.67 |
| mobile_aloha_cook_shrimp | mobile/panning | 2.62 / 11.18 | [36, 30, 18, 24] | [0, 6, 30, 36] | 0.02 | 0.20 | 14.48 | 14.76 |

关键帧指标图/跨帧轨迹图见各片段 `plots/keyframe_scores.png`、`plots/cross_frame.png`。

## 2. 多帧聚合 vs 单帧：残差、可辨识性与跨帧一致性

变体：`single_first`=第 0 帧（v2 基线）；`single_clean`=选中 clean 帧中得分最高的一帧；`multi_clean`=clean K 帧逐对象中位数聚合；`multi_random`=随机 K 帧中位数聚合（对照）。残差为 `revise_real` 前后对观测的 combined/centroid/size（px）。跨帧一致性：clean K 帧上物体像素位置标准差（px）与用修订后相机反投影得到的 xy 离散度（mm，含物体真实运动）。

### aloha_unleashed_kitchen_stack（相机：handheld-ish，相机平移中位 1.83 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 2 | 5.19 | 1.95 | 1.46 | 0.98 | 2/4 | 29.90 | 61.3 |
| single_clean | [6] | 2 | 4.55 | 2.80 | 1.34 | 2.91 | 6/8 | 29.90 | 58.6 |
| multi_clean | [6, 18, 36, 30] | 2 | 4.20 | 2.02 | 1.20 | 1.65 | 5/8 | 29.90 | 60.0 |
| multi_random | [0, 6, 30, 36] | 2 | 4.43 | 1.94 | 0.96 | 1.97 | 3/4 | 29.90 | 60.4 |

- 逐对象像素离散（clean K）：bowl=13.9px/xy=28mm, cup=45.9px/xy=92mm。
- 物体半径估计 (m)：single_clean bowl=0.038, cup=0.027；multi_clean bowl=0.033, cup=0.029。
- 修订相机位置：single_clean [0.072, -0.529, 0.592]；multi_clean [0.062, -0.56, 0.576]。

### aloha_unleashed_gear_insert（相机：handheld-ish，相机平移中位 2.24 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 3 | 25.72 | 25.72 | 16.38 | 18.68 | 0/8 | 21.73 | 35.9 |
| single_clean | [18] | 3 | 7.59 | 6.03 | 1.15 | 9.76 | 2/8 | 21.73 | 37.3 |
| multi_clean | [18, 48, 54, 42] | 3 | 10.91 | 10.64 | 1.24 | 18.80 | 1/8 | 21.73 | 34.5 |
| multi_random | [0, 6, 30, 36] | 3 | 10.21 | 6.24 | 2.94 | 6.61 | 8/8 | 21.73 | 38.6 |

- 逐对象像素离散（clean K）：gear=26.5px/xy=31mm, socket=16.4px/xy=34mm, blue_part=22.3px/xy=38mm。
- 物体半径估计 (m)：single_clean gear=0.045, socket=0.045, blue_part=0.051；multi_clean gear=0.056, socket=0.052, blue_part=0.058。
- 修订相机位置：single_clean [-0.012, -0.562, 0.492]；multi_clean [0.0, -0.55, 0.45]。

### aloha_static_prep_tape_front（相机：fixed，相机平移中位 0.00 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 1 | 12.60 | 2.52 | 2.41 | 0.22 | 3/8 | 3.35 | 4.7 |
| single_clean | [42] | 1 | 12.14 | 2.35 | 2.31 | 0.08 | 3/8 | 3.35 | 4.7 |
| multi_clean | [42, 54, 24, 48] | 1 | 12.11 | 2.33 | 2.29 | 0.06 | 4/8 | 3.35 | 4.7 |
| multi_random | [0, 6, 30, 36] | 1 | 12.71 | 2.48 | 2.43 | 0.09 | 4/8 | 3.35 | 4.7 |

- 逐对象像素离散（clean K）：dispenser=3.4px/xy=5mm。
- 物体半径估计 (m)：single_clean dispenser=0.049；multi_clean dispenser=0.049。
- 修订相机位置：single_clean [0.007, -0.659, 0.558]；multi_clean [0.007, -0.659, 0.559]。

### aloha_static_open_cup_front（相机：fixed，相机平移中位 0.00 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 2 | 130.67 | 38.07 | 19.09 | 37.97 | 7/8 | 110.47 | 685.4 |
| single_clean | [27] | 2 | 159.15 | 159.15 | 86.31 | 145.67 | 0/8 | 110.47 | 140.8 |
| multi_clean | [27, 4, 19, 15] | 2 | 140.91 | 68.73 | 39.45 | 58.56 | 2/8 | 110.47 | 156.2 |
| multi_random | [0, 4, 19, 23] | 2 | 158.58 | 89.24 | 41.19 | 96.09 | 4/8 | 110.47 | 342.8 |

- 逐对象像素离散（clean K）：cup=125.2px/xy=183mm, marker=95.7px/xy=130mm。
- 物体半径估计 (m)：single_clean cup=0.027, marker=0.113；multi_clean cup=0.029, marker=0.102。
- 修订相机位置：single_clean [0.0, -0.55, 0.45]；multi_clean [-0.564, -0.485, 0.378]。

### bilibili_mobile_aloha_pickplace_demo（相机：fixed overhead (new clip v2)，相机平移中位 3.00 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 1 | 31.26 | 5.30 | 5.25 | 0.10 | 4/8 | 5.82 | 12.3 |
| single_clean | [30] | 1 | 4.50 | 1.65 | 0.67 | 1.95 | 2/4 | 5.82 | 12.0 |
| multi_clean | [30, 18, 24, 36] | 1 | 4.48 | 1.55 | 0.57 | 1.96 | 2/4 | 5.82 | 12.0 |
| multi_random | [0, 6, 30, 36] | 1 | 4.47 | 1.50 | 0.57 | 1.86 | 2/4 | 5.82 | 12.0 |

- 逐对象像素离散（clean K）：red_tray=5.8px/xy=12mm。
- 物体半径估计 (m)：single_clean red_tray=0.032；multi_clean red_tray=0.032。
- 修订相机位置：single_clean [-0.014, -0.616, 0.506]；multi_clean [-0.013, -0.616, 0.506]。

### bilibili_ultraarm_dualarm_sort（相机：fixed close-up (new clip v2)，相机平移中位 0.00 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 2 | 54.44 | 54.44 | 14.01 | 80.86 | 0/8 | 65.56 | 93.2 |
| single_clean | [30] | 2 | 6.86 | 2.47 | 1.52 | 1.90 | 8/8 | 65.56 | 126.2 |
| multi_clean | [30, 36, 54, 18] | 2 | 6.22 | 2.20 | 1.11 | 2.19 | 5/8 | 65.56 | 123.3 |
| multi_random | [0, 6, 30, 36] | 2 | 9.97 | 9.97 | 5.87 | 8.20 | 0/8 | 65.56 | 100.4 |

- 逐对象像素离散（clean K）：red_block=2.0px/xy=5mm, green_block=129.1px/xy=241mm。
- 物体半径估计 (m)：single_clean red_block=0.033, green_block=0.035；multi_clean red_block=0.031, green_block=0.031。
- 修订相机位置：single_clean [0.028, -0.642, 0.606]；multi_clean [0.036, -0.644, 0.543]。

### mobile_aloha_cook_shrimp（相机：mobile/panning，相机平移中位 2.62 px）

| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| single_first | [0] | 3 | 8.57 | 8.57 | 3.41 | 10.32 | 0/8 | 19.04 | 51.0 |
| single_clean | [36] | 3 | 8.08 | 3.43 | 2.45 | 1.95 | 7/8 | 19.04 | 49.7 |
| multi_clean | [36, 30, 18, 24] | 3 | 9.12 | 3.77 | 2.59 | 2.36 | 7/8 | 19.04 | 50.7 |
| multi_random | [0, 6, 30, 36] | 3 | 7.74 | 3.23 | 2.58 | 1.29 | 7/8 | 19.04 | 48.6 |

- 逐对象像素离散（clean K）：pan=17.1px/xy=33mm, plate=20.3px/xy=51mm, bottle=19.7px/xy=68mm。
- 物体半径估计 (m)：single_clean pan=0.055, plate=0.038, bottle=0.049；multi_clean pan=0.061, plate=0.042, bottle=0.054。
- 修订相机位置：single_clean [0.022, -0.583, 0.608]；multi_clean [0.022, -0.602, 0.615]。

## 3. 真实场景扩充（expand_layout）

| 片段 | 变体 | 源场景通过 check_scene(0.30) | 请求/生成 | 尝试次数 | 有效产出率 | anchor 均值/最小 |
|---|---|---|---|---|---|---|
| aloha_unleashed_kitchen_stack | multi_clean | True | 12/12 | 14 | 0.86 | 1.000 / 1.000 |
| aloha_unleashed_gear_insert | single_clean | False | 12/12 | 12 | 1.00 | 1.000 / 1.000 |
| aloha_static_open_cup_front | multi_clean | True | 12/12 | 12 | 1.00 | 1.000 / 1.000 |
| bilibili_ultraarm_dualarm_sort | multi_clean | False | 12/12 | 42 | 0.29 | 0.000 / 0.000 |
| mobile_aloha_cook_shrimp | multi_clean | False | 12/12 | 12 | 1.00 | 0.806 / 0.667 |

- `aloha_unleashed_gear_insert` 源场景未通过：[{'check': 'in_bounds', 'ok': False, 'detail': "out=['socket']"}]
- `bilibili_ultraarm_dualarm_sort` 源场景未通过：[{'check': 'in_bounds', 'ok': False, 'detail': "out=['red_block', 'green_block']"}]
- `mobile_aloha_cook_shrimp` 源场景未通过：[{'check': 'in_bounds', 'ok': False, 'detail': "out=['bottle']"}]

## 4. 真实场景脚本策略延迟评测（n=4）

| 片段 | target→goal | target 半径/高 (m) | goal 半径 (m) | 协议 | think 0.05 | 0.3 | 0.9 |
|---|---|---|---|---|---|---|---|
| aloha_unleashed_kitchen_stack | cup→bowl | 0.029 / 0.058 | 0.033 | offline | SR 1.00 / AT 0.88 | SR 1.00 / AT 0.88 | SR 1.00 / AT 0.88 |
| aloha_unleashed_kitchen_stack | cup→bowl | 0.029 / 0.058 | 0.033 | rt_1.0 | SR 1.00 / AT 0.74 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |
| aloha_unleashed_gear_insert | gear→socket | 0.045 / 0.089 | 0.045 | offline | SR 0.50 / AT 0.43 | SR 0.50 / AT 0.43 | SR 0.50 / AT 0.43 |
| aloha_unleashed_gear_insert | gear→socket | 0.045 / 0.089 | 0.045 | rt_1.0 | SR 0.75 / AT 0.57 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |
| aloha_static_open_cup_front | marker→cup | 0.102 / 0.205 | 0.029 | offline | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |
| aloha_static_open_cup_front | marker→cup | 0.102 / 0.205 | 0.029 | rt_1.0 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |
| bilibili_ultraarm_dualarm_sort | red_block→green_block | 0.031 / 0.062 | 0.031 | offline | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |
| bilibili_ultraarm_dualarm_sort | red_block→green_block | 0.031 / 0.062 | 0.031 | rt_1.0 | SR 0.50 / AT 0.36 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |
| mobile_aloha_cook_shrimp | plate→pan | 0.042 / 0.085 | 0.061 | offline | SR 1.00 / AT 0.90 | SR 1.00 / AT 0.90 | SR 1.00 / AT 0.90 |
| mobile_aloha_cook_shrimp | plate→pan | 0.042 / 0.085 | 0.061 | rt_1.0 | SR 1.00 / AT 0.77 | SR 0.00 / AT 0.00 | SR 0.00 / AT 0.00 |

诊断（released = 是否完成释放，n_errors = 策略异常/接地失败）：

| 片段 | 协议 | think | released | errors | 平均末距 (mm) |
|---|---|---|---|---|---|
| aloha_unleashed_kitchen_stack | rt_1.0 | 0.05 | 1.00 | 0 | 20.2 |
| aloha_unleashed_kitchen_stack | rt_1.0 | 0.30 | 1.00 | 0 | 66.1 |
| aloha_unleashed_kitchen_stack | rt_1.0 | 0.90 | 0.00 | 0 | nan |
| aloha_unleashed_gear_insert | rt_1.0 | 0.05 | 1.00 | 0 | 30.8 |
| aloha_unleashed_gear_insert | rt_1.0 | 0.30 | 0.00 | 1 | nan |
| aloha_unleashed_gear_insert | rt_1.0 | 0.90 | 0.00 | 0 | nan |
| aloha_static_open_cup_front | rt_1.0 | 0.05 | 0.00 | 0 | nan |
| aloha_static_open_cup_front | rt_1.0 | 0.30 | 0.00 | 0 | nan |
| aloha_static_open_cup_front | rt_1.0 | 0.90 | 0.00 | 0 | nan |
| bilibili_ultraarm_dualarm_sort | rt_1.0 | 0.05 | 1.00 | 0 | 26.7 |
| bilibili_ultraarm_dualarm_sort | rt_1.0 | 0.30 | 0.00 | 0 | nan |
| bilibili_ultraarm_dualarm_sort | rt_1.0 | 0.90 | 0.00 | 0 | nan |
| mobile_aloha_cook_shrimp | rt_1.0 | 0.05 | 1.00 | 0 | 13.4 |
| mobile_aloha_cook_shrimp | rt_1.0 | 0.30 | 1.00 | 0 | 87.4 |
| mobile_aloha_cook_shrimp | rt_1.0 | 0.90 | 0.00 | 0 | nan |

## 5. 真实场景 RSI 难度阶梯（rt_1.0，4 代）

### aloha_unleashed_kitchen_stack（t_think=0.05s, n=4, target_sr=0.5）

| 代 | amp (m) | period (s) | jitter (m) | 目标速度 (m/s) | SR | AT | 失败 | 动作 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.090 | 9.00 | 0.006 | 0.063 | 1.00 | 0.763 | 0/4 | escalate: period 9.00->7.65s, speed 0.063->0.076m/s |
| 1 | 0.093 | 7.65 | 0.007 | 0.076 | 1.00 | 0.751 | 0/4 | escalate: period 7.65->6.50s, speed 0.076->0.092m/s |
| 2 | 0.095 | 6.50 | 0.008 | 0.092 | 1.00 | 0.736 | 0/4 | escalate: period 6.50->5.53s, speed 0.092->0.112m/s |
| 3 | 0.098 | 5.53 | 0.009 | 0.112 | 0.00 | 0.000 | 4/4 | ease: period 5.53->6.36s (frontier back-off) |
- 难例数：4；失败原因统计：{'timeout': 0, 'miss': 0, 'error': 0} ... {'timeout': 0, 'miss': 4, 'error': 0}。


### aloha_unleashed_gear_insert（t_think=0.05s, n=4, target_sr=0.5）

| 代 | amp (m) | period (s) | jitter (m) | 目标速度 (m/s) | SR | AT | 失败 | 动作 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.090 | 9.00 | 0.006 | 0.063 | 1.00 | 0.748 | 0/4 | escalate: period 9.00->7.65s, speed 0.063->0.076m/s |
| 1 | 0.093 | 7.65 | 0.007 | 0.076 | 1.00 | 0.755 | 0/4 | escalate: period 7.65->6.50s, speed 0.076->0.092m/s |
| 2 | 0.095 | 6.50 | 0.008 | 0.092 | 1.00 | 0.756 | 0/4 | escalate: period 6.50->5.53s, speed 0.092->0.112m/s |
| 3 | 0.098 | 5.53 | 0.009 | 0.112 | 0.50 | 0.388 | 2/4 | hold (near frontier) |
- 难例数：2；失败原因统计：{'timeout': 0, 'miss': 0, 'error': 0} ... {'timeout': 0, 'miss': 2, 'error': 0}。


### bilibili_ultraarm_dualarm_sort（t_think=0.05s, n=4, target_sr=0.5）

| 代 | amp (m) | period (s) | jitter (m) | 目标速度 (m/s) | SR | AT | 失败 | 动作 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.090 | 9.00 | 0.006 | 0.063 | 0.00 | 0.000 | 4/4 | ease: period 9.00->10.35s (frontier back-off) |
| 1 | 0.087 | 10.35 | 0.006 | 0.053 | 0.00 | 0.000 | 4/4 | ease: period 10.35->11.90s (frontier back-off) |
| 2 | 0.085 | 11.90 | 0.006 | 0.045 | 0.00 | 0.000 | 4/4 | ease: period 11.90->12.00s (frontier back-off) |
| 3 | 0.082 | 12.00 | 0.006 | 0.043 | 0.75 | 0.559 | 1/4 | escalate: period 12.00->10.20s, speed 0.043->0.052m/s |
- 难例数：13；失败原因统计：{'timeout': 0, 'miss': 4, 'error': 0} ... {'timeout': 0, 'miss': 1, 'error': 0}。


### mobile_aloha_cook_shrimp（t_think=0.05s, n=4, target_sr=0.5）

| 代 | amp (m) | period (s) | jitter (m) | 目标速度 (m/s) | SR | AT | 失败 | 动作 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.090 | 9.00 | 0.006 | 0.063 | 1.00 | 0.794 | 0/4 | escalate: period 9.00->7.65s, speed 0.063->0.076m/s |
| 1 | 0.093 | 7.65 | 0.007 | 0.076 | 1.00 | 0.763 | 0/4 | escalate: period 7.65->6.50s, speed 0.076->0.092m/s |
| 2 | 0.095 | 6.50 | 0.008 | 0.092 | 1.00 | 0.763 | 0/4 | escalate: period 6.50->5.53s, speed 0.092->0.112m/s |
| 3 | 0.098 | 5.53 | 0.009 | 0.112 | 1.00 | 0.768 | 0/4 | escalate: period 5.53->4.70s, speed 0.112->0.135m/s |
- 难例数：0；失败原因统计：{'timeout': 0, 'miss': 0, 'error': 0} ... {'timeout': 0, 'miss': 0, 'error': 0}。


## 6. 结论与局限

### 6.1 遮挡感知关键帧选择有效吗？—— 有效，但前提是感知可靠，且须同时惩罚物体间重叠/重复检测

- **避免“沙盒全拒”的退化**：`aloha_unleashed_gear_insert` 第 0 帧 `socket` 与 `gear` 掩码完全重合（同 uv、同面积，DINO 重复检测同一目标），修订时两圆柱在仿真中重叠 → `check_scene` 的 `no_overlap` 永不通过，`single_first` 残差 25.72px 一步未动；关键帧选择把重复检测标为低置信并把 clean 帧选到 f18/f48/f54/f42，`single_clean` 7.59→6.03px（接受 2 步）。`mobile_aloha_cook_shrimp` 第 0 帧 plate/bottle 图像重叠，`single_first` 8.57px 一步未动，`single_clean` 8.08→3.43px。
- **必须显式惩罚物体间重叠（堆叠）**：`aloha_unleashed_kitchen_stack` 的碗/杯在 f30–f42 被叠放，按“遮挡+运动”排序会选中 f36；此时杯在碗内，仿真两物体重叠，所有修订步被沙盒拒绝（11.95px 不动）。在 clean score 中加入物体框 IoU 惩罚后，clean 帧首选 f6，`single_clean` 4.55→2.80px，`multi_clean` 4.20→2.02px。
- **反例 `aloha_static_open_cup_front`**：白色杯子/白色横条与白色机械臂同色，DINO+SAM3 在多数帧把夹爪识别成 `marker`（面积 1.2k–80k px 跳变）或把夹爪识别成 `cup`；关键帧选择只能在这些“错检但低遮挡”的帧里挑，所有变体残差 38–159px、xy 离散 141–685mm，修订相机飞到 (−0.56,−0.49,0.38) 等病态位置。关键帧选择不能替代可靠的分割/本体位姿先验。
- **新片段 `bilibili_ultraarm_dualarm_sort`** 再次复现同一模式：第 0 帧红/青块检测坐标完全重合（(0.006,−0.193)），`single_first` 54.44px 一步未动（`multi_random` 也因随机帧含 f0 重复而 9.97px 未动）；`single_clean` 6.86→2.47px，`multi_clean` 6.22→2.20px（clean 帧 [30,36,54,18]）。`bilibili_mobile_aloha_pickplace_demo`（静止红托盘，单物体）`single_first` 31.26→5.30px（f0 面积残差 54.6px），`single_clean` 4.50→1.65px，`multi_clean` 4.48→1.55px。

### 6.2 多帧聚合是否优于单帧、是否降低噪声？—— 取决于物体/相机是否静止，收益有条件

- **静止物体 + 静止相机（tape）**：clean 帧间物体像素离散仅 3.35px / xy 4.7mm；`single_first` 已很好，`multi_clean` 12.11→2.33px ≈ `single_clean` 2.35px ≈ `single_first` 2.52px。随机 K 帧含 3 帧高遮挡/错检仍 2.48px，说明中位数聚合对离群帧有鲁棒性。
- **手持相机（kitchen, 相机平移中位 1.8px）**：`multi_clean` 初始残差 4.20px（single_first 5.19），修订后 2.02px / 质心 1.20px，优于 `single_clean` 2.80px，与 `single_first` 1.95px 基本持平；但碗/杯在片段中被真实移动（clean 帧像素离散 29.9px / xy 60mm），中位数会把不同构型混合，提升有限。
- **物体被操作移动（gear）**：clean 帧 f18→f48 gear 从 (349,256) 移到 (407,272)（约 60px），`multi_clean` 中位数把运动目标抹平为中间构型 10.91→10.64px，差于 `single_clean` 6.03px。**移动物体上多帧聚合反而有害**。
- **移动相机（shrimp，平移中位 2.6px、最大 11.2px）**：`multi_clean` 3.77px 略差于 `single_clean` 3.43px，与 `multi_random` 3.23px 持平；该片段相机运动幅度不大（≤11px），多帧未显著变坏，但也没有收益；若相机运动更大（如显著 pan），中位数混叠会更严重。
- **跨帧一致性**：tape 3.35px/4.7mm、new pickplace（静止红托盘）5.82px/12mm ≪ kitchen 29.9px/60mm ≈ gear 21.7px/35mm ≈ shrimp 19.0px/50mm（后几者包含真实物体运动/相机运动），open_cup 110px/156–685mm（错检）。新 sort 片段最说明问题：红块像素离散 2.0px（静止）、青块 129.1px（被机械臂搬运）→ 平均 65.6px；逐对象门控比全局门控更合理。建议只聚合物体位移 < ~5px 的帧，或对运动物体逐帧建模后做相机/布局联合拟合。

### 6.3 真实场景扩充、延迟评测与 RSI

- **扩充**：kitchen `multi_clean` 12/12（有效产出率 0.86，anchor 1.00，源场景通过 check_scene）；open_cup 12/12（anchor 1.00，但源场景本身不可辨识）；gear `single_clean` 与 shrimp `multi_clean` 源场景 `in_bounds` 不通过（socket y=0.381、bottle y=0.311 超出默认 ±0.30 工作区，`expand_layout` 会把坐标 clip 回 ±0.28 再生成，因此仍生成 12/12 但已不是围绕原场景的小扰动）；shrimp 的 anchor 均值 0.806、最小 0.667——真实场景物体间距小（相对合成 4 物体场景），σ=0.04m 重采样更容易翻转相对方位符号。
- **延迟评测（n=4）**：kitchen 与 shrimp 真实修订场景 offline SR 1.00（AT 0.884/0.897），rt_1.0 think 0.05s 仍 1.00（AT 0.739/0.765），think 0.3/0.9s 降为 0，与合成场景同向（冻结协议不反映延迟）；gear 因 socket 靠近画面上缘（v≈102），目标盘 ±9cm 正弦运动会周期性地把 goal 推出视场，ground 报 `target/goal not visible`（offline 2/4 异常，SR 0.50；rt_1.0 0.05s 0.75）。open_cup 全协议 SR 0.00：场景病态（marker 半径 0.102m/高度 0.205m 超过 HOME_WP_Z=0.16，相机掠射导致 goal 反投影在 0.03–1.33m 间跳变），策略节点接地/平面假设均失效。
- **RSI 难度阶梯（rt_1.0, think=0.05s, n=4, 4 代）**：三个可辨识场景在 gen0 都是 SR 1.00，随后按 frontier-seeking 提速：period 9.0→7.65→6.50→5.53s（速度 0.063→0.112 m/s）；kitchen 在 0.112 m/s 时 SR 0.00 触发回退（ease→6.36s），gear 在 0.112 m/s 为 0.50（hold 在 frontier），shrimp 在 0.112 m/s 仍 1.00（继续提速至 4.70s / 0.135 m/s），说明 frontier 在 ~0.11 m/s 附近、场景间可达难度不同。验收档 think=0.3s 下三场景 SR 都为 0（延迟表），阶梯在该档没有梯度，故阶梯在 0.05s 档运行；难例全部写入 `rsi/rsi_<clip>.json` 的 `hard_cases`（含失败 episode 的协议/种子/末距）。
- **新片段 `bilibili_ultraarm_dualarm_sort`**：扩充 valid_rate 0.29、anchor 均值 0.00（源场景 `in_bounds` 不通过：红块 x=−0.41；两块间距仅 ~0.09m，σ=0.04m 重采样/裁剪后相对方位全部翻转）；延迟 offline SR 0.00（已释放但末距 35.6mm > goal.half−5mm=26mm，小目标平台精度不足），rt_1.0 0.05s SR 0.50、0.3/0.9s 0.00；RSI 在 gen0–2 连续 SR=0 → ease 至 period 12.0s，gen3 SR=0.75 → escalate 回 10.2s，说明该场景 frontier 更低（小 goal 半径 0.031m），阶梯能自动回退找可行域。`bilibili_mobile_aloha_pickplace_demo` 与 tape 一样是单物体，仅做关键帧/多帧分析（无 pick-place 任务）。

### 6.4 诚实局限

1. **物体尺度由掩码面积反推**：真实物体半径 0.03–0.10m 且假设为圆柱（h=r）；扁/高/大物体（如 open_cup 的横条、gear 的 socket）尺寸误差直接传给抓放高度。脚本策略 `grasp_z = z_rest+h+0.007`、`HOME_WP_Z=0.16` 对高物体（h>0.15m）会提前触发抓取/释放，大半径目标要求 `dist < goal.half-0.005` 才判成功，容易 miss。
2. **白对白/小目标感知瓶颈**：open_cup（白色物体）与 bilibili pickplace（小色块）上 DINO+SAM3 错检严重；真实场景的 DINO pbox 重叠度只作为遮挡代理，未使用掩码级遮挡。
3. **无真实标定**：相机先验固定 (0,−0.55,0.45)/45°，修订只能局部调整；远处物体被放到工作区外（gear/shrimp），真实布局的绝对尺度不可辨识，跨帧 xy 离散包含真实运动而非纯噪声。
4. **多帧聚合假设静态相机**：未做相机运动补偿（未做 homography/估计外参），因此只适合静态相机或小位移；下一步是选帧时加位移门控 + 每帧估计相对相机位姿后再联合拟合。
5. **新片段（r2s2r_data_v2）**：`bilibili_mobile_aloha_pickplace_demo`（只分割红托盘，小色块被 DINO 漏检/误检为托盘或绿桌）与 `bilibili_ultraarm_dualarm_sort`（红/青双块，但两块的词提示不稳定：'green block.' 匹配 30k px 背景，'teal block.' 才正确）已用同一管线完成感知/对比/扩充/延迟/RSI；`bilibili...pickplace` 只有 1 个可建模物体，不做 pick-place 评测。
