# B站真实双臂视频复现报告（2026-12-24）

## 1. 视频来源与筛选

通过 yt-dlp（WSL `/home/azuma/.local/bin/yt-dlp`）下载公开 B站视频（`bilisearch` 搜索接口被 B站风控 412 拦截，改用网页搜索定位 BV 号后下载成功），另从 HuggingFace LeRobot 与 ALOHA Unleashed 项目页补了 5 段，共 **8 段新视频（全部真机双臂）**，在 149 抽帧（2fps，≤60 帧/段）并逐帧 PIL 校验通过。索引见 `video_index_v2.json`。

| 片段 | 平台 / 来源 | 任务 |
|---|---|---|
| `bilibili_ur_dualarm_cap_screw` | B站 BV1D3rkBgEJE（北京艾科伯特，双 UR 拧瓶盖） | 一手扶瓶一手拧盖 |
| `bilibili_mobile_aloha_pickplace_demo` | B站 BV1n1421k7Wk（智能佳，Mobile-ALOHA 方块入红箱） | 双臂抓取色块放入红箱 |
| `bilibili_ultraarm_dualarm_sort` | B站 BV19F411m7fe（大象 ultraArm，传送带分拣） | 双臂分拣与方块金字塔堆叠 |
| `aloha_unleashed_shirt_fold` | ALOHA Unleashed 项目页 | 叠蓝 T 恤 |
| `aloha_static_pro_pencil_handover` | LeRobot `aloha_static_pro_pencil`（MIT） | 右臂递笔给左臂 |
| `aloha_static_ziploc_slide` | LeRobot `aloha_static_ziploc_slide`（MIT） | 双手拉开自封袋 |
| `aloha_static_towel_spill` | LeRobot `aloha_static_towel`（Apache-2.0） | 撕纸巾擦洒出的液体 |
| `aloha_static_thread_velcro` | LeRobot `aloha_static_thread_velcro`（Apache-2.0） | 穿魔术贴环 |

注：以上 B站视频为学术研究演示视频，仅作研究复现使用，版权归原作者/机构。

## 2. 关键工程发现：开放词汇检测的"框坍缩"与解决

在 B站真实画面上，朴素的 Grounding DINO"每个文本提示取最高分分框"失效：
- Mobile-ALOHA 帧上，`purple_cube` 和 `red_bin` 都命中了同一个红箱框（u=390, v=208.6）→ 两个物体重叠、颜色也取成暗红 → 修订后残差仍高达 20.2px。
- 双 UR 拧瓶盖近景里，`tube`、`cap`、`gripper` 全命中同一块灰色夹爪主体。

**改进方法**（实现于 `r2s2r/open_vocab.py` 的 `perceive_candidates` / `assign_prompts`）：
1. DINO 每个提示保留 top-6 候选框（阈值 0.1），对去重后的候选框逐个用 SAM3 分割并计算掩码平均色。
2. 指派阶段按"提示颜色一致性过滤（如 purple 要求 B>G、R>G 且饱和度足够）+ 两两 IoU<0.45 去重"贪心挑选候选。

效果（`pickplace` 帧）：

| 检测方式 | purple_cube 位置/RGB | 初始残差 px | 修订后残差 px | 质心残差 px |
|---|---|---|---|---|
| 朴素 top-1 | (390, 209)，RGB 暗红（错） | 27.64 | 20.16 | 17.47 → 16.79 |
| 颜色一致性 + IoU 指派 | (344.5, 220.5)，RGB [113, 96, 174]（紫） | **3.14** | **1.81** | 0.84 → **0.25** |

## 3. B站场景端到端复现结果（Mobile-ALOHA 方块入红箱）

流程：开放词汇 → 动态色板 SceneSpec（紫方块半宽约 1.2cm、红箱目标区半径约 3.6cm）→ `revise_real` 修订（5 步迭代）→ 布局扩充 → 延迟协议评测（目标区正弦运动，n=6）。

- **Real2Sim**：图像残差 3.14 → 1.81 px；质心残差 0.84 → 0.25 px。
- **扩充**（N=12，布局抖动 σ=3cm）：有效环境率 70.6%（17 次尝试产 12 个），anchor 关系一致率 0.58。
- **策略与延迟评测**（`real_video_policy.py`，任务"把 purple_cube 放进 red_bin"，目标区运动）：

| 协议 | think 0.05s | 0.3s | 0.9s |
|---|---|---|---|
| offline | SR 1.00 / AT 0.848 | 1.00 / 0.848 | 1.00 / 0.848 |
| rt_0.25 | 0.17 / 0.104 | 0.17 / 0.104 | 0.00 / 0.000 |
| rt_1.0 | 0.17 / 0.104 | 0.00 / 0.000 | 0.00 / 0.000 |

说明：红箱目标半径小（3.1cm 容差）且紫色物体在动态色板下重检测存在少量像素抖动，因此实时协议下即使在 0.05s 延迟也有掉点；离线协议 100% 成功。

## 4. 其他两段的复现情况

- `ultraarm` 传送带红方块：DINO+SAM3 正确检出红色方块（u=81.1, v=172.4, area=1296px）与传送带区域，但画面中目标区即传送带本身，"抓放到容器"的策略任务不适用；传送带动态场景正好对应我们 `rt_1.0` 延迟评测里的运动目标建模。
- `bilibili_ur_dualarm_cap_screw`（拧瓶盖）：近景画面中瓶身被两臂夹爪遮挡，DINO 的 `bottle` 框与 `gripper` 严重重叠，`tube/cap/gripper` 坍缩到同一区域——**该任务不适合用单目 RGB 直接做无标定 3D 重建**，需加视角或结合机械臂本体位姿。
