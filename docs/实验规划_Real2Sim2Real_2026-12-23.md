# 实验规划：Real2Sim2Real 框架与后续路线（2026-12-23）

依据：《本周研究内容总结.docx》与《本周研究内容总结_图文精简版_2026-12-22.pptx》里的三条未来方向与落地顺序。

## 0. 输入：三条未来方向（手写版原文要点）

- **方向① Skydive 真机**：先校准视角（矫正机位或加侧边相机），再在同一校准画面下对比三种输出粒度——遥控器按钮 / 连续轨迹输出 / 目标位置输出；统一记录：任务成功率、到位误差、安全停住次数、单轮完成时间。
- **方向② 仿真侧自动闭环**：采真机视频 → Agent 写仿真环境 → 找差异自修正（沙盒验证 + 过滤坏环境）→ RoboSimStudio GPU 批量并行 → 布局重采样扩充 + 延迟档位评测 → 回流真机。
- **方向③ 运行时策略**：上层大模型 Plan 建图 + 计算图节点层（GaP 思路）+ 4B VLM 感知选点 + 解析几何工具 + 动作 VLM（参考 SPAR 训练 ΔEEF）+ 快慢双模型异步兜底。
- **落地顺序**：① 真机视角与接口（近期）→ ② 最小仿真闭环 + 延迟评测（同步）→ ③ 分层策略与动作模型（中期）。

## 1. 总目标与阶段

| 阶段 | 目标 | 产出 | 依赖 |
|---|---|---|---|
| **Phase 0（本周，已开始）** | 本机 MuJoCo 最小 Real2Sim2Real 闭环框架，端到端可跑、可复现、后端可替换 | `real2sim2real/` 包 + 结果报告 | 本机 Python 3.14 + mujoco 4.1（已验证） |
| **Phase 1（近期，硬件）** | Skydive 真机视角校准 + 三接口对比 | 校准流程 + 三接口评测脚本 + 数据 | 314 机械臂、相机、Skydive |
| **Phase 2（同步）** | 服务器后端适配（RoboSimStudio / Isaac Sim）+ RUABench 时间协议全量评测 | SimBackend 适配器 + 延迟评测报告 | 148/149 服务器、RoboSimStudio、RUABench 资产（已就绪） |
| **Phase 3（中期）** | 分层运行时策略：计算图 + VLM 节点 + 动作 VLM | 图运行时 + 策略对照实验 | Phase 0/1/2 + 模型训练 |

## 2. 各阶段实验设计

### Phase 0：Real2Sim2Real 自动闭环框架（本机 MuJoCo，已启动）

**任务**：桌面抓放——把红色方块放进绿色目标盘（EE 用 mocap 末端，动作接口 = ΔEEF，与 SPAR 一致；抓取用 weld 约束模拟吸盘；瞄准/放置失败与真实接触物理耦合）。

**数据流**（对应方向②的五步）：

```
真机参照帧（隐藏真值世界渲染：真实相机 + 真实布局 + 噪声/模糊）
   │  ① ingest：颜色分割 → 像素质心 → 标定反投影到桌面平面
   ▼
初始 SceneSpec（标定误差 → 初始重建有偏）
   │  ② SceneWriter：SceneSpec → MuJoCo MJCF（逻辑同 RoMA 写环境）
   ▼
Verifier：结构检查（边界/重叠/可达）+ 图像一致性检查
   │  ③ Diff-Revise（SimEX 式）：渲染 → 检测 → 像素残差 → 诊断 → 修订候选 → 沙盒验证（残差下降才接受）
   ▼
修订后 SceneSpec（相机 5 参数 + 物体 xy 联合拟合）
   │  ④ Expand（RoboExpand 式）：布局重采样 N=16 + 相机/光照随机化 + 质量过滤
   ▼
扩充环境集
   │  ⑤ Latency-aware eval（RUABench 式）：offline / 0.25x / 1.0x 协议 × 思考延迟 {0.05, 0.9, 3.0}s
   ▼
指标：重建残差(px)、3D 布局误差(mm)、修订收敛轮数/接受率、扩充可用率、SR / AT-Score
```

**“真机视频”的占位说明**：本机无 314 机械臂视频，用隐藏真值 MuJoCo 世界渲染 3 帧带噪声/模糊的“真实参照”序列（含名义标定误差）；`ingest` 接口对真实视频/帧目录一视同仁，Phase 1 采到真机视频后直接替换输入即可。

**评测口径**：
- Real2Sim：图像质心残差（px，初始→修订后）、物体 3D 位置误差（mm，相对隐藏真值）、修订接受率
- 扩充：有效环境率（过 Verifier 的比例）
- 策略：成功率 SR、AT-Score、平均完成时间；延迟档位曲线（离线冻结 vs 实时）

### Phase 1：Skydive 真机（依赖硬件，先备协议）

1. **1A 视角改造与校准**
   - 方案 A：矫正现有相机位置/角度；方案 B：加侧边或靠后相机提供横向参照。
   - 校准流程：已知尺寸标定板（或 ArUco 标记）→ 内参 + 外参 + 工作平面单应矩阵；产出 `calibration.json`（与 Phase 0 的 calibration 格式一致）。
   - 验收：工作平面重投影误差 < 5 mm；目标点、距离、到位可判。
2. **1B 三接口对比**（画面校准后，314 机械臂）：
   - A 按钮基线（Skydive 离散按钮）/ B 连续轨迹（SuperServo 式：LLM 给航点 + 500Hz CTC+NDO 跟踪）/ C 目标位置（上层判断、底层规划到位）。
   - 统一口径：任务成功率、到位误差(mm)、安全停住次数、单轮完成时间；每接口每任务 n≥20。
3. **1C 数据采集协议**（同时服务 Phase 0/2）：每任务 3–5 条演示视频 + 标定 JSON + 初始位姿记录 → 直接喂给框架 `ingest`。

### Phase 2：服务器后端 + 延迟评测

- 实现 `SimBackend` 适配器：`MujocoBackend`（已在本机）、`RoboSimStudioBackend`（Newton/warp，149）、`IsaacBackend`（RUABench，149）。
- RUABench 65 任务全量评测 + 4 档时间协议；把 Phase 0 的 `PolicyGraph` 接入 `PolicySpec`。
- 用已测吞吐做选择判据：渲染 168–405×、256 世界 89,399 世界步/秒、单场景物理 CPU 更快 → 大批量并行用 GPU 多世界，单episode调试用 CPU。

### Phase 3：分层运行时策略

- 计算图运行时（typed graph）：节点 `perceive / ground / locate / plan / act / verify`，失败归因到节点（Phase 0 的 `policy.py` 已是这个骨架）。
- 模型分工：上层大模型 Planner（输出 JSON 图）→ 4B VLM grounding → 解析几何工具 → 动作 VLM（ΔEEF，参考 SPAR CPT→SFT→RL）+ NDO/FP4。
- 快慢双模型异步 + <5ms 预门控兜底（已复现 20%→90%）。

## 3. 里程碑（建议排期）

| 周 | 内容 | 验收 |
|---|---|---|
| W1（12-23 起） | Phase 0 本机框架跑通 + 报告 | 端到端一次跑完：残差收敛、扩充集、延迟曲线 |
| W2 | Phase 0 后端扩展到服务器 MuJoCo/RoboSimStudio；准备 314 校准工具与采集协议 | 同一 pipeline 换后端不改上层代码 |
| W3–4 | Phase 1 视角校准 + 三接口对比；Phase 2 RUABench 65 任务全量 + 时间协议 | 三接口对比表；65 任务评测报告 |
| W5–8 | Phase 3 计算图运行时 + 动作 VLM 训练（SPAR 式） | 自有任务分层策略基线 + 对照 |

## 4. 指标定义（统一口径）

- **Real2Sim 重建**：图像质心残差（px）；3D 位置误差（mm）；修订轮数、沙盒接受率
- **扩充**：有效环境率；relation anchor 一致率
- **策略**：SR；到位误差；安全停住次数；单轮完成时间；AT-Score = 成功 × max(0, 1 − t / T_budget)
- **延迟**：思考延迟 P50/P90；offline vs 实时 SR 落差；决策延迟

## 5. 资源与风险

- 本机：Python 3.14 + mujoco 4.1.0 + numpy/PIL/matplotlib/scipy（已验证；无 ffmpeg → 帧用 PNG 序列 + GIF）
- 服务器：148/149（RTX 5090）；RoboSimStudio、Isaac Sim 5.1 + RUABench 资产 10.9GB 已就绪
- 真机：314 机械臂、Skydive（账号已购）、相机（待校准）
- 风险：① SSH/VPN 不稳定（本轮 149 超时）→ 本地优先、结果落地后同步服务器；② 真机相机未校准 → 先用合成"真值参照"验证框架，Phase 1 换真视频；③ CUDA 12.8 约束 → 沿用已验证的 cu12 wheel/软链方案。

---

# 附录 v2：组会新增方向（2026-12-23 晚）

## A. 总蓝图：R2S2R 自进化闭环（RSI 式）

```
[用户扫描家里环境] → 视频
      │  ① agentic 前端：视频 → 关键帧 → VLM 读图/文字描述 → 场景规格(SceneSpec + 文字)
      ▼
[场景仓库] ── 数据增强（布局重采样 / 相机 / 光照 / 物体替换）
      │  ② 写环境（RoMA 式）+ 校验（Verifier）→ 失败归因（大云端模型分析失败点）
      ▼
[训练数据 / 任务集] ── ③ 模型后训练（SFT+RL；蒸馏云端大模型轨迹；动作输出：语言规划+规则引擎 / 动作VLM / WAM）
      ▼
[评测（带延迟协议 + 难度阶梯）] ── ④ 失败分析 → 针对性加难（改场景/加任务/提速度）
      │  ⑤ 真机反馈 → 修正场景与模型
      └──→ 回到 ①/②（场景自进化）、③（模型自增强）、④（评测自进化）
```

**场景**：家庭安全场景（桌面/厨房/客厅的整理、收纳、避障），从安全小任务起步。
**三个自进化对象**：场景（难例生成与扩充）、模型（蒸馏+RL+后训练）、评测任务（难度阶梯+延迟档位）。

## B. 分模块实验规划

### B1. R2S2R 全链路 agentic 前端（视频 → 文字 → 场景）
- 输入：用户扫描家里的视频（手机/机械臂相机）；抽关键帧 → 均匀采样 + 变化检测去重。
- Agentic 读取：VLM（4B 级本地 / 云端大模型）输出结构化场景描述：
  `{objects:[{name,shape,color,size,pose}], relations:[...], task_candidates:[...], safety_notes:[...]}`
- 文字 → SceneSpec → 现有 `scene_writer`（MuJoCo MJCF）→ Verifier → Diff-Revise（Phase 0 已实现）。
- 产出：`scene_description.txt` + `scene_spec.json` + 可渲染环境。
- 评测：文字-图像一致性（VLM 复核）、重建像素残差（Phase 0 已有）。

### B2. 场景自进化（失败驱动 + 大模型分析）
- 每轮评测收集失败 episode：失败阶段（grasp/miss/timeout）、位姿误差、延迟失效。
- **失败归因**：规则统计 + 云端大模型读日志/帧 → 输出"失败原因 + 建议加难参数"。
- **针对性加难**：对高失败区域做布局重采样（难例优先）、提高目标运动速度/幅度、增加干扰物；难度向量 `d = (amp, 1/period, jitter, #distractors)`。
- 评测难度阶梯：固定策略在 d 递增下的 SR/AT 曲线 → 检查评测是否"始终有区分度"。
- 接入样例场景：RoboTwin / LIBERO-Plus / DOMINO 作为外部难度源，格式统一到 SceneSpec/Backend。

### B3. 模型自增强（分层 harness：VLA / VLM / WAM）
- **分层结构**：上层 Planner（大模型，输出 JSON 计划/图）→ 中层 VLM grounding（4B）→ 解析几何工具 → 底层动作策略（动作 VLM 或 WAM）。
- **蒸馏**：云端大模型（教师）产生规划/轨迹/纠错数据 → 蒸馏到本地小模型（SFT 初始，RL 强化）。
- **RL**：在仿真里用任务 reward + 延迟惩罚做在线 RL（路线参照 SPAR 的 CPT→SFT→RL）。
- **WAM 结合**：世界动作模型给出未来帧预测/动作先验，可作底层动作模块或中层"预判"校验（检索：WAM/Fast-WAM/RAP-WAM 等）。
- 评测：同 B2 的难度阶梯 + 延迟协议，验证"自增强是否抬高 SR/AT 曲线"。

### B4. VLM 语言表示 + 规则引擎 / 流式解码（替代 action 头）
- 假设：微调 VLM 输出固定语言表示（如 `MOVE(x,y) / GRASP() / PLACE(z)` 或 JSON 状态机），由**规则引擎 / 确定性解码器**翻译成控制序列；VLM 不做连续动作回归。
- 训练：SFT（离线轨迹转语言标注）+ RL（结果奖励，PPO/GRPO 风格）。
- **流式快速解码**：自回归每出一个 token 就触发增量执行（action chunk 渐进释放），减少等待；
  - 相关文献：[FAST 动作 tokenizer](https://arxiv.org/abs/2501.09747)、[NAT VLA（causal action tokenization + streaming decoding）](https://wiki.seeedstudio.com/robotics/paper_reading_nat_vla/)、[FlashVLA（streaming action decoding）](https://arxiv.org/html/2608.27384v1)、TTF-VLA、TokenPB。
  - tokenizer 侧：BPE/FAST 类动作离散化压缩 token 数；语言动作词表（如 LAPA 的 latent action tokens）。
- 原型（Phase 0 扩展）：在 `policy.py` 的图节点里把 `plan` 输出改成"文本计划 → 规则引擎 → 控制序列"，并测"逐步流式解码 vs 整段等待"的端到端延迟。

### B5. 新评测环境
- 外部：RoboTwin（双臂操作）、LIBERO-Plus（泛化维度）、DOMINO（动态干扰/多任务）——统一接入 SimBackend 适配层，作为对照环境。
- 自有：家庭安全场景（桌面收纳/厨房避障/物品归位），含延迟协议（offline/0.25x/1.0x）+ 难度阶梯 + 安全指标（误碰/超力）。
- 指标：SR、AT-Score、到位误差、安全停住次数、单轮时间、难度斜率（SR 随 d 下降的斜率）。

### B6. LAM 调研结论
- 最相关：**LAPA（Latent Action Pretraining from Videos, ICLR 2025, arXiv:2410.11758）** 的 **Latent Action Model（LAM）**：
  VQ-VAE 在相邻帧间学离散潜在动作 token（类似"动作 BPE"），VLM 以当前图 + 语言为条件预测潜在动作，再少量真机数据微调动作头。
- 如何加入我们：
  1. **视频输入 embedding 部分**：LAM/VQ-VAE 编码器把家里视频转成潜在动作 token 序列 → 作为"视频→动作先验"的表示，喂给 Planner/动作 VLM 或作为 RL 的辅助预训练任务。
  2. **分层模型**：LAM 适合放在"底层动作"或"中层时序抽象"（无动作标签时可从人类视频预训练）。
  3. 现成工作：LAPA（开源 `LatentActionPretraining/LAPA`）、Genie（潜在动作）、LAPA-World Model（2509.18428）。
- 另一含义：Large Action Model（网页/App 操作 agent，如 LAM Simulator）与机器人操作关系较远，暂不采用。
