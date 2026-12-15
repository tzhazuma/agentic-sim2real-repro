# 小红书参考笔记原文整理（2026-12-15 抓取）

## 1. 牛码｜RoMA（baseline）
- 链接：https://www.xiaohongshu.com/discovery/item/6b1ea5a9000000002901117e
- 标题：🦾 RoMA：让大模型既造练兵场，又亲自当机器人策略
- 论文：RoMA: VLM as Universal Robot Policy via Environment Scaling（arXiv:2611.41797）
- 要点：
  - 让 VLM 当编程 agent 造 5000 个自带「标准答案」的仿真任务，再当策略；零样本迁移到没见过的机器人和真机。
  - 任务程序包含建场景、指令、成功判定函数、反例；执行后修订，三关验证（起点失败、目标成功、所有反例失败）。
  - 策略用像素定位 + 相机几何把 2D 像素换算成 3D 坐标，输出厘米/度级原子动作；俯视复核 + 腕部精修；轨迹冷启动 + RL。
  - 结果：环境从 100 扩到 5000，LIBERO-Pro 成功率 11.07%→56.07%；未见过的 RoboLab-120 39.3%，超过 π0.5 的 28%；真机 30 次成功 23 次（76.7%）；每轮推理 4.75 秒，比对照快近 9 倍。
  - 局限：只适合慢速精细操作；验证函数非形式化完备证明。

## 2. Panda师兄的AI笔记｜agent Robotics，机器人的第三条路
- 链接：https://www.xiaohongshu.com/discovery/item/6b09a8d70000000009021df4
- 要点：
  - 第一步 Real2Sim：演示视频 + 任务描述 + 目标机器人/传感器规格 + 环境几何，Agent 用 RoboSimStudio 在 Newton 物理引擎里搭参数化仿真环境，对比真实视频反复修正（Agentic Inverse Physics，AUTOLab）。
  - 第二步代码生成：Graph-as-Policy（GaP）拿到仿真环境和任务变化范围，生成机器人计算图，递归自我改进（成功率、节拍、覆盖初始状态）。
  - 第三步 Sim2Real：计算图导出 ROS2 代码，真机测试；失败视频回流前两阶段。
- 关联论文：RoboSimStudio（arXiv:2610.18835）、GaP（arXiv:2607.05369）、AUTOLab。

## 3. Guanya｜MPC到Agentic Sim2Real: Sim2Real四次演进
- 链接：https://www.xiaohongshu.com/discovery/item/6b0fcfb40000000020034734
- 要点：
  - Sim2Real 演进：MPC → Sim2Real RL → Real2Sim2Real → Agentic Sim2Real。
  - Sim2Real RL 在训练阶段用大量计算求解最优控制，再 amortize 到神经网络。
  - Agentic Sim2Real 也发生两次 amortize：LLM 预训练已有机器人相关智能与工具能力；Agent 设计控制策略的搜索计算可进一步 amortize 到神经网络策略。
  - 需重新思考 System 1（快系统）训练：自底向上 BC/VLA → 自顶向下学习范式。
  - 传统控制回归：MPC 局限在 cost、terminal value、dynamics model、constraints、initial solution 设计，这些是 Agent 擅长的。
  - Sim 有上限，但模型越强 sim2real gap 越不重要（只要 intuitive physics 正确）；sim 也是 code，有正确 real-world feedback 就能解决。
- 关联论文：SimEX（arXiv:2609.38982）、Cléo（arXiv:2612.07934）。

## 4. 上大学｜伯克利为具身造数据再续新作！大Agent
- 链接：https://www.xiaohongshu.com/discovery/item/6b0aec680000000022039bce
- 论文：Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation（arXiv:2611.31098，UC Berkeley × NVIDIA）
- 要点：
  - Agentic Real2Sim2Real 框架，Agent 在闭环里掌控 Real → Worlds → Real 全流程。
  - 从真实到世界：输入 RGB 视频，Agent 调度视觉/3D/物理工具，主动检查视觉与物理差异并重新生成资产，直到几何与动力学对齐；再扩展成多样、可物理执行的「数字表亲」（换房间、布局、物体、物理参数）。
  - 从世界回到真实：根据仿真 rollout 反馈在 RL/IL/交互式纠正/MPC/code-as-policy 间自主选择并改进策略，再迁移真机。
  - 跨任务自我改进：技能库沉淀验证过的建世界 + 策略开发流程；技能库越大，新世界搭建越快，行为可组合成长时序任务。

## 5. macarich｜RoboExpand: 从一条真机演示，扩展N条数据
- 链接：https://www.xiaohongshu.com/discovery/item/6b0d81e2000000002b026191
- 项目页：https://roboexpand.github.io/ ；论文：https://arxiv.org/pdf/2611.36418
- 要点：
  - 1 条真机示范 → 场景、动作、多视角画面一起扩展。
  - 重建 Agent：标定相机、重建物体几何/材质/布局，在仿真重放动作；比较夹爪接触后的物体运动差异，迭代改场景。
  - 泛化 Agent：拆分抓取/搬运/放下，采样新摆放；有效动作段复用，受影响段用 cuRobo 重规划。9 任务、768 种摆放，规划成功 720（93.8%）。
  - 多视角视频 Transfer：仿真深度保留动作/场景结构，参考图 + 文字描述控制外观，头部与双腕相机同步生成，帧与动作/状态对齐。
  - 结果（微调 π0.5，3 平台 4 任务，每任务 80 条）：原始仿真渲染 40.0%，RoboExpand 生成数据 72.5%，真实示范 75.0%；视觉扰动泛化：默认真机示范 39.0%，覆盖条件的合成数据 68.0%。

## 6. momo｜SPAR：原生RUA走完CPT-SFT-RL全流程
- 链接：https://www.xiaohongshu.com/discovery/item/6b1be25d000000000f02bfc6
- 项目/代码：https://github.com/manyuan97/spar
- 论文：SPAR: Scaling Native Robot Control in Foundation Models（美团 Robotics）
- 要点：
  - 沿用 PEAR 范式，VLM 直出 ΔEEF 的 RUA 从 CPT → Co-SFT → RL → 实时部署完整走通。
  - VLM 结构不改，复用 LLM Infra 和 Scaling 路线；传统 VLA 训动作降智，SPAR CPT+SFT+RL 后 VLM 基准不降反增（LIBERO-Pro 近 80%）。
  - 真机多任务联合模型，几条 Demo 一遍过；9B 单卡 5090D 加速到 ~100–200ms。
  - 核心洞察：PT 把物理和 3D 信息内化进权重，0 CoT 就能精准控制；VLM 任务反哺控制 OOD；双臂 RL 零样本提升单臂；CPT 和多任务 Co-SFT 都 Scaling。
  - 代码、仿真回放 SFT 数据、CPT/SFT/RL 权重全开源。

## 7. 丨J丨｜Sharpa✖️NTU:灵巧手Agentic新范式
- 链接：https://www.xiaohongshu.com/discovery/item/6b1aa299000000002a011a18
- 项目页：https://jingliangli.com/DaP/ ；论文：https://arxiv.org/pdf/2612.14378
- 要点：
  - Dataset as Policy（DaP）：Coding agent 很难从零写出灵巧手 contact-rich 精细手指动作；VLA 受限于昂贵遥操数据与泛化。
  - 从 SharpaDex 300 小时真机遥操数据中按接触变化切成 contact snippet（211,647 个），构建图；Agent 筛选、调整、组合片段，利用视觉/触觉适配新任务/新物体；简单或未覆盖动作由 coding agent 补齐。
  - 初步实验：zero-shot 拧开各种新瓶子瓶盖、完成全新 8 阶段长程任务；80% 成功率（50 次真机试验）vs 无片段 coding agent 18%、微调 VLA 0%；8 阶段任务 8/10。
  - Data engine：验证成功的真机数据回流扩充数据集与片段库，形成闭环，可用于训练 VLA/IL policy。

## 8. 于超 THU｜skydive在实时具身benchmark表现如何？
- 链接：https://www.xiaohongshu.com/discovery/item/6b212a42000000000f02bc48
- 发布时间/地点：2026-12-15 上海（编辑于 2026-12-15 20:00，截图抓取于 2026-12-16）
- 背景：OpenAI 于 2026-12-15 发布 Skydive（ChatGPT macOS 桌面端的实时 computer-use 界面，GPT-6.1 Terra 驱动，连续看屏幕视频 + 语音/键鼠操作；OSWorld 2.1 速度约 2 分钟/任务 vs 旧版 11 分钟）。
- 笔记核心内容：
  - 作者团队用 Skydive 在机器人仿真上做了内部测评（2 小时出视频+结果）。
  - **二指夹爪**：把控制抽象成“点画面取点 + 敲坐标 + 开合夹爪”，Skydive 纯键鼠能打通感知、规划和闭环纠错，展现很强的通用智能；抓偏后会自己张开夹爪、抬高换腕部视角重新对准并完成任务（Offline 仿真暂停等思考）。
  - **复杂本体（灵巧手）**：高维自由度、多指协同和连续精细接触很难靠离散键鼠操控凑出来，通用 CUA 明显吃力。
  - **Offline → Real-Time 边界**：Offline（仿真暂停等你思考）下 Skydive 很聪明；Real-Time（真实时间不暂停）下，同一个模型思考 + 操作键鼠的几秒延迟致命——“脑子算明白了，回车刚敲下去，物体早就走了”。
  - 评论补充：real-time track 最好的还是 π 类策略；bench 执行时仿真也不静止；作者正在搭真机灵巧手基建；**RUABench 将在约 3 天后（2026-12-19）发布**，可提交测评。
- 关键词：Skydive、RUABench、computer-use agent (CUA)、实时具身 benchmark、Offline vs Real-Time、二指夹爪 vs 灵巧手、键鼠操控抽象。
