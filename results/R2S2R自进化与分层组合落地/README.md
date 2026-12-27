# R2S2R 自进化与分层组合落地

- `R2S2R自进化与分层组合落地综合报告.md` / `.pptx`：总报告与汇报 PPT（17 页）。
- `E3免实验室相对视觉伺服/`：眼在手上相对视觉伺服（全局偏差 0–5cm、比例 1.0–1.15 下 G2 275/275）。
- `E1低方差自进化5种子/`：固定 π0 + reset-DAgger + EMA 5 种子 U/E 对照，含 r3 权重与 best 权重。
- `E2双臂全栈分层组合/`：VLM LoRA → 紧凑 DSL → 规则引擎 → 腕部视觉伺服闭环（400 episodes）。
- `异构混合栈与视觉迁移/`：多规划器对比（Llama LoRA / qwen3-vl-4b / 基座）、神经策略+闭环 IK 混合执行栈、严格纯视觉矩阵、观测噪声微调权重与脚本。

复现时 Python 3.14 安装 `mujoco numpy scipy Pillow matplotlib python-pptx`；远端训练与推理脚本在 148/149 的 Linux 环境运行。
