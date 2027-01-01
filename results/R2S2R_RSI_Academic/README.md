# R2S2R 仿真内递归自进化（RSI）与抗延迟/卸载专项实验归档

本目录归档了 R2S2R 项目在不上真机条件下按 RSI（递归自我改进）闭环完成的新增实验代码、原始 JSON 结果、图表、最新版学术报告 Word 与汇报 PPT。
所有模型训练与评测均在服务器（5090desktop 与 148）完成，大模型权重未下载到 Windows 本机。真机仅做只读勘察，未执行任何运动或控制指令。

## 内容结构
- `report/`：完整版学术报告 Word（第 5.6 节 RQ5（5.6.1–5.6.8 及课程顺序、DiGPro、模型汤等补充消融小节）与 50 篇参考文献）以及新增第 5.7 节 RQ6（多引擎推理加速与 R2S2R Studio 工程化工作台）和 53 篇参考文献的最新版配套报告与 PPT。
- `results_json/`：SFT0 基线、R1 三臂、R2-SP 抗遗忘三臂、R3 顺序迭代、Harness 自进化与交叉迁移、多基座小模型对比、LLM 教师蒸馏、Qwen4/Qwen3.8-27B/Mistral5 Nano/Muse-30B 卸载基准、DiGPro 梯度投影消融、Model Soup 权重融合消融与跨家族契约零重搜迁移、Gemma-4-12B 学习率诊断、128 种子抗延迟与摩擦 StressBench 原始结果。
- `code/`：全部训练、推理、约束解码、Harness 规则契约、异步抗延迟仿真与报告生成脚本。
- `figures/`：本轮生成的高分辨率图表 PNG。
- `lit_refs.json`：全部已核验参考文献元数据（新增文献追加在旧编号之后，保持旧编号不变）。

## 复现环境要点
- Llama 主线：5090desktop `/home/fourdvlab/projects/FastWAM/.venv/bin/python`（torch 2.7.1+cu128, transformers 4.49.0, peft 0.14.0），`PYTHONPATH` 指向工作目录与 `tzh_f2a/pylibs`；训练与评测均从干净 SFT0 adapter 起训并落盘干净重载。
- Qwen3.5 / Gemma4 基座：使用 transformers 5.x 环境与 `rsi_common_v5.py`；由于 Qwen/Gemma tokenizer 仅将 0–9 编为单整数 token，`make_maps_general` 自动构造 1,025 个互不重叠的原生单 token 双射（25 结构 + 1,000 坐标）并落盘 `maps.json`。多模态包装权重通过 `load_text_lm_v5` 以 safetensors mmap 仅加载语言塔。
- Harness 自进化：在 148 上用 bitsandbytes 4-bit NF4 加载冻结 Llama-8B + SFT0 adapter 执行单分量台账搜索与三态准入闸；交叉矩阵使用 `run_cross_wxh.py`。
- 抗延迟与 StressBench：纯 CPU MuJoCo（`CUDA_VISIBLE_DEVICES=''`，`LocalPiperEnv` GT 观测，无 OpenGL 渲染），`F_gate=19.0N` 力安全壳；复现命令见各脚本 `--help`。
