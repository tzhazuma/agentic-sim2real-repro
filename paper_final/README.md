# Symbolic Skill Contracts and Physical-Execution Falsification Audits for Dual-Arm Manipulation

Paper package for the Real2Sim2Real Studio / dual-PiPER simulation study.

## Contents
- `corl2027/`：CoRL 2027 匿名投稿格式完整 LaTeX 源码、矢量图、`refs.bib` 与编译好的 `main.pdf`（正文含 Limitations 与 Conclusion 共 8 页，References 从第 9 页起）。
- `ieee_ral/`：IEEE RA-L 双栏格式 LaTeX 源码与 `main.pdf`。
- `reviews/`：四家模型（DeepSeek V4.1 Flash、MiniMax M4、Gemini 4 Neon、ChatGPT 6.3 Astra Max）从 R1 到 R5 的原始审稿 Markdown 与 `scores_summary.json`。
- `repro_scripts/` 与 `evidence_summary/`：闭环符号到物理 MuJoCo 执行、IK 可达性审计、可达性重选臂路由、规则消融、精确统计的核心脚本与汇总 JSON。

## Key Findings (v6 final)
- Post-hoc rule gains come solely from restoring a spatial default-arm convention (holder edits = 0, wrong-target repairs = 0 across all five backbones).
- Executing predicted plans in closed-loop MuJoCo IK physics lifts physical SR from 27.0% to 55.67% on Llama (p=6.6e-24), 35.0% to 55.33% on Qwen4B, and 26.33% to 55.33% on Qwen9B, matching or nearly matching the GT-label execution reference (55.67%).
- IK audit flags 28.67% (86/300) of Exam A GT prompts with placement targets beyond GT-arm reach; reach-aware arm routing with relays on the same GT destinations lifts physical SR from 55.67% to 67.33% (paired McNemar p=1.03e-4).
- Final 4-model simulated peer review scores on the final manuscript are all Overall 5/6 (Accept); simulated reviews are internal development feedback, not an official conference decision.

Hardware verification in this work stops at read-only preflight and interlocked dry-run; no physical robot motion was executed.
