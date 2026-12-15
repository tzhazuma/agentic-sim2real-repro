# RoMA-27B 官方权重量化加载与最小 smoke 复现报告

日期：2026-12-15

## 结论（真实结果）

- 官方仓库与 **56GB 权重已完整就绪**；在 148 GPU3（RTX 5090 32GB，driver 12.8）上用 bitsandbytes 成功加载：
  - **4-bit**：加载 17.0s，显存 allocated 17.92GB / reserved 18.12GB，OpenAI 兼容 server 正常监听 18000；
  - **8-bit**：加载 71.4s，allocated 29.95GB / reserved 31.21GB。
- **但量化后的生成输出退化（degenerate repetition）**：官方 client HTTP 200 返回 1200 tokens（1836 prompt tokens、2 张图、164.1s、7.31 tok/s），文本是乱码/重复标记，不是合法动作 JSON；8-bit 同样退化；手工简单 prompt “What is 2+2?” 也输出类似 `1Answer4+EM4+em4...` 的重复串。
- 因此：**权重/量化加载/serving 链路跑通，功能级 smoke test 未通过**；本次没有伪造动作或成功率，未进入 LIBERO-Pro 评测。

## 已完成步骤

1. 克隆 `https://github.com/vlm-as-policy/RoMA` 到 `/dev/shm/tangzh_roma/repo`。
2. 下载 `h-siyuan/RoMA-27B` 全部 20 个 safetensors 分片（约 56GB）到 `/dev/shm/tangzh_roma/models/RoMA-27B`，核对 20/20 分片与 index；清理 5GB+ aria2 临时日志。
3. 编写/运行 `/dev/shm/tangzh_roma/work/roma_tf_server.py`（transformers + bitsandbytes OpenAI 兼容 server，max 支持端口 18000）。
4. 启动 4-bit 服务并用官方 `python -m roma.deploy.client` 发送官方样例（system/observation/front+image/wrist image）：
   - server log：`[roma] loaded in 17.0s`、`mem allocated=17.92GB reserved=18.12GB`、`gen prompt_tokens=1836 images=2 new_tokens=1200 time=164.1s speed=7.31 tok/s`、HTTP 200；
   - 输出文件 `/dev/shm/tangzh_roma/work/smoke_reply.txt`：内容为重复/乱码，不是合法动作 JSON。
5. 诊断：
   - 8-bit 加载成功（71.4s，29.95GB），输出同样退化；
   - 手工 prompt “What is 2+2? Answer in one word.” 输出 `1Answer4+EM4+em4...`，说明不是官方 system prompt 特有问题，而是该量化/transformers 组合与 Qwen3.8-27B 的兼容性问题（或量化实现导致数值异常）；
   - 相关日志：`diag_8bit.log`、`diag_manual.log`、`diag_cache.log`、`diag_cpu.log`、`diag_gen.py`、`diag_prompt.py`、`diag_manual.py`、`diag_cache.py`。

## 阻塞与下一步建议

- 官方推理栈使用 `vLLM>=0.27.1`（2×H100 TP=2，或单 80GB GPU TP=1）；当前 5090 32GB 无法容纳 BF16 27B，bitsandbytes 4-bit/8-bit 在 transformers 5.9 下出现输出退化。
- 可继续尝试：
  1. 用官方推荐 **vLLM** 对 RoMA-27B 做 BF16 张量并行（需要 2 张空闲 ≥32GB 卡或跨机聚合；需等资源）或 vLLM 的 AWQ/GPTQ/FP8 量化路径；
  2. 修复 transformers/bitsandbytes 量化兼容性（升级/降级 transformers、换 `attn_implementation`、或使用较新 bitsandbytes）；
  3. 若上述都不可行，记录为“量化加载/服务链路已跑通、生成未通过”，不再消耗大量时间。
- 评测协议已读：官方 `examples/eval/libero_pro/README.md`，含 60-task smoke 入口与 6-cell/3,000-episode 全量协议；待生成链路正常后再执行。

## 产物位置

- 服务器：`/dev/shm/tangzh_roma/{repo,models/RoMA-27B,work/}`
- Windows：`C:\Users\tzh03\Downloads\复现结果\RoMA_27B\`
- 代码/日志：`roma_tf_server.py`、`diag_*.py`、`report.md`、`slides_summary.json`
