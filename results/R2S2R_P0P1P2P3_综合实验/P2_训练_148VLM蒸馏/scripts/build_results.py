# -*- coding: utf-8 -*-
"""Assemble the final p2_vlm_lora_results.json from the raw artifacts
(148 GPU3 training/eval summary + local MuJoCo 30-prompt execution results)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsl_parser as P  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *p: os.path.join(ROOT, *p)
L = lambda path: [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    raw_summary = json.load(open(J("logs", "train_eval_summary.json"), encoding="utf-8"))
    base_metrics = json.load(open(J("eval_raw", "base_metrics.json"), encoding="utf-8"))
    lora_metrics = json.load(open(J("eval_raw", "lora_metrics.json"), encoding="utf-8"))
    base_outputs = L(J("eval_raw", "base_val_outputs.jsonl"))
    lora_outputs = L(J("eval_raw", "lora_val_outputs.jsonl"))
    train_rows = L(J("data", "train_dsl.jsonl"))
    val_rows = L(J("data", "val_dsl.jsonl"))
    mj = json.load(open(J("eval_raw", "mujoco_val30_results.json"), encoding="utf-8"))
    adapter_dir = J("lora_adapter")
    adapter_files = {fn: os.path.getsize(os.path.join(adapter_dir, fn))
                     for fn in os.listdir(adapter_dir)}

    def cat_counts(rows):
        d = {}
        for r in rows:
            d[r["category"]] = d.get(r["category"], 0) + 1
        return d

    # supplementary: lenient parse (valid DSL block extractable anywhere in output)
    for name, outs in (("base", base_outputs), ("lora", lora_outputs)):
        for r in outs:
            r["lenient_ok"] = P.lenient_extract(r["raw"]) is not None

    def metric_block(metrics, outs):
        n = len(outs)
        syn = sum(r["syntax_ok"] for r in outs)
        sem = sum(r["semantic_ok"] for r in outs)
        ex = sum(r["exact_ok"] for r in outs)
        lenient = sum(r["lenient_ok"] for r in outs)
        return {
            "n": n,
            "syntax_legal_rate": round(syn / n, 4),
            "semantic_accuracy": round(sem / n, 4),
            "exact_match_rate": round(ex / n, 4),
            "semantic_accuracy_given_syntax_ok": round(sem / syn, 4) if syn else None,
            "lenient_dsl_extract_rate": round(lenient / n, 4),
            "avg_gen_tokens": metrics["avg_gen_tokens"],
            "avg_decode_time_s_per_sample": metrics["avg_decode_time_s"],
            "total_decode_time_s": metrics["total_gen_time_s"],
            "avg_batch_decode_time_s_bs16": metrics["avg_batch_decode_time_s"],
            "peak_eval_mem_gb": metrics["peak_eval_mem_gb"],
            "by_category": metrics["by_category"],
        }

    base_m = metric_block(base_metrics, base_outputs)
    lora_m = metric_block(lora_metrics, lora_outputs)
    delta = {
        "syntax_legal_rate": round(lora_m["syntax_legal_rate"] - base_m["syntax_legal_rate"], 4),
        "semantic_accuracy": round(lora_m["semantic_accuracy"] - base_m["semantic_accuracy"], 4),
        "exact_match_rate": round(lora_m["exact_match_rate"] - base_m["exact_match_rate"], 4),
        "avg_gen_tokens": round(lora_m["avg_gen_tokens"] - base_m["avg_gen_tokens"], 2),
        "avg_decode_time_s_per_sample": round(
            lora_m["avg_decode_time_s_per_sample"] - base_m["avg_decode_time_s_per_sample"], 4),
    }

    # 30-prompt examples with base & lora raw + MuJoCo verdicts
    base_res = {r["id"]: r for r in mj["base"]["results"]}
    lora_res = {r["id"]: r for r in mj["lora"]["results"]}
    oracle_res = {r["id"]: r for r in mj["oracle"]["results"]}
    val30_items = json.load(open(J("eval_raw", "val30_spec.json"), encoding="utf-8"))
    mj_cases = []
    for it in val30_items:
        b, l, o = base_res[it["id"]], lora_res[it["id"]], oracle_res[it["id"]]
        mj_cases.append({
            "id": it["id"], "category": it["category"], "instruction": it["instruction"],
            "scene_objects_cm": it["objects"], "teacher_dsl": it["teacher_dsl"],
            "base_raw": it["base_raw"], "lora_raw": it["lora_raw"],
            "oracle_end2end_ok": o["end2end_ok"],
            "base": {k: b.get(k) for k in ("parsed_ok", "semantic_ok", "exec_ok", "end2end_ok", "parse_error", "exec_error")},
            "lora": {k: l.get(k) for k in ("parsed_ok", "semantic_ok", "exec_ok", "end2end_ok", "parse_error", "exec_error")},
            "base_goal_checks": b.get("checks"),
            "lora_goal_checks": l.get("checks"),
        })

    # failure breakdown of base model on the 200 held-out prompts
    base_fail_reason = {}
    for r in base_outputs:
        if not r["syntax_ok"]:
            key = "syntax_invalid"
        elif not r["semantic_ok"]:
            key = "valid_syntax_wrong_plan"
        else:
            key = "correct"
        base_fail_reason[key] = base_fail_reason.get(key, 0) + 1

    out = {
        "experiment": "P2 VLM/VLM 规划蒸馏 LoRA SFT（场景描述+自然语言指令 -> 紧凑规划 DSL）",
        "date_local": "2026-12-26",
        "server": {
            "host": "10.19.138.148", "user": "tangzh",
            "gpu_verified": raw_summary["gpu_name"],
            "gpu_total_mem_gb": raw_summary["gpu_total_mem_gb"],
            "cuda_visible_devices": raw_summary["cuda_visible_devices"],
            "torch": raw_summary["torch_version"],
            "transformers": raw_summary["transformers_version"],
            "peft": raw_summary["peft_version"],
            "python": "/home/tangzh/venv314/bin/python",
            "remote_work_dir": "/tmp/r2s2r_vlm_lora_148 (final footprint ~82 MB)",
            "offline_flags": "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; local_files_only=True; no writes to ~/.cache",
        },
        "base_model": {
            "name": "Llama-3.1-8B-Instruct (LlamaForCausalLM, bf16)",
            "path_on_148": raw_summary["model_path"],
            "params_b": raw_summary["base_params_b"],
            "why_this_model": (
                "需求中列出的 Qwen2.5-7B-Instruct / SmolLM3-3B 在 148 的 HF 缓存里只有 refs（权重未实际缓存，12 KB 占位）；"
                "实际完整可用的本地模型为 Qwen3.5-4B（HF cache，8.8 GB）、Qwen3.5-0.8B、Llama-3.1-8B-Instruct（15 GB）。"
                "实测 Qwen3.5 系列因缺少 fla/causal-conv1d 走 torch 降级路径，训练每优化步 ~8.4-9.7 s（4B 峰值 18.5 GB）；"
                "Llama-3.1-8B-Instruct 为纯标准注意力，训练每微批 0.74 s、每优化步 ~3.2 s（峰值 22.1 GB），3 epoch 15 分钟可完成，因此最终选用它。"
            ),
        },
        "dataset": {
            "n_train": len(train_rows), "n_val": len(val_rows),
            "train_categories": cat_counts(train_rows), "val_categories": cat_counts(val_rows),
            "data_files": ["data/train_dsl.jsonl (1.46 MB)", "data/val_dsl.jsonl (0.19 MB)"],
            "system_prompt_chars": len(P.SYSTEM_PROMPT),
            "token_len_train": {"mean": 578, "max": 650, "prefix_mean": 546, "label_mean": 32},
            "design": (
                "1500 训练 / 200 留出验证；5 类任务：inside_single（放进容器）、relative_single（OFFSET_FROM 相对白篮左/右壁或自身前/后）、"
                "area_single（left_area/right_area）、two_step（先…再…两步有序，双臂或同臂不同目标）、handoff（L 取蓝盒→交接 R→ABS 放置到右侧桌面）。"
                "指令模板训练/验证完全不相交（中文/英文/中英混写多同义说法，物名/容器名多同义词），坐标为随机采样；"
                "验证集指令与训练集零重叠。所有标签由规则引擎生成并与 prompt 中坐标严格一致。"
            ),
            "dsl_grammar": (
                "PICK(<arm>,<object>,<grasp>); PLACE_IN(<arm>,<container>); "
                "PLACE_AT(<arm>,<object>,OFFSET_FROM(<ref>,<dx>,<dy>) | ABS(<x>,<y>) | AREA(left_area|right_area)); "
                "HANDOFF_TO_R(L,R). 坐标系：桌面中心为原点，+x 向右，+y 向后，单位 cm。"
            ),
        },
        "lora": {
            "r": raw_summary["lora"]["r"], "alpha": raw_summary["lora"]["alpha"],
            "dropout": raw_summary["lora"]["dropout"],
            "target_modules": raw_summary["lora"]["target_modules"],
            "trainable_params": raw_summary["lora"]["trainable_params"],
            "trainable_params_m": raw_summary["lora"]["trainable_params_m"],
            "trainable_ratio": round(raw_summary["lora"]["trainable_params"] / (8.03e9), 6),
            "adapter_dir_local": "lora_adapter/",
            "adapter_files_bytes": adapter_files,
            "adapter_format_note": (
                "peft 默认以 fp32 保存（167.8 MB）；交付前在 148 上把权重转成 bf16（83.9 MB，最大舍入误差 6.1e-5），"
                "并重新加载验证：4/4 条样本贪心生成结果与 fp32 适配器完全一致。"
            ),
        },
        "training": {
            "epochs": raw_summary["train"]["epochs"],
            "batch_size": raw_summary["train"]["batch_size"],
            "grad_accum": raw_summary["train"]["grad_accum"],
            "effective_batch": raw_summary["train"]["effective_batch"],
            "lr": raw_summary["train"]["lr"],
            "max_len": raw_summary["train"]["max_len"],
            "steps": raw_summary["train"]["steps"],
            "steps_per_epoch": raw_summary["train"]["steps_per_epoch"],
            "n_train": raw_summary["train"]["n_train"],
            "wall_time_s": raw_summary["train"]["wall_time_s"],
            "wall_time_min": round(raw_summary["train"]["wall_time_s"] / 60.0, 2),
            "peak_train_mem_alloc_gb": raw_summary["train"]["peak_train_mem_alloc_gb"],
            "peak_train_mem_reserved_gb": raw_summary["train"]["peak_train_mem_reserved_gb"],
            "final_train_loss_reported_5dp": raw_summary["train"]["final_train_loss"],
            "final_train_loss_note": "训练末段 loss 已 < 5e-5（日志按 4-5 位小数四舍五入显示为 0.0000）",
            "optimizer": "AdamW(lr=2e-4, betas=(0.9,0.95), wd=0.01) + cosine LR (warmup 13 steps)",
            "precision": "bf16 autocast + gradient checkpointing (use_reentrant=False) + 纯 PyTorch 手动训练循环（无 Trainer/accelerate）",
            "loss_curve_every_10_steps": raw_summary["train"]["loss_curve"],
        },
        "heldout_eval_200": {
            "protocol": "贪心解码 do_sample=False, max_new_tokens=96, batch=16（左 padding）; 200 条留出验证 prompt",
            "base_model": base_m,
            "lora_model": lora_m,
            "delta_lora_minus_base": delta,
            "base_output_breakdown": base_fail_reason,
            "exact_vs_semantic_note": "语义正确率按规则解析后的动作序列比较（臂/对象/容器/偏移数值容差 0.5cm）；字符串严格相等与语义等价的数值在本实验完全一致。",
        },
        "mujoco_exec_val30_local": {
            "protocol": (
                "从 200 条留出验证集中按类别各取前 6 条（共 30 条，覆盖 5 类），把 148 上 base/LoRA 的原始输出与 teacher DSL 拉回本地，"
                "用 C:/Program Files/Python314/python.exe + mujoco + C:/Users/tzh03/piper_extract_local/ik_controller.py (DualPiperIK) 执行。"
                "原 07_put_block_inside_basket.xml 只读；每条任务按 prompt 给出的物体/容器坐标生成临时副本场景（07 基础 + white_basket 原位 + "
                "yellow_basket/white_bag/orange_box 三个箱式容器 + 该 prompt 的全部物体）。"
                "DSL 解析后由规则引擎解码为 PICK/PLACE_IN/PLACE_AT 目标坐标（含 OFFSET_FROM 尺寸感知边距计算），逐臂 move_to + 夹取/放置；"
                "HANDOFF_TO_R 通过固定交接位姿 (-8,-2,12cm, 双手 w_rot=0.02 GPS 收敛 + 预置位) 交接：L 持物到位→R 闭合→L 松开撤出→R 持物去放置。"
                "判定：严格端到端成功 = DSL 语法合法 且 语义与教师一致 且 所有目标在 MuJoCo 物理仿真中达成（容器内/相对偏移 3cm 内/ABS 3cm 内）。"
            ),
            "grasp_tuning_note": "夹爪对 ≤6cm 物体抓取稳定；bread 由 7cm 缩为 5.6×4.5×4.0cm 以适配 7cm 夹爪开口（规则引擎同步更新）。",
            "teacher_oracle_sanity": {
                "n": mj["oracle"]["summary"]["n"],
                "end2end_success_rate": mj["oracle"]["summary"]["end2end_success_rate"],
                "n_ok": mj["oracle"]["summary"]["n_end2end_ok"],
                "wall_s": mj["oracle"]["summary"]["wall_s"],
            },
            "base_model": mj["base"]["summary"],
            "lora_model": mj["lora"]["summary"],
            "delta_end2end_success_rate": round(
                mj["lora"]["summary"]["end2end_success_rate"] - mj["base"]["summary"]["end2end_success_rate"], 4),
            "cases": mj_cases,
        },
        "representative_examples": raw_summary["examples"],
        "files": {
            "results_json": "p2_vlm_lora_results.json",
            "report_md": "P2_VLM蒸馏报告.md",
            "adapter": ["lora_adapter/adapter_model.safetensors (bf16)", "lora_adapter/adapter_config.json"],
            "scripts": sorted(os.listdir(J("scripts"))),
            "raw": ["logs/train_eval_summary.json", "logs/train_eval_148_remote.log", "logs/gen_dataset.log",
                    "logs/mujoco_val30_run.log", "eval_raw/base_val_outputs.jsonl", "eval_raw/lora_val_outputs.jsonl",
                    "eval_raw/base_metrics.json", "eval_raw/lora_metrics.json", "eval_raw/val30_spec.json",
                    "eval_raw/mujoco_val30_results.json", "data/train_dsl.jsonl", "data/val_dsl.jsonl"],
        },
        "notes": [
            "raw_summary (logs/train_eval_summary.json) 的 model_name 字段是脚本旧默认值 'Qwen3.5-4B ...'，实际训练的基座是 Llama-3.1-8B-Instruct（model_path/params=8.03B 为准）；训练脚本已修正该字段的生成逻辑。",
            "Qwen3.5-4B（4.21B，HF 缓存快照）在调试阶段实测：加载 9.1s、峰值 8.57GB、单步训练 ~9.7s（grad ckpt，bs=4×~610tok），因线性注意力 torch 降级路径过慢未作为最终基座；Qwen3.5-0.8B 同样走降级路径（~8.4s/step）。",
            "GPU3 为 148 服务器上完全空闲的 RTX 5090（33.7GB 可用），全程 CUDA_VISIBLE_DEVICES=3，未触碰 GPU0/1（他人 vLLM）与 GPU2（另一训练子智能体）。",
        ],
    }
    path = J("p2_vlm_lora_results.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", path, os.path.getsize(path), "bytes")
    print("base:", {k: base_m[k] for k in ("syntax_legal_rate", "semantic_accuracy", "exact_match_rate", "avg_gen_tokens", "avg_decode_time_s_per_sample")})
    print("lora:", {k: lora_m[k] for k in ("syntax_legal_rate", "semantic_accuracy", "exact_match_rate", "avg_gen_tokens", "avg_decode_time_s_per_sample")})
    print("delta:", delta)
    print("mj oracle/base/lora e2e:", mj["oracle"]["summary"]["end2end_success_rate"],
          mj["base"]["summary"]["end2end_success_rate"], mj["lora"]["summary"]["end2end_success_rate"])


if __name__ == "__main__":
    main()
