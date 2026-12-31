# -*- coding: utf-8 -*-
"""RSI-1 baseline SFT for Atomic-Integer Compact DSL on raw Llama-3.1-8B-Instruct (5090desktop)."""
import os
import sys
import json
import time

WORK = "/home/fourdvlab/tzh_rsi_dsl"
sys.path.insert(0, WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import rsi_common as R
import rsi_dsl_data as D

t_start = time.time()
tok = R.load_tokenizer()
maps = R.build_llama_maps(tok)
D.verify_labels([], maps)  # smoke no-op


def main():
    smoke = "--smoke" in sys.argv
    torch.manual_seed(42)
    if smoke:
        suite_small = {"ExamA_mini": D.build_fixed_suite(16, 0, 0)["ExamA_CompNew"]}
        rows = D.build_sft_core(32, seed=20270110)
        D.verify_labels(rows, maps)
        model = R.new_lora_model()
        st = R.lora_sft_train(model, tok, rows, maps, lr=2e-4, epochs=1, bs=2, accum=2, numeric_w=2.0, max_steps=4)
        ck = os.path.join(WORK, "ckpt_smoke")
        R.save_adapter(model, ck)
        del model
        import gc; gc.collect(); torch.cuda.empty_cache()
        out = R.clean_reload_eval(ck, suite_small, maps, tok)
        print("SMOKE_OK train_info=", st, "eval_sem=", out["ExamA_mini"]["semantic"],
              "peak_gpu_gb=", round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2), flush=True)
        return

    ck_dir = os.path.join(WORK, "ckpt_sft0")
    suite = D.build_fixed_suite(300, 300, 200)
    sft_rows = D.build_sft_core(4800, seed=20270110)
    D.verify_labels(sft_rows, maps)
    for rows in suite.values():
        D.verify_labels(rows, maps)
    # strict disjointness checks SFT vs all Exams (instruction, user, templates)
    sft_u = set(r["user"] for r in sft_rows); sft_i = set(r["instruction"] for r in sft_rows)
    for nm, rows in suite.items():
        assert not any(r["user"] in sft_u or r["instruction"] in sft_i for r in rows), f"leakage vs {nm}"

    # persist datasets for all subsequent RSI rounds
    json.dump(suite, open(os.path.join(WORK, "fixed_exam_suite.json"), "w"), ensure_ascii=False)
    json.dump(sft_rows, open(os.path.join(WORK, "sft_core_rows.json"), "w"), ensure_ascii=False)

    model = R.new_lora_model()
    info = R.lora_sft_train(model, tok, sft_rows, maps, lr=2e-4, epochs=1, bs=8, accum=2, numeric_w=2.0, seed=42)
    R.save_adapter(model, ck_dir)
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()

    res = R.clean_reload_eval(ck_dir, suite, maps, tok)
    out = dict(
        experiment="RSI-1 baseline LoRA SFT on raw Llama-3.1-8B-Instruct with native 25 letter structural tokens + 1000 integer tokens (no hooks, clean reload)",
        train_info=info, n_train_rows=len(sft_rows), lora=dict(r=16, alpha=32, lr=2e-4, bs=8, accum=2, numeric_w=2.0),
        structural_token_letters=[chr(ord("a") + i) for i in range(25)],
        exam_rows_counts={k: len(v) for k, v in suite.items()},
        results=res,
        wall_s_total=round(time.time() - t_start, 1),
    )
    json.dump(out, open(os.path.join(WORK, "rsi_sft0_results.json"), "w"), ensure_ascii=False, indent=2)
    print("SFT0_ALL_DONE wall_s=", out["wall_s_total"], flush=True)


if __name__ == "__main__":
    main()
