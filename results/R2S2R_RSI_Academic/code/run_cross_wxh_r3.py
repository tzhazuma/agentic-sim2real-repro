# -*- coding: utf-8 -*-
"""Evaluate R3 weight checkpoints with and without evolved rule-contract Harness (4-bit Llama on 148 GPU0)."""
import os, sys, json, time, gc

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import rsi_common as R
from run_cross_wxh import run_h, BASE


def mcn_direct(raw_a, raw_b):
    # wins of a over b vs losses of a to b
    w = sum(1 for x, y in zip(raw_a, raw_b) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(raw_a, raw_b) if x == 0 and y == 1)
    n = w + l
    if n == 0:
        return w, l, 1.0
    from math import comb
    k = min(w, l)
    ck = comb(n, k)
    p = min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    return w, l, p


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)
    suite = json.load(open("/mnt/data/tzh_rsi_148/fixed_exam_suite.json", encoding="utf-8"))
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    out = dict(combos={}, mcnemar_rule_vs_base=[])
    weights = [
        ("W_r3_it_anchor", "/mnt/data/tzh_rsi_148/ckpt_r3_iter_anchor_cpd"),
        ("W_r3_weak_grpo", "/mnt/data/tzh_rsi_148/ckpt_r3_weak_grpo"),
        ("W_r3_mix_sft", "/mnt/data/tzh_rsi_148/ckpt_r3_corr_sft_mix"),
    ]
    harnesses = [("H_base", (0, 0, 0.0, 1)), ("H_rule_only", (0, 1, 0.0, 1))]
    for wname, wdir in weights:
        base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        model = PeftModel.from_pretrained(base, wdir)
        model.eval(); model.config.use_cache = True
        for hname, h in harnesses:
            d = {}
            for sname, rows in suite.items():
                rb = run_h(model, tok, rows, maps, h)
                d[sname] = dict(semantic=round(sum(rb) / len(rb), 4), raw_bool=[1 if x else 0 for x in rb])
            out["combos"][f"{wname}__{hname}"] = d
            print(f"[XW3] {wname} {hname}: " + ", ".join(f"{s}={d[s]['semantic']}" for s in suite), flush=True)
            json.dump(out, open("/mnt/data/tzh_rsi_148/cross_wxh_r3_results.json", "w"), ensure_ascii=False, indent=2)
        del model, base; gc.collect(); torch.cuda.empty_cache()

    for wname, _ in weights:
        mcn = {}
        a = out["combos"][f"{wname}__H_rule_only"]
        b = out["combos"][f"{wname}__H_base"]
        for s in suite:
            w, l, pv = mcn_direct(a[s]["raw_bool"], b[s]["raw_bool"])
            mcn[s] = dict(rule_wins=w, rule_losses=l, p=pv)
        out["mcnemar_rule_vs_base"].append(dict(weight=wname, tests=mcn))
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open("/mnt/data/tzh_rsi_148/cross_wxh_r3_results.json", "w"), ensure_ascii=False, indent=2)
    print("CROSS_WXH_R3_DONE", flush=True)


if __name__ == "__main__":
    main()
