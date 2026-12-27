# -*- coding: utf-8 -*-
"""Short-lived batch VLM (Llama-3.1-8B-Instruct + LoRA planner) inference on 148 GPU0.

Loads base model + adapter once, runs greedy batched decoding on all test
prompts (LoRA), then switches to the base model via disable_adapter() and runs
the same prompts as a control, writes one JSON, and exits (CUDA memory freed).
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: E402
from peft import PeftModel  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsl_parser import SYSTEM_PROMPT, eval_prediction  # noqa: E402


def log(*a):
    print(*a, flush=True)


def chat_prefix(tok, user_text):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_eos_ids(tok):
    ids = []
    for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        v = tok.convert_tokens_to_ids(t)
        if isinstance(v, int) and v >= 0 and v != tok.unk_token_id:
            ids.append(v)
    if tok.eos_token_id is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return ids


def generate_all(model, tok, rows, batch_size, max_new_tokens, tag):
    old_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = get_eos_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    results = []
    total_gen = 0.0
    total_tok = 0
    batch_log = []
    t_all0 = time.time()
    for s in range(0, len(rows), batch_size):
        batch = rows[s:s + batch_size]
        prompts = [chat_prefix(tok, r["user"]) for r in batch]
        enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to("cuda:0")
        att = enc["attention_mask"].to("cuda:0")
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=att,
                                 max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=eos_ids, pad_token_id=pad_id)
        torch.cuda.synchronize()
        dt = time.time() - t0
        total_gen += dt
        in_len = ids.shape[1]
        for i, r in enumerate(batch):
            out_ids = gen[i, in_len:].tolist()
            ntok = 0
            for v in out_ids:
                ntok += 1
                if v in eos_ids:
                    break
            raw = tok.decode(out_ids, skip_special_tokens=True).strip()
            m = eval_prediction(raw, r["teacher_dsl"])
            total_tok += ntok
            results.append(dict(id=r["id"], category=r["category"], raw=raw,
                                gen_tokens=int(ntok), syntax_ok=m["syntax_ok"],
                                semantic_ok=m["semantic_ok"], exact_ok=m["exact_ok"],
                                error=m["error"]))
        batch_log.append(dict(batch=len(batch_log), bs=len(batch), dt_s=round(dt, 3),
                              peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3)))
        log("[%s] batch %d dt=%.2fs peak=%.2f GB" % (
            tag, len(batch_log), dt, torch.cuda.max_memory_allocated() / 1e9))
    tok.padding_side = old_side
    wall = time.time() - t_all0
    return results, dict(tag=tag, n=len(rows), batch_size=batch_size, max_new_tokens=max_new_tokens,
                         gen_time_s=round(total_gen, 3), wall_s=round(wall, 3),
                         mean_gen_s_per_item=round(total_gen / max(1, len(rows)), 4),
                         mean_tokens=round(total_tok / max(1, len(rows)), 2),
                         peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                         peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 3),
                         batches=batch_log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/tangzh/specdec/models/Llama-3.1-8B-Instruct")
    ap.add_argument("--adapter", default="/tmp/r2s2r_hier_e2/lora_adapter")
    ap.add_argument("--data", default="/tmp/r2s2r_hier_e2/testset.json")
    ap.add_argument("--out", default="/tmp/r2s2r_hier_e2/vlm_outputs.json")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_base", action="store_true")
    args = ap.parse_args()
    rows = json.load(open(args.data, encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    log("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
    log("before load: free %.2f GB / total %.2f GB" % (
        torch.cuda.mem_get_info()[0] / 1e9, torch.cuda.mem_get_info()[1] / 1e9))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                low_cpu_mem_usage=True)
    base.to("cuda:0")
    base.eval()
    t_load = time.time() - t0
    log("base loaded in %.1fs, alloc %.2f GB" % (t_load, torch.cuda.max_memory_allocated() / 1e9))
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    log("adapter loaded, alloc %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

    torch.cuda.reset_peak_memory_stats()
    lora_res, lora_stat = generate_all(model, tok, rows, args.bs, args.max_new_tokens, "lora")
    base_res, base_stat = [], None
    if not args.skip_base:
        with model.disable_adapter():
            base_res, base_stat = generate_all(model, tok, rows, args.bs, args.max_new_tokens, "base")
    out = dict(model=args.model, adapter=args.adapter, n=len(rows),
               load_time_s=round(t_load, 2),
               lora=dict(summary=lora_stat, results=lora_res),
               base=dict(summary=base_stat, results=base_res) if base_stat else None,
               gpu_peak_memory_allocated_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
               gpu_peak_memory_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 3))
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("saved", args.out, "lora gen_time", lora_stat["gen_time_s"], "s peak", out["gpu_peak_memory_allocated_gb"], "GB")
    for tag, rs in (("lora", lora_res), ("base", base_res)):
        if rs:
            n = len(rs)
            log("== %s: syntax %.3f semantic %.3f exact %.3f" % (
                tag, sum(r["syntax_ok"] for r in rs) / n, sum(r["semantic_ok"] for r in rs) / n,
                sum(r["exact_ok"] for r in rs) / n))


if __name__ == "__main__":
    main()
