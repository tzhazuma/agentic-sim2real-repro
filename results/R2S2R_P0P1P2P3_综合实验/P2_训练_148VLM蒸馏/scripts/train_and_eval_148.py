#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LoRA SFT distillation + base-vs-LoRA held-out evaluation on the 148 RTX 5090 (GPU3).

Pure PyTorch training loop (no Trainer/accelerate dependency).

Example:
  CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    /home/tangzh/venv314/bin/python train_and_eval_148.py \
      --model_path /home/tangzh/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/<rev> \
      --data_dir /tmp/r2s2r_vlm_lora_148/data --out_dir /tmp/r2s2r_vlm_lora_148
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsl_parser import SYSTEM_PROMPT, eval_prediction  # noqa: E402

DEFAULT_MODEL = ("/home/tangzh/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/"
                 "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "in_proj_qkv", "in_proj_z", "out_proj",
                  "gate_proj", "up_proj", "down_proj"]


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def chat_prefix(tok, user_text):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        # e.g. Llama built-in template that has no enable_thinking switch
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode_rows(tok, rows, imm_end=None):
    if imm_end is None:
        imm_end = tok.eos_token or "<|im_end|>"
    out = []
    for r in rows:
        prefix = chat_prefix(tok, r["user"])
        label = r["dsl"].strip() + imm_end
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        l_ids = tok(label, add_special_tokens=False).input_ids
        if tok.bos_token_id is not None and (not p_ids or p_ids[0] != tok.bos_token_id):
            p_ids = [tok.bos_token_id] + p_ids
        out.append((p_ids, l_ids))
    return out


def collate(enc, pad_id, max_len):
    L = min(max(len(p) + len(l) for p, l in enc), max_len)
    ids = torch.full((len(enc), L), pad_id, dtype=torch.long)
    lab = torch.full((len(enc), L), -100, dtype=torch.long)
    att = torch.zeros((len(enc), L), dtype=torch.long)
    for i, (p, l) in enumerate(enc):
        seq = p + l
        seq = seq[:L]
        labseq = [-100] * len(p) + l
        labseq = labseq[:L]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        lab[i, :len(labseq)] = torch.tensor(labseq, dtype=torch.long)
        att[i, :len(seq)] = 1
    return ids, lab, att


def get_eos_ids(tok):
    ids = []
    for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        v = tok.convert_tokens_to_ids(t)
        if isinstance(v, int) and v >= 0 and v != tok.unk_token_id:
            ids.append(v)
    if tok.eos_token_id is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return ids


def evaluate(model, tok, rows, batch_size=16, max_new_tokens=96, tag="eval"):
    was_training = model.training
    was_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = get_eos_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    results = []
    total_gen_time = 0.0
    total_gen_tokens = 0
    n_batches = 0
    for s in range(0, len(rows), batch_size):
        batch = rows[s:s + batch_size]
        prompts = [chat_prefix(tok, r["user"]) for r in batch]
        enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to("cuda")
        att = enc["attention_mask"].to("cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=att,
                                 max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=eos_ids, pad_token_id=pad_id)
        torch.cuda.synchronize()
        dt = time.time() - t0
        total_gen_time += dt
        n_batches += 1
        in_len = ids.shape[1]
        for i, r in enumerate(batch):
            out_ids = gen[i, in_len:].tolist()
            # tokens until first eos
            ntok = 0
            for v in out_ids:
                ntok += 1
                if v in eos_ids:
                    break
            raw = tok.decode(out_ids, skip_special_tokens=True).strip()
            m = eval_prediction(raw, r["dsl"])
            total_gen_tokens += ntok
            results.append(dict(
                id=r["id"], category=r["category"], instruction=r["instruction"],
                teacher_dsl=r["dsl"], raw=raw, gen_tokens=int(ntok),
                decode_time_s=round(dt / len(batch), 3),
                syntax_ok=m["syntax_ok"], semantic_ok=m["semantic_ok"], exact_ok=m["exact_ok"],
                gen_steps=m["gen_steps"], error=m["error"],
            ))
        log("[%s] batch %d/%d bs=%d dt=%.2fs" % (tag, n_batches, math.ceil(len(rows) / batch_size), len(batch), dt))
    tok.padding_side = old_side
    if was_cache is not None:
        model.config.use_cache = was_cache
    if was_training:
        model.train()

    def agg(rs):
        n = max(1, len(rs))
        return dict(
            n=len(rs),
            syntax_legal_rate=round(sum(r["syntax_ok"] for r in rs) / n, 4),
            semantic_accuracy=round(sum(r["semantic_ok"] for r in rs) / n, 4),
            exact_match_rate=round(sum(r["exact_ok"] for r in rs) / n, 4),
            avg_gen_tokens=round(sum(r["gen_tokens"] for r in rs) / n, 2),
            avg_decode_time_s=round(sum(r["decode_time_s"] for r in rs) / n, 4),
        )

    summary = agg(results)
    summary["total_gen_time_s"] = round(total_gen_time, 2)
    summary["avg_batch_decode_time_s"] = round(total_gen_time / max(1, n_batches), 3)
    by_cat = {}
    for cat in sorted(set(r["category"] for r in results)):
        by_cat[cat] = agg([r for r in results if r["category"] == cat])
    summary["by_category"] = by_cat
    return results, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL)
    ap.add_argument("--data_dir", default="/tmp/r2s2r_vlm_lora_148/data")
    ap.add_argument("--out_dir", default="/tmp/r2s2r_vlm_lora_148")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bench_steps", type=int, default=0, help="if >0: only run N optimizer steps and exit")
    ap.add_argument("--skip_base_eval", action="store_true")
    ap.add_argument("--grad_ckpt", type=int, default=1)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    eval_dir = os.path.join(args.out_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    log("GPU:", gpu_name, "total=%.1fGB" % gpu_total, "torch", torch.__version__)
    import transformers
    import peft
    log("transformers", transformers.__version__, "peft", peft.__version__)

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log("tokenizer", type(tok).__name__, "vocab", len(tok), "eos", tok.eos_token, tok.eos_token_id,
        "pad", tok.pad_token, tok.pad_token_id, "bos", tok.bos_token, tok.bos_token_id, "eos_ids", get_eos_ids(tok))

    train_rows = load_rows(os.path.join(args.data_dir, "train_dsl.jsonl"))
    val_rows = load_rows(os.path.join(args.data_dir, "val_dsl.jsonl"))
    log("train", len(train_rows), "val", len(val_rows))

    train_enc = encode_rows(tok, train_rows)
    _p0, _l0 = train_enc[0]
    log("sample prefix head ids:", _p0[:4], "label ids:", _l0, "label text:", repr(tok.decode(_l0)))
    lens = [len(p) + len(l) for p, l in train_enc]
    plens = [len(p) for p, l in train_enc]
    llens = [len(l) for p, l in train_enc]
    log("token lens: total mean=%.0f max=%d | prefix mean=%.0f max=%d | label mean=%.0f max=%d" % (
        sum(lens) / len(lens), max(lens), sum(plens) / len(plens), max(plens),
        sum(llens) / len(llens), max(llens)))
    assert max(lens) <= args.max_len, "max_len too small: %d" % max(lens)

    log("loading base model ...", flush=True)
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                  local_files_only=True).to("cuda")
    model.config.use_cache = False
    n_params = sum(p.numel() for p in model.parameters())
    log("base model loaded in %.1fs, params=%.2fB, mem=%.2fGB" % (
        time.time() - t_load, n_params / 1e9, torch.cuda.memory_allocated() / 1e9))

    eos_ids = get_eos_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]

    # ------------------------------------------------------------------ base eval
    base_metrics = None
    base_results = None
    if not args.skip_base_eval:
        log("=== evaluating BASE model on %d val prompts ===" % len(val_rows), flush=True)
        torch.cuda.reset_peak_memory_stats()
        base_results, base_metrics = evaluate(model, tok, val_rows, args.eval_batch_size,
                                              args.max_new_tokens, tag="base")
        base_metrics["peak_eval_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        log("BASE metrics:", json.dumps({k: v for k, v in base_metrics.items() if k != "by_category"}))
        with open(os.path.join(eval_dir, "base_val_outputs.jsonl"), "w", encoding="utf-8") as f:
            for r in base_results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(base_metrics, open(os.path.join(eval_dir, "base_metrics.json"), "w"), indent=2)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ LoRA train
    leaf_linear = set()
    for nm, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            leaf_linear.add(nm.split(".")[-1])
    targets = [t for t in TARGET_MODULES if t in leaf_linear]
    log("LoRA target modules detected in model:", targets)
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lcfg)
    if args.grad_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_tr = sum(p.numel() for _, p in trainable)
    log("LoRA r=%d alpha=%d targets=%s -> trainable=%.2fM params (bf16 %.1f MB)" % (
        args.lora_r, args.lora_alpha, targets, n_tr / 1e6, n_tr * 2 / 1e6))

    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-8)
    n_train = len(train_enc)
    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = n_train // eff_bs
    total_steps = steps_per_epoch * args.epochs
    warmup = min(20, max(5, total_steps // 20))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log("training config: bs=%d ga=%d eff=%d steps/epoch=%d epochs=%d total_steps=%d warmup=%d lr=%g" % (
        args.batch_size, args.grad_accum, eff_bs, steps_per_epoch, args.epochs, total_steps, warmup, args.lr))

    rng = random.Random(args.seed)
    loss_curve = []
    global_step = 0
    running = 0.0
    running_cnt = 0
    torch.cuda.reset_peak_memory_stats()
    t_train0 = time.time()
    stop_early = False
    for epoch in range(args.epochs):
        idxs = list(range(n_train))
        rng.shuffle(idxs)
        # drop last incomplete effective batch
        idxs = idxs[:steps_per_epoch * eff_bs]
        ep_loss = []
        for s in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for g in range(args.grad_accum):
                sl = idxs[s * eff_bs + g * args.batch_size: s * eff_bs + (g + 1) * args.batch_size]
                enc = [train_enc[i] for i in sl]
                ids, lab, att = collate(enc, pad_id, args.max_len)
                ids, lab, att = ids.to("cuda"), lab.to("cuda"), att.to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=ids, attention_mask=att, labels=lab)
                    loss = out.loss
                (loss / args.grad_accum).backward()
                step_loss += loss.item() / args.grad_accum
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            global_step += 1
            running += step_loss
            running_cnt += 1
            ep_loss.append(step_loss)
            if global_step % 10 == 0 or global_step == 1:
                avg10 = running / running_cnt
                loss_curve.append(dict(step=global_step, epoch=epoch + 1,
                                       loss=round(avg10, 5), batch_loss=round(step_loss, 5),
                                       lr=round(sched.get_last_lr()[0], 8),
                                       elapsed_s=round(time.time() - t_train0, 1)))
                running = 0.0
                running_cnt = 0
                log("step %d/%d ep %d loss=%.4f lr=%.2e elapsed=%.1fs peak=%.2fGB" % (
                    global_step, total_steps, epoch + 1, avg10, sched.get_last_lr()[0],
                    time.time() - t_train0, torch.cuda.max_memory_allocated() / 1e9))
            if args.bench_steps and global_step >= args.bench_steps:
                stop_early = True
                break
        log("epoch %d done: mean_loss=%.4f elapsed=%.1fs" % (epoch + 1, sum(ep_loss) / len(ep_loss),
                                                            time.time() - t_train0))
        if stop_early:
            break
    train_wall = time.time() - t_train0
    train_peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    train_peak_res = torch.cuda.max_memory_reserved() / 1e9
    log("training finished: steps=%d wall=%.1fs peak_alloc=%.2fGB peak_reserved=%.2fGB" % (
        global_step, train_wall, train_peak_alloc, train_peak_res))

    if args.bench_steps:
        log("BENCH ONLY DONE")
        return

    # ------------------------------------------------------------------ save adapter
    lora_dir = os.path.join(args.out_dir, "lora_adapter")
    model.save_pretrained(lora_dir)
    adapter_files = []
    for fn in os.listdir(lora_dir):
        p = os.path.join(lora_dir, fn)
        if os.path.isfile(p):
            adapter_files.append((fn, os.path.getsize(p)))
    log("saved adapter:", adapter_files)

    # ------------------------------------------------------------------ LoRA eval
    log("=== evaluating LoRA model on %d val prompts ===" % len(val_rows), flush=True)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    lora_results, lora_metrics = evaluate(model, tok, val_rows, args.eval_batch_size,
                                          args.max_new_tokens, tag="lora")
    lora_metrics["peak_eval_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    log("LORA metrics:", json.dumps({k: v for k, v in lora_metrics.items() if k != "by_category"}))
    with open(os.path.join(eval_dir, "lora_val_outputs.jsonl"), "w", encoding="utf-8") as f:
        for r in lora_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(lora_metrics, open(os.path.join(eval_dir, "lora_metrics.json"), "w"), indent=2)

    # ------------------------------------------------------------------ val30 for local MuJoCo
    base_by_id = {r["id"]: r for r in (base_results or [])}
    lora_by_id = {r["id"]: r for r in lora_results}
    cat_order = ["inside_single", "relative_single", "area_single", "two_step", "handoff"]
    per_cat = 6
    picked = []
    for cat in cat_order:
        cand = [r for r in val_rows if r["category"] == cat]
        picked += cand[:per_cat]
    val30 = []
    for r in picked:
        b = base_by_id.get(r["id"])
        l = lora_by_id.get(r["id"])
        val30.append(dict(
            id=r["id"], category=r["category"], arms_line=r["arms_line"],
            objects=r["objects"], instruction=r["instruction"], user=r["user"],
            teacher_dsl=r["dsl"], ops=r["ops"], steps=r["steps"],
            base_raw=(b["raw"] if b else None),
            lora_raw=(l["raw"] if l else None),
            base_metrics=({k: b[k] for k in ("syntax_ok", "semantic_ok", "exact_ok", "gen_tokens")} if b else None),
            lora_metrics=({k: l[k] for k in ("syntax_ok", "semantic_ok", "exact_ok", "gen_tokens")} if l else None),
        ))
    json.dump(val30, open(os.path.join(args.out_dir, "val30_spec.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log("val30 size:", len(val30))

    # ------------------------------------------------------------------ report examples
    examples = []
    for cat in cat_order:
        cand = [r for r in val_rows if r["category"] == cat]
        for r in cand[:2]:
            b = base_by_id.get(r["id"])
            l = lora_by_id.get(r["id"])
            examples.append(dict(
                id=r["id"], category=cat, instruction=r["instruction"], teacher_dsl=r["dsl"],
                base_raw=(b["raw"] if b else None),
                lora_raw=l["raw"],
                base_syntax=(b["syntax_ok"] if b else None), lora_syntax=l["syntax_ok"],
                base_semantic=(b["semantic_ok"] if b else None), lora_semantic=l["semantic_ok"],
            ))

    # ------------------------------------------------------------------ summary json
    final_train_loss = (round(sum(x["loss"] for x in loss_curve[-5:]) / max(1, len(loss_curve[-5:])), 4)
                        if loss_curve else None)
    base_dir = os.path.basename(os.path.normpath(args.model_path))
    model_name = base_dir + (" (local HF cache snapshot)" if "huggingface" in args.model_path else " (local model dir)")
    summary = dict(
        model_name=model_name,
        model_path=args.model_path,
        base_params_b=round(n_params / 1e9, 3),
        gpu_name=gpu_name,
        gpu_total_mem_gb=round(gpu_total, 1),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        peft_version=peft.__version__,
        lora=dict(r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
                  target_modules=targets, trainable_params=int(n_tr),
                  trainable_params_m=round(n_tr / 1e6, 2),
                  adapter_files=[(fn, int(sz)) for fn, sz in adapter_files]),
        train=dict(epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum,
                   effective_batch=eff_bs, lr=args.lr, max_len=args.max_len,
                   steps=global_step, steps_per_epoch=steps_per_epoch,
                   n_train=len(train_rows), wall_time_s=round(train_wall, 1),
                   peak_train_mem_alloc_gb=round(train_peak_alloc, 2),
                   peak_train_mem_reserved_gb=round(train_peak_res, 2),
                   final_train_loss=final_train_loss,
                   loss_curve=loss_curve),
        eval=dict(n_val=len(val_rows), max_new_tokens=args.max_new_tokens, do_sample=False,
                  base=base_metrics, lora=lora_metrics),
        examples=examples,
    )
    json.dump(summary, open(os.path.join(args.out_dir, "train_eval_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log("ALL DONE")


if __name__ == "__main__":
    main()
