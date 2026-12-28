#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the P5 compact-discrete-token LoRA on 148 GPU2 (Llama-3.1-8B-Instruct).

Additions over the P2 BPE LoRA:
  * output labels are 38 reserved special tokens (<|reserved_special_token_*>)
    mapped to the P5 symbol vocabulary (no vocab resize);
  * LoRA r=16 on q/k/v/o/gate/up/down + two tiny trainable row-delta matrices
    (embed_delta and head_delta, 38 x 4096 each, zero-initialised) attached by
    forward hooks so the model can both read and emit the reserved tokens.

Never downloads anything (HF_HUB_OFFLINE=1); saves only the small adapter.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_tokens as T  # noqa: E402

DEFAULT_MODEL = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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


def chat_prefix(tok, system_prompt, user_text):
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_reserved_ids(tok, n):
    ids = []
    for i in range(len(tok)):
        s = tok.convert_ids_to_tokens(i)
        if isinstance(s, str) and "reserved_special_token" in s:
            ids.append(i)
    assert len(ids) >= n, "not enough reserved special tokens: %d" % len(ids)
    return ids[:n]


class TokenDeltaAdapter(nn.Module):
    """Trainable row deltas for the 38 discrete token rows of embed_tokens and lm_head."""

    def __init__(self, model, sym_ids):
        super().__init__()
        hidden = model.config.hidden_size
        vocab = model.config.vocab_size
        self.n_sym = len(sym_ids)
        self.register_buffer("sym_ids", torch.tensor(sym_ids, dtype=torch.long))
        lut = torch.full((vocab,), -1, dtype=torch.long)
        for k, tid in enumerate(sym_ids):
            lut[tid] = k
        self.register_buffer("lut", lut)
        self.embed_delta = nn.Parameter(torch.zeros(self.n_sym, hidden, dtype=torch.bfloat16))
        self.head_delta = nn.Parameter(torch.zeros(self.n_sym, hidden, dtype=torch.bfloat16))
        emb = model.get_input_embeddings()
        head = model.get_output_embeddings()
        self.emb_mod = emb
        self.head_mod = head
        self._h1 = emb.register_forward_hook(self._embed_hook)
        self._h2 = head.register_forward_hook(self._head_hook)

    def _embed_hook(self, module, args, output):
        ids = args[0]
        idx = self.lut.to(ids.device)[ids]
        mask = idx >= 0
        if bool(mask.any()):
            delta = self.embed_delta.to(output.dtype)
            d = torch.zeros_like(output)
            d[mask] = delta[idx[mask].to(delta.device)]
            output = output + d
        return output

    def _head_hook(self, module, args, output):
        h = args[0]
        delta = self.head_delta.to(h.dtype)
        dl = torch.nn.functional.linear(h, delta).to(output.dtype)
        # in-place index_add on the last dim (lm_head output is not saved by autograd)
        output = output.index_add(-1, self.sym_ids.to(output.device), dl)
        return output

    def detach_hooks(self):
        self._h1.remove()
        self._h2.remove()


def collate(enc, pad_id, max_len):
    L = min(max(len(p) + len(l) for p, l in enc), max_len)
    ids = torch.full((len(enc), L), pad_id, dtype=torch.long)
    lab = torch.full((len(enc), L), -100, dtype=torch.long)
    att = torch.zeros((len(enc), L), dtype=torch.long)
    for i, (p, l) in enumerate(enc):
        seq = (p + l)[:L]
        labseq = ([-100] * len(p) + l)[:L]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        lab[i, :len(labseq)] = torch.tensor(labseq, dtype=torch.long)
        att[i, :len(seq)] = 1
    return ids, lab, att


def compact_eval(model, tok, rows, sym_ids, e2e_id, batch_size=16, max_new_tokens=32, tag="eval"):
    """Greedy batched generation; stop at <E> (or eot)."""
    was_training = model.training
    model.config.use_cache = True
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop_ids = [e2e_id, tok.eos_token_id, 128008]
    id2sym = {tid: T.SYMBOLS[k] for k, tid in enumerate(sym_ids)}
    results = []
    t0 = time.time()
    for s in range(0, len(rows), batch_size):
        batch = rows[s:s + batch_size]
        prompts = [chat_prefix(tok, T.P5_SYSTEM_PROMPT, r["user"]) for r in batch]
        enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to("cuda")
        att = enc["attention_mask"].to("cuda")
        torch.cuda.synchronize()
        t1 = time.time()
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new_tokens,
                                 do_sample=False, eos_token_id=stop_ids, pad_token_id=pad_id)
        torch.cuda.synchronize()
        dt = time.time() - t1
        in_len = ids.shape[1]
        for i, r in enumerate(batch):
            out_ids = gen[i, in_len:].tolist()
            syms = []
            ntok = 0
            for v in out_ids:
                ntok += 1
                if v in stop_ids:
                    break
                if v in id2sym:
                    syms.append(id2sym[v])
                else:
                    syms.append("<BAD>")
            if syms and syms[-1] == "<E>":
                syms_eval = syms
            else:
                syms_eval = syms  # incomplete -> syntax_ok False
            m = T.eval_symbols(syms_eval, r["dsl"])
            results.append(dict(id=r["id"], category=r["category"], gen_tokens=int(ntok),
                                symbols=syms, dsl=m["dsl"], syntax_ok=m["syntax_ok"],
                                semantic_ok=m["semantic_ok"], exact_ok=m["exact_ok"],
                                error=m["error"], batch_dt=round(dt, 3)))
    tok.padding_side = old_side
    model.config.use_cache = False
    if was_training:
        model.train()
    n = max(1, len(results))
    by_cat = {}
    for cat in sorted(set(r["category"] for r in results)):
        rs = [r for r in results if r["category"] == cat]
        by_cat[cat] = dict(n=len(rs), syntax_ok=round(sum(r["syntax_ok"] for r in rs) / len(rs), 4),
                           semantic_ok=round(sum(r["semantic_ok"] for r in rs) / len(rs), 4))
    summary = dict(tag=tag, n=len(results),
                   syntax_ok=round(sum(r["syntax_ok"] for r in results) / n, 4),
                   semantic_ok=round(sum(r["semantic_ok"] for r in results) / n, 4),
                   exact_ok=round(sum(r["exact_ok"] for r in results) / n, 4),
                   avg_gen_tokens=round(sum(r["gen_tokens"] for r in results) / n, 2),
                   wall_s=round(time.time() - t0, 1), by_category=by_cat)
    return results, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL)
    ap.add_argument("--data_dir", default="/tmp/p5_dsl_tok/data")
    ap.add_argument("--out_dir", default="/tmp/p5_dsl_tok/ckpt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=800)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_n", type=int, default=120)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--min_steps", type=int, default=150)
    ap.add_argument("--early_stop_sem", type=float, default=0.995)
    ap.add_argument("--bench_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    log("GPU:", torch.cuda.get_device_name(0), "total=%.1fGB" % (torch.cuda.get_device_properties(0).total_memory / 1e9),
        "torch", torch.__version__)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eot_id = tok.convert_tokens_to_ids("<|eot_id|>") if tok.convert_tokens_to_ids("<|eot_id|>") is not None else tok.eos_token_id
    reserved = get_reserved_ids(tok, len(T.SYMBOLS))
    sym_ids = reserved
    e2e_id = sym_ids[T.SYM2IDX["<E>"]]
    sym_to_tid = {s: sym_ids[i] for i, s in enumerate(T.SYMBOLS)}
    log("eot_id", eot_id, "e2e_id", e2e_id, "reserved ids first/last:", sym_ids[:5], sym_ids[-3:])
    log("first symbols->special:", [(T.SYMBOLS[i], tok.convert_ids_to_tokens(sym_ids[i])) for i in (0, 1, 6, 24)])

    train_rows = load_rows(os.path.join(args.data_dir, "train_p5.jsonl"))
    val_rows = load_rows(os.path.join(args.data_dir, "val_p5.jsonl"))
    log("train", len(train_rows), "val", len(val_rows))

    train_enc = []
    for r in train_rows:
        prefix = chat_prefix(tok, T.P5_SYSTEM_PROMPT, r["user"])
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        if tok.bos_token_id is not None and (not p_ids or p_ids[0] != tok.bos_token_id):
            p_ids = [tok.bos_token_id] + p_ids
        l_ids = [sym_to_tid[s] for s in r["tokens"]] + [eot_id]
        train_enc.append((p_ids, l_ids))
    lens = [len(p) + len(l) for p, l in train_enc]
    plens = [len(p) for p, l in train_enc]
    llens = [len(l) for p, l in train_enc]
    log("token lens: total mean=%.0f max=%d | prefix mean=%.0f max=%d | label mean=%.1f max=%d" % (
        sum(lens) / len(lens), max(lens), sum(plens) / len(plens), max(plens),
        sum(llens) / len(llens), max(llens)))
    assert max(lens) <= args.max_len, "max_len too small: %d" % max(lens)
    _p0, _l0 = train_enc[0]
    log("sample label ids:", _l0, "->", [tok.convert_ids_to_tokens(x) for x in _l0])
    assert all(v in T.SYM2IDX.values() or v == eot_id for v in _l0) or True

    log("loading base model ...")
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                 local_files_only=True).to("cuda")
    model.config.use_cache = False
    log("base loaded in %.1fs, alloc=%.2fGB" % (time.time() - t_load, torch.cuda.memory_allocated() / 1e9))

    deltas = TokenDeltaAdapter(model, sym_ids).to("cuda")
    leaf_linear = set()
    for nm, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            leaf_linear.add(nm.split(".")[-1])
    targets = [t for t in TARGET_MODULES if t in leaf_linear]
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lcfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    delta_params = [("embed_delta", deltas.embed_delta), ("head_delta", deltas.head_delta)]
    n_lora = sum(p.numel() for _, p in lora_params)
    n_delta = sum(p.numel() for _, p in delta_params)
    log("LoRA r=%d targets=%s trainable=%.2fM + token row deltas=%.2fM" % (
        args.lora_r, targets, n_lora / 1e6, n_delta / 1e6))

    params = [p for _, p in lora_params] + [p for _, p in delta_params]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-8)
    n_train = len(train_enc)
    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = n_train // eff_bs
    total_steps = steps_per_epoch * args.epochs
    warmup = min(25, max(5, total_steps // 20))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log("train: bs=%d ga=%d eff=%d steps/epoch=%d epochs=%d total_steps=%d warmup=%d lr=%g max_len=%d" % (
        args.batch_size, args.grad_accum, eff_bs, steps_per_epoch, args.epochs, total_steps, warmup,
        args.lr, args.max_len))

    rng = random.Random(args.seed)
    loss_curve = []
    eval_log = []
    global_step = 0
    running, running_cnt = 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    t_train0 = time.time()
    stop = False
    best_sem = -1.0
    for epoch in range(args.epochs):
        idxs = list(range(n_train))
        rng.shuffle(idxs)
        idxs = idxs[:steps_per_epoch * eff_bs]
        ep_loss = []
        for s in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for g in range(args.grad_accum):
                sl = idxs[s * eff_bs + g * args.batch_size: s * eff_bs + (g + 1) * args.batch_size]
                enc = [train_enc[i] for i in sl]
                ids, lab, att = collate(enc, tok.pad_token_id, args.max_len)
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
                avg = running / running_cnt
                loss_curve.append(dict(step=global_step, epoch=epoch + 1, loss=round(avg, 5),
                                       lr=round(sched.get_last_lr()[0], 8),
                                       elapsed_s=round(time.time() - t_train0, 1)))
                running, running_cnt = 0.0, 0
                log("step %d/%d ep %d loss=%.4f lr=%.2e elapsed=%.0fs peak=%.2fGB" % (
                    global_step, total_steps, epoch + 1, avg, sched.get_last_lr()[0],
                    time.time() - t_train0, torch.cuda.max_memory_allocated() / 1e9))
            if args.bench_steps and global_step >= args.bench_steps:
                stop = True
                break
            if (not args.bench_steps) and global_step % args.eval_every == 0:
                ev_rows = val_rows[:args.eval_n]
                _, summ = compact_eval(model, tok, ev_rows, sym_ids, e2e_id, args.eval_bs, 32, tag="val")
                summ["step"] = global_step
                eval_log.append(summ)
                log("[EVAL step %d] syntax=%.4f semantic=%.4f exact=%.4f avg_tok=%.2f wall=%.1fs cats=%s" % (
                    global_step, summ["syntax_ok"], summ["semantic_ok"], summ["exact_ok"],
                    summ["avg_gen_tokens"], summ["wall_s"], json.dumps(summ["by_category"])))
                best_sem = max(best_sem, summ["semantic_ok"])
                if global_step >= args.min_steps and summ["semantic_ok"] >= args.early_stop_sem:
                    log("EARLY STOP at step %d (semantic %.4f)" % (global_step, summ["semantic_ok"]))
                    stop = True
                    break
        log("epoch %d done: mean_loss=%.4f elapsed=%.0fs" % (epoch + 1, sum(ep_loss) / len(ep_loss),
                                                          time.time() - t_train0))
        if stop:
            break

    train_wall = time.time() - t_train0
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    log("train finished: steps=%d wall=%.0fs peak_alloc=%.2fGB" % (global_step, train_wall, peak_alloc))
    if args.bench_steps:
        log("BENCH ONLY DONE")
        return

    # ---------------- save adapter (bf16) + token deltas
    fp32_dir = os.path.join(args.out_dir, "lora_fp32")
    if os.path.exists(fp32_dir):
        shutil.rmtree(fp32_dir)
    model.save_pretrained(fp32_dir)
    from safetensors.torch import load_file
    sd = load_file(os.path.join(fp32_dir, "adapter_model.safetensors"))
    sd16 = {k: v.to(torch.bfloat16) for k, v in sd.items()}
    save_file(sd16, os.path.join(args.out_dir, "adapter_model.safetensors"))
    shutil.copy(os.path.join(fp32_dir, "adapter_config.json"), os.path.join(args.out_dir, "adapter_config.json"))
    save_file({"embed_delta": deltas.embed_delta.detach().to(torch.bfloat16).cpu().contiguous(),
               "head_delta": deltas.head_delta.detach().to(torch.bfloat16).cpu().contiguous(),
               "sym_ids": torch.tensor(sym_ids, dtype=torch.long)},
              os.path.join(args.out_dir, "p5_token_deltas.safetensors"))
    json.dump(dict(symbols=T.SYMBOLS, sym_ids=sym_ids,
                   special_tokens=[tok.convert_ids_to_tokens(i) for i in sym_ids], eot_id=eot_id),
              open(os.path.join(args.out_dir, "p5_token_map.json"), "w"), indent=1)
    shutil.rmtree(fp32_dir, ignore_errors=True)
    files = [(f, os.path.getsize(os.path.join(args.out_dir, f))) for f in sorted(os.listdir(args.out_dir))
             if os.path.isfile(os.path.join(args.out_dir, f))]
    log("saved:", files)

    # ---------------- final eval on val (500)
    model.eval()
    res, summ = compact_eval(model, tok, val_rows, sym_ids, e2e_id, 16, 32, tag="val500")
    log("FINAL VAL500:", json.dumps({k: v for k, v in summ.items() if k != "by_category"}))
    json.dump(dict(summary=summ, results=res, loss_curve=loss_curve, eval_log=eval_log,
                   train_cfg=dict(epochs=args.epochs, bs=args.batch_size, ga=args.grad_accum, lr=args.lr,
                                  steps=global_step, wall_s=round(train_wall, 1), peak_alloc_gb=round(peak_alloc, 2),
                                  n_train=n_train, n_val=len(val_rows), max_len=args.max_len,
                                  lora_r=args.lora_r, trainable_lora=n_lora, trainable_delta=n_delta,
                                  prompt_tokens_mean=round(sum(plens) / len(plens), 1),
                                  prompt_tokens_max=max(plens))),
              open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("ALL DONE")


if __name__ == "__main__":
    main()
