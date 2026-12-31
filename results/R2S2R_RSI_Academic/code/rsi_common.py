# -*- coding: utf-8 -*-
"""Shared training & clean-reload evaluation helpers for Atomic-Integer DSL RSI experiments.

Runs on 5090desktop with raw Llama-3.1-8B-Instruct + native 25 letter structural token IDs
(no extended vocab, no forward hooks, LoRA weights saved & cleanly reloaded for eval).
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import json
import time
import math
import random
import copy
import gc

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig
from math import comb

import p5_tokens as T
import dsl_parser as P
import atomic_dsl as A

BASE_MODEL = "/home/fourdvlab/tzh_models/llama31_8b"

SYS_ATOMIC = (
    "Dual-arm planner (L/R). Output compact plan tokens only: one block <S> <ARM> <OBJ> <G0> "
    "[<HANDOFF_R>|<HANDOFF_L>] <PLACE_IN> <CONT> or <PLACE_AT> (<ABS> <NUM> <NUM> | <OFFSET_FROM> <REF> <NUM> <NUM> | <AREA> <AREA_TOK>) per unit, then <E>. "
    "<HANDOFF_R>=L->R handoff, <HANDOFF_L>=R->L handoff. Default arm by object x sign (x<0 L else R) unless handoff. "
    "OFFSET_FROM dx<0 left of ref, dx>0 right, dx=0 dy<0 front(towards robot,-y), dy>0 back(+y). "
    "Each <NUM> is 1 integer token u with cm=(u-500)/10."
)


def build_llama_maps(tok):
    letters = [chr(ord("a") + i) for i in range(25)]
    sym_ids = []
    for ch in letters:
        ids = tok.encode(ch, add_special_tokens=False)
        assert len(ids) == 1, (ch, ids)
        sym_ids.append(ids[0])
    assert len(set(sym_ids)) == 25
    maps = A.build_maps(tok, sym_ids)
    overlap = set(maps["struct_s2t"].values()) & set(maps["u_to_tid"].values())
    assert not overlap, f"struct/integer token id collision: {overlap}"
    assert A.BIAS == 500 and len(maps["u_to_tid"]) == 1000
    return maps


def build_prompt_ids(tok, user):
    msgs = [{"role": "system", "content": SYS_ATOMIC}, {"role": "user", "content": user}]
    ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p = tok(ptxt, add_special_tokens=False)["input_ids"]
    return p


def set_gc(model, on):
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def new_lora_model(adapter_init_dir=None):
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    if adapter_init_dir:
        model = PeftModel.from_pretrained(base, adapter_init_dir, is_trainable=True)
    else:
        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model_wrapped(base, cfg)
    model.config.use_cache = False
    return model


def get_peft_model_wrapped(base, cfg):
    from peft import get_peft_model
    return get_peft_model(base, cfg)


def save_adapter(model, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir, safe_serialization=True)


def lora_sft_train(model, tok, rows, maps, lr=2e-4, epochs=1, bs=2, accum=4, numeric_w=2.0,
                   sample_weights=None, seed=42, log_every=25, max_steps=None):
    """Pure LoRA SFT on atomic token labels (no hooks). sample_weights optional per-row loss multiplier."""
    num_tids = set(maps["tid_to_u"].keys())
    enc = []
    for r in rows:
        p = build_prompt_ids(tok, r["user"])
        l = A.encode_dsl_atomic(r["dsl"], maps)
        enc.append((p, l))
    if sample_weights is None:
        sample_weights = [1.0] * len(rows)

    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    set_gc(model, True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) > 0, "no trainable params"
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_ep = math.ceil(len(enc) / (bs * accum))
    total_steps = max(1, steps_per_ep * epochs)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=max(lr * 0.1, 1e-6))

    t0 = time.time()
    gstep = 0
    loss_log = []
    stop_flag = False
    for ep in range(epochs):
        if stop_flag:
            break
        order = list(range(len(enc)))
        random.Random(seed + ep * 1009).shuffle(order)
        micro = 0
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(order), bs):
            bidx = order[i:i + bs]
            B = len(bidx)
            maxp = max(len(enc[j][0]) for j in bidx)
            maxl = max(len(enc[j][1]) for j in bidx)
            maxl = max(maxl, 8)
            total_len = maxp + maxl
            ids = torch.full((B, total_len), int(tok.pad_token_id), dtype=torch.long)
            att = torch.zeros((B, total_len), dtype=torch.long)
            pos = torch.zeros((B, total_len), dtype=torch.long)
            lab = torch.full((B, total_len), -100, dtype=torch.long)
            rw = torch.ones((B,), dtype=torch.float32)
            for b, j in enumerate(bidx):
                p, l = enc[j]
                ids[b, :len(p)] = torch.tensor(p, dtype=torch.long)
                ids[b, len(p):len(p) + len(l)] = torch.tensor(l, dtype=torch.long)
                att[b, :len(p) + len(l)] = 1
                pos[b, :len(p) + len(l)] = torch.arange(len(p) + len(l), dtype=torch.long)
                lab[b, len(p):len(p) + len(l)] = torch.tensor(l, dtype=torch.long)
                rw[b] = float(sample_weights[j])
            ids = ids.cuda(); att = att.cuda(); pos = pos.cuda(); lab = lab.cuda(); rw = rw.cuda()
            out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            target = lab[:, 1:]
            num_ids_t = torch.tensor(sorted(num_tids), dtype=torch.long, device=target.device)
            is_num = torch.isin(target, num_ids_t)
            w = torch.where(is_num, torch.full_like(target, float(numeric_w), dtype=torch.float32), torch.ones_like(target, dtype=torch.float32))
            w = torch.where(target != -100, w, torch.zeros_like(w))
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none", ignore_index=-100).view_as(target)
            mask_f = (target != -100).float()
            per_row = (ce * w * mask_f).sum(dim=1) / (w * mask_f).sum(dim=1).clamp(min=1.0)
            loss = (per_row * rw).sum() / rw.sum()
            (loss / accum).backward()
            micro += 1
            if micro % accum == 0 or (i + bs) >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                loss_log.append(float(loss.item()))
                if gstep % log_every == 0:
                    print(f"[SFT] step {gstep}/{total_steps} loss={np.mean(loss_log[-log_every:]):.4f} elapsed={time.time()-t0:.0f}s", flush=True)
                if gstep >= total_steps:
                    stop_flag = True
                    break
    set_gc(model, False)
    model.eval()
    model.config.use_cache = True
    return dict(steps=gstep, loss_last50=round(float(np.mean(loss_log[-50:])), 5) if loss_log else None,
                wall_s=round(time.time() - t0, 1))


@torch.no_grad()
def run_cb_atomic(model, tok, prompt_ids_list, maps, max_new=40, batch_size=16, temperature=0.0, seed=0):
    device = next(model.parameters()).device
    e2e_id = maps["struct_s2t"]["<E>"]
    eot_id = int(tok.convert_tokens_to_ids("<|eot_id|>"))
    eos_id = int(tok.eos_token_id)
    out_rows = []
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        set_gc(model, False)
    model.eval()
    model.config.use_cache = True
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))

    for s in range(0, len(prompt_ids_list), batch_size):
        batch = prompt_ids_list[s:s + batch_size]
        B = len(batch)
        maxlen = max(len(p) for p in batch)
        pad_id = int(tok.pad_token_id)
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((B, maxlen), dtype=torch.long)
        pos = torch.zeros((B, maxlen), dtype=torch.long)
        for i, p in enumerate(batch):
            ids[i, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
            att[i, maxlen - len(p):] = 1
            pos[i, maxlen - len(p):] = torch.arange(len(p), dtype=torch.long)
        ids = ids.to(device); att = att.to(device); pos = pos.to(device)
        grams = [A.AtomicGrammar(maps) for _ in range(B)]
        done = [False] * B
        gens = [[] for _ in range(B)]
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        next_pos = pos[:, -1:] + 1
        for step in range(max_new):
            next_in = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
            for b in range(B):
                if done[b]:
                    continue
                legal = grams[b].legal_tids()
                tid = e2e_id
                if legal:
                    lt = torch.tensor(legal, dtype=torch.long, device=device)
                    sl = logits[b].index_select(0, lt).float()
                    if temperature and temperature > 0:
                        probs = F.softmax(sl / float(temperature), dim=-1).cpu()
                        idx_pick = int(torch.multinomial(probs, 1, generator=rng).item())
                        tid = legal[idx_pick]
                    else:
                        tid = legal[int(torch.argmax(sl).item())]
                if tid not in maps["tid_to_u"] and tid not in maps["struct_t2s"]:
                    tid = e2e_id
                if tid == e2e_id or tid in (eot_id, eos_id):
                    if e2e_id in grams[b].legal_tids():
                        grams[b].feed(e2e_id)
                        gens[b].append(e2e_id)
                    done[b] = True
                else:
                    grams[b].feed(tid)
                    gens[b].append(tid)
                    if grams[b].done:
                        done[b] = True
                next_in[b, 0] = gens[b][-1] if gens[b] else e2e_id
            if all(done):
                break
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            cur_pos = next_pos.clone(); next_pos = next_pos + 1
            out = model(input_ids=next_in, attention_mask=att, position_ids=cur_pos, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
        out_rows.extend(gens)
    if was_gc:
        set_gc(model, True)
    if was_training:
        model.train()
    return out_rows


def summarize_rows(rows_out):
    n = max(1, len(rows_out))
    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows_out)):
        sub = [r for r in rows_out if r["category"] == cat]
        by_cat[cat] = dict(n=len(sub), semantic=round(sum(x["semantic"] for x in sub) / len(sub), 4),
                           exact=round(sum(x["exact"] for x in sub) / len(sub), 4))
    return dict(n=len(rows_out),
                syntax=round(sum(r["syntax"] for r in rows_out) / n, 4),
                semantic=round(sum(r["semantic"] for r in rows_out) / n, 4),
                exact=round(sum(r["exact"] for r in rows_out) / n, 4),
                tok_mean=round(float(np.mean([r["n_tokens"] for r in rows_out])), 3) if rows_out else 0,
                by_cat=by_cat)


def eval_model_on_suite(model, tok, suite_dict, maps, tag_prefix="eval", batch_size=16, save_preds=True):
    out = {}
    for sname, rows in suite_dict.items():
        t0 = time.time()
        pids = [build_prompt_ids(tok, r["user"]) for r in rows]
        tids_list = run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=batch_size, temperature=0.0)
        m_only = []
        pred_list = []
        for r, tids in zip(rows, tids_list):
            m = A.eval_atomic(tids, r["dsl"], maps)
            m_only.append(dict(id=r["id"], category=r["category"], syntax=bool(m["syntax_ok"]), semantic=bool(m["semantic_ok"]),
                               exact=bool(m["exact_ok"]), n_tokens=len(tids)))
            pred_list.append(dict(id=r["id"], category=r["category"], user=r["user"], instruction=r["instruction"], gt=r["dsl"],
                                  pred=m.get("dsl"), semantic=bool(m["semantic_ok"]), exact=bool(m["exact_ok"])))
        s = summarize_rows(m_only)
        s["raw_bool"] = [1 if r["semantic"] else 0 for r in m_only]
        s["wall_s"] = round(time.time() - t0, 1)
        if save_preds:
            s["preds"] = pred_list
        out[sname] = s
        print(f"[EVAL {tag_prefix} {sname}] sem={s['semantic']} exact={s['exact']} tok={s['tok_mean']} by_cat={s['by_cat']} wall={s['wall_s']}s", flush=True)
    return out


def clean_reload_eval(adapter_dir, suite_dict, maps, tok=None):
    tok = tok or load_tokenizer()
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval(); model.config.use_cache = True
    out = eval_model_on_suite(model, tok, suite_dict, maps, tag_prefix="clean_reload")
    del model, base
    gc.collect(); torch.cuda.empty_cache()
    return out


def mcnemar_p(b, c):
    b = int(b); c = int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    ck = comb(n, k)
    num = sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck)
    return min(1.0, float(num) / float(2 ** n))


def compare_semantic(raw_a, raw_b):
    b = sum(1 for x, y in zip(raw_a, raw_b) if y == 1 and x == 0)
    c = sum(1 for x, y in zip(raw_a, raw_b) if x == 1 and y == 0)
    return dict(b_win=int(b), c_lose=int(c), n_pairs=len(raw_a), p=mcnemar_p(b, c))
