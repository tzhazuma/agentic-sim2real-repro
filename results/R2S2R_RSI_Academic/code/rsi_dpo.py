# -*- coding: utf-8 -*-
"""Preference optimization (DPO / Counterfactual Preference Distillation) for Atomic DSL.

Chunked logsumexp+gather implementation avoids materializing full fp32 [B,L,V] log_softmax.
Reference log-probabilities precomputed BEFORE training (single 8B model on GPU at any time).
"""
import math
import time
import gc
import torch
import torch.nn.functional as F
import numpy as np

import atomic_dsl as A
import rsi_common as R

PAD_ID = 128001


def _batch_seq_logprobs_forward(model, prompt_list, target_list):
    B = len(prompt_list)
    seqs = [list(p) + list(t) for p, t in zip(prompt_list, target_list)]
    maxl = max(len(s) for s in seqs)
    ids = torch.full((B, maxl), PAD_ID, dtype=torch.long)
    att = torch.zeros((B, maxl), dtype=torch.long)
    lab = torch.full((B, maxl), -100, dtype=torch.long)
    ntoks = []
    for i, (p, t) in enumerate(zip(prompt_list, target_list)):
        s = p + t
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
        ntoks.append(max(1, len(t)))
        if len(t) > 0:
            lab[i, len(p):len(p) + len(t)] = torch.tensor(t, dtype=torch.long)
    dev = next(model.parameters()).device
    ids = ids.to(dev); att = att.to(dev); lab = lab.to(dev)
    pos = torch.arange(maxl, device=dev).unsqueeze(0).expand(B, -1)
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits[:, :-1, :]
    lab_s = lab[:, 1:]
    sums = torch.zeros(B, device=dev, dtype=torch.float32)
    for c0 in range(0, lab_s.shape[1], 64):
        lc = lab_s[:, c0:c0 + 64]
        cl = logits[:, c0:c0 + 64, :]
        idx_c = lc.clamp(min=0).unsqueeze(-1)
        lt = cl.gather(2, idx_c).squeeze(-1).float()
        lse = torch.logsumexp(cl.float(), dim=-1)
        mask = (lc != -100).float()
        sums = sums + ((lt - lse) * mask).sum(dim=1)
    nlls = -sums / torch.tensor(ntoks, device=sums.device, dtype=torch.float32)
    return sums, nlls


@torch.no_grad()
def precompute_ref_logps(adapter_dir, pairs, maps, batch_size=4):
    """Load clean reference model once, compute ref logps for chosen/rejected, then free GPU."""
    tok = R.load_tokenizer()
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(R.BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        pids = [R.build_prompt_ids(tok, pr["user"]) for pr in chunk]
        c_tids = [A.encode_dsl_atomic(pr["gt"], maps) for pr in chunk]
        r_tids = [pr["pred_tids"] for pr in chunk]
        lp_c, _ = _batch_seq_logprobs_forward(model, pids, c_tids)
        lp_r, _ = _batch_seq_logprobs_forward(model, pids, r_tids)
        for pr, a, b in zip(chunk, lp_c.tolist(), lp_r.tolist()):
            pr["ref_lp_c"] = float(a)
            pr["ref_lp_r"] = float(b)
    del model, base
    gc.collect(); torch.cuda.empty_cache()
    return pairs


def dpo_train(model, tok, pairs, maps, beta=0.1, lr=5e-5, epochs=1, bs=4, accum=2, seed=42, log_every=20, nll_coef=0.0):
    t0 = time.time()
    R.set_gc(model, True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    steps_per_ep = math.ceil(len(pairs) / (bs * accum))
    total_steps = max(1, steps_per_ep * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)
    gstep = 0
    losses = []
    n_pref_correct = 0
    n_seen = 0
    stop = False
    for ep in range(epochs):
        if stop:
            break
        order = list(range(len(pairs)))
        np.random.default_rng(seed + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for i in range(0, len(order), bs):
            bidx = order[i:i + bs]
            sub = [pairs[j] for j in bidx]
            prompts = [R.build_prompt_ids(tok, pr["user"]) for pr in sub]
            c_t = [A.encode_dsl_atomic(pr["gt"], maps) for pr in sub]
            r_t = [pr["pred_tids"] for pr in sub]
            lp_c, nll_c = _batch_seq_logprobs_forward(model, prompts, c_t)
            lp_r, _ = _batch_seq_logprobs_forward(model, prompts, r_t)
            ref_c = torch.tensor([pr["ref_lp_c"] for pr in sub], device=lp_c.device, dtype=torch.float32)
            ref_r = torch.tensor([pr["ref_lp_r"] for pr in sub], device=lp_c.device, dtype=torch.float32)
            logit = beta * ((lp_c - ref_c) - (lp_r - ref_r))
            loss = -F.logsigmoid(logit).mean()
            if nll_coef and nll_coef > 0:
                loss = loss + float(nll_coef) * nll_c.mean()
            (loss / accum).backward()
            micro += 1
            losses.append(float(loss.item()))
            n_pref_correct += int((logit.detach() > 0).sum().item())
            n_seen += len(sub)
            if micro % accum == 0 or (i + bs) >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % log_every == 0:
                    print(f"[DPO] step {gstep}/{total_steps} loss={np.mean(losses[-log_every:]):.4f} acc={n_pref_correct/max(1,n_seen):.3f} elapsed={time.time()-t0:.0f}s", flush=True)
                if gstep >= total_steps:
                    stop = True
                    break
    R.set_gc(model, False)
    model.eval()
    model.config.use_cache = True
    return dict(steps=gstep, loss_last=round(float(np.mean(losses[-50:])), 4), pref_acc=round(n_pref_correct / max(1, n_seen), 4),
                beta=beta, lr=lr, nll_coef=nll_coef, bs=bs, accum=accum, wall_s=round(time.time() - t0, 1))
