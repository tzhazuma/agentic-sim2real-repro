#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P5 inference eval on 148 GPU2:
  * 200 test rows: BPE LoRA vs compact-token LoRA (greedy), syntax/semantic acc
  * 60 fixed rows (12 per category): batch=1 KV-cache greedy loop with per-token
    wall-clock timestamps (real measurements, CUDA sync after each decode).

Outputs /tmp/p5_dsl_tok/eval_out/p5_infer_results.json
"""
import argparse
import gc
import json
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsl_parser as P  # noqa: E402
import p5_tokens as T  # noqa: E402

DEFAULT_MODEL = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
BPE_DIR = "/tmp/p5_dsl_tok/bpe_lora_adapter"
K_ONSET = 3  # content token index (1-based): <S>, <ARM_x>, <O_obj> -> (arm, obj) known


def log(*a):
    print(*a, flush=True)


class TokenDeltaAdapter(nn.Module):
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
        return output.index_add(-1, self.sym_ids.to(output.device), dl)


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
    return ids[:n]


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_bpe(tok):
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.bfloat16,
                                                 local_files_only=True)
    model = PeftModel.from_pretrained(model, BPE_DIR)
    model = model.to("cuda").eval()
    model.config.use_cache = True
    return model


def load_compact(tok, ckpt_dir, sym_ids):
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.bfloat16,
                                                 local_files_only=True)
    deltas = TokenDeltaAdapter(model, sym_ids)
    from safetensors.torch import load_file
    sd = load_file(os.path.join(ckpt_dir, "p5_token_deltas.safetensors"))
    deltas.embed_delta.data.copy_(sd["embed_delta"].to(torch.bfloat16))
    deltas.head_delta.data.copy_(sd["head_delta"].to(torch.bfloat16))
    model = PeftModel.from_pretrained(model, ckpt_dir)
    model = model.to("cuda").eval()
    model.config.use_cache = True
    return model, deltas


# ---------------- batch greedy eval ----------------
@torch.no_grad()
def eval_bpe_batch(model, tok, rows, bs=8, max_new=96):
    was_tr = model.training
    model.config.use_cache = True
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.eos_token_id
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = sorted(set([eot, tok.eos_token_id, 128008, 128001]))
    out = []
    t0 = time.time()
    for s in range(0, len(rows), bs):
        batch = rows[s:s + bs]
        prompts = [chat_prefix(tok, P.SYSTEM_PROMPT, r["user"]) for r in batch]
        enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to("cuda")
        att = enc["attention_mask"].to("cuda")
        gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new,
                             do_sample=False, eos_token_id=stop_ids, pad_token_id=pad_id)
        in_len = ids.shape[1]
        for i, r in enumerate(batch):
            g = gen[i, in_len:].tolist()
            toks, stopped = [], False
            for v in g:
                if v in stop_ids:
                    stopped = True
                    break
                toks.append(v)
            text = tok.decode(toks, skip_special_tokens=True)
            m = P.eval_prediction(text, r["dsl"])
            out.append(dict(id=r["id"], category=r["category"], gen_tokens=len(toks),
                            text=text, syntax_ok=m["syntax_ok"], semantic_ok=m["semantic_ok"],
                            exact_ok=m["exact_ok"], error=m["error"]))
    tok.padding_side = old_side
    model.config.use_cache = False
    if was_tr:
        model.train()
    dt = time.time() - t0
    return out, dt


@torch.no_grad()
def eval_compact_batch(model, tok, rows, sym_ids, e2e_id, bs=16, max_new=32):
    was_tr = model.training
    model.config.use_cache = True
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = sorted(set([e2e_id, eot, tok.eos_token_id, 128008]))
    id2sym = {tid: T.SYMBOLS[k] for k, tid in enumerate(sym_ids)}
    out = []
    t0 = time.time()
    for s in range(0, len(rows), bs):
        batch = rows[s:s + bs]
        prompts = [chat_prefix(tok, T.P5_SYSTEM_PROMPT, r["user"]) for r in batch]
        enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to("cuda")
        att = enc["attention_mask"].to("cuda")
        gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new,
                             do_sample=False, eos_token_id=stop_ids, pad_token_id=pad_id)
        in_len = ids.shape[1]
        for i, r in enumerate(batch):
            g = gen[i, in_len:].tolist()
            syms = []
            stop_tok = None
            for v in g:
                if v in stop_ids:
                    if v == e2e_id:
                        syms.append("<E>")
                        stop_tok = "e2e"
                    else:
                        stop_tok = "eot"
                    break
                syms.append(id2sym.get(v, "<BAD>"))
            m = T.eval_symbols(syms, r["dsl"])
            out.append(dict(id=r["id"], category=r["category"], gen_tokens=len(syms),
                            symbols=syms, dsl=m["dsl"], syntax_ok=m["syntax_ok"],
                            semantic_ok=m["semantic_ok"], exact_ok=m["exact_ok"],
                            error=m["error"], stop_tok=stop_tok))
    tok.padding_side = old_side
    model.config.use_cache = False
    if was_tr:
        model.train()
    dt = time.time() - t0
    return out, dt


# ---------------- batch=1 KV-cache greedy loop with per-token timing ----------------
@torch.no_grad()
def greedy_timed(model, prompt_ids, stop_ids, max_new_tokens=128):
    model.config.use_cache = True
    ids = prompt_ids.view(1, -1).to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1]
    nxt_t = logits.argmax(dim=-1)
    nxt = int(nxt_t.item())
    torch.cuda.synchronize()
    tau = time.perf_counter() - t0
    toks = [nxt]
    taus = [tau]
    ttft = tau
    while nxt not in stop_ids and len(toks) < max_new_tokens:
        out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device="cuda"),
                    past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[0, -1].argmax(dim=-1).item())
        torch.cuda.synchronize()
        tau = time.perf_counter() - t0
        toks.append(nxt)
        taus.append(tau)
    return toks, taus, ttft


def timed_eval_bpe(model, tok, rows, max_new=96):
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = set([eot, tok.eos_token_id, 128008, 128001])
    out = []
    for k, r in enumerate(rows):
        prompt = chat_prefix(tok, P.SYSTEM_PROMPT, r["user"])
        pids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        toks, taus, ttft = greedy_timed(model, pids, stop_ids, max_new)
        eos_emitted = toks[-1] in stop_ids
        content = toks[:-1] if eos_emitted else toks
        ctaus = taus[:len(content)]
        tokens, stopped = [], False
        for v in toks:
            if v in stop_ids:
                stopped = True
                break
            tokens.append(v)
        text = tok.decode(tokens, skip_special_tokens=True)
        m = P.eval_prediction(text, r["dsl"])
        t_full = ctaus[-1] if ctaus else ttft
        out.append(dict(id=r["id"], category=r["category"], n_tokens=len(content),
                        ttft_s=round(ttft, 6), t_full_s=round(t_full, 6),
                        tau_list=[round(x, 6) for x in ctaus],
                        tau_eos_s=round(taus[-1], 6) if eos_emitted else None,
                        prompt_tokens=int(pids.shape[1]), prompt=prompt,
                        text=text, syntax_ok=m["syntax_ok"], semantic_ok=m["semantic_ok"]))
        if (k + 1) % 10 == 0:
            log("  timed BPE %d/%d" % (k + 1, len(rows)))
    return out


def timed_eval_compact(model, tok, rows, sym_ids, e2e_id, max_new=32):
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = set([e2e_id, eot, tok.eos_token_id, 128008])
    id2sym = {tid: T.SYMBOLS[k] for k, tid in enumerate(sym_ids)}
    out = []
    for k, r in enumerate(rows):
        prompt = chat_prefix(tok, T.P5_SYSTEM_PROMPT, r["user"])
        pids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        toks, taus, ttft = greedy_timed(model, pids, stop_ids, max_new)
        # content tokens: everything before a non-<E> stop token; <E> itself is kept
        content, ctaus = [], []
        for v, tau in zip(toks, taus):
            if v in stop_ids and v != e2e_id:
                break
            content.append(v)
            ctaus.append(tau)
            if v == e2e_id:
                break
        syms = [id2sym.get(v, "<BAD>") for v in content]
        m = T.eval_symbols(syms, r["dsl"])
        t_full = ctaus[-1] if ctaus else ttft
        onset_ok = (len(syms) >= K_ONSET and syms[0] == "<S>"
                    and syms[1] in T.TOKEN_ARMS and syms[2] in T.NAME_TOKENS)
        out.append(dict(id=r["id"], category=r["category"], n_tokens=len(content),
                        ttft_s=round(ttft, 6), t_full_s=round(t_full, 6),
                        tau_list=[round(x, 6) for x in ctaus],
                        symbols=syms,
                        tau_onset_s=round(ctaus[K_ONSET - 1], 6) if onset_ok else None,
                        onset_ok=onset_ok,
                        onset_arm=T.TOKEN_ARMS.get(syms[1]) if len(syms) > 1 else None,
                        onset_obj=T.NAME_TOKENS.get(syms[2]) if len(syms) > 2 else None,
                        prompt_tokens=int(pids.shape[1]), prompt=prompt,
                        syntax_ok=m["syntax_ok"], semantic_ok=m["semantic_ok"],
                        dsl=m["dsl"]))
        if (k + 1) % 10 == 0:
            log("  timed compact %d/%d" % (k + 1, len(rows)))
    return out


def summarize(res):
    n = len(res)
    by_cat = {}
    for cat in sorted(set(r["category"] for r in res)):
        rs = [r for r in res if r["category"] == cat]
        by_cat[cat] = dict(n=len(rs),
                           syntax_ok=round(sum(r["syntax_ok"] for r in rs) / len(rs), 4),
                           semantic_ok=round(sum(r["semantic_ok"] for r in rs) / len(rs), 4))
    toks = sorted(r["gen_tokens"] for r in res)
    def pct(v, p):
        return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return dict(n=n,
                syntax_ok=round(sum(r["syntax_ok"] for r in res) / n, 4),
                semantic_ok=round(sum(r["semantic_ok"] for r in res) / n, 4),
                exact_ok=round(sum(r.get("exact_ok", 0) for r in res) / n, 4),
                gen_tokens_mean=round(sum(toks) / n, 2),
                gen_tokens_median=float(pct(toks, 0.5)),
                gen_tokens_p95=float(pct(toks, 0.95)),
                gen_tokens_max=int(max(toks)),
                gen_tokens_min=int(min(toks)),
                by_category=by_cat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/tmp/p5_dsl_tok/data")
    ap.add_argument("--ckpt_dir", default="/tmp/p5_dsl_tok/ckpt_final")
    ap.add_argument("--out", default="/tmp/p5_dsl_tok/eval_out/p5_infer_results.json")
    ap.add_argument("--n_timed", type=int, default=12)  # per category -> 60
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_bpe", action="store_true")
    ap.add_argument("--skip_compact", action="store_true")
    ap.add_argument("--timed_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    test_rows = load_rows(os.path.join(args.data_dir, "test_p5.jsonl"))
    reserved = get_reserved_ids(tok, len(T.SYMBOLS))
    sym_ids = reserved[:len(T.SYMBOLS)]
    e2e_id = sym_ids[T.SYM2IDX["<E>"]]
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    log("test rows", len(test_rows), "sym_ids", len(sym_ids), "e2e", e2e_id, "eot", eot)

    # fixed 60 timing rows: 12 per category, sorted by id, fixed seed
    cats = sorted(set(r["category"] for r in test_rows))
    rng = random.Random(args.seed)
    timed_rows = []
    for cat in cats:
        pool = sorted([r for r in test_rows if r["category"] == cat], key=lambda r: r["id"])
        pick = rng.sample(pool, min(args.n_timed, len(pool)))
        timed_rows += sorted(pick, key=lambda r: r["id"])
    timed_rows.sort(key=lambda r: r["id"])
    log("timed rows:", len(timed_rows), "cats:", {c: sum(r["category"] == c for r in timed_rows) for c in cats})

    result = dict(meta=dict(ckpt_dir=args.ckpt_dir, bpe_dir=BPE_DIR, n_test=len(test_rows),
                            n_timed=len(timed_rows), seed=args.seed, k_onset=K_ONSET,
                            timed_ids=[r["id"] for r in timed_rows],
                            token_def_note="content tokens = generated tokens before model EOS; "
                                           "compact keeps the explicit <E> symbol as its last content token",
                            timing_note="batch=1, greedy, KV-cache; CUDA sync after each decode; "
                                        "tau_i = perf_counter() - t_start at sampling of token i; "
                                        "t_full = tau of last non-EOS content token"))

    if os.path.exists(args.out) and (args.skip_bpe or args.skip_compact or args.timed_only):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            old.update(result)
            result = old
            log("merged existing", args.out)
        except Exception as e:
            log("merge failed:", e)

    if not args.skip_bpe:
        log("loading BPE LoRA ...")
        t0 = time.time()
        bpe = load_bpe(tok)
        log("  loaded in %.1fs alloc=%.1fGB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9))
        if not args.timed_only:
            bpe_res, dt = eval_bpe_batch(bpe, tok, test_rows, bs=8, max_new=96)
            result["bpe_all"] = dict(answer_metrics=summarize(bpe_res), wall_s=round(dt, 1), results=bpe_res)
            log("BPE 200:", json.dumps({k: v for k, v in result["bpe_all"]["answer_metrics"].items()
                                        if k != "by_category"}))
        result["bpe_timed"] = timed_eval_bpe(bpe, tok, timed_rows)
        log("timed BPE done")
        del bpe
        gc.collect()
        torch.cuda.empty_cache()

    if not args.skip_compact:
        log("loading compact-token LoRA ...")
        t0 = time.time()
        comp, deltas = load_compact(tok, args.ckpt_dir, sym_ids)
        log("  loaded in %.1fs alloc=%.1fGB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9))
        if not args.timed_only:
            c_res, dt = eval_compact_batch(comp, tok, test_rows, sym_ids, e2e_id, bs=16, max_new=32)
            result["compact_all"] = dict(answer_metrics=summarize(c_res), wall_s=round(dt, 1), results=c_res)
            log("COMPACT 200:", json.dumps({k: v for k, v in result["compact_all"]["answer_metrics"].items()
                                            if k != "by_category"}))
        comp_timed = timed_eval_compact(comp, tok, timed_rows, sym_ids, e2e_id)
        result["compact_timed"] = comp_timed
        ok = [r for r in comp_timed if r["onset_ok"]]
        result["compact_timed_onset"] = dict(n=len(ok), onset_ok_rate=round(len(ok) / len(comp_timed), 4),
                                             tau_onset_mean=round(sum(r["tau_onset_s"] for r in ok) / max(1, len(ok)), 6),
                                             tau_onset_median=sorted(r["tau_onset_s"] for r in ok)[len(ok) // 2] if ok else None,
                                             ttft_mean=round(sum(r["ttft_s"] for r in comp_timed) / len(comp_timed), 6),
                                             t_full_mean=round(sum(r["t_full_s"] for r in comp_timed) / len(comp_timed), 6))
        log("timed compact done:", json.dumps(result["compact_timed_onset"]))
        del comp
        gc.collect()
        torch.cuda.empty_cache()

    if "bpe_timed" in result:
        bt = result["bpe_timed"]
        tt = sorted(r["t_full_s"] for r in bt)
        ttft = sorted(r["ttft_s"] for r in bt)
        nt = sorted(r["n_tokens"] for r in bt)
        result["bpe_timed_summary"] = dict(
            n=len(bt),
            n_tokens_mean=round(sum(nt) / len(nt), 2), n_tokens_median=float(nt[len(nt) // 2]),
            n_tokens_p95=float(nt[int(round(0.95 * (len(nt) - 1)))]), n_tokens_max=int(nt[-1]),
            ttft_mean=round(sum(ttft) / len(ttft), 6), ttft_median=float(ttft[len(ttft) // 2]),
            t_full_mean=round(sum(tt) / len(tt), 6), t_full_median=float(tt[len(tt) // 2]),
            t_full_p95=float(tt[int(round(0.95 * (len(tt) - 1)))]), t_full_max=float(tt[-1]))
    if "compact_timed" in result:
        ct = result["compact_timed"]
        tt = sorted(r["t_full_s"] for r in ct)
        nt = sorted(r["n_tokens"] for r in ct)
        tos = sorted(r["tau_onset_s"] for r in ct if r["onset_ok"])
        result["compact_timed_summary"] = dict(
            n=len(ct),
            n_tokens_mean=round(sum(nt) / len(nt), 2), n_tokens_median=float(nt[len(nt) // 2]),
            n_tokens_p95=float(nt[int(round(0.95 * (len(nt) - 1)))]), n_tokens_max=int(nt[-1]),
            ttft_mean=round(sum(r["ttft_s"] for r in ct) / len(ct), 6),
            ttft_median=float(sorted(r["ttft_s"] for r in ct)[len(ct) // 2]),
            t_full_mean=round(sum(tt) / len(tt), 6), t_full_median=float(tt[len(tt) // 2]),
            t_full_p95=float(tt[int(round(0.95 * (len(tt) - 1)))]), t_full_max=float(tt[-1]),
            tau_onset_mean=round(sum(tos) / len(tos), 6) if tos else None,
            tau_onset_median=float(tos[len(tos) // 2]) if tos else None)
        log("compact_timed_summary:", json.dumps(result["compact_timed_summary"]))
    if "bpe_timed_summary" in result:
        log("bpe_timed_summary:", json.dumps(result["bpe_timed_summary"]))

    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    log("SAVED", args.out)


if __name__ == "__main__":
    main()
