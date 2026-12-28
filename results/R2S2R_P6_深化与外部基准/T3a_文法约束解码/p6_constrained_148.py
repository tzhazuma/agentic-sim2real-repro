# -*- coding: utf-8 -*-
"""P6 Task 3a: grammar-constrained vs unconstrained greedy decoding on compact-token model (148 GPU0, inference only)."""
import os, sys, json, time, copy
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from safetensors.torch import load_file

sys.path.insert(0, "/tmp/p5_dsl_tok/scripts")
import p5_tokens as T

MODEL_PATH = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
ADAPTER = "/tmp/p5_dsl_tok/ckpt_final_stable"


def chat_prefix(tok, sys_prompt, user_text):
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def clone_decoder(d):
    # TokenDecoder attributes: use deepcopy for exact isolation (small object)
    return copy.deepcopy(d)


def legal_pick(dec, sym_ids, logits_row, id2sym):
    """Pick argmax token among those that keep TokenDecoder valid. Returns (chosen_token_id, mask_ms)."""
    t0 = time.perf_counter()
    vocab_logits = torch.tensor([float(logits_row[tid]) for tid in sym_ids])
    order = torch.argsort(vocab_logits, descending=True).tolist()
    chosen_tid = None
    mask_ms = (time.perf_counter() - t0) * 1000.0
    # fast path: top-1 already legal -> skip deepcopy of others
    for rank, k in enumerate(order):
        tid = sym_ids[k]
        sym = id2sym[tid]
        if sym == "<E>":
            # <E> legal only if current decoder state accepts <E> cleanly
            pass
        d2 = clone_decoder(dec)
        prev_state = getattr(d2, "state", None)
        try:
            d2.feed(sym)
            # reject tolerated stray in START (state START and still not cur)
            if getattr(d2, "error", None):
                continue
            if prev_state == "START" and sym != "<S>":
                continue
            chosen_tid = tid
            break
        except Exception:
            continue
    t1 = time.perf_counter()
    return chosen_tid, (t1 - t0) * 1000.0, rank


def greedy_loop(model, prompt_ids, stop_ids, max_new_tokens, constrained, sym_ids, id2sym):
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    e2e_id = sym_ids[T.SYM2IDX["<E>"]]
    model.eval()
    mask_ms_total = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dec = T.TokenDecoder() if constrained else None
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        logits = out.logits[0, -1, :]
        past = out.past_key_values
        taus = []
        gen_ids = []
        for step in range(max_new_tokens):
            if constrained:
                if step == 0:
                    # must start with <S>? model might start with <S>; legality filter handles it
                    pass
                tid, ms, _rank = legal_pick(dec, sym_ids, logits.float().cpu().numpy(), id2sym)
                mask_ms_total += ms
                torch.cuda.synchronize()
                # sync timestamp AFTER mask computation to include mask cost in per-token timeline
                taus.append(time.perf_counter() - t0)
                gen_ids.append(tid)
                # feed real decoder with chosen symbol
                dec.feed(id2sym[tid])
                if tid in stop_ids or dec.done:
                    break
            else:
                tid = int(torch.argmax(logits, dim=-1).item())
                torch.cuda.synchronize()
                taus.append(time.perf_counter() - t0)
                gen_ids.append(tid)
                if tid in stop_ids:
                    break
            if step < max_new_tokens - 1:
                inp = torch.tensor([[tid]], dtype=torch.long, device=device)
                out = model(input_ids=inp, past_key_values=past, use_cache=True)
                logits = out.logits[0, -1, :]
                past = out.past_key_values
    # compute t_full and syms
    content_ids = []; t_full = 0.0; syms = []
    for v, tv in zip(gen_ids, taus):
        if v == e2e_id:
            content_ids.append(v); syms.append("<E>"); t_full = tv; break
        if v in stop_ids:
            break
        content_ids.append(v); syms.append(id2sym.get(v, "<BAD>")); t_full = tv
    return dict(gen_tokens=len(content_ids), t_full_s=t_full, ttft_s=taus[0] if taus else 0.0,
                mask_ms_total=round(mask_ms_total, 2), syms=syms, taus=taus)


def main():
    t_all = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, ADAPTER)
    d = load_file(os.path.join(ADAPTER, "p5_token_deltas.safetensors"))
    sym_ids = d["sym_ids"].tolist()
    with torch.no_grad():
        emb = model.get_input_embeddings().weight.data
        head = model.get_output_embeddings().weight.data
        emb[sym_ids] += d["embed_delta"].to(emb.dtype).cuda()
        head[sym_ids] += d["head_delta"].to(head.dtype).cuda()
    model.eval(); model.config.use_cache = True
    id2sym = {tid: T.SYMBOLS[k] for k, tid in enumerate(sym_ids)}
    e2e_id = sym_ids[T.SYM2IDX["<E>"]]
    eot_id = int(tok.convert_tokens_to_ids("<|eot_id|>"))
    stop_ids = list({e2e_id, eot_id, int(tok.eos_token_id)})

    rows = [json.loads(l) for l in open("/tmp/p5_dsl_tok/data/test_p5.jsonl", encoding="utf-8") if l.strip()]
    out = {"unconstrained": [], "constrained": []}
    peak_gb = 0.0
    for idx, r in enumerate(rows):
        ptxt = chat_prefix(tok, T.P5_SYSTEM_PROMPT, r["user"])
        p_ids = tok([ptxt], add_special_tokens=False)["input_ids"][0]
        if tok.bos_token_id is not None and (not p_ids or p_ids[0] != tok.bos_token_id):
            p_ids = [tok.bos_token_id] + p_ids
        for mode, cflag in (("unconstrained", False), ("constrained", True)):
            g = greedy_loop(model, p_ids, stop_ids, 32, cflag, sym_ids, id2sym)
            m = T.eval_symbols(g["syms"], r["dsl"])
            out[mode].append(dict(id=r["id"], category=r["category"], n_tokens=g["gen_tokens"],
                                  t_full_s=round(g["t_full_s"], 5), ttft_s=round(g["ttft_s"], 5),
                                  mask_ms_total=g["mask_ms_total"],
                                  syntax_ok=bool(m["syntax_ok"]), semantic_ok=bool(m["semantic_ok"]),
                                  exact_ok=bool(m["exact_ok"]), syms=g["syms"], dsl=m["dsl"], err=m["error"]))
        peak_gb = max(peak_gb, torch.cuda.max_memory_allocated() / 1e9)
        if (idx + 1) % 40 == 0:
            print(f"done {idx+1}/{len(rows)} peak_alloc={peak_gb:.2f}GB elapsed={time.time()-t_all:.0f}s", flush=True)

    summary = {}
    for mode in ("unconstrained", "constrained"):
        rs = out[mode]
        n = len(rs)
        summary[mode] = dict(
            n=n, syntax_ok=round(sum(x["syntax_ok"] for x in rs) / n, 4),
            semantic_ok=round(sum(x["semantic_ok"] for x in rs) / n, 4),
            exact_ok=round(sum(x["exact_ok"] for x in rs) / n, 4),
            tok_mean=round(float(np.mean([x["n_tokens"] for x in rs])), 3),
            t_full_mean_s=round(float(np.mean([x["t_full_s"] for x in rs])), 4),
            t_full_median_s=round(float(np.median([x["t_full_s"] for x in rs])), 4),
            ttft_mean_s=round(float(np.mean([x["ttft_s"] for x in rs])), 4),
            mask_ms_per_item_mean=round(float(np.mean([x["mask_ms_total"] for x in rs])), 2),
        )
    out["summary"] = summary
    out["peak_alloc_gb"] = round(peak_gb, 3)
    json.dump(out, open("/tmp/p5_dsl_tok/p6_constrained_results.json", "w"), ensure_ascii=False)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    print("PEAK ALLOC GB", round(peak_gb, 3), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
