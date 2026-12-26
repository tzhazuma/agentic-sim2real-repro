# -*- coding: utf-8 -*-
"""Re-evaluate GPT token models after fixing KV-cache bug in generate() (prefix cache was None).

Loads trained ckpts + tokenizers, recomputes greedy generation metrics, latency and test preds,
updates out/results_149.json and rewrites out/pred_seqs_eval.npz (without DP entries; DP v2 adds its own).
"""
import os, sys, json, time
import numpy as np
import torch

ROOT = "/tmp/r2s2r_149_diff"
sys.path.insert(0, ROOT)
from models_def import (CausalGPT, UniformBinTokenizer, VQTokenizer, TRAJ_LEN, ACTION_DIM, count_params)

dev = "cuda"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
d = np.load(os.path.join(ROOT, "data", "expert_full.npz"))
seq_tr = d["seq_train"].astype(np.float32)
seq_va = d["seq_val"].astype(np.float32)
seq_ex = d["seq_extra"].astype(np.float32)
cond_tr = d["cond_train"].astype(np.float32)
cond_va = d["cond_val"].astype(np.float32)
cond_ex = d["cond_extra"].astype(np.float32)
cond_mean = d["cond_mean"].astype(np.float32)
cond_std = d["cond_std"].astype(np.float32)
act_mean = seq_tr.reshape(-1, ACTION_DIM).mean(0).astype(np.float32)
act_std = np.maximum(seq_tr.reshape(-1, ACTION_DIM).std(0), 0.02).astype(np.float32)
x_tr = ((seq_tr - act_mean) / act_std).astype(np.float32)
x_va = ((seq_va - act_mean) / act_std).astype(np.float32)
c_va = ((cond_va - cond_mean) / cond_std).astype(np.float32)
cond_test = np.concatenate([cond_va, cond_ex], 0)
seq_test_expert = np.concatenate([seq_va, seq_ex], 0)
x_te = ((seq_test_expert - act_mean) / act_std).astype(np.float32)
c_te = ((cond_test - cond_mean) / cond_std).astype(np.float32)
Cva = torch.tensor(c_va, device=dev)
Cte = torch.tensor(c_te, device=dev)
N_VA, N_TE = len(Cva), len(Cte)

with open(os.path.join(ROOT, "out", "results_149.json")) as f:
    RES = json.load(f)
with open(os.path.join(ROOT, "out", "tokenizers.json")) as f:
    tj = json.load(f)


def bench_ms(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def to_raw(x_norm):
    return x_norm * act_std[None, None, :] + act_mean[None, None, :]


old = np.load(os.path.join(ROOT, "out", "pred_seqs.npz"))
pred_out = {k: old[k] for k in ["cond_test", "seq_test_expert", "expert", "bc_mlp"]}
for k in old.files:
    if k.startswith("oracle_"):
        pred_out[k] = old[k]

TORCH_CFG = ["v1_b16", "v1_b64", "vq_c1_k256", "vq_c4_k256", "vq_c4_k64"]
for cfg in TORCH_CFG:
    if tj[cfg]["type"] == "uniform_bin":
        tok = UniformBinTokenizer.from_state_dict(tj[cfg])
    else:
        tok = VQTokenizer.from_state_dict(tj[cfg])
    ck = torch.load(os.path.join(ROOT, "ckpts", f"gpt_{cfg}.pt"), map_location=dev, weights_only=False)
    g = CausalGPT(ck["config"]["vocab_size"], d_model=ck["config"]["d_model"], n_layer=ck["config"]["n_layer"],
                  n_head=ck["config"]["n_head"], max_tokens=600, n_prefix=5).to(dev)
    g.load_state_dict(ck["state_dict"]); g.eval()
    ids_va = torch.tensor(tok.encode(x_va), device=dev)
    ids_te = tok.encode(x_te)
    L = ids_va.shape[1]
    with torch.no_grad():
        lv = g(Cva, ids_va)
        val_nll = float(torch.nn.functional.cross_entropy(lv.reshape(-1, tok.vocab_size), ids_va.reshape(-1)))
        val_acc = float((lv.argmax(-1) == ids_va).float().mean())
        gen_va = g.generate(Cva, L, temperature=0.0)
    gen_va_np = gen_va.cpu().numpy()
    ids_va_np = ids_va.cpu().numpy()
    tok_acc_gen = float((gen_va_np == ids_va_np).mean())
    seq_exact = float((gen_va_np == ids_va_np).all(axis=1).mean())
    dec_va = tok.decode(gen_va_np)
    gen_va_mse_norm = float(((dec_va - x_va) ** 2).mean())
    gen_va_mse_phys = float(((to_raw(dec_va) - seq_va) ** 2).mean())
    ttft = bench_ms(lambda: g.generate(Cva[:1], 1), warmup=10, iters=50)
    iters_full = 20 if L <= 80 else 5
    full_lat = bench_ms(lambda: g.generate(Cva[:1], L), warmup=2, iters=iters_full)
    per_tok = (full_lat - ttft) / max(1, L - 1)
    # batched test preds
    pred_list = []
    with torch.no_grad():
        for s in range(0, N_TE, 64):
            gte = g.generate(Cte[s:s + 64], L, temperature=0.0)
            pred_list.append(gte.cpu().numpy())
    ids_gen_te = np.concatenate(pred_list, 0)
    dec_te = tok.decode(ids_gen_te)
    pred_out[cfg] = to_raw(dec_te).astype(np.float32)
    # test-set generated token accuracy vs ground-truth tokens
    test_tok_acc = float((ids_gen_te == ids_te).mean())
    RES["tokenizers"][cfg].update({
        "val_token_nll": val_nll, "val_token_acc_teacher_forcing": val_acc,
        "val_token_acc_greedy_gen": tok_acc_gen, "val_seq_exact_match_greedy": seq_exact,
        "test_token_acc_greedy_gen": test_tok_acc,
        "val_gen_mse_norm": gen_va_mse_norm, "val_gen_mse_phys": gen_va_mse_phys,
        "ttft_ms_b1": round(ttft, 3), "full_gen_ms_per_traj_b1": round(full_lat, 3),
        "per_token_ms_b1": round(per_tok, 3),
        "generation": "greedy temperature=0, KV cache (prefix cached), eager PyTorch, batch=1 timing",
        "kv_cache_note": "re-evaluated after fixing GPTBlock cache return in generate(); weights unchanged",
    })
    print(f"{cfg:12s} L {L:3d} TFacc {val_acc:.4f} genacc {tok_acc_gen:.4f} exact {seq_exact:.3f} "
          f"gen_mse {gen_va_mse_norm:.4f} ttft {ttft:.2f}ms full {full_lat:.1f}ms ({per_tok:.2f}ms/tok) test_gen_acc {test_tok_acc:.4f}", flush=True)
    del g
    torch.cuda.empty_cache()

RES["latency_summary_ms_per_traj_b1"].update({f"gpt_{cfg}": RES["tokenizers"][cfg]["full_gen_ms_per_traj_b1"] for cfg in TORCH_CFG})
with open(os.path.join(ROOT, "out", "results_149.json"), "w") as f:
    json.dump(RES, f, indent=2)
np.savez(os.path.join(ROOT, "out", "pred_seqs_eval.npz"), **pred_out)
print("saved results_149.json and pred_seqs_eval.npz; keys:", list(pred_out.keys()))
print("GPT_EVAL_DONE")
