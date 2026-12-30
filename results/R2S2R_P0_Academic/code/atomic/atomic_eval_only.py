# -*- coding: utf-8 -*-
"""Eval-only pass for atomic DSL using saved ckpt_atomic (no retraining)."""
import os
import sys
import json
import time
import gc

sys.path.insert(0, "/data/tangzh/atomic_dsl_work")
import atomic_sft as S
import atomic_dsl as A
import p5_tokens as T
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoTokenizer

t0 = time.time()
ck_dir = os.path.join(S.WORK, "ckpt_atomic")
assert os.path.exists(os.path.join(ck_dir, "adapter_config.json")), "missing adapter_config.json"

tok = AutoTokenizer.from_pretrained(S.MODEL_DIR, local_files_only=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
d_brl = load_file(os.path.join(S.BRL_CKPT, "p5_token_deltas.safetensors"))
sym_ids_brl = d_brl["sym_ids"].tolist()
maps = A.build_maps(tok, sym_ids_brl)
S.MAPS = maps

sft_rows, orig_test, new_test, dstats = S.build_sft_data()
print("[EVAL] data stats:", json.dumps(dstats), flush=True)
assert len(orig_test) == 200 and len(new_test) == 200

m_reload = S.load_model_clean(ck_dir, os.path.join(S.BRL_CKPT, "p5_token_deltas.safetensors"))
reload_ev = dict(
    orig200=S.evaluate_atomic_model(m_reload, tok, orig_test, maps, "atomic_reload_orig200"),
    new200=S.evaluate_atomic_model(m_reload, tok, new_test, maps, "atomic_reload_new200"),
)
print("[EVAL] reload orig model_only:", json.dumps(reload_ev["orig200"]["model_only"], ensure_ascii=False)[:400], flush=True)
print("[EVAL] reload new model_only:", json.dumps(reload_ev["new200"]["model_only"], ensure_ascii=False)[:400], flush=True)
print("[EVAL] reload with_rule orig/new:", reload_ev["orig200"]["with_rule"]["semantic"], reload_ev["new200"]["with_rule"]["semantic"], flush=True)
with open(os.path.join(S.WORK, "atomic_reload_partial.json"), "w", encoding="utf-8") as f:
    json.dump(reload_ev, f, ensure_ascii=False)
del m_reload
gc.collect()
import torch
torch.cuda.empty_cache()

base_i, sym_i = S.bake_base_with_deltas(os.path.join(S.INIT_CKPT, "p5_token_deltas.safetensors"))
m_init = PeftModel.from_pretrained(base_i, S.INIT_CKPT)
m_init.eval()
m_init.config.use_cache = True
base_rows = {}
for name, rows in (("orig200", orig_test), ("new200", new_test)):
    sy_list = S.run_cb_legacy(m_init, tok, [S.build_prompt_ids(tok, r["user"]) for r in rows], sym_i, max_new=28)
    brows = []
    for r, sy in zip(rows, sy_list):
        mm = T.eval_symbols(sy, r["dsl"])
        brows.append(dict(id=r["id"], category=r["category"], syntax=bool(mm["syntax_ok"]), semantic=bool(mm["semantic_ok"]), exact=bool(mm["exact_ok"]), n_tokens=len(sy)))
    base_rows[name] = dict(summary=S.summarize(brows), rows=brows)
    print(f"[INIT CLEAN {name}]", json.dumps(base_rows[name]["summary"], ensure_ascii=False)[:300], flush=True)
    with open(os.path.join(S.WORK, "atomic_base_partial.json"), "w", encoding="utf-8") as f:
        json.dump(base_rows, f, ensure_ascii=False)


def binomtest_two_sided_half(w, l):
    from math import comb
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    prob = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * prob)


mcn_out = {}
for name in ("orig200", "new200"):
    for kind in ("model_only", "with_rule"):
        b_ok = [r["semantic"] for r in base_rows[name]["rows"]]
        a_ok = [r["semantic"] for r in reload_ev[name][kind + "_rows"]]
        assert len(b_ok) == len(a_ok) == 200
        win = sum(1 for x, y in zip(b_ok, a_ok) if (not x) and y)
        lose = sum(1 for x, y in zip(b_ok, a_ok) if x and (not y))
        p = binomtest_two_sided_half(win, lose)
        mcn_out[f"{name}__{kind}_vs_init"] = dict(new_win=win, new_lose=lose, p=p)

out = dict(
    method="Atomic-integer coordinate tokens (u = round(10*v_cm) + 500 mapped to Llama native single BPE integer token 'u'), 25 structural tokens reused, official T.eval_symbols scoring. LoRA-only SFT on top of BRL LoRA + BRL deltas pre-baked into base weights (no runtime hooks).",
    bias=A.BIAS, n_int_tokens=len(maps["tid_to_u"]), n_struct_tokens=len(maps["struct_s2t"]),
    train_data_stats=dstats, lr=4e-5, numeric_loss_weight=2.0, epochs=1,
    reload_clean=reload_ev, baseline_init_clean_reload=base_rows, mcnemar_reload_vs_init=mcn_out,
    eval_only=True,
    note="Adapter trained for full 763 steps and saved to ckpt_atomic; metrics below are from a fresh independent clean-reload evaluation process (no hooks, deltas pre-baked).",
    wall_s=round(time.time() - t0, 1),
)
with open(os.path.join(S.WORK, "atomic_dsl_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("ATOMIC EVAL DONE", json.dumps(mcn_out), "wall_s=", out["wall_s"], flush=True)
