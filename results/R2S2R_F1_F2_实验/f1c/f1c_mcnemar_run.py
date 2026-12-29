# -*- coding: utf-8 -*-
import os, sys, json, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, "/data/tangzh/f12_work/peft_only")
sys.path.insert(0, "/data/tangzh/f12_work")
sys.path.insert(0, "/data/tangzh/f12_models/scripts")
sys.path.insert(0, "/data/tangzh/f12_work/f1c2")

from transformers import AutoTokenizer
from safetensors.torch import load_file
import f1c_sft2 as S

OUT = "/data/tangzh/f12_work/f1c_soup"
new_test = [json.loads(l) for l in open("/data/tangzh/f12_work/f1c/new_test_200.jsonl", encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(S.MODEL_DIR, local_files_only=True)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token

sym_ids = load_file(os.path.join(OUT, "ck_pure_init_B", "p5_token_deltas.safetensors"))["sym_ids"].tolist()
res = {}
for tag in ("ck_pure_init_B", "ck_pure_brl_B"):
    m = S.load_fresh(os.path.join(OUT, tag), sym_ids)
    s, rows = S.evaluate_set(m, tok, new_test, sym_ids, f"mcn_{tag}_new200")
    res[tag] = dict(summary={k: v for k, v in s.items() if k != "failures"}, rows=[dict(id=r["id"], success=bool(r["semantic_ok"]), syntax=bool(r["syntax_ok"]), n_tokens=r["n_tokens"]) for r in rows])
    del m
    torch.cuda.empty_cache()
json.dump(res, open(os.path.join(OUT, "f1c_paired_rows.json"), "w"), ensure_ascii=False, indent=2)
print("MCN ROWS SAVED", flush=True)
