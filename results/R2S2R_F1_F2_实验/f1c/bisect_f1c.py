# -*- coding: utf-8 -*-
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, "/data/tangzh/f12_work/peft_only")
sys.path.insert(0, "/data/tangzh/f12_work")
sys.path.insert(0, "/data/tangzh/f12_models/scripts")
sys.path.insert(0, "/data/tangzh/f12_work/f1c2")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from safetensors.torch import load_file
import f1c_sft2 as S
import run_f1c as G
from train_p5_tok_148 import TokenDeltaAdapter

out = {}
tok = AutoTokenizer.from_pretrained(S.MODEL_DIR, local_files_only=True)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
orig_test = [json.loads(l) for l in open(os.path.join(S.DATA_DIR, "test_p5.jsonl"), encoding="utf-8")]
new_test = [json.loads(l) for l in open("/data/tangzh/f12_work/f1c/new_test_200.jsonl", encoding="utf-8")]
ho_o = [r for r in orig_test if r["category"] == "handoff"]
ho_n = [r for r in new_test if r["category"] == "handoff"]
sym_ids = S.G.NUM_SYMS if False else None

d0 = load_file(os.path.join(S.INIT_CKPT, "p5_token_deltas.safetensors"))
sym_ids = d0["sym_ids"].tolist()

# Baseline check: clean INIT_CKPT load_fresh
mb = S.load_fresh(S.INIT_CKPT, sym_ids)
b_o, _ = S.evaluate_set(mb, tok, ho_o, sym_ids, "INIT_baseline_ho_o")
b_n, _ = S.evaluate_set(mb, tok, ho_n, sym_ids, "INIT_baseline_ho_n")
out["init_ho"] = dict(orig=b_o["semantic"], new=b_n["semantic"])
del mb
torch.cuda.empty_cache()

# Now load SFT2 saved ck via load_fresh and test ablations on handoff subsets
ms = S.load_fresh(S.WORK + "/ckpt_sft2", sym_ids)
s_o, _ = S.evaluate_set(ms, tok, ho_o, sym_ids, "SFT2_saved_ho_o")
s_n, _ = S.evaluate_set(ms, tok, ho_n, sym_ids, "SFT2_saved_ho_n")
out["sft2_saved_ho"] = dict(orig=s_o["semantic"], new=s_n["semantic"])

# Swap in d0 deltas (remove current delta then add d0) on SFT2 LoRA model
d_new = load_file(os.path.join(S.WORK + "/ckpt_sft2/p5_token_deltas.safetensors"))
with torch.no_grad():
    emb = ms.get_input_embeddings().weight.data
    head = ms.get_output_embeddings().weight.data
    emb[sym_ids] += (d0["embed_delta"] - d_new["embed_delta"]).to(emb.dtype).to(emb.device)
    head[sym_ids] += (d0["head_delta"] - d_new["head_delta"]).to(head.dtype).to(head.device)
s_o_d0, _ = S.evaluate_set(ms, tok, ho_o, sym_ids, "SFT2lora_d0delta_ho_o")
s_n_d0, _ = S.evaluate_set(ms, tok, ho_n, sym_ids, "SFT2lora_d0delta_ho_n")
out["sft2lora_d0delta_ho"] = dict(orig=s_o_d0["semantic"], new=s_n_d0["semantic"])
del ms
torch.cuda.empty_cache()

# Reverse: INIT LoRA + SFT2 deltas
mi = S.load_fresh(S.INIT_CKPT, sym_ids)
with torch.no_grad():
    emb = mi.get_input_embeddings().weight.data
    head = mi.get_output_embeddings().weight.data
    emb[sym_ids] += (d_new["embed_delta"] - d0["embed_delta"]).to(emb.dtype).to(emb.device)
    head[sym_ids] += (d_new["head_delta"] - d0["head_delta"]).to(head.dtype).to(head.device)
i_o_dn, _ = S.evaluate_set(mi, tok, ho_o, sym_ids, "INITlora_sft2delta_ho_o")
i_n_dn, _ = S.evaluate_set(mi, tok, ho_n, sym_ids, "INITlora_sft2delta_ho_n")
out["initlora_sft2delta_ho"] = dict(orig=i_o_dn["semantic"], new=i_n_dn["semantic"])
del mi
torch.cuda.empty_cache()

print("BISECT RESULT:", json.dumps(out), flush=True)
json.dump(out, open("/data/tangzh/f12_work/f1c2/bisect_ho.json", "w"), indent=2)
