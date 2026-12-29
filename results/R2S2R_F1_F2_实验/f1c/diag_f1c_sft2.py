# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", "/data/tangzh/hf")

import sys, json
sys.path.insert(0, "/data/tangzh/f12_work/peft_only")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from safetensors.torch import load_file

sys.path.insert(0, "/data/tangzh/f12_work")
sys.path.insert(0, "/data/tangzh/f12_models/scripts")
sys.path.insert(0, "/data/tangzh/f12_work/f1c2")

import f1c_sft2 as S
import p5_tokens as T
from train_p5_tok_148 import TokenDeltaAdapter

MODEL_DIR = S.MODEL_DIR
INIT_CKPT = S.INIT_CKPT
CK = "/data/tangzh/f12_work/f1c2/ckpt_sft2"
DATA_DIR = S.DATA_DIR

for name in ("adapter_config.json",):
    for d in (INIT_CKPT, CK):
        p = os.path.join(d, name)
        if os.path.exists(p):
            print("CFG", p, open(p).read()[:1200], flush=True)
print("FILES INIT:", os.listdir(INIT_CKPT), flush=True)
print("FILES CK:", os.listdir(CK), flush=True)

d_init = load_file(os.path.join(INIT_CKPT, "p5_token_deltas.safetensors"))
d_new = load_file(os.path.join(CK, "p5_token_deltas.safetensors"))
sym_ids = d_new["sym_ids"].tolist()
print("sym_ids match:", d_init["sym_ids"].tolist() == sym_ids, "n sym:", len(sym_ids))
print("embed_delta diff norm:", float((d_new["embed_delta"].float() - d_init["embed_delta"].float()).norm()),
      "norm new:", float(d_new["embed_delta"].float().norm()), flush=True)
print("head_delta diff norm:", float((d_new["head_delta"].float() - d_init["head_delta"].float()).norm()),
      "norm new:", float(d_new["head_delta"].float().norm()), flush=True)

lora_ck = load_file(os.path.join(CK, "adapter_model.safetensors"))
lora_init = load_file(os.path.join(INIT_CKPT, "adapter_model.safetensors"))
print("lora ck keys n:", len(lora_ck), "sample:", list(lora_ck.keys())[:5], flush=True)
diffs = {k: float((lora_ck[k].float() - lora_init[k].float()).abs().max()) for k in lora_ck if k in lora_init}
mx = sorted(diffs.items(), key=lambda x: -x[1])[:8]
print("max lora changes vs INIT:", mx, flush=True)

orig_test = [json.loads(l) for l in open(os.path.join(DATA_DIR, "test_p5.jsonl"), encoding="utf-8")]
new_test = [json.loads(l) for l in open("/data/tangzh/f12_work/f1c/new_test_200.jsonl", encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

# Method A: reconstruct exact training setup (base + INIT Peft + TokenDeltaAdapter hooks loaded with trained weights + LoRA weights from CK)
base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
print("tie_word_embeddings:", base.config.tie_word_embeddings, "emb ptr == head ptr:", base.get_input_embeddings().weight.data_ptr() == base.get_output_embeddings().weight.data_ptr(), flush=True)
model = PeftModel.from_pretrained(base, INIT_CKPT, is_trainable=True)
deltas = TokenDeltaAdapter(model, sym_ids)
deltas.to("cuda")
with torch.no_grad():
    deltas.embed_delta.data.copy_(d_new["embed_delta"].to(deltas.embed_delta.device))
    deltas.head_delta.data.copy_(d_new["head_delta"].to(deltas.head_delta.device))
# load trained LoRA state dict into model (strict=False for adapters)
from peft import set_peft_model_state_dict
set_peft_model_state_dict(model, lora_ck)
model.eval()

# only evaluate handoff rows (40) + sample of others to be fast
ho_o = [r for r in orig_test if r["category"] == "handoff"]
ho_n = [r for r in new_test if r["category"] == "handoff"]
sub_o = ho_o + orig_test[:20]
sub_n = ho_n + new_test[:20]
a_o, _ = S.evaluate_set(model, tok, sub_o, sym_ids, "A_hook_initlora_handoff")
a_n, _ = S.evaluate_set(model, tok, sub_n, sym_ids, "A_hook_initlora_handoff_new")
del model, base, deltas
torch.cuda.empty_cache()

# Method B on pure init + updated LoRA only (what PeftModel saves)
base2 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
m2 = PeftModel.from_pretrained(base2, CK)
m2.eval()
d = d_new
with torch.no_grad():
    emb = m2.get_input_embeddings().weight.data
    head = m2.get_output_embeddings().weight.data
    print("emb shape", tuple(emb.shape), "d shape", tuple(d["embed_delta"].shape), "head shape", tuple(head.shape), flush=True)
    emb[sym_ids] += d["embed_delta"].to(emb.dtype).to(emb.device)
    head[sym_ids] += d["head_delta"].to(head.dtype).to(head.device)
b_o, rows_bo = S.evaluate_set(m2, tok, sub_o, sym_ids, "B_reload_handoff")
b_n, rows_bn = S.evaluate_set(m2, tok, sub_n, sym_ids, "B_reload_handoff_new")
for r in rows_bo[:8]:
    print("B orig fail sample:", r["instruction"][:60], "pred=", r["pred_dsl"][:120].replace("\n", " | "), "gt=", r["gt_dsl"][:120].replace("\n", " | "), flush=True)
out = {"A_hook_reload": {"sub_o": a_o, "sub_n": a_n}, "B_weight_add_reload": {"sub_o": b_o, "sub_n": b_n}}
json.dump(out, open("/data/tangzh/f12_work/f1c2/diag_sft2_load.json", "w"), ensure_ascii=False, indent=2)
print("DIAG DONE", flush=True)
