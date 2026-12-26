import os, sys, json, time
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
sys.path.insert(0, "/tmp/r2s2r_vlm_lora_148")
import train_and_eval_148 as T

SRC = "/tmp/r2s2r_vlm_lora_148/lora_adapter/adapter_model.safetensors"
DST_DIR = "/tmp/r2s2r_vlm_lora_148/lora_adapter_bf16"
os.makedirs(DST_DIR, exist_ok=True)
sd = load_file(SRC)
print("n tensors", len(sd), "dtypes", set(str(v.dtype) for v in sd.values()), "params", sum(v.numel() for v in sd.values()))
sd16 = {k: v.to(torch.bfloat16) for k, v in sd.items()}
save_file(sd16, os.path.join(DST_DIR, "adapter_model.safetensors"))
import shutil
shutil.copy("/tmp/r2s2r_vlm_lora_148/lora_adapter/adapter_config.json", os.path.join(DST_DIR, "adapter_config.json"))
print("bf16 adapter size MB: %.1f" % (os.path.getsize(os.path.join(DST_DIR, "adapter_model.safetensors")) / 1e6))
# max error of cast
mx = max((sd[k].float() - sd16[k].float()).abs().max().item() for k in sd)
print("max cast abs diff: %.3e" % mx)

# verify: load base + bf16 adapter, regenerate first 2 val samples, compare to fp32 eval outputs
MODEL = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
val_rows = T.load_rows("/tmp/r2s2r_vlm_lora_148/data/val_dsl.jsonl")[:4]
ref = [json.loads(l) for l in open("/tmp/r2s2r_vlm_lora_148/eval/lora_val_outputs.jsonl", encoding="utf-8")][:4]
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True).to("cuda")
model = PeftModel.from_pretrained(base, DST_DIR)
model.eval(); model.config.use_cache = True
tok.padding_side = "left"
prompts = [T.chat_prefix(tok, r["user"]) for r in val_rows]
enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
with torch.no_grad():
    gen = model.generate(input_ids=enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(),
                         max_new_tokens=96, do_sample=False, eos_token_id=[tok.eos_token_id], pad_token_id=tok.eos_token_id)
in_len = enc["input_ids"].shape[1]
for i, r in enumerate(val_rows):
    out = tok.decode(gen[i, in_len:], skip_special_tokens=True).strip()
    print("sample", i, r["id"], "match_fp32_eval:", out == ref[i]["raw"], "| out:", repr(out[:90]))
print("VERIFY DONE")
