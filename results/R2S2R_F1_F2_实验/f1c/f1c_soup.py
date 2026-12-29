# -*- coding: utf-8 -*-
import os, sys, json, time, gc, shutil
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/data/tangzh/f12_work/peft_only")
sys.path.insert(0, "/data/tangzh/f12_work")
sys.path.insert(0, "/data/tangzh/f12_models/scripts")
sys.path.insert(0, "/data/tangzh/f12_work/f1c2")

import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file, save_file
import f1c_sft2 as S

INIT = S.INIT_CKPT
BRL = "/data/tangzh/f12_work/f1c/ckpt_best_rl"
OUT = "/data/tangzh/f12_work/f1c_soup"
os.makedirs(OUT, exist_ok=True)

orig_test = [json.loads(l) for l in open(os.path.join(S.DATA_DIR, "test_p5.jsonl"), encoding="utf-8")]
new_test = [json.loads(l) for l in open("/data/tangzh/f12_work/f1c/new_test_200.jsonl", encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(S.MODEL_DIR, local_files_only=True)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token

lora_init = load_file(os.path.join(INIT, "adapter_model.safetensors"))
lora_brl = load_file(os.path.join(BRL, "adapter_model.safetensors"))
d_init = load_file(os.path.join(INIT, "p5_token_deltas.safetensors"))
d_brl = load_file(os.path.join(BRL, "p5_token_deltas.safetensors"))
sym_ids = d_init["sym_ids"].tolist()

res_path = os.path.join(OUT, "soup_results.json")
all_res = json.load(open(res_path)) if os.path.exists(res_path) else {}

# also verify pure INIT via method B (no hooks) full 200+200 for clean baseline reference
for tag, alpha in [("pure_init_B", -1.0), ("soup_a30", 0.3), ("soup_a50", 0.5), ("soup_a65", 0.65), ("soup_a80", 0.8), ("pure_brl_B", 1.0)]:
    if tag in all_res:
        print("SKIP already done:", tag, flush=True)
        continue
    t0 = time.time()
    ckdir = os.path.join(OUT, "ck_" + tag)
    os.makedirs(ckdir, exist_ok=True)
    shutil.copy2(os.path.join(INIT, "adapter_config.json"), os.path.join(ckdir, "adapter_config.json"))
    if alpha == -1.0:
        save_file({k: v.contiguous() for k, v in lora_init.items()}, os.path.join(ckdir, "adapter_model.safetensors"))
        save_file({"embed_delta": d_init["embed_delta"].contiguous(), "head_delta": d_init["head_delta"].contiguous(), "sym_ids": d_init["sym_ids"]}, os.path.join(ckdir, "p5_token_deltas.safetensors"))
    else:
        mixed = {k: ((1.0 - alpha) * lora_init[k].float() + alpha * lora_brl[k].float()).to(lora_init[k].dtype).contiguous() for k in lora_init}
        save_file(mixed, os.path.join(ckdir, "adapter_model.safetensors"))
        save_file({"embed_delta": ((1.0 - alpha) * d_init["embed_delta"].float() + alpha * d_brl["embed_delta"].float()).to(d_init["embed_delta"].dtype).contiguous(),
                   "head_delta": ((1.0 - alpha) * d_init["head_delta"].float() + alpha * d_brl["head_delta"].float()).to(d_init["head_delta"].dtype).contiguous(),
                   "sym_ids": d_init["sym_ids"]}, os.path.join(ckdir, "p5_token_deltas.safetensors"))
    m = S.load_fresh(ckdir, sym_ids)
    mo, _ = S.evaluate_set(m, tok, orig_test, sym_ids, f"{tag}_orig200")
    mn, _ = S.evaluate_set(m, tok, new_test, sym_ids, f"{tag}_new200")
    del m
    gc.collect()
    torch.cuda.empty_cache()
    all_res[tag] = dict(alpha=alpha, orig200=mo, new200=mn, wall_s=round(time.time() - t0, 1))
    json.dump(all_res, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"SOUP {tag} DONE: orig sem={mo['semantic']} syn={mo['syntax']} tok={mo['tok_mean']} | new sem={mn['semantic']} syn={mn['syntax']} tok={mn['tok_mean']}", flush=True)

print("ALL SOUP DONE", flush=True)
