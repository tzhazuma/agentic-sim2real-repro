#!/usr/bin/env python3
"""Transformers BF16 reference check for RoMA-27B (weights vs vLLM)."""
import json
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL = "/dev/shm/tangzh_roma_mnt/models/RoMA-27B"
OUT = "/dev/shm/tangzh_roma_149/work/hf_bf16_result.json"

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
print("processor loaded in", round(time.time() - t0, 1), flush=True)
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto",
    max_memory={0: "29GiB", 1: "31GiB"},
    trust_remote_code=True,
)
print("model loaded in", round(time.time() - t0, 1), flush=True)
print("dtype", next(model.parameters()).dtype, flush=True)
try:
    print("hf_device_map", model.hf_device_map, flush=True)
except Exception:
    pass

results = {}
for name, prompt in [
    ("capital", "The capital of France is"),
    ("math", "What is 2+2? Answer in one word."),
]:
    messages = [{"role": "user", "content": prompt}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    results[name] = {
        "prompt": prompt,
        "prompt_rendered": text,
        "reply": processor.decode(gen, skip_special_tokens=False),
    }
    print(name, "=>", repr(results[name]["reply"]), flush=True)

json.dump(results, open(OUT, "w"), ensure_ascii=False, indent=2)
print("WROTE", OUT, flush=True)
