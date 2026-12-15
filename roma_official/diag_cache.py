import sys, time, torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

path = "/dev/shm/tangzh_roma/models/RoMA-27B"
p = AutoProcessor.from_pretrained(path)
kw = {"trust_remote_code": True, "device_map": {"": 0},
      "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)}
t0 = time.time()
m = AutoModelForImageTextToText.from_pretrained(path, **kw)
m.eval()
print("loaded 4bit", f"{time.time()-t0:.1f}s", flush=True)
print("gen_config:", m.generation_config, flush=True)

def run(text, max_new=20, use_cache=True):
    msgs = [{"role": "user", "content": text}]
    txt = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = p(text=txt, return_tensors="pt")
    inp = {k: (v.to(m.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    n0 = inp["input_ids"].shape[1]
    t1 = time.time()
    with torch.inference_mode():
        out = m.generate(**inp, max_new_tokens=max_new, do_sample=False, use_cache=use_cache)
    print(f"OUT(use_cache={use_cache}):", repr(p.decode(out[0][n0:], skip_special_tokens=False)), f"{time.time()-t1:.1f}s", flush=True)

run("What is 2+2? Answer in one word.", 16, use_cache=False)
run("Count from 1 to 5, separated by commas.", 20, use_cache=False)
run("What is 2+2? Answer in one word.", 16, use_cache=True)
