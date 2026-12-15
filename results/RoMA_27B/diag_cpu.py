import time, torch
from transformers import AutoProcessor, AutoModelForImageTextToText

path = "/dev/shm/tangzh_roma/models/RoMA-27B"
p = AutoProcessor.from_pretrained(path)
t0 = time.time()
m = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": "cpu"})
m.eval()
print("loaded cpu bf16", f"{time.time()-t0:.1f}s", flush=True)

def run(text, max_new=12):
    msgs = [{"role": "user", "content": text}]
    txt = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = p(text=txt, return_tensors="pt")
    n0 = inp["input_ids"].shape[1]
    t1 = time.time()
    with torch.inference_mode():
        out = m.generate(**inp, max_new_tokens=max_new, do_sample=False)
    gen = out[0][n0:]
    print("OUT:", repr(p.decode(gen, skip_special_tokens=False)), f"{time.time()-t1:.1f}s", flush=True)

run("What is 2+2? Answer in one word.", 12)
run("Count from 1 to 5, separated by commas.", 20)
