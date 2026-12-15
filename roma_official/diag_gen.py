import sys, time, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

quant = sys.argv[1] if len(sys.argv) > 1 else "4bit"
path = "/dev/shm/tangzh_roma/models/RoMA-27B"
p = AutoProcessor.from_pretrained(path)
kw = {"trust_remote_code": True, "device_map": {"": 0}}
if quant == "4bit":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
elif quant == "8bit":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
t0 = time.time()
m = AutoModelForImageTextToText.from_pretrained(path, **kw)
m.eval()
print("loaded", quant, f"{time.time()-t0:.1f}s", "alloc", round(torch.cuda.memory_allocated()/1e9, 2), "reserved", round(torch.cuda.memory_reserved()/1e9, 2), flush=True)

def run(msgs, images=None, max_new=24):
    txt = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = p(text=txt, images=images or None, return_tensors="pt")
    inp = {k: (v.to(m.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    n0 = inp["input_ids"].shape[1]
    with torch.inference_mode():
        out = m.generate(**inp, max_new_tokens=max_new, do_sample=False)
    gen = out[0][n0:]
    print("OUT:", repr(p.decode(gen, skip_special_tokens=False)), flush=True)

run([{"role": "user", "content": "What is 2+2? Answer in one word."}], max_new=16)
run([{"role": "user", "content": "Count from 1 to 5, separated by commas."}], max_new=24)
sysp = open("/dev/shm/tangzh_roma/repo/examples/data/sample_system.txt").read()
obs = open("/dev/shm/tangzh_roma/repo/examples/data/sample_observation.txt").read()
imgs = [Image.open("/dev/shm/tangzh_roma/repo/examples/data/front_sample.jpg").convert("RGB"),
        Image.open("/dev/shm/tangzh_roma/repo/examples/data/wrist_sample.jpg").convert("RGB")]
content = [{"type": "text", "text": obs + "\n"}, {"type": "image", "image": imgs[0]}, {"type": "text", "text": "\n"}, {"type": "image", "image": imgs[1]}]
run([{"role": "system", "content": sysp}, {"role": "user", "content": content}], images=imgs, max_new=120)
