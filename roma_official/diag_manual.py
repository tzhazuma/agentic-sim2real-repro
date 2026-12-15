import time, torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

path = "/dev/shm/tangzh_roma/models/RoMA-27B"
p = AutoProcessor.from_pretrained(path)
kw = {"trust_remote_code": True, "device_map": {"": 0},
      "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)}
m = AutoModelForImageTextToText.from_pretrained(path, **kw)
m.eval()
print("config mtp:", getattr(m.config, "mtp_num_hidden_layers", None), "vision:", getattr(m.config, "vision_config", None) is not None, flush=True)

msg = [{"role": "user", "content": "What is 2+2? Answer in one word."}]
txt = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = p(text=txt, return_tensors="pt")["input_ids"].to(m.device)
print("prompt:", repr(txt), ids.shape, flush=True)

# manual forward-step greedy using input_ids only (model computes positions)
seq = ids.clone()
for step in range(16):
    with torch.inference_mode():
        out = m(input_ids=seq)
    logits = out.logits[0, -1].float()
    top = torch.topk(logits, 5)
    tok = int(top.indices[0])
    if step < 4:
        print("step", step, "top5", [(p.tokenizer.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)], flush=True)
    seq = torch.cat([seq, torch.tensor([[tok]], device=seq.device)], dim=1)
print("MANUAL OUT:", repr(p.decode(seq[0, ids.shape[1]:], skip_special_tokens=False)), flush=True)

# check model forward with explicit position_ids
seq2 = ids.clone()
pos = torch.arange(ids.shape[1], device=m.device).unsqueeze(0)
for step in range(16):
    with torch.inference_mode():
        out = m(input_ids=seq2, position_ids=pos)
    tok = int(out.logits[0, -1].argmax())
    seq2 = torch.cat([seq2, torch.tensor([[tok]], device=seq2.device)], dim=1)
    pos = torch.cat([pos, torch.tensor([[pos[0, -1] + 1]], device=pos.device)], dim=1) if False else torch.arange(seq2.shape[1], device=m.device).unsqueeze(0)
print("MANUAL+POS OUT:", repr(p.decode(seq2[0, ids.shape[1]:], skip_special_tokens=False)), flush=True)
