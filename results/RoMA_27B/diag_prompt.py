from transformers import AutoProcessor
from PIL import Image

p = AutoProcessor.from_pretrained("/dev/shm/tangzh_roma/models/RoMA-27B")
sys = open("examples/data/sample_system.txt").read()
obs = open("examples/data/sample_observation.txt").read()
imgs = [
    Image.open("examples/data/front_sample.jpg").convert("RGB"),
    Image.open("examples/data/wrist_sample.jpg").convert("RGB"),
]
content = [
    {"type": "text", "text": obs + "\n"},
    {"type": "image", "image": imgs[0]},
    {"type": "text", "text": "\n"},
    {"type": "image", "image": imgs[1]},
]
msgs = [{"role": "system", "content": sys}, {"role": "user", "content": content}]
txt = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium")
print("PROMPT_LEN", len(txt))
print("HEAD:", txt[:400].replace("\n", "\\n"))
print("TAIL:", txt[-800:].replace("\n", "\\n"))
inp = p(text=txt, images=imgs, return_tensors="pt")
print({k: tuple(v.shape) for k, v in inp.items()})
tok = p.tokenizer
img_id = tok.convert_tokens_to_ids("<|image_pad|>")
print("image_pad_id", img_id, "count", (inp["input_ids"] == img_id).sum().item())
print("vision_start_id", tok.convert_tokens_to_ids("<|vision_start|>"), "count", (inp["input_ids"] == tok.convert_tokens_to_ids("<|vision_start|>")).sum().item())
print("first tokens", tok.decode(inp["input_ids"][0][:40]))
print("last tokens", tok.decode(inp["input_ids"][0][-40:]))
