# -*- coding: utf-8 -*-
"""Route 2 inference policy: Qwen2.5-VL-3B (+LoRA adapter, merged) -> H=4 delta-EEF action chunk."""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from f2a_vlm_common import MODEL_PATH, H, build_prompt, parse_chunk


class VLMPolicy:
    def __init__(self, adapter=None, max_new_tokens=48, merge=True):
        self.proc = AutoProcessor.from_pretrained(MODEL_PATH)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0")
        self.merged = False
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            if merge:
                model = model.merge_and_unload()
                self.merged = True
        model.eval()
        self.model = model
        self.tok = self.proc.tokenizer
        self.max_new_tokens = max_new_tokens
        self.n_parse_fail = 0
        self.n_calls = 0
        self.cs = 0
        self.last_img = None
        self.last_cs = 0

    def reset(self):
        self.n_parse_fail = 0
        self.n_calls = 0
        self.cs = 0

    def _update_cs(self, acts):
        for a in acts:
            if a[3] < 0:
                self.cs += 1
            else:
                self.cs = 0

    def query(self, o, runner):
        if float(o[25]) > 0.5:
            self.cs = 0
        self.last_cs = self.cs
        img_arr = runner.render84()
        self.last_img = img_arr
        pil = Image.fromarray(img_arr)
        prompt = build_prompt(o, runner.r.env.p_ref, self.cs)
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[pil], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True,
                                      pad_token_id=self.tok.pad_token_id)
        gen = out[0, inp["input_ids"].shape[1]:]
        s = self.tok.decode(gen, skip_special_tokens=True)
        acts, ok = parse_chunk(s)
        self.n_calls += 1
        if not ok:
            self.n_parse_fail += 1
        self._update_cs(acts)
        return acts
