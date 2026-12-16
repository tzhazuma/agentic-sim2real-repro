#!/usr/bin/env python3
"""Text-state policy/grounding eval for Qwen3.5 local checkpoints via transformers.

Reuses the exact same 40 queries (20 projection / 10 selection / 10 planning) and
scoring logic from text_policy_eval.py, replacing the OpenAI HTTP client with
in-process transformers generation (no vLLM server).

Run:
  CUDA_VISIBLE_DEVICES=2 python qwen35_transformers_eval.py \
      --model-path /home/tangzh/.cache/.../Qwen3.5-4B/snapshots/... \
      --model-name Qwen3.5-4B --out text_qwen35_4b_server.json [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import text_policy_eval as tpe


class LocalQwen35:
    request_errors = 0

    def __init__(self, model_path, device="cuda:0", max_new_tokens=160, image_token_id=None):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=dtype, device_map=device, local_files_only=True
        )
        self.model.eval()
        self.tok = getattr(self.processor, "tokenizer", self.processor)
        self.eos = []
        for attr in ("eos_token_id",):
            v = getattr(self.model.config, attr, None)
            if isinstance(v, int):
                self.eos.append(v)
            elif isinstance(v, (list, tuple)):
                self.eos.extend([x for x in v if isinstance(x, int)])
        tc = getattr(self.model.config, "text_config", None)
        if tc is not None:
            v = getattr(tc, "eos_token_id", None)
            if isinstance(v, int):
                self.eos.append(v)
            elif isinstance(v, (list, tuple)):
                self.eos.extend([x for x in v if isinstance(x, int)])
        if self.tok.eos_token_id is not None:
            self.eos.append(self.tok.eos_token_id)
        self.eos = sorted(set(self.eos))

    def _messages(self, prompt):
        return [{"role": "user", "content": prompt}]

    def ask(self, prompt):
        t0 = time.perf_counter()
        try:
            messages = self._messages(prompt)
            try:
                enc = self.processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt", enable_thinking=False,
                )
            except Exception:
                enc = self.tok.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt", enable_thinking=False,
                )
            if hasattr(enc, "to"):
                enc = enc.to(self.device)
            elif isinstance(enc, dict):
                enc = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in enc.items()}
            if "input_ids" not in enc:
                ids = enc.get("input_ids", None)
                if ids is None:
                    raise RuntimeError("tokenize returned no input_ids")
            in_len = enc["input_ids"].shape[-1]
            with torch.inference_mode():
                out = self.model.generate(
                    **enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    eos_token_id=self.eos or None, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                )
            gen = out[0][in_len:]
            text = self.tok.decode(gen, skip_special_tokens=True)
        except Exception as e:
            self.request_errors += 1
            return None, time.perf_counter() - t0, "%s: %s" % (type(e).__name__, str(e)[:160])
        return text, time.perf_counter() - t0, None


def smoke(model_path, device, prompt):
    agent = LocalQwen35(model_path, device=device, max_new_tokens=120)
    text, lat, err = agent.ask(prompt)
    print("SMOKE_LAT", round(lat, 3), "ERR", err)
    print("SMOKE_RAW", repr(text))
    return 0 if (text is not None and len(text.strip()) > 0) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", default="Qwen3.5-4B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="text_qwen35_4b_server.json")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--smoke", action="store_true")
    # remaining args are passed straight to text_policy_eval
    args, rest = ap.parse_known_args()

    if args.smoke:
        smoke_prompt = (
            "You are the planning module of a robot arm observing a 320x240 tabletop camera image.\n"
            "Objects on the table: red cube center=(0.0,0.0,0.045), green sphere center=(0.1,0.05,0.045).\n"
            "Task: Estimate where the center of the red cube projects into the 320x240 image. "
            "Return ONLY JSON with normalized 0-1000 image coordinates like {\"x\": 500, \"y\": 500}."
        )
        return smoke(args.model_path, args.device, smoke_prompt)

    # Patch the HTTP client used by text_policy_eval.main()
    holder = {}

    def make_agent(base_url, model, api_key="", timeout=90, max_tokens=160):
        if "agent" not in holder:
            holder["agent"] = LocalQwen35(args.model_path, device=args.device,
                                          max_new_tokens=args.max_tokens)
        return holder["agent"]

    tpe.TextLLM = make_agent
    sys.argv = ["text_policy_eval.py", "--model", args.model_name, "--out", args.out] + rest
    tpe.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
