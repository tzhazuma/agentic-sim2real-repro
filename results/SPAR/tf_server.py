#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/chat/completions shim backed by transformers (BF16).

Deviation from official serving: official stack uses vLLM / RTX 5090D megakernel.
Here we only need a faithful chat-completions endpoint for the official SPAR LIBERO client.
"""
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_PATH = os.environ["MODEL_PATH"]
SERVED_NAME = os.environ.get("SERVED_NAME", "spar-9b")
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "24576"))

print(f"[tf_server] loading {MODEL_PATH}", flush=True)
t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda"
)
model.eval()
print(f"[tf_server] loaded in {time.time()-t0:.1f}s, cuda mem {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
lock = threading.Lock()


def decode_image_block(blk):
    url = (blk.get("image_url") or {}).get("url")
    if not url or not url.startswith("data:"):
        raise ValueError("unsupported image block (uuid cache not supported by shim)")
    b64 = url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def prepare(messages, enable_thinking, continue_final):
    images = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for blk in c:
                if blk.get("type") == "image_url":
                    images.append(decode_image_block(blk))
    kwargs = dict(tokenize=False, add_generation_prompt=not continue_final, enable_thinking=enable_thinking)
    if continue_final:
        kwargs["continue_final_message"] = True
    text = processor.apply_chat_template(messages, **kwargs)
    if images:
        inputs = processor(text=[text], images=images, return_tensors="pt")
    else:
        inputs = processor(text=[text], return_tensors="pt")
    return inputs


def generate(payload):
    messages = payload["messages"]
    temperature = float(payload.get("temperature", 0.0))
    max_tokens = int(payload.get("max_tokens", 160))
    enable_thinking = bool((payload.get("chat_template_kwargs") or {}).get("enable_thinking", False))
    continue_final = bool(payload.get("continue_final_message", False))
    stop = payload.get("stop") or []
    include_stop = bool(payload.get("include_stop_str_in_output", False))
    if isinstance(stop, str):
        stop = [stop]
    inputs = prepare(messages, enable_thinking, continue_final)
    n_in = int(inputs["input_ids"].shape[1])
    if n_in > MAX_MODEL_LEN:
        raise ValueError(f"prompt too long: {n_in} > {MAX_MODEL_LEN}")
    inputs = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        do_sample=temperature > 0.0,
        use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
    )
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = float(payload.get("top_p", 0.95))
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    dt = time.time() - t1
    new_ids = out[0][n_in:]
    text = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
    # truncate at first stop string (inclusive stops in vLLM with include_stop_str_in_output)
    cut = None
    for s in stop:
        idx = text.find(s)
        if idx != -1:
            end = idx + len(s) if include_stop else idx
            cut = end if cut is None else min(cut, end)
    if cut is not None:
        text = text[:cut]
    finish = "stop" if cut is not None else ("length" if len(new_ids) >= max_tokens else "stop")
    return {
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", SERVED_NAME),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": n_in,
            "completion_tokens": int(len(new_ids)),
            "total_tokens": n_in + int(len(new_ids)),
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "spar_shim": {"wall_s": round(dt, 3)},
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{"id": SERVED_NAME, "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(n).decode("utf-8"))
        try:
            with lock:
                t0 = time.time()
                resp = generate(payload)
            print(f"[tf_server] req ok prompt_tokens={resp['usage']['prompt_tokens']} "
                  f"gen={resp['usage']['completion_tokens']} wall={time.time()-t0:.2f}s "
                  f"cuda={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
            self._send(200, resp)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": {"message": str(e), "type": type(e).__name__}})


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"[tf_server] serving {SERVED_NAME} on http://{host}:{port}/v1", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
