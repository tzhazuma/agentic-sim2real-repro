"""Minimal OpenAI-compatible server for RoMA-27B via transformers + bitsandbytes 4-bit.

Usage:
  CUDA_VISIBLE_DEVICES=3 ~/venv314/bin/python roma_tf_server.py \
      --model /dev/shm/tangzh_roma/models/RoMA-27B --port 8000 --quant 4bit
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

_IMG_DATAURL = re.compile(r"data:image/[^;]+;base64,(.*)")


def _load_image_from_url(url: str) -> Image.Image:
    m = _IMG_DATAURL.match(url or "")
    raw = base64.b64decode(m.group(1)) if m else None
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _convert_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    converted: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue
        parts: list[dict[str, Any]] = []
        for item in content or []:
            t = item.get("type")
            if t == "text":
                parts.append({"type": "text", "text": item.get("text", "")})
            elif t in ("image_url", "image"):
                url = item.get("image_url", {}).get("url") if t == "image_url" else item.get("image")
                if isinstance(item.get("image_url"), str):
                    url = item["image_url"]
                img = _load_image_from_url(url)
                images.append(img)
                parts.append({"type": "image", "image": img})
        converted.append({"role": role, "content": parts})
    return converted, images


class Model:
    def __init__(self, path: str, quant: str = "4bit"):
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        kwargs: dict[str, Any] = {"trust_remote_code": True, "device_map": {"": 0}}
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif quant == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quant == "none":
            kwargs["torch_dtype"] = torch.bfloat16
        self.model = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
        self.model.eval()
        self.load_s = time.time() - t0
        print(f"[roma] loaded in {self.load_s:.1f}s", flush=True)

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        messages, images = _convert_messages(payload["messages"])
        ctk = payload.get("chat_template_kwargs") or {}
        enable_thinking = bool(ctk.get("enable_thinking", True))
        reasoning_effort = ctk.get("reasoning_effort", "medium")
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort if enable_thinking else None,
        )
        inputs = self.processor(text=prompt, images=images or None, return_tensors="pt")
        inputs = {k: (v.to(self.model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])
        max_new_tokens = int(payload.get("max_tokens", 4096))
        temperature = float(payload.get("temperature", 0.3))
        top_p = float(payload.get("top_p", 1.0))
        top_k = int(payload.get("top_k", -1))
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "repetition_penalty": 1.0,
        }
        if temperature > 0:
            gen_kwargs.update(temperature=temperature, top_p=top_p)
            if top_k and top_k > 0:
                gen_kwargs["top_k"] = top_k
        else:
            gen_kwargs["do_sample"] = False
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][input_len:]
        text = self.processor.decode(gen_ids, skip_special_tokens=False)
        text = text.replace("<|im_end|>", "").strip()
        dt = time.time() - t0
        n_new = int(gen_ids.shape[0])
        print(
            f"[roma] gen prompt_tokens={input_len} images={len(images)} new_tokens={n_new} "
            f"time={dt:.1f}s speed={n_new / max(dt, 1e-3):.2f} tok/s",
            flush=True,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model", "h-siyuan/RoMA-27B"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": input_len, "completion_tokens": n_new, "total_tokens": input_len + n_new},
        }


MODEL: Model | None = None
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        print("[http]", fmt % args, flush=True)

    def _send(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            self._send(200, {"status": "ok", "object": "list", "data": [{"id": "h-siyuan/RoMA-27B"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        try:
            with LOCK:
                result = MODEL.generate(payload)  # type: ignore[union-attr]
            self._send(200, result)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            self._send(500, {"error": str(exc)})


def main() -> None:
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/dev/shm/tangzh_roma/models/RoMA-27B")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    args = ap.parse_args()
    MODEL = Model(args.model, args.quant)
    print(f"[roma] mem allocated={torch.cuda.memory_allocated() / 1e9:.2f}GB reserved={torch.cuda.memory_reserved() / 1e9:.2f}GB", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[roma] serving on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
