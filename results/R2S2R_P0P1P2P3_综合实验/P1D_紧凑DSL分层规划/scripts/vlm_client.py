# -*- coding: utf-8 -*-
"""Direct (proxy-bypassing) OpenAI-compatible client for the 148 vLLM server."""
import json, time, urllib.request, urllib.error

API_URL = "http://10.19.138.148:8000/v1/chat/completions"
MODEL = "qwen3-vl-4b-instruct"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _headers():
    return {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}


def _nonstream(messages, max_tokens, json_mode=False):
    body = {"model": MODEL, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode("utf-8"), headers=_headers())
    t0 = time.perf_counter()
    try:
        resp = OPENER.open(req, timeout=420)
        raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        if json_mode:
            body.pop("response_format", None)
            req = urllib.request.Request(API_URL, data=json.dumps(body).encode("utf-8"), headers=_headers())
            t0 = time.perf_counter()
            resp = OPENER.open(req, timeout=420)
            raw = resp.read().decode("utf-8", errors="replace")
            json_mode = False
        else:
            raise
    total = time.perf_counter() - t0
    j = json.loads(raw)
    ch = (j.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content") or ""
    return {
        "text": text, "ttft_s": None, "total_s": total, "first_exec_s": None,
        "usage": j.get("usage") or {}, "finish_reason": ch.get("finish_reason"),
        "stream_ok": False, "fallback_nonstream": True, "stream_error": None,
        "json_mode_requested": json_mode,
    }


def chat(messages, max_tokens=600, json_mode=False, exec_check=None):
    """Streaming chat call; returns timings. exec_check(cum_text, t_rel, final) updates external state."""
    body = {
        "model": MODEL, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode("utf-8"), headers=_headers())
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    finish_reason = None
    stream_ok = True
    stream_err = None
    try:
        resp = OPENER.open(req, timeout=420)
        for rawline in resp:
            line = rawline.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            chs = j.get("choices") or []
            if chs:
                delta = chs[0].get("delta") or {}
                c = delta.get("content")
                if c:
                    now = time.perf_counter() - t0
                    if ttft is None:
                        ttft = now
                    chunks.append(c)
                    if exec_check:
                        exec_check("".join(chunks), now, False)
                fr = chs[0].get("finish_reason")
                if fr:
                    finish_reason = fr
        total = time.perf_counter() - t0
        cum = "".join(chunks)
        if exec_check:
            exec_check(cum, total, True)
        return {
            "text": cum, "ttft_s": ttft, "total_s": total, "first_exec_s": None,
            "usage": usage, "finish_reason": finish_reason, "stream_ok": True,
            "fallback_nonstream": False, "stream_error": None,
            "json_mode_requested": bool(json_mode),
        }
    except Exception as e:
        stream_err = f"{type(e).__name__}: {e}"
        stream_ok = False
    # fallback non-stream
    try:
        res = _nonstream(messages, max_tokens, json_mode=json_mode)
        res["stream_ok"] = False
        res["stream_error"] = stream_err
        res["fallback_nonstream"] = True
        if exec_check:
            exec_check(res["text"], res["total_s"], True)
        return res
    except Exception as e2:
        total = time.perf_counter() - t0
        return {
            "text": "", "ttft_s": None, "total_s": total, "first_exec_s": None,
            "usage": {}, "finish_reason": None, "stream_ok": False, "fallback_nonstream": True,
            "stream_error": stream_err, "error": f"{type(e2).__name__}: {e2}",
            "json_mode_requested": bool(json_mode),
        }
