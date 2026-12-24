#!/usr/bin/env python3
"""Remote runner for basalt (llama-swap) models on 149. Executed ON 149.

Usage: python3 basalt_runner.py jobs.json results.jsonl status.json
Loads each model once (warmup request, never aborted), then runs all jobs for that
model sequentially before moving to the next model (llama-swap unloads after 90s idle).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:18083"
AUTH = "Bearer basalt"


def _req(path, method="GET", body=None, timeout=60):
    url = BASE + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": AUTH, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat(mid, messages, max_tokens, timeout):
    body = {"model": mid, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stream": False}
    t = time.time()
    d = _req("/v1/chat/completions", "POST", body, timeout=timeout)
    return d, time.time() - t


def err_detail(e):
    if isinstance(e, urllib.error.HTTPError):
        try:
            return (e.read().decode("utf-8", "replace") or "")[:400]
        except Exception:
            return ""
    return repr(e)


def main():
    jobs_file, out_file, status_file = sys.argv[1], sys.argv[2], sys.argv[3]
    spec = json.load(open(jobs_file, encoding="utf-8"))
    total = sum(len(m["jobs"]) for m in spec["models"])
    status = {"done": False, "n_done": 0, "total": total, "models": {}, "t0": time.time()}

    def wstatus():
        tmp = status_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f)
        os.replace(tmp, status_file)

    out_f = open(out_file, "w", encoding="utf-8")
    wstatus()
    for m in spec["models"]:
        mid = m["id"]
        ms = {"state": "loading", "cold_load_s": None, "error": None, "already_loaded": False}
        status["models"][mid] = ms
        wstatus()
        # ---- warmup: triggers the on-demand load; never abort ----
        t0 = time.time()
        loaded = False
        err_msg = None
        n_other = 0
        for _attempt in range(80):
            try:
                chat(mid, [{"role": "user", "content": "ping"}], 8, timeout=1500)
                loaded = True
                ms["cold_load_s"] = round(time.time() - t0, 2)
                ms["state"] = "ready"
                ms["already_loaded"] = ms["cold_load_s"] < 15.0
                break
            except urllib.error.HTTPError as e:
                detail = err_detail(e)
                err_msg = "HTTP %s: %s" % (e.code, detail[:300])
                low = detail.lower()
                if e.code in (503, 429) or "loading" in low or "starting" in low:
                    time.sleep(4)
                    continue
                n_other += 1
                if n_other >= 3:
                    break
                time.sleep(3)
            except Exception as e:  # noqa: BLE001
                err_msg = "%s: %s" % (type(e).__name__, err_detail(e)[:300])
                n_other += 1
                if n_other >= 6:
                    break
                time.sleep(4)
        if not loaded:
            ms["state"] = "failed"
            ms["error"] = err_msg
            wstatus()
            for j in m["jobs"]:
                rec = {"key": j["key"], "model": mid, "text": None, "latency_s": None,
                       "error": "model load failed: " + str(err_msg)[:300]}
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                status["n_done"] += 1
            wstatus()
            continue
        wstatus()
        # ---- jobs sequentially, one model at a time ----
        for j in m["jobs"]:
            rec = {"key": j["key"], "model": mid}
            try:
                d, dt = chat(mid, j["messages"], j.get("max_tokens", 4096), timeout=900)
                msg = d["choices"][0]["message"]
                content = msg.get("content")
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                rec["text"] = content if content is not None else ""
                rec["latency_s"] = round(dt, 3)
                rec["extra"] = {"finish_reason": d["choices"][0].get("finish_reason"),
                                "usage": d.get("usage"),
                                "reasoning_chars": len(msg.get("reasoning_content") or "")}
                rec["error"] = None
            except Exception as e:  # noqa: BLE001
                rec["text"] = None
                rec["latency_s"] = None
                rec["error"] = ("%s: %s" % (type(e).__name__, err_detail(e)))[:400]
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            status["n_done"] += 1
            wstatus()
            time.sleep(0.5)
        ms["state"] = "done"
        wstatus()
        time.sleep(1.0)
    status["done"] = True
    wstatus()
    out_f.close()


if __name__ == "__main__":
    main()
