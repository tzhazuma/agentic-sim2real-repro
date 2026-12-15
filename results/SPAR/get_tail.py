#!/usr/bin/env python3
"""Parallel range downloader for the tail of model.safetensors (Windows side)."""
import os
import sys
import time
import threading
import urllib.request
import concurrent.futures

URL = "https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast/resolve/main/model.safetensors"
TOTAL = 18819729424
BASE = int(sys.argv[1])
OUT = sys.argv[2]
CHUNK = 4 * 1024 * 1024
WORKERS = 48
assert BASE < TOTAL

n = (TOTAL - BASE + CHUNK - 1) // CHUNK
lock = threading.Lock()
done = 0
t0 = time.time()

def fetch(i):
    start = BASE + i * CHUNK
    end = min(TOTAL - 1, start + CHUNK - 1)
    for attempt in range(8):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end-start+1}")
            return i, data
        except Exception as e:
            time.sleep(1 + attempt)
    raise RuntimeError(f"chunk {i} failed")

def main():
    global done
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.truncate(TOTAL - BASE)
    fd = os.open(OUT, os.O_RDWR)
    start_time = time.time()
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(fetch, i) for i in range(n)]
        for fut in concurrent.futures.as_completed(futs):
            i, data = fut.result()
            os.pwrite(fd, data, i * CHUNK)
            done += 1
            if done % 50 == 0 or done == n:
                el = time.time() - start_time
                mb = done * CHUNK / 1e6
                print(f"[tail] {done}/{n} chunks {mb:.0f}MB {mb/el:.2f}MB/s eta={(TOTAL-BASE-done*CHUNK)/1e6/max(mb/el,1e-6)/60:.1f}min", flush=True)
    os.close(fd)
    print("[tail] DONE", OUT, flush=True)

if __name__ == "__main__":
    main()
