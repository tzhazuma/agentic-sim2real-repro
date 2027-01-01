import os, sys, json, time, subprocess, signal, urllib.request, shutil

SHM = "/dev/shm/sgl_149_bench"
PY = "/home/tangzh/qwen4-5090/sglang-env/bin/python"
MODEL = SHM + "/model_ram"
CASES = json.load(open("/home/fourdvlab_dummy_nonexist", "r")) if False else json.load(open("/data/tangzh/bench_repair_cases.json", "r")) if os.path.exists("/data/tangzh/bench_repair_cases.json") else None
if CASES is None:
    for p in ("/tmp/bench_repair_cases.json", SHM + "/bench_repair_cases.json", "/home/tangzh/bench_repair_cases.json"):
        if os.path.exists(p):
            CASES = json.load(open(p, encoding="utf-8")); break
if CASES is None:
    CASES = [{"user": "场景：红方块在(-5,2)，篮子在(8,0)。错误规划：PICK(R, red_block, 0) | PLACE_IN(L, basket)。请修正。", "gt": "PICK(L, red_block, 0) | PLACE_IN(L, basket)"}]
else:
    CASES = CASES[:1]

NV_HOME = "/home/tangzh/nvcc130_full/nvidia/cu13"
CU = "/home/tangzh/qwen4-5090/sglang-env/lib/python3.12/site-packages/nvidia/cu13"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_HOME=NV_HOME,
           PATH=NV_HOME + "/bin:/home/tangzh/qwen4-5090/sglang-env/bin:" + os.environ.get("PATH", ""),
           LD_LIBRARY_PATH=CU + "/lib:" + CU + "/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""),
           LIBRARY_PATH="/dev/shm/sgl_149_bench/link_lib:" + CU + "/lib:" + os.environ.get("LIBRARY_PATH", ""),
           PYTHONUNBUFFERED="1", XDG_CACHE_HOME=SHM + "/xdg", TRITON_CACHE_DIR=SHM + "/triton",
           TMPDIR=SHM + "/tmp", HF_HUB_OFFLINE="1")

base = [PY, "-m", "sglang.launch_server", "--model-path", MODEL, "--served-model-name", "m", "--host", "127.0.0.1",
        "--tp-size", "1", "--context-length", "2048", "--trust-remote-code",
        "--disable-prefill-cuda-graph", "--sampling-backend", "pytorch",
        "--disable-radix-cache", "--mamba-radix-cache-strategy", "no_buffer",
        "--num-reserved-decode-tokens", "128", "--chunked-prefill-size", "1024", "--max-prefill-tokens", "2048",
        "--mem-fraction-static", "0.95", "--cpu-offload-gb", "6", "--max-total-tokens", "4096", "--max-running-requests", "2"]

configs = [
    ("D1_auto_cutlass_thinkFalse", ["--attention-backend", "triton", "--fp8-gemm-backend", "auto"], True),
    ("D2_triton_fp8gemm_thinkFalse", ["--attention-backend", "triton", "--fp8-gemm-backend", "triton"], True),
    ("D3_triton_fp8gemm_defaultkw", ["--attention-backend", "triton", "--fp8-gemm-backend", "triton"], False),
]

out = {}
for idx, (name, extra, nothink) in enumerate(configs):
    port = 18451 + idx
    cmd = base + ["--port", str(port)] + extra
    lf = open(f"{SHM}/{name}.log", "w")
    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    entry = {"cmd_extra": extra, "nothink": nothink}
    try:
        ready = False
        t0 = time.time()
        while time.time() - t0 < 420:
            if p.poll() is not None: break
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                    ready = True; break
            except Exception:
                pass
            time.sleep(3)
        entry["ready"] = ready
        entry["startup_s"] = round(time.time() - t0, 1)
        if ready:
            kw = {"enable_thinking": False} if nothink else None
            prompts = [
                ("place", "桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。请给出放置顺序建议。", 128),
                ("repair", CASES[0]["user"] + "\n\n请直接输出JSON对象：{\"error_type\": \"arm_choice\", \"corrected_dsl\": \"修正后的完整DSL\"}", 360),
            ]
            entry["samples"] = []
            for tag, txt, mt in prompts:
                body = {"model": "m", "messages": [{"role": "user", "content": txt}], "max_tokens": mt, "temperature": 0.0}
                if kw is not None: body["chat_template_kwargs"] = kw
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                ts = time.time()
                try:
                    with urllib.request.urlopen(req, timeout=180) as r:
                        rj = json.loads(r.read().decode())
                    dt = time.time() - ts
                    ch = rj["choices"][0]
                    u = rj.get("usage") or {}
                    entry["samples"].append({"tag": tag, "wall_s": round(dt, 2), "usage": u,
                                             "content": ch["message"].get("content"), "finish_reason": ch.get("finish_reason")})
                    print(name, tag, "wall", round(dt, 2), "tokens", u.get("completion_tokens"), "content:", repr(ch["message"].get("content"))[:300], flush=True)
                except Exception as e:
                    entry["samples"].append({"tag": tag, "error": str(e)})
            # measure pure decode throughput on a prompt forced long via min_tokens
            body = {"model": "m", "messages": [{"role": "user", "content": "请详细列出双臂机械臂协作抓取、交接和放置的安全操作清单，每条写一句解释。"}],
                    "max_tokens": 128, "min_tokens": 128, "temperature": 0.0, "ignore_eos": True}
            body["chat_template_kwargs"] = {"enable_thinking": False}
            t0 = time.time()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                rj = json.loads(r.read().decode())
            dt = time.time() - t0
            ct = (rj.get("usage") or {}).get("completion_tokens", 128)
            entry["forced_speed"] = {"wall_s": round(dt, 3), "comp_tokens": ct, "tok_s_e2e": round(ct / dt, 2),
                                     "text_head": (rj["choices"][0]["message"].get("content") or "")[:120]}
            print(name, "forced 128 tok/s(e2e incl ttft):", entry["forced_speed"], flush=True)
    finally:
        try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception: pass
        try: p.wait(timeout=10)
        except Exception: pass
        lf.close()
        time.sleep(6)
    out[name] = entry
    json.dump(out, open(SHM + "/sgl_diag.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

out["done"] = True
json.dump(out, open(SHM + "/sgl_diag.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("SGL_DIAG_DONE", flush=True)
