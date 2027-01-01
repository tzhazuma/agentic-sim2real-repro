import os, sys, json, time, subprocess, urllib.request, signal, re, shutil, concurrent.futures

SHM = "/dev/shm/sgl_149_bench"
os.makedirs(SHM, exist_ok=True)
for d in ("xdg", "inductor", "triton", "torch_ext", "tmp"):
    os.makedirs(os.path.join(SHM, d), exist_ok=True)

FP8_SRC = "/mnt/nas_datasets/models/qwen3.6-27b-fp8"
CLEAN = os.path.join(SHM, "model_ram")
CASES = json.load(open("/tmp/sgl_repair_cases.json", encoding="utf-8"))
PY = "/home/tangzh/qwen4-5090/sglang-env/bin/python"
OUT = os.path.join(SHM, "sglang_149_results.json")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


def http_json(method, url, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(port, body, timeout=180):
    body = dict(body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None; t_first = None; t_last = None; ntok = 0; parts = []; usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        buf = b""
        while True:
            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    break
                try:
                    obj = json.loads(ds)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {})
                txt = delta.get("content") or ""
                rt = delta.get("reasoning_content") or ""
                if txt or rt:
                    now = time.time()
                    if ttft is None:
                        ttft = now - t0; t_first = now
                    t_last = now
                    ntok += 1
                    if txt:
                        parts.append(txt)
    t_end = time.time()
    comp = int(usage.get("completion_tokens") or ntok)
    dur = max(1e-3, (t_last - t_first)) if (t_last and t_first and t_last > t_first) else (t_end - t0)
    return dict(text="".join(parts), ttft_s=round(ttft or 0.0, 4), wall_s=round(t_end - t0, 3),
                comp_tokens=comp, decode_tok_s=round(max(0, comp - 1) / dur, 2) if comp > 1 else 0.0)


def bench(port):
    out = {}
    s1 = stream_chat(port, dict(model="m", messages=[{"role": "user", "content": "桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。请给出放置顺序建议。"}], max_tokens=128, temperature=0.0))
    out["single"] = s1
    log("single stream:", s1)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(lambda i: stream_chat(port, dict(model="m", messages=[{"role": "user", "content": f"任务{i+1}：列出双臂协作放置的安全检查清单。"}], max_tokens=80, temperature=0.0)), range(4)))
    wall_c = time.time() - t0
    tot = sum(o["comp_tokens"] for o in outs)
    out["concurrency"] = dict(n=4, wall_s=round(wall_c, 2), total_tokens=tot, agg_tok_s=round(tot / max(0.01, wall_c), 2))
    log("concurrency:", out["concurrency"])

    sys_msg = ("你是机器人分层规划器的故障归因与纠错专家。DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
               "规则：x<0默认左臂L、x>=0默认右臂R（除非明确交接）；交接后由接手方放置。直接只输出一个JSON对象：{\"error_type\":\"arm_choice\",\"corrected_dsl\":\"修正后的完整DSL字符串\"}")
    nj = nsem = 0; walls = []
    for i, c in enumerate(CASES[:8]):
        body = dict(model="m", messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{c['user']}\n\n错误规划DSL：\n{c['pred']}"}],
                    max_tokens=360, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
        t0 = time.time()
        try:
            r = http_json("POST", f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=180)
            content = (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            content = ""
        walls.append(round(time.time() - t0, 2))
        j_ok = False; s_ok = False
        try:
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                obj = json.loads(m.group(0)); j_ok = True
                cd = obj.get("corrected_dsl")
                if isinstance(cd, str) and cd.strip():
                    norm = normalize_dsl_text(cd)
                    gt_n = "\n".join(re.sub(r"\s*,\s*", ", ", ln.strip()) for ln in c["gt"].strip().splitlines() if ln.strip())
                    s_ok = (norm == gt_n)
        except Exception:
            pass
        nj += int(j_ok); nsem += int(s_ok)
        log(f"repair {i} json={j_ok} norm_sem={s_ok} t={walls[-1]}s")
    out["repair"] = dict(n=len(CASES[:8]), json_valid_rate=round(nj / len(CASES[:8]), 4), norm_sem_rate=round(nsem / len(CASES[:8]), 4), mean_wall_s=round(sum(walls) / len(CASES), 2))
    return out


def gpu_used_for(cuda_ids):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"]).decode()
    res = {}
    for ln in out.strip().splitlines():
        i, u, f = [int(x.strip()) for x in ln.split(",")]
        if i in cuda_ids:
            res[i] = dict(used_mib=u, free_mib=f)
    return res


modes = [
    ("SG1_FullGPU_graph_mrs2_mem95", ["--mem-fraction-static", "0.95", "--cpu-offload-gb", "0", "--max-total-tokens", "4096", "--max-running-requests", "2", "--cuda-graph-max-bs-decode", "2"]),
    ("SG2_CPUOff8_graph_mrs4_mem92", ["--mem-fraction-static", "0.92", "--cpu-offload-gb", "8", "--max-total-tokens", "4096", "--max-running-requests", "4", "--cuda-graph-max-bs-decode", "4"]),
    ("SG3_CPUOff14_graph_mrs4_mem92", ["--mem-fraction-static", "0.92", "--cpu-offload-gb", "14", "--max-total-tokens", "4096", "--max-running-requests", "4", "--cuda-graph-max-bs-decode", "4"]),
]

results = {"engine": "SGLang", "model": "Qwen3.6-27B-FP8 (Qwen3.5 text arch)", "host": "5090-149", "gpu": 0, "modes": {}}
CU13 = "/home/tangzh/qwen4-5090/sglang-env/lib/python3.12/site-packages/nvidia/cu13"
NV_HOME = "/home/tangzh/nvcc130_full/nvidia/cu13"
common_env = dict(os.environ, LIBRARY_PATH="/dev/shm/sgl_149_bench/link_lib:" + CU13 + "/lib:" + os.environ.get("LIBRARY_PATH", ""), CUDA_VISIBLE_DEVICES="0", CUDA_HOME=NV_HOME, PATH="/home/tangzh/qwen4-5090/sglang-env/bin:" + NV_HOME + "/bin:" + os.environ.get("PATH", ""), LD_LIBRARY_PATH="/dev/shm/sgl_149_bench/link_lib:" + CU13 + "/lib:" + CU13 + "/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""),
                  XDG_CACHE_HOME=f"{SHM}/xdg", TORCHINDUCTOR_CACHE_DIR=f"{SHM}/inductor",
                  TRITON_CACHE_DIR=f"{SHM}/triton", TORCH_EXTENSIONS_DIR=f"{SHM}/torch_ext",
                  TMPDIR=f"{SHM}/tmp", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SGLANG_ENABLE_JIT_DEEPGEMM="0")

for idx, (name, fl) in enumerate(modes):
    port = 18431 + idx
    for _w in range(40):
        u_now = gpu_used_for([0])[0]["used_mib"]
        if u_now < 900:
            break
        time.sleep(3)
    u_before = gpu_used_for([0])
    cmd = [PY, "-m", "sglang.launch_server", "--model-path", CLEAN, "--served-model-name", "m", "--host", "127.0.0.1",
           "--port", str(port), "--tp-size", "1", "--context-length", "2048", "--trust-remote-code",
           "--default-chat-template-kwargs", '{"enable_thinking": false}', "--disable-prefill-cuda-graph", "--sampling-backend", "pytorch", "--attention-backend", "triton", "--disable-radix-cache", "--mamba-radix-cache-strategy", "no_buffer", "--skip-server-warmup", "--num-reserved-decode-tokens", "128", "--chunked-prefill-size", "1024", "--max-prefill-tokens", "2048"] + fl
    logp = f"{SHM}/{name}.log"
    log("START", name, " ".join(cmd))
    lf = open(logp, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=common_env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    entry = dict(flags=fl, cmd=cmd)
    try:
        ready = False
        while time.time() - t0 < 600:
            if proc.poll() is not None:
                break
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health_generate", timeout=3).status == 200:
                    ready = True; break
            except Exception:
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                        ready = True; break
                except Exception:
                    pass
            time.sleep(3)
        entry["startup_s"] = round(time.time() - t0, 1)
        entry["ready"] = ready
        if ready:
            time.sleep(5)
            u_after = gpu_used_for([0])
            entry["vram_used_mib_total_card"] = u_after[0]["used_mib"]
            entry["gpu_delta_mib"] = u_after[0]["used_mib"] - u_before[0]["used_mib"]
            try:
                entry["bench"] = bench(port)
            except Exception as _be:
                entry["bench_error"] = str(_be)
                log("BENCH ERROR", name, str(_be))
        else:
            entry["log_tail"] = open(logp, errors="ignore").read()[-3500:]
            log("FAILED TO START", name, "tail:", entry["log_tail"][-600:])
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        time.sleep(10)
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        lf.close()
        time.sleep(8)
    results["modes"][name] = entry
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("MODE DONE", name, "ready=", ready)

results["done"] = True
json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
log("SGLANG_149_ALL_DONE")
