# -*- coding: utf-8 -*-
"""Clean vLLM benchmark on 5090desktop GPU0 (32GB, driver 595.11) with Qwen3.8-27B-FP8."""
import os, sys, json, time, subprocess, urllib.request, signal, re, concurrent.futures

sys.path.insert(0, "/home/fourdvlab/tzh_rsi_dsl")
import p5_tokens as T

VLLM_PY = "/home/fourdvlab/vllm_clean_venv/bin/python"
MODEL = "/home/fourdvlab/tzh_models/Qwen3.5-4B"
OUT = "/home/fourdvlab/tzh_rsi_dsl/vllm_small_bench.json"
SHM_CACHE = "/dev/shm/tzh_vllm_cache"
os.makedirs(SHM_CACHE, exist_ok=True)
CASES = json.load(open("/home/fourdvlab/basalt_rsi/bench_repair_cases.json", encoding="utf-8"))


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


def gpu_used():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"]).decode()
    return int(out.strip())


def gpu_free():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"]).decode()
    return int(out.strip())


def rss_gb(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1048576, 2)
    except Exception:
        pass
    return None


def http_json(url, payload=None, timeout=240):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(port, body, timeout=240):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; t_first = None; t_last = None; parts = []; usage = {}; ntok = 0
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
                    t_last = now; ntok += 1
                    if txt:
                        parts.append(txt)
    t_end = time.time()
    comp = int(usage.get("completion_tokens") or ntok)
    dur = max(1e-3, (t_last - t_first)) if (t_last and t_first and t_last > t_first) else (t_end - t0)
    return dict(text="".join(parts), ttft_s=round(ttft or 0.0, 4), wall_s=round(t_end - t0, 3),
                comp_tokens=comp, decode_tok_s=round(max(0, comp - 1) / dur, 2) if comp > 1 else 0.0)


def bench(port):
    out = {}
    try:
        stream_chat(port, dict(model="m", messages=[{"role": "user", "content": "你好，请用一句话自我介绍。"}], max_tokens=16, temperature=0.0, chat_template_kwargs={"enable_thinking": False}))
    except Exception:
        pass
    s1 = stream_chat(port, dict(model="m", messages=[{"role": "user", "content": "桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。请给出放置顺序建议。"}], max_tokens=128, temperature=0.0, chat_template_kwargs={"enable_thinking": False}))
    out["single"] = s1
    log("single:", s1["decode_tok_s"], "tok/s ttft=", s1["ttft_s"])
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(lambda i: stream_chat(port, dict(model="m", messages=[{"role": "user", "content": f"任务{i+1}：列出双臂协作放置的安全检查清单。"}], max_tokens=96, temperature=0.0, chat_template_kwargs={"enable_thinking": False})), range(4)))
    wc = time.time() - t0
    tot = sum(o["comp_tokens"] for o in outs)
    out["concurrency"] = dict(n=4, wall_s=round(wc, 2), total_tokens=tot, agg_tok_s=round(tot / max(0.01, wc), 2))
    log("conc4:", out["concurrency"])
    # also higher concurrency 8 for throughput mode
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        outs8 = list(ex.map(lambda i: stream_chat(port, dict(model="m", messages=[{"role": "user", "content": f"任务{i+1}：简述桌面双臂避障原则。"}], max_tokens=80, temperature=0.0, chat_template_kwargs={"enable_thinking": False})), range(8)))
    wc8 = time.time() - t0
    tot8 = sum(o["comp_tokens"] for o in outs8)
    out["concurrency8"] = dict(n=8, wall_s=round(wc8, 2), total_tokens=tot8, agg_tok_s=round(tot8 / max(0.01, wc8), 2))
    log("conc8:", out["concurrency8"])

    sys_msg = ("你是机器人分层规划器的故障归因与纠错专家。DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
               "规则：x<0默认左臂L、x>=0默认右臂R（除非明确交接）；交接后由接手方放置。直接只输出一个JSON对象：{\"error_type\":\"arm_choice\",\"corrected_dsl\":\"修正后的完整DSL字符串\"}")
    nj = ns = nm = 0; walls = []
    for i, c in enumerate(CASES[:8]):
        body = dict(model="m", messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{c['user']}\n\n错误规划DSL：\n{c['pred']}"}],
                    max_tokens=300, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
        t0 = time.time()
        try:
            r = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=180)
            content = (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            content = ""
        walls.append(round(time.time() - t0, 2))
        j = s_ok = m_ok = False
        try:
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                obj = json.loads(m.group(0)); j = True
                cd = obj.get("corrected_dsl")
                if isinstance(cd, str) and cd.strip():
                    es = T.eval_symbols(T.encode_dsl(normalize_dsl_text(cd)), c["gt"], tol=0.5)
                    s_ok = bool(es["syntax_ok"]); m_ok = bool(es["semantic_ok"])
        except Exception:
            pass
        nj += int(j); ns += int(s_ok); nm += int(m_ok)
        log(f"repair {i} json={j} sem={m_ok} t={walls[-1]}s")
    n = len(CASES[:8])
    out["repair"] = dict(n=n, json_valid_rate=round(nj / n, 4), norm_syn_rate=round(ns / n, 4),
                         norm_sem_rate=round(nm / n, 4), mean_wall_s=round(sum(walls) / n, 2))
    return out


def main():
    t_w = time.time()
    while not os.path.exists("/home/fourdvlab/QWEN38_FP8_READY"):
        if time.time() - t_w > 3600:
            raise TimeoutError("QWEN38_FP8_READY timeout")
        time.sleep(10)
    # verify vllm import
    r = subprocess.run([VLLM_PY, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError("vllm import failed: " + r.stderr[-500:])
    log("vLLM env ready:", r.stdout.strip())

    CU = "/home/fourdvlab/vllm_clean_venv/lib/python3.12/site-packages/nvidia/cu13"
    os.makedirs("/home/fourdvlab/vllm_nvcc_link/lib64", exist_ok=True)
    for nm, tgt in [("lib64/libcudart.so", CU + "/lib/libcudart.so.13"), ("libcudart.so", CU + "/lib/libcudart.so.13")]:
        lp = "/home/fourdvlab/vllm_nvcc_link/" + nm
        if not os.path.exists(lp):
            try: os.symlink(tgt, lp)
            except Exception: pass
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_HOME=CU, PATH=CU + "/bin:/home/fourdvlab/vllm_clean_venv/bin:" + os.environ.get("PATH", ""),
               LIBRARY_PATH="/home/fourdvlab/vllm_nvcc_link/lib64:" + CU + "/lib:" + os.environ.get("LIBRARY_PATH", ""),
               LD_LIBRARY_PATH=CU + "/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
               XDG_CACHE_HOME=f"{SHM_CACHE}/xdg", TORCHINDUCTOR_CACHE_DIR=f"{SHM_CACHE}/inductor",
               TRITON_CACHE_DIR=f"{SHM_CACHE}/triton", HF_HOME=f"{SHM_CACHE}/hf_home",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

    modes = [
        ("Q35_4B_FullGPU_bf16KV_graph_gmu82", "/home/fourdvlab/tzh_models/Qwen3.5-4B", "Qwen3.5-4B (BF16)", ["--gpu-memory-utilization", "0.82", "--kv-cache-dtype", "auto", "--max-num-seqs", "8", "--max-model-len", "8192", "--language-model-only"]),
        ("Q35_9B_FullGPU_bf16KV_graph_gmu88", "/home/fourdvlab/tzh_models/Qwen3.5-9B", "Qwen3.5-9B (BF16)", ["--gpu-memory-utilization", "0.88", "--kv-cache-dtype", "auto", "--max-num-seqs", "8", "--max-model-len", "8192", "--language-model-only"]),
        ("Q35_9B_FullGPU_fp8KV_graph_gmu85", "/home/fourdvlab/tzh_models/Qwen3.5-9B", "Qwen3.5-9B (BF16+KV FP8)", ["--gpu-memory-utilization", "0.85", "--kv-cache-dtype", "fp8", "--max-num-seqs", "8", "--max-model-len", "8192", "--language-model-only"]),
    ]
    out = dict(experiment="Clean vLLM on 5090desktop 32GB Qwen3.8-27B-FP8 (dedicated GPU0, driver 595.11)",
               vllm_version=r.stdout.strip(), modes={})

    for idx, (name, mpath, mlabel, fl) in enumerate(modes):
        MODEL = mpath
        while gpu_free() < 26000:
            log(f"waiting GPU0 free >=27GB (now {gpu_free()})...")
            time.sleep(10)
        port = 18541 + idx
        u0 = gpu_used()
        cmd = [VLLM_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--served-model-name", "m",
               "--host", "127.0.0.1", "--port", str(port)] + fl
        logp = f"/home/fourdvlab/vllm_desk_{name}.log"
        lf = open(logp, "w")
        t0 = time.time()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        entry = dict(flags=fl, model_label=mlabel, model_path=mpath)
        try:
            ready = False
            while time.time() - t0 < 600:
                if proc.poll() is not None:
                    break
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
                entry["gpu_vram_delta_gb"] = round((gpu_used() - u0) / 1024, 2)
                entry["gpu_total_free_after_gb"] = round(gpu_free() / 1024, 2)
                entry["server_rss_gb"] = rss_gb(proc.pid)
                entry["bench"] = bench(port)
            else:
                entry["log_tail"] = open(logp, errors="ignore").read()[-3000:]
                log("FAILED START", name, entry["log_tail"][-500:])
        finally:
            def _tree(root):
                allp = {}
                for _d in os.listdir("/proc"):
                    if _d.isdigit():
                        try:
                            st = open(f"/proc/{_d}/stat").read().rsplit(")", 1)[1].split()
                            allp[int(_d)] = int(st[1])
                        except Exception:
                            pass
                kids = {}
                for k, pp in allp.items(): kids.setdefault(pp, []).append(k)
                out_ids, stack = [], [root]
                while stack:
                    x = stack.pop(); out_ids.append(x); stack.extend(kids.get(x, []))
                return out_ids
            for sig in (signal.SIGTERM, signal.SIGKILL):
                ids = list(reversed(_tree(proc.pid)))
                for i2 in ids:
                    try: os.kill(i2, sig)
                    except Exception: pass
                time.sleep(6)
                if proc.poll() is not None and not any(os.path.exists(f"/proc/{i2}") for i2 in _tree(proc.pid)):
                    break
            lf.close()
            time.sleep(8)
        out["modes"][name] = entry
        json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log("MODE DONE", name, "ready=", ready, "vramGB=", entry.get("gpu_vram_delta_gb"), "dec=", entry.get("bench", {}).get("single", {}).get("decode_tok_s"))

    out["done"] = True
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("VLLM_DESK_ALL_DONE")


if __name__ == "__main__":
    main()
