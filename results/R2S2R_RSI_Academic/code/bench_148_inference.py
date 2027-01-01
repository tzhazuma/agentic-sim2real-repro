# -*- coding: utf-8 -*-
"""Large-model inference efficiency benchmark on 148 (substitute for unreachable 149).
Compares llama.cpp (multi-GPU layer split / partial layers / KV placement) and vLLM 0.26
(tensor parallel + --cpu-offload-gb + FP8 KV cache + CUDA graph/eager) on 27B-class models.
Safety: selects only GPUs with >= 11.2GB free, low gpu-memory-utilization targets so other users keep headroom,
all compilation caches in /dev/shm RAM disk, exact process-group cleanup of spawned servers only."""
import os, sys, json, time, subprocess, urllib.request, signal, re, shutil, concurrent.futures

ROOT = "/mnt/data/tzh_rsi_148"
OUT_JSON = os.path.join(ROOT, "bench_148_inference.json")
SHM = "/dev/shm/tzh_148_bench"
os.makedirs(SHM, exist_ok=True)
sys.path.insert(0, ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import p5_tokens as T

LL_BIN = "/mnt/data/tzh_llamacpp/llama_cpp_src/build/bin/llama-server"
PY = "/home/tangzh/exp23/venv312/bin/python"
GGUF_SRC = "/mnt/nas_datasets/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf"
GGUF_SHM = os.path.join(SHM, "qwen38_27b.gguf")
FP8_SRC = "/mnt/nas_datasets/models/qwen3.6-27b-fp8"
FP8_CLEAN = os.path.join(SHM, "qwen36_27b_fp8_clean")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


def build_cases():
    suite = json.load(open(os.path.join(ROOT, "fixed_exam_suite.json"), encoding="utf-8"))
    cases = []
    for src_name in ("ExamA_CompNew", "ExamB_NewTpl"):
        for r in suite[src_name][:6]:
            gt = r["dsl"]
            pred = gt.replace("PICK(L,", "PICK(R,").replace("PLACE_IN(L,", "PLACE_IN(R,").replace("PLACE_AT(L,", "PLACE_AT(R,")
            cases.append(dict(user=r["user"], gt=gt, pred=pred, category=r["category"]))
    return cases


CASES = build_cases()
json.dump(CASES, open(os.path.join(ROOT, "bench_repair_cases.json"), "w"), ensure_ascii=False, indent=2)


def http_json(method, url, payload=None, timeout=240):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(port, body, timeout=240):
    body = dict(body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    t_last = None
    n_tok_chunks = 0
    text_parts = []
    usage = {}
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
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or ""
                if txt or rtxt:
                    now = time.time()
                    if ttft is None:
                        ttft = now - t0
                    t_last = now
                    n_tok_chunks += 1
                    if txt:
                        text_parts.append(txt)
    t_end = time.time()
    comp_toks = int(usage.get("completion_tokens") or n_tok_chunks)
    dec_dur = max(1e-3, (t_last - (t0 + (ttft or 0))) if (t_last and ttft is not None) else (t_end - t0))
    return dict(text="".join(text_parts), ttft_s=round(ttft or 0.0, 4), wall_s=round(t_end - t0, 3),
                comp_tokens=comp_toks, prompt_tokens=int(usage.get("prompt_tokens") or 0),
                decode_tok_s=round(max(0, comp_toks - 1) / dec_dur, 2) if comp_toks > 1 else 0.0)


def eval_repair(port, no_think=True):
    sys_msg = (
        "你是机器人分层规划器的故障归因与纠错专家。输入给出桌面物体坐标、用户指令、以及规划器生成的错误DSL计划。"
        "DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
        "规则：x<0默认左臂L、x>=0默认右臂R（除非明确交接）；交接后由接手方放置（HANDOFF_TO_R后右臂放，HANDOFF_TO_L后左臂放）。"
        '直接只输出一个JSON对象：{"error_type": "arm_choice", "corrected_dsl": "修正后的完整DSL字符串"}'
    )
    n_json = n_norm_syn = n_norm_sem = 0
    walls = []
    t_rep0 = time.time()
    done_n = 0
    for i, c in enumerate(CASES[:8]):
        if time.time() - t_rep0 > 150 and done_n >= 2:
            log(f"  repair time budget reached after {done_n} cases, stopping early")
            break
        done_n += 1
        usr = f"{c['user']}\n\n错误规划DSL：\n{c['pred']}"
        body = dict(model="m", messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr}],
                    max_tokens=220, temperature=0.0)
        if no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        try:
            resp = http_json("POST", f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=240)
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
        except Exception as e:
            content = ""
        walls.append(round(time.time() - t0, 2))
        j_ok = False; ns_ok = False; nm_ok = False
        try:
            m_j = re.search(r"\{.*\}", content, re.S)
            if m_j:
                obj = json.loads(m_j.group(0))
                j_ok = True
                cd = obj.get("corrected_dsl")
                if isinstance(cd, str) and cd.strip():
                    ns = normalize_dsl_text(cd)
                    r_nm = T.eval_symbols(T.encode_dsl(ns), c["gt"], tol=0.5)
                    ns_ok = bool(r_nm["syntax_ok"])
                    nm_ok = bool(r_nm["semantic_ok"])
        except Exception:
            pass
        n_json += int(j_ok); n_norm_syn += int(ns_ok); n_norm_sem += int(nm_ok)
        log(f"  repair case {i}: json={j_ok} syn={ns_ok} sem={nm_ok} t={walls[-1]}s")
    n = max(1, done_n)
    return dict(n=done_n, json_valid_rate=round(n_json / n, 4), norm_syn_rate=round(n_norm_syn / n, 4),
                norm_sem_rate=round(n_norm_sem / n, 4), mean_case_wall_s=round(sum(walls) / n, 2))


def gpu_free_map():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).decode()
    m = {}
    for ln in out.strip().splitlines():
        i, f = ln.split(",")
        m[int(i.strip())] = int(f.strip())
    return m


def gpu_used_map(ids):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]).decode()
    m = {}
    for ln in out.strip().splitlines():
        i, u = ln.split(",")
        i = int(i.strip())
        if i in ids:
            m[i] = int(u.strip())
    return m


def rss_gb(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def bench_server(port, engine_label, extra_conc=2):
    sp = {}
    sp["single_speed_stream"] = stream_chat(port, dict(model="m", messages=[{"role": "user", "content": "桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。请给出放置顺序建议。"}], max_tokens=72, temperature=0.0, chat_template_kwargs={"enable_thinking": False}))
    log(f"  [{engine_label}] single stream: {sp['single_speed_stream']}")
    # 4-way concurrent throughput
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=extra_conc) as ex:
        futs = [ex.submit(stream_chat, port, dict(model="m", messages=[{"role": "user", "content": f"任务{i+1}：给出双臂协作放置的安全检查清单。"}], max_tokens=48, temperature=0.0, chat_template_kwargs={"enable_thinking": False})) for i in range(extra_conc)]
        outs = [f.result() for f in futs]
    wall_c = time.time() - t0
    tot_tok = sum(o["comp_tokens"] for o in outs)
    sp["concurrency"] = dict(n=extra_conc, wall_s=round(wall_c, 2), total_tokens=tot_tok,
                             agg_tok_s=round(tot_tok / max(0.01, wall_c), 2),
                             mean_ttft_s=round(sum(o["ttft_s"] for o in outs) / extra_conc, 3))
    log(f"  [{engine_label}] concurrency: {sp['concurrency']}")
    sp["repair"] = eval_repair(port, no_think=True)
    return sp


def prepare_models():
    if not os.path.exists(GGUF_SHM) or os.path.getsize(GGUF_SHM) != os.path.getsize(GGUF_SRC):
        log("copying Qwen3.8-27B GGUF to /dev/shm RAM disk...")
        t0 = time.time()
        shutil.copyfile(GGUF_SRC, GGUF_SHM)
        log(f"GGUF copied in {time.time()-t0:.1f}s size={os.path.getsize(GGUF_SHM)}")
    if os.path.isdir(FP8_CLEAN):
        shutil.rmtree(FP8_CLEAN)
    os.makedirs(FP8_CLEAN)
    for fn in os.listdir(FP8_SRC):
        if fn.endswith(".safetensors"):
            os.symlink(os.path.join(FP8_SRC, fn), os.path.join(FP8_CLEAN, fn))
        elif fn in ("model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                    "generation_config.json", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
            shutil.copy2(os.path.join(FP8_SRC, fn), os.path.join(FP8_CLEAN, fn))
    shutil.copy2(os.path.join(FP8_SRC, "config.json.bak"), os.path.join(FP8_CLEAN, "config.json"))
    log("FP8 clean symlink dir prepared:", len(os.listdir(FP8_CLEAN)), "entries")


def run_llama_mode(name, gpu_ids, extra_flags, port=18321):
    fm = gpu_free_map()
    min_free = min(fm.get(g, 0) for g in gpu_ids)
    entry = dict(engine="llama.cpp", model="Qwen3.8-27B-Q4_K_XL", physical_gpus=gpu_ids, extra_flags=extra_flags)
    entry["free_per_gpu_before_mib"] = {g: fm.get(g) for g in gpu_ids}
    if min_free < 10500:
        entry["skipped"] = f"free VRAM {min_free} < 10500 MiB"
        return entry
    entry["min_free_guard_mib"] = 10500
    u_before = gpu_used_map(gpu_ids)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpu_ids),
               LD_LIBRARY_PATH="/mnt/data/tzh_llamacpp/llama_cpp_src/build/bin:/usr/local/cuda-12.8/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""))
    cmd = [LL_BIN, "-m", GGUF_SHM, "--host", "127.0.0.1", "--port", str(port), "-c", "16384", "-np", "4",
           "--jinja", "-ctk", "q8_0", "-ctv", "q8_0"] + extra_flags
    logp = os.path.join(SHM, f"ll_{name}.log")
    lf = open(logp, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ready = False
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                break
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                    ready = True; break
            except Exception:
                pass
            time.sleep(2)
        entry["startup_s"] = round(time.time() - t0, 1)
        entry["ready"] = ready
        if not ready:
            entry["log_tail"] = open(logp).read()[-2500:]
            log(f"[{name}] llama failed to start")
            return entry
        u_after = gpu_used_map(gpu_ids)
        entry["gpu_used_delta_mib"] = {g: u_after.get(g, 0) - u_before.get(g, 0) for g in gpu_ids}
        entry["gpu_total_free_after_mib"] = {g: gpu_free_map().get(g) for g in gpu_ids}
        entry["server_rss_gb"] = rss_gb(proc.pid)
        entry["bench"] = bench_server(port, name)
        return entry
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        lf.close()
        time.sleep(6)


def run_vllm_mode(name, gpu_ids, flags, port=18331):
    fm = gpu_free_map()
    min_free = min(fm.get(g, 0) for g in gpu_ids)
    entry = dict(engine="vLLM-0.26.0", model="Qwen3.6-27B-FP8", physical_gpus=gpu_ids, flags=flags,
                 free_per_gpu_before_mib={g: fm.get(g) for g in gpu_ids})
    if min_free < 10500:
        entry["skipped"] = f"free VRAM {min_free} < 10500 MiB"
        return entry
    u_before = gpu_used_map(gpu_ids)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpu_ids),
               VLLM_WORKER_MULTIPROC_METHOD="spawn",
               XDG_CACHE_HOME=os.path.join(SHM, "xdg_cache"),
               TORCHINDUCTOR_CACHE_DIR=os.path.join(SHM, "inductor_cache"),
               TRITON_CACHE_DIR=os.path.join(SHM, "triton_cache"),
               HF_HOME=os.path.join(SHM, "hf_home"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    os.makedirs(env["XDG_CACHE_HOME"], exist_ok=True)
    cmd = [PY, "-m", "vllm.entrypoints.openai.api_server", "--model", FP8_CLEAN, "--served-model-name", "m",
           "--host", "127.0.0.1", "--port", str(port), "--trust-remote-code"] + flags
    logp = os.path.join(SHM, f"vllm_{name}.log")
    lf = open(logp, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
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
        if not ready:
            entry["log_tail"] = open(logp).read()[-4000:]
            log(f"[{name}] vllm failed to start rc={proc.poll()}")
            return entry
        time.sleep(5)
        u_after = gpu_used_map(gpu_ids)
        entry["gpu_used_delta_mib"] = {g: u_after.get(g, 0) - u_before.get(g, 0) for g in gpu_ids}
        entry["gpu_total_free_after_mib"] = {g: gpu_free_map().get(g) for g in gpu_ids}
        entry["bench"] = bench_server(port, name)
        return entry
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        time.sleep(12)
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=15)
        except Exception:
            pass
        lf.close()
        time.sleep(8)


def main():
    t_all = time.time()
    prepare_models()
    out = dict(experiment="148 large-model multi-engine VRAM/RAM placement benchmark (149 unreachable -> 148)", llama={}, vllm={})
    safe2 = sorted([g for g, f in gpu_free_map().items() if f >= 11000], key=lambda g: -gpu_free_map()[g])[:2]
    log("selected safe GPUs:", safe2, gpu_free_map())

    ll_modes = []
    if safe2:
        ll_modes.append(("L1_1GPU_L16of64_KVgpu", [safe2[0]], ["-ngl", "16"]))
        if len(safe2) >= 2:
            ll_modes.append(("L2_2GPU_AllLayer_KVgpu", safe2[:2], ["-ngl", "99", "--split-mode", "layer", "--tensor-split", "1,1"]))
            ll_modes.append(("L3_2GPU_AllLayer_KVcpu", safe2[:2], ["-ngl", "99", "--split-mode", "layer", "--tensor-split", "1,1", "-nkvo"]))
    for name, gids, fl in ll_modes:
        log(f"=== LLAMA MODE {name} ===")
        out["llama"][name] = run_llama_mode(name, gids, fl)
        json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"=== DONE LLAMA MODE {name} ready={out['llama'][name].get('ready')} ===")

    if len(safe2) >= 2:
        v_modes = [
            ("V1_TP2_cpuOff16_kvFP8_eager", ["--tensor-parallel-size", "2", "--gpu-memory-utilization", "0.28", "--cpu-offload-gb", "16", "--kv-cache-dtype", "fp8", "--max-model-len", "4096", "--enforce-eager", "--max-num-seqs", "4"]),
            ("V2_TP2_cpuOff10_kvFP8_eager", ["--tensor-parallel-size", "2", "--gpu-memory-utilization", "0.30", "--cpu-offload-gb", "10", "--kv-cache-dtype", "fp8", "--max-model-len", "4096", "--enforce-eager", "--max-num-seqs", "4"]),
    
        ]
        for name, fl in v_modes:
            log(f"=== VLLM MODE {name} ===")
            out["vllm"][name] = run_vllm_mode(name, safe2[:2], fl)
            json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            log(f"=== DONE VLLM MODE {name} ready={out['vllm'][name].get('ready')} ===")

    out["total_wall_s"] = round(time.time() - t_all, 1)
    out["done"] = True
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("BENCH_148_INFERENCE_ALL_DONE wall_s=", out["total_wall_s"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc()
        raise
