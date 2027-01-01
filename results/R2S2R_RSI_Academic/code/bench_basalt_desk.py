# -*- coding: utf-8 -*-
"""Basalt Qwen4-35B-A3B NVFP4 inference benchmark on 5090desktop GPU0 (driver 595, 32GB).
Compares ple-io (direct NVMe vs ram) and KV precision (int8 vs nvfp4) VRAM/RAM tradeoffs.
Uses official p5_tokens semantic evaluator and the exact same 12 repair cases as other engines."""
import os, sys, json, time, subprocess, urllib.request, signal, re, concurrent.futures

ROOT = "/home/fourdvlab/basalt_rsi"
PKG = f"{ROOT}/basalt-v0.12.0-linux-x64"
PACK = f"{ROOT}/models/Qwen4-35B-A3B-NVFP4.basalt"
BIN = f"{PKG}/bin/basalt"
PY = "/home/fourdvlab/projects/FastWAM/.venv/bin/python"
sys.path.insert(0, "/home/fourdvlab/tzh_rsi_dsl")

OUT = "/home/fourdvlab/tzh_rsi_dsl/basalt_qwen4_bench.json"

ENV = dict(os.environ, LD_LIBRARY_PATH=f"{ROOT}/libcublas:" + os.environ.get("LD_LIBRARY_PATH", ""))


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


def gpu_free():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"]).decode()
    return int(out.strip())


def gpu_used():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"]).decode()
    return int(out.strip())


def rss_gb(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def http_json(url, payload=None, timeout=240):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(port, body, timeout=240):
    body = dict(body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    body.setdefault("reasoning_effort", "none")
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


def bench(port, cases, T):
    out = {}
    # non-stream native usage timing too
    t0 = time.time()
    s1 = stream_chat(port, dict(model="qwen4", messages=[{"role": "user", "content": "桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。请给出放置顺序建议。"}], max_tokens=160, temperature=0.0))
    out["single"] = s1
    log("single stream:", s1)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(lambda i: stream_chat(port, dict(model="qwen4", messages=[{"role": "user", "content": f"任务{i+1}：列出双臂协作放置的安全检查清单。"}], max_tokens=128, temperature=0.0)), range(4)))
    wall_c = time.time() - t0
    tot = sum(o["comp_tokens"] for o in outs)
    out["concurrency"] = dict(n=4, wall_s=round(wall_c, 2), total_tokens=tot, agg_tok_s=round(tot / max(0.01, wall_c), 2))
    log("concurrency:", out["concurrency"])

    sys_msg = ("你是机器人分层规划器的故障归因与纠错专家。输入给出桌面物体坐标、用户指令、以及规划器生成的错误DSL计划。"
               "DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
               "规则：x<0默认左臂L、x>=0默认右臂R（除非明确交接）；交接后由接手方放置（HANDOFF_TO_R后右臂放，HANDOFF_TO_L后左臂放）；"
               '直接只输出一个JSON对象：{"error_type": "arm_choice", "corrected_dsl": "修正后的完整DSL字符串"}')
    nj = n_syn = n_sem = 0; walls = []; per_case = []
    for i, c in enumerate(cases):
        body = dict(model="qwen4", messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{c['user']}\n\n错误规划DSL：\n{c['pred']}"}],
                    max_tokens=380, temperature=0.0, reasoning_effort="none")
        t0 = time.time()
        try:
            r = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=240)
            content = (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            content = ""
        walls.append(round(time.time() - t0, 2))
        j_ok = syn_ok = sem_ok = False
        try:
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                obj = json.loads(m.group(0)); j_ok = True
                cd = obj.get("corrected_dsl")
                if isinstance(cd, str) and cd.strip():
                    ns = normalize_dsl_text(cd)
                    es = T.eval_symbols(T.encode_dsl(ns), c["gt"], tol=0.5)
                    syn_ok = bool(es["syntax_ok"]); sem_ok = bool(es["semantic_ok"])
        except Exception:
            pass
        nj += int(j_ok); n_syn += int(syn_ok); n_sem += int(sem_ok)
        per_case.append(dict(i=i, json_ok=j_ok, syn=syn_ok, sem=sem_ok, wall_s=walls[-1], raw=content[:400]))
        log(f"repair {i} json={j_ok} syn={syn_ok} sem={sem_ok} t={walls[-1]}s")
    n = len(cases)
    out["repair"] = dict(n=n, json_valid_rate=round(nj / n, 4), norm_syn_rate=round(n_syn / n, 4),
                         norm_sem_rate=round(n_sem / n, 4), mean_wall_s=round(sum(walls) / n, 2), per_case=per_case)
    return out


def main():
    # Wait for pack readiness
    t_wait = time.time()
    while not os.path.exists(f"{ROOT}/PACK_READY"):
        if time.time() - t_wait > 3600:
            raise TimeoutError("PACK_READY not produced within 1h")
        time.sleep(15)
    log("PACK_READY found, starting Basalt benchmarks")

    # Load shared repair cases (identical 12 cases as 148 runner) via T scoring
    import p5_tokens as T
    # Cases identical to bench_148 generator from fixed_exam_suite.json
    suite = json.load(open("/home/fourdvlab/tzh_rsi_dsl/fixed_exam_suite.json", encoding="utf-8")) if os.path.exists("/home/fourdvlab/tzh_rsi_dsl/fixed_exam_suite.json") else None
    cases_path = f"{ROOT}/bench_repair_cases.json"
    if os.path.exists(cases_path):
        cases = json.load(open(cases_path, encoding="utf-8"))
    else:
        cases = []
        for r in suite["ExamA_CompNew"][:6] + suite["ExamB_NewTpl"][:6]:
            gt = r["dsl"]
            pred = gt.replace("PICK(L,", "PICK(R,").replace("PLACE_IN(L,", "PLACE_IN(R,").replace("PLACE_AT(L,", "PLACE_AT(R,")
            cases.append(dict(user=r["user"], gt=gt, pred=pred, category=r["category"]))
        json.dump(cases, open(cases_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    modes = [
        ("B1_pleDirect_kvInt8", ["--kv", "int8", "--ple-io", "direct"]),
        ("B2_pleRam_kvInt8", ["--kv", "int8", "--ple-io", "ram"]),
        ("B3_pleRam_kvNVFP4", ["--kv", "nvfp4", "--ple-io", "ram"]),
    ]
    out = dict(experiment="Basalt v0.12.0 Qwen4-35B-A3B-NVFP4 on 5090desktop GPU0 (32GB, driver 595.11, cuBLAS 13.1 user-space)",
               model=PACK, modes={})

    for idx, (name, fl) in enumerate(modes):
        port = 18091 + idx
        while gpu_free() < 26000:
            log(f"waiting GPU0 free >= 26GB (now {gpu_free()} MiB)...")
            time.sleep(10)
        u0 = gpu_used()
        cmd = [BIN, "serve", PACK, "--host", "127.0.0.1", "--port", str(port), "--max-running", "4", "--max-context", "8192"] + fl
        logp = f"{ROOT}/server_{name}.log"
        lf = open(logp, "w")
        log("START", name, " ".join(cmd))
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=PKG, env=ENV, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        entry = dict(flags=fl, cmd=cmd, free_before_mib=gpu_free())
        try:
            ready = False
            while time.time() - t0 < 600:
                if proc.poll() is not None:
                    break
                try:
                    hb = http_json(f"http://127.0.0.1:{port}/health", timeout=5)
                    if hb.get("loaded", True) is True:
                        ready = True; break
                except Exception:
                    pass
                time.sleep(3)
            entry["startup_s"] = round(time.time() - t0, 1)
            entry["ready"] = ready
            txt_log = open(logp, errors="ignore").read()
            entry["placement_lines"] = [ln.strip() for ln in txt_log.splitlines() if re.search(r"placed|expert|VRAM|RAM|vram|kv |drafter|mtp|dflash", ln, re.I)][-40:]
            if ready:
                time.sleep(5)
                u1 = gpu_used()
                entry["gpu_vram_delta_gb"] = round((u1 - u0) / 1024, 2)
                entry["gpu_total_used_gb"] = round(u1 / 1024, 2)
                entry["server_rss_gb"] = rss_gb(proc.pid)
                entry["bench"] = bench(port, cases, T)
                entry["server_rss_gb_end"] = rss_gb(proc.pid)
                # Try fetch engine stats endpoint if present
                try:
                    entry["stats"] = http_json(f"http://127.0.0.1:{port}/api/stats", timeout=5)
                except Exception:
                    pass
            else:
                entry["log_tail"] = txt_log[-3500:]
                log("FAILED START", name, entry["log_tail"][-800:])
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
            time.sleep(10)
        out["modes"][name] = entry
        json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log("MODE DONE", name, "ready=", ready, "vramGB=", entry.get("gpu_vram_delta_gb"), "dec=", entry.get("bench", {}).get("single", {}).get("decode_tok_s"))

    out["done"] = True
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("BASALT_BENCH_ALL_DONE")


if __name__ == "__main__":
    main()
