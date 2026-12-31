# -*- coding: utf-8 -*-
"""Benchmark Qwen4-35B-A3B (and other GGUF LLMs) with partial weight + KV cache CPU offload on 5090desktop.

Measures startup time, VRAM & RSS RAM footprint, prefill/decode throughput, and real planner failure
attribution & plan-repair accuracy scored by our official DSL semantic verifier.
"""
import os, sys, json, time, subprocess, urllib.request, urllib.error, signal, re, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--port", type=int, default=18123)
ap.add_argument("--out", default="/home/fourdvlab/tzh_rsi_dsl/moe_qwen4_bench.json")
ap.add_argument("--n-cases", type=int, default=12)
ap.add_argument("--bin-dir", default="/home/fourdvlab/tzh_llama_bin")
ap.add_argument("--modes-json", default="")
ap.add_argument("--min-free-mb", type=int, default=6500)
ap.add_argument("--no-think", action="store_true")
ap.add_argument("--max-tokens", type=int, default=420)
ap.add_argument("--template-kwargs-json", default="")
args = ap.parse_args()

sys.path.insert(0, "/home/fourdvlab/tzh_rsi_dsl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch  # noqa: F401 (only used for dtype compat libs presence)
import atomic_dsl as A
import rsi_common as R
import p5_tokens as T


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())

CUD = "/home/fourdvlab/projects/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cuda_runtime/lib"
CUBL = "/home/fourdvlab/projects/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cublas/lib"
ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = args.bin_dir + ":" + CUD + ":" + CUBL + ":" + ENV.get("LD_LIBRARY_PATH", "")
ENV["CUDA_VISIBLE_DEVICES"] = "0"


def gpu_stats():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits", "-i", "0"]).decode()
    used, free = out.strip().split(",")
    return int(used), int(free)


def rss_gb(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def http_json(method, url, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# build fixed evaluation cases from R1 errors (stratified across categories)
r1 = json.load(open("/home/fourdvlab/tzh_rsi_dsl/rsi_round1_results.json", encoding="utf-8"))
sft0 = json.load(open("/home/fourdvlab/tzh_rsi_dsl/rsi_sft0_results.json", encoding="utf-8"))["results"]
cases = []
NUM = r"-?\d+(?:\.\d+)?"

def rule_err_key(pred, gt):
    if not pred or "PICK(" not in pred or "PLACE" not in pred:
        return "object_or_type"
    if ("HANDOFF_TO_R" in pred) != ("HANDOFF_TO_R" in gt) or ("HANDOFF_TO_L" in pred) != ("HANDOFF_TO_L" in gt):
        return "handoff"
    if re.findall(r"PICK\(([LR]),", pred) != re.findall(r"PICK\(([LR]),", gt):
        return "arm_choice"
    if ("PLACE_IN" in pred) != ("PLACE_IN" in gt):
        return "object_or_type"
    return "offset_value"

pools = {"arm_choice": [], "handoff": [], "offset_value": [], "object_or_type": []}
for src in [sft0["ExamA_CompNew"], sft0["ExamB_NewTpl"], r1["arms"]["CorrSFT"]["eval"]["ExamA_CompNew"], r1["arms"]["CorrSFT"]["eval"]["ExamC_NewSkillTpl"]]:
    for p in src["preds"]:
        if p["semantic"] or not p["pred"]:
            continue
        k = rule_err_key(p["pred"], p["gt"])
        pools[k].append(p)
for k, target in [("arm_choice", 5), ("handoff", 3), ("offset_value", 2), ("object_or_type", 2)]:
    cases.extend(pools[k][:target])
cases = cases[:args.n_cases]

LABEL_DESC = {
    "arm_choice": "取物臂或放置臂选择错误（没有按场景物体x正负选默认臂，也没有按交接链换手）",
    "handoff": "交接缺失、多余或交接方向(L->R vs R->L)混淆",
    "offset_value": "偏移量(dx/dy)数值或正负方向错误",
    "object_or_type": "目标物体、容器、放置类型或任务步数错误",
}

m_min_map = {}
if args.modes_json:
    _raw_modes = json.loads(args.modes_json)
    modes = []
    for m in _raw_modes:
        modes.append((m[0], m[1]))
        if len(m) >= 3:
            m_min_map[m[0]] = int(m[2])
else:
    modes = [
        ("cmoe_expertsCPU_KVgpu", ["-ngl", "99", "-cmoe"]),
        ("partMoE30layersCPU_KVgpu", ["-ngl", "99", "-ncmoe", "30"]),
        ("cmoe_expertsCPU_KVcpu", ["-ngl", "99", "-cmoe", "-nkvo"]),
    ]

results = dict(model=args.model, tag=args.tag, cases_gt_types=[rule_err_key(c["pred"], c["gt"]) for c in cases], modes={})

for mname, mflags in modes:
    u, f = gpu_stats()
    entry = dict(flags=mflags, free_vram_before_MiB=f)
    mm_req = m_min_map.get(mname, args.min_free_mb)
    if f < mm_req:
        entry["skipped"] = f"unsafe low free VRAM {f} MiB (min required {mm_req})"
        results["modes"][mname] = entry
        continue
    logp = f"/home/fourdvlab/tzh_rsi_dsl/server_{args.tag}_{mname}.log"
    lf = open(logp, "w")
    cmd = [os.path.join(args.bin_dir, "llama-server"), "-m", args.model,
           "--host", "127.0.0.1", "--port", str(args.port), "-c", "8192", "-t", "16", "--parallel", "1", "--jinja",
           "-ctk", "q8_0", "-ctv", "q8_0"] + mflags
    t_start = time.time()
    proc = subprocess.Popen(cmd, env=ENV, stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False
        while time.time() - t_start < 300:
            if proc.poll() is not None:
                break
            try:
                r = urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=3)
                if r.status == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2)
        entry["startup_s"] = round(time.time() - t_start, 1)
        entry["ready"] = ready
        if not ready:
            entry["fail_log_tail"] = open(logp).read()[-2000:]
            results["modes"][mname] = entry
            continue
        ug, _ = gpu_stats()
        entry["gpu_vram_delta_MiB"] = ug - u
        entry["gpu_vram_total_used_MiB"] = ug
        entry["server_rss_GB"] = rss_gb(proc.pid)

        # speed tests: short (~200 tok) and long (~2000 tok) prompts, decode 128 tokens
        speed = {}
        for sname, repeat in [("short_prompt", 1), ("long_prompt", 3)]:
            text = ("桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。双臂机器人位于中间。请规划路径。" * (12 if repeat > 1 else 4))
            t0 = time.time()
            resp = http_json("POST", f"http://127.0.0.1:{args.port}/v1/chat/completions",
                             dict(model="m", messages=[{"role": "user", "content": text + "\n请给出放置顺序建议。"}], max_tokens=128, temperature=0.0), timeout=180)
            wall = time.time() - t0
            u_info = resp.get("usage", {})
            tim = resp.get("timings", {})
            speed[sname] = dict(wall_s=round(wall, 2), prompt_tokens=u_info.get("prompt_tokens"),
                                completion_tokens=u_info.get("completion_tokens"),
                                decode_tok_s=round(float(tim.get("predicted_per_second", 0.0)), 2),
                                prefill_tok_s=round(float(tim.get("prompt_per_second", 0.0)), 2),
                                rss_GB_after=rss_gb(proc.pid))
        entry["speed"] = speed

        # attribution & repair task on real R1 failure cases (no response_format constraint -> measures raw JSON discipline too)
        n_json_ok, n_type_ok, n_fix_sem_ok, n_norm_sem_ok, n_norm_syn_ok = 0, 0, 0, 0, 0
        per_case = []
        tok = None
        maps = None
        for ci, c in enumerate(cases):
            gt_key = rule_err_key(c["pred"], c["gt"])
            sys_msg = ("你是机器人分层规划器的故障归因与纠错专家。输入给出桌面物体坐标、用户中文指令、以及规划器生成的错误DSL计划。"
                       "DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
                       "规则：x<0默认左臂L、x>=0默认右臂R（除非明确交接）；交接后由接手方放置（HANDOFF_TO_R后右臂放，HANDOFF_TO_L后左臂放）；"
                       "OFFSET_FROM中dx<0表示左、dx>0右，dy<0表示朝向机器人前方、dy>0后方。直接只输出一个JSON对象，不要多余文字："
                       '{"error_type": "arm_choice"|"handoff"|"offset_value"|"object_or_type", "corrected_dsl": "修正后的完整DSL字符串"}')
            usr = f"{c['user']}\n\n错误规划DSL：\n{c['pred']}"
            t0 = time.time()
            try:
                pl_body = dict(model="m", messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr}],
                               max_tokens=args.max_tokens, temperature=0.0)
                if args.no_think:
                    pl_body["chat_template_kwargs"] = {"enable_thinking": False}
                if args.template_kwargs_json:
                    pl_body["chat_template_kwargs"] = json.loads(args.template_kwargs_json)
                resp = http_json("POST", f"http://127.0.0.1:{args.port}/v1/chat/completions", pl_body, timeout=180)
                content = resp["choices"][0]["message"]["content"].strip()
                dt = time.time() - t0
            except Exception as e:
                content, dt = str(e), 0.0
            j_ok, ty_ok, fx_ok = False, False, False
            obj = None
            try:
                m_j = re.search(r"\{.*\}", content, re.S)
                if m_j:
                    obj = json.loads(m_j.group(0))
                    j_ok = True
            except Exception:
                j_ok = False
            if j_ok and isinstance(obj, dict):
                if obj.get("error_type") == gt_key:
                    ty_ok = True
                cd = obj.get("corrected_dsl")
                if isinstance(cd, str) and cd.strip():
                    try:
                        if tok is None:
                            tok = R.load_tokenizer()
                            maps = R.build_llama_maps(tok)
                        tids = A.encode_dsl_atomic(cd.strip(), maps)
                        ev = A.eval_atomic(tids, c["gt"], maps)
                        fx_ok = bool(ev["semantic_ok"])
                    except Exception:
                        fx_ok = False
            n_norm_ok = False
            n_norm_syn = False
            if j_ok and isinstance(obj, dict) and isinstance(obj.get("corrected_dsl"), str):
                try:
                    ns = normalize_dsl_text(obj["corrected_dsl"])
                    r_nm = T.eval_symbols(T.encode_dsl(ns), c["gt"], tol=0.5)
                    n_norm_ok = bool(r_nm["semantic_ok"])
                    n_norm_syn = bool(r_nm["syntax_ok"])
                except Exception:
                    pass
            n_json_ok += int(j_ok); n_type_ok += int(ty_ok); n_fix_sem_ok += int(fx_ok)
            n_norm_sem_ok += int(n_norm_ok); n_norm_syn_ok += int(n_norm_syn)
            per_case.append(dict(case_idx=ci, gt_err_type=gt_key, json_ok=j_ok, type_ok=ty_ok, fix_semantic_ok=fx_ok,
                                 norm_syn_ok=n_norm_syn, norm_semantic_ok=n_norm_ok, wall_s=round(dt, 2), raw_content=content[:600]))
            print(f"[{args.tag} {mname}] case {ci} gt={gt_key} json={j_ok} type_ok={ty_ok} raw_fix={fx_ok} norm_fix={n_norm_ok} t={dt:.1f}s", flush=True)
        n = len(cases)
        entry["attribution_repair"] = dict(n=n, json_valid_rate=round(n_json_ok / n, 4),
                                           root_cause_acc=round(n_type_ok / n, 4),
                                           repaired_dsl_semantic_acc=round(n_fix_sem_ok / n, 4),
                                           norm_syn_rate=round(n_norm_syn_ok / n, 4),
                                           norm_repaired_semantic_acc=round(n_norm_sem_ok / n, 4),
                                           per_case=per_case)
        entry["server_rss_GB_final"] = rss_gb(proc.pid)
        ug_end, _ = gpu_stats()
        entry["gpu_vram_used_end_MiB"] = ug_end
        results["modes"][mname] = entry
        json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)
        print(f"[MODE DONE {args.tag} {mname}] {entry.get('speed')} attrib={entry.get('attribution_repair', {}).get('json_valid_rate')} type_acc={entry.get('attribution_repair', {}).get('root_cause_acc')} fix_acc={entry.get('attribution_repair', {}).get('repaired_dsl_semantic_acc')}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        lf.close()
        time.sleep(5)

results["done"] = True
json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)
print(f"MOE_BENCH_DONE {args.tag}", flush=True)
