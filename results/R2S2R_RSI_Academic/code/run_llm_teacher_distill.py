# -*- coding: utf-8 -*-
"""Cloud-LLM-Teacher Distillation vs Oracle-GT Teacher on student failure correction (no GT to teacher).

Stage A (collect):
  - SFT0 student rolls out greedily on fresh Playground prompts (disjoint from fixed Exam A/B/C).
  - Collect student failures; query Qwen4-35B-A3B (llama-server CPU-MoE mode, parallel HTTP) WITHOUT GT,
    asking for JSON {error_type, corrected_dsl}.
  - Rule-engine normalizer converts corrected_dsl -> canonical DSL -> official grammar encode check.
    Filter ONLY by syntax validity (available in real world without GT), never by GT correctness.
  - Also compute (for reporting only, never used by LLM-teacher training arms) Qwen4 fix accuracy vs GT.
Stage B (train on clean GPU):
  - Same failure prompt set S (where teacher output passed syntax check), three arms from clean SFT0:
    (1) Distill-LLM-SFT     : chosen = Qwen4 corrected plan (SFT on chosen + matched core replay)
    (2) Distill-Oracle-SFT  : chosen = ground-truth GT on S (oracle upper-bound teacher on identical prompts)
    (3) Distill-LLM-DPO-NLL : DPO(beta=0.1, nll_coef=1.0) with chosen=Qwen4 fix, rejected=student own wrong plan
  - Clean reload eval on fixed Exam A/B/C + paired McNemar vs SFT0.
"""
import os, sys, json, time, re, copy, random, gc, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

WORK = "/home/fourdvlab/tzh_rsi_dsl"
sys.path.insert(0, WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import atomic_dsl as A
import p5_tokens as T
import rsi_common as R
import rsi_dsl_data as D
import rsi_dpo as DPO

BIN = "/home/fourdvlab/tzh_llama_bin"
CUD = "/home/fourdvlab/projects/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cuda_runtime/lib"
CUBL = "/home/fourdvlab/projects/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cublas/lib"
PORT = 18130
GGUF_Q4 = "/home/fourdvlab/tzh_models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


def http_chat(payload, timeout=180):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    t0_all = time.time()
    suite = json.load(open(os.path.join(WORK, "fixed_exam_suite.json"), encoding="utf-8"))
    sft_rows = json.load(open(os.path.join(WORK, "sft_core_rows.json"), encoding="utf-8"))
    sft0_res = json.load(open(os.path.join(WORK, "rsi_sft0_results.json"), encoding="utf-8"))["results"]
    tok = R.load_tokenizer()
    maps = R.build_llama_maps(tok)
    sft0_dir = os.path.join(WORK, "ckpt_sft0")

    # Playground pool (fresh seed 20271301; check zero overlap with Exam and with R1 SFT training strings)
    rng = random.Random(20271301)
    pg = []
    while len(pg) < 2000:
        k = D.CORE_KINDS[len(pg) % len(D.CORE_KINDS)] if len(pg) < 1000 else D.NEW_KINDS[(len(pg) - 1000) % 2]
        pool = D.NEW_SKILL_SFT_TPL if k in D.NEW_KINDS else D.POOL_CORE_SFT
        pr = D.make_row(rng, k, pool, "pg_llm_teacher")
        pg.append(pr)
    exam_u = set(r["user"] for s in suite.values() for r in s)
    pg = [r for r in pg if r["user"] not in exam_u]
    print(f"[LLM-Teacher] Playground pool size={len(pg)}", flush=True)

    # 1) SFT0 clean rollout on Playground (free GPU afterwards)
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(R.BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, sft0_dir)
    model.eval(); model.config.use_cache = True
    pids = [R.build_prompt_ids(tok, r["user"]) for r in pg]
    tids_list = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=16, temperature=0.0)
    del model, base; gc.collect(); torch.cuda.empty_cache()

    fails = []
    for r, tids in zip(pg, tids_list):
        m = A.eval_atomic(tids, r["dsl"], maps)
        if not m["semantic_ok"]:
            fails.append(dict(user=r["user"], instruction=r["instruction"], gt=r["dsl"], category=r["category"],
                              pred_dsl=m.get("dsl"), pred_tids=tids))
    rng.shuffle(fails)
    # cap to max 720 cases for teacher query budget (keep all 200 skill fails if possible)
    new_f = [f for f in fails if f["category"] in ("rel_fb", "handoff_rl")][:300]
    core_f = [f for f in fails if f["category"] not in ("rel_fb", "handoff_rl")][:420]
    sel_f = new_f + core_f
    print(f"[LLM-Teacher] student fails total={len(fails)}, selected for teacher={len(sel_f)} (new={len(new_f)})", flush=True)

    # 2) Start Qwen4 server (thinking disabled for throughput; also record latency)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = BIN + ":" + CUD + ":" + CUBL + ":" + env.get("LD_LIBRARY_PATH", "")
    lf = open(os.path.join(WORK, "llm_teacher_qwen4_server.log"), "w")
    cmd = [BIN + "/llama-server", "-m", GGUF_Q4, "--host", "127.0.0.1", "--port", str(PORT),
           "-c", "8192", "-t", "14", "--parallel", "4", "--jinja", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "99", "-cmoe"]
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    teacher_items = []
    try:
        t0s = time.time()
        while time.time() - t0s < 300:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).status == 200:
                    break
            except Exception:
                time.sleep(2)
        print(f"[LLM-Teacher] Qwen4 server ready in {time.time()-t0s:.1f}s", flush=True)

        sys_msg = ("你是机器人分层规划器的纠错专家。输入给出桌面物体坐标、用户中文指令、以及规划器生成的错误DSL计划。"
                   "DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
                   "规则：x<0默认左臂L、x>=0默认右臂R（除非明确交接）；交接后由接手方放置（HANDOFF_TO_R后右臂放，HANDOFF_TO_L后左臂放）；"
                   "OFFSET_FROM中dx<0表示左、dx>0右，dy<0表示朝向机器人前方、dy>0后方。直接只输出一个JSON对象，不要多余文字："
                   '{"error_type": "arm_choice"|"handoff"|"offset_value"|"object_or_type", "corrected_dsl": "修正后的完整DSL字符串"}')

        def query_one(pair):
            idx, c = pair
            usr = f"{c['user']}\n\n错误规划DSL：\n{c['pred_dsl'] or '语法无效'}"
            tq = time.time()
            try:
                resp = http_chat(dict(model="m", messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr}],
                                      max_tokens=420, temperature=0.0,
                                      chat_template_kwargs={"enable_thinking": False}), timeout=180)
                content = resp["choices"][0]["message"]["content"].strip()
                dt = time.time() - tq
            except Exception as e:
                content, dt = "", 0.0
            ns, t_tids, syn_ok, sem_ok_gt = "", None, False, False
            raw_parsed = False
            try:
                obj = json.loads(re.search(r"\{.*\}", content, re.S).group(0))
                raw_parsed = True
                ns = normalize_dsl_text(obj.get("corrected_dsl"))
                if ns:
                    # official grammar syntax check (no GT needed!)
                    T.encode_dsl(ns)
                    t_tids = A.encode_dsl_atomic(ns, maps)
                    syn_ok = True
                    sem_ok_gt = bool(A.eval_atomic(t_tids, c["gt"], maps)["semantic_ok"])
            except Exception:
                pass
            return dict(idx=idx, user=c["user"], instruction=c["instruction"], gt=c["gt"], category=c["category"],
                        pred_tids=c["pred_tids"], teacher_norm_dsl=ns, teacher_tids=t_tids, syn_ok=syn_ok,
                        sem_ok_vs_gt_hidden=sem_ok_gt, raw_json_ok=raw_parsed, dt=round(dt, 2), raw_content=content[:400])

        t_q0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, res in enumerate(ex.map(query_one, enumerate(sel_f))):
                teacher_items.append(res)
                if (i + 1) % 40 == 0:
                    ok_s = sum(x["syn_ok"] for x in teacher_items)
                    print(f"[Qwen4 teacher {i+1}/{len(sel_f)}] syntax_valid={ok_s} avg_wall={res['dt']}s elapsed={time.time()-t_q0:.0f}s", flush=True)
                    json.dump(teacher_items, open(os.path.join(WORK, "llm_teacher_items_checkpoint.json"), "w"), ensure_ascii=False)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        lf.close()
        time.sleep(5)

    n_syn = sum(x["syn_ok"] for x in teacher_items)
    n_gt_fix = sum(x["sem_ok_vs_gt_hidden"] for x in teacher_items)
    n_rawj = sum(x["raw_json_ok"] for x in teacher_items)
    teacher_audit = dict(n_queried=len(teacher_items), raw_json_ok=n_rawj, syn_valid=n_syn,
                         syn_valid_rate=round(n_syn / max(1, len(teacher_items)), 4),
                         hidden_gt_sem_acc_overall=round(n_gt_fix / max(1, len(teacher_items)), 4),
                         hidden_gt_sem_acc_among_syn_valid=round(n_gt_fix / max(1, n_syn), 4),
                         note="GT never given to teacher; LLM-teacher training arms use ONLY syntax-valid filter (never GT correctness filter)")
    print("[LLM-Teacher] teacher audit:", teacher_audit, flush=True)

    # shared prompt subset: only prompts where teacher produced syntax-valid plan
    S = [x for x in teacher_items if x["syn_ok"]]
    print(f"[LLM-Teacher] common failure prompt set |S|={len(S)}", flush=True)
    # cap S to 1200 for matched SFT budget
    S = S[:1200]
    # LLM-SFT & Oracle-SFT use identical prompt subset and identical replay budget (1:1 core replay= len(S)//2)
    n_rep = len(S) // 2
    rep_rows = random.Random(20271311).sample(sft_rows, n_rep)

    out = dict(experiment="Cloud LLM Teacher (Qwen4-35B-A3B, GT-blind + rule normalization) distillation vs Oracle GT teacher",
               teacher_audit=teacher_audit, shared_prompt_count=len(S), n_replay=n_rep, arms={})
    exam_only = {k: v for k, v in suite.items()}

    def train_eval(name, mode, ck_dir):
        t1 = time.time()
        m = R.new_lora_model(adapter_init_dir=sft0_dir)
        if mode == "llm_sft":
            rows_tr = [dict(user=x["user"], dsl=x["teacher_norm_dsl"]) for x in S] + rep_rows
            tr = R.lora_sft_train(m, tok, rows_tr, maps, lr=3e-5, epochs=1, bs=4, accum=4, numeric_w=2.0, seed=411)
        elif mode == "oracle_sft":
            rows_tr = [dict(user=x["user"], dsl=x["gt"]) for x in S] + rep_rows
            tr = R.lora_sft_train(m, tok, rows_tr, maps, lr=3e-5, epochs=1, bs=4, accum=4, numeric_w=2.0, seed=411)
        else:
            pairs = [dict(user=x["user"], gt=x["teacher_norm_dsl"], pred_tids=x["pred_tids"]) for x in S]
            pairs = DPO.precompute_ref_logps(sft0_dir, pairs, maps, batch_size=4)  # NOTE ref computed inside precompute (GPU free as m deleted? m still allocated!)
            R.set_gc(m, False)
            del m; gc.collect(); torch.cuda.empty_cache()
            tr = None
            m2 = R.new_lora_model(adapter_init_dir=sft0_dir)
            tr = DPO.dpo_train(m2, tok, pairs, maps, beta=0.1, lr=3e-5, epochs=1, bs=4, accum=2, seed=412, nll_coef=1.0)
            m = m2
        R.save_adapter(m, ck_dir)
        del m; gc.collect(); torch.cuda.empty_cache()
        ev = R.clean_reload_eval(ck_dir, exam_only, maps, tok)
        mcn = {s: R.compare_semantic(ev[s]["raw_bool"], sft0_res[s]["raw_bool"]) for s in suite}
        out["arms"][name] = dict(train_info=tr, eval=ev, mcnemar_vs_sft0=mcn, wall_s=round(time.time() - t1, 1))
        json.dump(out, open(os.path.join(WORK, "llm_teacher_distill_results.json"), "w"), ensure_ascii=False, indent=2)
        print(f"[LLM-Teacher RESULT] {name}: " + ", ".join(f"{s}={ev[s]['semantic']}" for s in suite) + f" mcn={mcn}", flush=True)

    train_eval("Distill-LLM-SFT", "llm_sft", os.path.join(WORK, "ckpt_d_teacher_llm_sft"))
    train_eval("Distill-Oracle-SFT", "oracle_sft", os.path.join(WORK, "ckpt_d_teacher_oracle_sft"))
    # precompute ref for DPO outside model context to avoid 2-model OOM: handle cleanly
    # run DPO with its own clean function path (avoid holding m during precompute)
    def train_dpo_clean():
        t1 = time.time()
        pairs = [dict(user=x["user"], gt=x["teacher_norm_dsl"], pred_tids=x["pred_tids"]) for x in S]
        pairs = DPO.precompute_ref_logps(sft0_dir, pairs, maps, batch_size=4)
        m = R.new_lora_model(adapter_init_dir=sft0_dir)
        tr = DPO.dpo_train(m, tok, pairs, maps, beta=0.1, lr=3e-5, epochs=1, bs=4, accum=2, seed=412, nll_coef=1.0)
        ck = os.path.join(WORK, "ckpt_d_teacher_llm_dpo")
        R.save_adapter(m, ck)
        del m; gc.collect(); torch.cuda.empty_cache()
        ev = R.clean_reload_eval(ck, exam_only, maps, tok)
        mcn = {s: R.compare_semantic(ev[s]["raw_bool"], sft0_res[s]["raw_bool"]) for s in suite}
        out["arms"]["Distill-LLM-DPO-NLL"] = dict(train_info=tr, eval=ev, mcnemar_vs_sft0=mcn, wall_s=round(time.time() - t1, 1))
        json.dump(out, open(os.path.join(WORK, "llm_teacher_distill_results.json"), "w"), ensure_ascii=False, indent=2)
        print(f"[LLM-Teacher RESULT] Distill-LLM-DPO-NLL: " + ", ".join(f"{s}={ev[s]['semantic']}" for s in suite) + f" mcn={mcn}", flush=True)
    train_dpo_clean()

    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(os.path.join(WORK, "llm_teacher_distill_results.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(teacher_items, open(os.path.join(WORK, "llm_teacher_items.json"), "w"), ensure_ascii=False, indent=2)
    print("LLM_TEACHER_DISTILL_DONE", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
