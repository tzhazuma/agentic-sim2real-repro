# -*- coding: utf-8 -*-
"""RSI Round 1 (weight-level): CPD-DPO vs CPD-DPO+NLL vs corrective SFT at matched chosen budget.

All arms initialize from a clean copy of SFT0 weights. Chosen/rejected preference pairs are
collected on Playground ONLY (never on fixed Exam suites). Reference DPO logps are precomputed
with clean-reload SFT0 model before training (zero hooks, one 8B model on GPU at a time).
"""
import os
import sys
import json
import time
import random
import shutil
import gc

WORK = "/home/fourdvlab/tzh_rsi_dsl"
sys.path.insert(0, WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import numpy as np
import atomic_dsl as A
import rsi_common as R
import rsi_dsl_data as D
import rsi_dpo as DPO

t0_all = time.time()


def gen_play_pool(seed=20270501, n_core=1400, n_new=1200):
    rng = random.Random(seed)
    pool = []
    while len(pool) < n_core:
        k = D.CORE_KINDS[len(pool) % len(D.CORE_KINDS)]
        pool.append(D.make_row(rng, k, D.POOL_CORE_SFT, "pg_r1_core"))
    c_new = 0
    while len(pool) < n_core + n_new:
        k = D.NEW_KINDS[c_new % len(D.NEW_KINDS)]
        pool.append(D.make_row(rng, k, D.NEW_SKILL_SFT_TPL, "pg_r1_new"))
        c_new += 1
    return pool


def main():
    suite = json.load(open(os.path.join(WORK, "fixed_exam_suite.json"), encoding="utf-8"))
    sft_rows = json.load(open(os.path.join(WORK, "sft_core_rows.json"), encoding="utf-8"))
    sft0_dir = os.path.join(WORK, "ckpt_sft0")
    tok = R.load_tokenizer()
    maps = R.build_llama_maps(tok)

    pg_pool = gen_play_pool()
    # strict check Playground pool disjoint from fixed Exam suites
    exam_u = set(r["user"] for s in suite.values() for r in s)
    pg_pool = [r for r in pg_pool if r["user"] not in exam_u]

    # 1) Rollout SFT0 greedy on Playground pool (clean reload SFT0)
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(R.BASE_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model = PeftModel.from_pretrained(base, sft0_dir)
    model.eval(); model.config.use_cache = True
    t_r0 = time.time()
    pids = [R.build_prompt_ids(tok, r["user"]) for r in pg_pool]
    tids_all = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=16, temperature=0.0)
    del model, base
    gc.collect(); torch.cuda.empty_cache()
    print(f"[R1] SFT0 Playground rollout on {len(pg_pool)} prompts took {time.time()-t_r0:.0f}s", flush=True)

    fails = []
    pg_stats = {}
    for r, tids in zip(pg_pool, tids_all):
        m = A.eval_atomic(tids, r["dsl"], maps)
        c = r["category"]
        st = pg_stats.setdefault(c, [0, 0])
        st[1] += 1
        if not m["semantic_ok"]:
            st[0] += 1
            fails.append(dict(user=r["user"], instruction=r["instruction"], gt=r["dsl"], category=c,
                              pred_tids=tids, pred_dsl=m.get("dsl")))
    pg_sr = {k: round(1.0 - v[0] / v[1], 4) for k, v in pg_stats.items()}
    print("[R1] Playground SFT0 SR by category:", pg_sr, "fail pool size=", len(fails), flush=True)

    # 2) Select fixed N_PAIRS=1200 preference pairs (50% core failures, 50% new-skill failures;
    #    if a category has too few natural failures, fill remaining from temperature-sampled diversity or remaining fails)
    rng_sel = random.Random(20270511)
    N_PAIRS = 1200
    core_fails = [f for f in fails if f["category"] not in ("rel_fb", "handoff_rl")]
    new_fails = [f for f in fails if f["category"] in ("rel_fb", "handoff_rl")]
    print(f"[R1] natural core fails={len(core_fails)}, natural new-skill fails={len(new_fails)}", flush=True)

    def pick_balanced(f_list, target_n):
        # round-robin by failure category to cover diverse failure types rather than only one dominant class
        by_c = {}
        for f in f_list:
            by_c.setdefault(f["category"], []).append(f)
        for k in by_c:
            rng_sel.shuffle(by_c[k])
        out = []
        cats = sorted(by_c.keys())
        while len(out) < target_n and any(by_c.values()):
            for c in list(cats):
                if by_c[c]:
                    out.append(by_c[c].pop())
                    if len(out) >= target_n:
                        break
        return out

    # allocate proportional up to half each, borrow shortfall from the other pool
    n_core_target = min(len(core_fails), N_PAIRS // 2)
    n_new_target = min(len(new_fails), N_PAIRS - n_core_target)
    sel_core = pick_balanced(core_fails, n_core_target)
    sel_new = pick_balanced(new_fails, n_new_target)
    chosen = sel_core + sel_new
    if len(chosen) < N_PAIRS:
        rest = [f for f in (core_fails + new_fails) if f not in chosen]
        chosen += pick_balanced(rest, N_PAIRS - len(chosen))
    # de-duplicate by user string
    uniq = {}
    for c in chosen:
        uniq[c["user"]] = c
    chosen = list(uniq.values())
    rng_sel.shuffle(chosen)
    print(f"[R1] unique selected pairs={len(chosen)} (core={sum(c['category'] not in ('rel_fb','handoff_rl') for c in chosen)}, new={sum(c['category'] in ('rel_fb','handoff_rl') for c in chosen)})", flush=True)

    # 3) Precompute SFT0 reference logps on these fixed pairs (clean reload SFT0 once)
    pairs = DPO.precompute_ref_logps(sft0_dir, chosen, maps, batch_size=4)
    print("[R1] reference DPO logps precomputed", flush=True)
    # persist pairs metadata (without huge pred_tids? pred_tids tiny ~14 ints -> fine)
    json.dump(pairs, open(os.path.join(WORK, "r1_fixed_pairs.json"), "w"), ensure_ascii=False)

    # replay subset from initial SFT core (25% of chosen count) fixed seed
    n_rep = len(pairs) // 3
    rep_rows = random.Random(20270512).sample(sft_rows, n_rep)

    out = dict(
        experiment="RSI Round 1 weight-level evolution: CorrSFT vs CPD-DPO vs CPD-DPO+NLL (RoboEvo2-inspired CPD) from same clean SFT0 init",
        budget=dict(n_pairs=len(pairs), n_new_chosen=len(pairs), n_replay_rows=n_rep,
                    note="All training arms see the exact same chosen ground-truth count and replay size; DPO arms additionally consume the paired negative rejected outputs. Reference=SFT0."),
        sft0_playground_sr_by_cat=pg_sr,
        sft0_playground_fail_pool_n=len(fails),
        arms={},
    )

    exam_only = {k: v for k, v in suite.items()}

    # Arm 1: CorrSFT (chosen SFT + replay, from SFT0 weights)
    t1 = time.time()
    m_sft = R.new_lora_model(adapter_init_dir=sft0_dir)
    tr_sft = R.lora_sft_train(m_sft, tok, [dict(user=p["user"], dsl=p["gt"]) for p in pairs] + rep_rows,
                              maps, lr=5e-5, epochs=1, bs=4, accum=4, numeric_w=2.0, seed=101)
    ck_sft = os.path.join(WORK, "ckpt_r1_sft")
    R.save_adapter(m_sft, ck_sft)
    del m_sft; gc.collect(); torch.cuda.empty_cache()
    out["arms"]["CorrSFT"] = dict(train_info=tr_sft, eval=R.clean_reload_eval(ck_sft, exam_only, maps, tok))

    # Arm 2: CPD-DPO (beta=0.1, lr=5e-5, nll_coef=0)
    m_dpo = R.new_lora_model(adapter_init_dir=sft0_dir)
    tr_dpo = DPO.dpo_train(m_dpo, tok, pairs, maps, beta=0.1, lr=5e-5, epochs=1, bs=4, accum=2, seed=102, nll_coef=0.0)
    ck_dpo = os.path.join(WORK, "ckpt_r1_dpo")
    R.save_adapter(m_dpo, ck_dpo)
    del m_dpo; gc.collect(); torch.cuda.empty_cache()
    out["arms"]["CPD-DPO"] = dict(train_info=tr_dpo, eval=R.clean_reload_eval(ck_dpo, exam_only, maps, tok))

    # Arm 3: CPD-DPO+NLL (nll_coef=0.2)
    m_dn = R.new_lora_model(adapter_init_dir=sft0_dir)
    tr_dn = DPO.dpo_train(m_dn, tok, pairs, maps, beta=0.1, lr=5e-5, epochs=1, bs=4, accum=2, seed=103, nll_coef=0.2)
    ck_dn = os.path.join(WORK, "ckpt_r1_dpo_nll")
    R.save_adapter(m_dn, ck_dn)
    del m_dn; gc.collect(); torch.cuda.empty_cache()
    out["arms"]["CPD-DPO+NLL"] = dict(train_info=tr_dn, eval=R.clean_reload_eval(ck_dn, exam_only, maps, tok))

    # paired McNemar vs SFT0 baseline on each exam set
    sft0_res = json.load(open(os.path.join(WORK, "rsi_sft0_results.json"), encoding="utf-8"))["results"]
    for aname, adata in out["arms"].items():
        comp = {}
        for sname in exam_only:
            raw_b = sft0_res[sname]["raw_bool"]
            raw_a = adata["eval"][sname]["raw_bool"]
            comp[sname] = R.compare_semantic(raw_a, raw_b)
        adata["mcnemar_vs_sft0"] = comp
        print(f"[R1 RESULT] {aname}: " + ", ".join(f"{k}={adata['eval'][k]['semantic']}" for k in exam_only) + f" | mcn={comp}", flush=True)
    out["sft0_baseline_sem"] = {k: sft0_res[k]["semantic"] for k in exam_only}

    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(os.path.join(WORK, "rsi_round1_results.json"), "w"), ensure_ascii=False, indent=2)
    print("RSI_R1_ALL_DONE wall_s=", out["total_wall_s"], flush=True)


if __name__ == "__main__":
    main()
