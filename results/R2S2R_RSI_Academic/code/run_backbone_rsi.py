# -*- coding: utf-8 -*-
"""Generic backbone SFT0 + Round-1 RSI evolution on Atomic-Integer DSL.

Usage (example):
  python run_backbone_rsi.py --base /path/model --work /path/run_dir --tag qwen35_4b \
      --code-dir /path/code --sft-bs 4 --sft-accum 2
"""
import os, sys, json, time, random, argparse, gc

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--code-dir", default="/home/fourdvlab/tzh_rsi_dsl")
ap.add_argument("--sft-rows-file", default="")
ap.add_argument("--exam-file", default="")
ap.add_argument("--sft-bs", type=int, default=4)
ap.add_argument("--sft-accum", type=int, default=2)
ap.add_argument("--dpo-bs", type=int, default=2)
ap.add_argument("--dpo-accum", type=int, default=4)
ap.add_argument("--sft-max-rows", type=int, default=4800)
ap.add_argument("--n-pairs", type=int, default=1200)
args = ap.parse_args()

sys.path.insert(0, args.code_dir)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import numpy as np
import atomic_dsl as A
import rsi_dsl_data as D
import rsi_common_v5 as R

os.makedirs(args.work, exist_ok=True)
WORK_RSI = "/home/fourdvlab/tzh_rsi_dsl"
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


def load_json(rel):
    if os.path.isabs(rel):
        return json.load(open(rel, encoding="utf-8"))
    for base_dir in (args.code_dir, WORK_RSI):
        p = os.path.join(base_dir, rel)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    raise FileNotFoundError(rel)


def main():
    suite = load_json(args.exam_file or "fixed_exam_suite.json")
    sft_rows = load_json(args.sft_rows_file or "sft_core_rows.json")[:args.sft_max_rows]
    tok = R.load_tokenizer_v5(args.base)
    maps_path = os.path.join(args.work, "maps.json")
    if os.path.exists(maps_path):
        maps = R.load_maps(maps_path)
    else:
        maps = R.make_maps_general(tok)
        R.save_maps(maps, maps_path)
    if "n_direct_digit_tokens" in getattr(maps, "_meta", {}):
        pass

    # ---- Phase 1: SFT0 ----
    ck_sft0 = os.path.join(args.work, "ckpt_sft0")
    sft0_res_path = os.path.join(args.work, "sft0_results.json")
    if not os.path.exists(sft0_res_path):
        m0 = R.new_lora_model_v5(args.base)
        tr0 = R.lora_sft_train_v5(m0, tok, sft_rows, maps, lr=2e-4, epochs=1, bs=args.sft_bs, accum=args.sft_accum, numeric_w=2.0, seed=42)
        R.save_adapter(m0, ck_sft0)
        del m0; gc.collect(); torch.cuda.empty_cache()
        ev0 = R.clean_reload_eval_v5(args.base, ck_sft0, suite, maps, tok)
        sft0_res = dict(train_info=tr0, results=ev0, base=args.base, tag=args.tag)
        json.dump(sft0_res, open(sft0_res_path, "w"), ensure_ascii=False, indent=2)
        print(f"[{args.tag} SFT0 DONE] train={tr0} " + ", ".join(f"{k}={v['semantic']}" for k, v in ev0.items()), flush=True)
    else:
        print(f"[{args.tag}] SFT0 result exists, loading", flush=True)

    # ---- Phase 2: Playground rollout of clean SFT0 ----
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    pg_pool = gen_play_pool()
    exam_u = set(r["user"] for s in suite.values() for r in s)
    pg_pool = [r for r in pg_pool if r["user"] not in exam_u]
    base = R.load_text_lm_v5(args.base, device="cuda")
    model = PeftModel.from_pretrained(base, ck_sft0)
    model.eval(); model.config.use_cache = True
    pids = [R.build_prompt_ids_v5(tok, r["user"]) for r in pg_pool]
    tids_all = R.run_cb_v5(model, tok, pids, maps, max_new=44, batch_size=16, temperature=0.0)
    del model, base
    gc.collect(); torch.cuda.empty_cache()

    fails = []
    pg_stats = {}
    for r, tids in zip(pg_pool, tids_all):
        m = A.eval_atomic(tids, r["dsl"], maps)
        c = r["category"]
        st = pg_stats.setdefault(c, [0, 0])
        st[1] += 1
        if not m["semantic_ok"]:
            st[0] += 1
            fails.append(dict(user=r["user"], instruction=r["instruction"], gt=r["dsl"], category=c, pred_tids=tids, pred_dsl=m.get("dsl")))
    pg_sr = {k: round(1.0 - v[0] / v[1], 4) for k, v in pg_stats.items()}
    print(f"[{args.tag} R1] Playground SFT0 SR={pg_sr} fails={len(fails)}", flush=True)

    rng_sel = random.Random(20270511)
    N_PAIRS = args.n_pairs
    core_fails = [f for f in fails if f["category"] not in ("rel_fb", "handoff_rl")]
    new_fails = [f for f in fails if f["category"] in ("rel_fb", "handoff_rl")]

    def pick_balanced(f_list, target_n):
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

    n_core_target = min(len(core_fails), N_PAIRS // 2)
    n_new_target = min(len(new_fails), N_PAIRS - n_core_target)
    chosen = pick_balanced(core_fails, n_core_target) + pick_balanced(new_fails, n_new_target)
    if len(chosen) < N_PAIRS:
        rest = [f for f in (core_fails + new_fails) if f not in chosen]
        chosen += pick_balanced(rest, N_PAIRS - len(chosen))
    uniq = {}
    for c in chosen:
        uniq[c["user"]] = c
    chosen = list(uniq.values())
    rng_sel.shuffle(chosen)

    pairs = R.precompute_ref_logps_v5(args.base, ck_sft0, chosen, maps, tok, batch_size=4)
    json.dump(pairs, open(os.path.join(args.work, "r1_fixed_pairs.json"), "w"), ensure_ascii=False)
    n_rep = len(pairs) // 3
    rep_rows = random.Random(20270512).sample(sft_rows, n_rep)

    out = dict(
        experiment="Cross-backbone RSI Round 1 (same protocol as Llama R1, model-specific native single-token maps)",
        tag=args.tag, base=args.base,
        budget=dict(n_pairs=len(pairs), n_replay_rows=n_rep),
        sft0_playground_sr_by_cat=pg_sr,
        sft0_playground_fail_pool_n=len(fails),
        sft0_baseline_sem={k: json.load(open(sft0_res_path, encoding="utf-8"))["results"][k]["semantic"] for k in suite},
        arms={},
    )
    sft0_res = json.load(open(sft0_res_path, encoding="utf-8"))["results"]

    arm_specs = [
        ("CorrSFT", "sft", os.path.join(args.work, "ckpt_r1_sft"), dict(lr=5e-5, bs=2, accum=8)),
        ("CPD-DPO", "dpo", os.path.join(args.work, "ckpt_r1_dpo"), dict(beta=0.1, lr=5e-5, bs=args.dpo_bs, accum=args.dpo_accum, nll_coef=0.0)),
        ("CPD-DPO+NLL", "dpo", os.path.join(args.work, "ckpt_r1_dpo_nll"), dict(beta=0.1, lr=5e-5, bs=args.dpo_bs, accum=args.dpo_accum, nll_coef=0.2)),
    ]
    for aname, kind, ck, kw in arm_specs:
        t1 = time.time()
        if kind == "sft":
            m = R.new_lora_model_v5(args.base, adapter_init_dir=ck_sft0)
            tr = R.lora_sft_train_v5(m, tok, [dict(user=p["user"], dsl=p["gt"]) for p in pairs] + rep_rows,
                                     maps, lr=kw["lr"], epochs=1, bs=kw["bs"], accum=kw["accum"], numeric_w=2.0, seed=101)
        else:
            m = R.new_lora_model_v5(args.base, adapter_init_dir=ck_sft0)
            tr = R.dpo_train_v5(m, tok, pairs, maps, beta=kw["beta"], lr=kw["lr"], epochs=1, bs=kw["bs"], accum=kw["accum"],
                                seed=103 if kw["nll_coef"] > 0 else 102, nll_coef=kw["nll_coef"])
        R.save_adapter(m, ck)
        del m; gc.collect(); torch.cuda.empty_cache()
        ev = R.clean_reload_eval_v5(args.base, ck, suite, maps, tok)
        mcn = {s: R.compare_semantic(ev[s]["raw_bool"], sft0_res[s]["raw_bool"]) for s in suite}
        out["arms"][aname] = dict(train_info=tr, eval=ev, mcnemar_vs_sft0=mcn, wall_s=round(time.time() - t1, 1))
        json.dump(out, open(os.path.join(args.work, "round1_results.json"), "w"), ensure_ascii=False, indent=2)
        print(f"[{args.tag} R1 RESULT] {aname}: " + ", ".join(f"{k}={ev[k]['semantic']}" for k in suite) + f" | mcn={mcn}", flush=True)

    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(os.path.join(args.work, "round1_results.json"), "w"), ensure_ascii=False, indent=2)
    print(f"BACKBONE_R1_ALL_DONE {args.tag} wall_s={out['total_wall_s']}", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
