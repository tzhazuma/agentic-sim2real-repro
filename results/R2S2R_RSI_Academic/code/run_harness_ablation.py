# -*- coding: utf-8 -*-
"""Follow-up Harness component ablation testing unreachable joint states (prompt cards + k=3 self-consistency)."""
import os, sys, json, time, collections

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import atomic_dsl as A
import rsi_common as R
from run_cross_wxh import apply_rule_contract, build_p, BASE

SYS0 = R.SYS_ATOMIC
SYS_VARIANTS = {
    0: SYS0,
    1: SYS0 + " CRITICAL HANDOFF DISTINCTION: <HANDOFF_R> means left hand gives object to right hand (L->R), after it right hand holds and places; <HANDOFF_L> means right hand gives to left hand (R->L), after it left hand holds and places. Only emit handoff if instruction explicitly asks for handoff/pass between hands.",
    4: SYS0 + " HANDOFF R->L vs L->R: 左臂拿起交给右臂 / left to right -> <HANDOFF_R> with L pick R place. 右臂拿起交给左臂 / right to left -> <HANDOFF_L> with R pick L place. Non-handoff tasks pick and place with the arm on the object's x side.",
}


def eval_cfg(model, tok, rows, maps, cfg, batch_size=16):
    # cfg = (sys_mode, rule_on, k_vote, vote_temp)
    sys_mode, rule_on, k_vote, vote_temp = cfg
    sp = SYS_VARIANTS[sys_mode]
    all_t = [[] for _ in rows]
    temps = [0.0] if k_vote == 1 else [vote_temp] * k_vote
    for si, ts in enumerate(temps):
        pids = [build_p(tok, r["user"], sp) for r in rows]
        tl = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=batch_size, temperature=ts, seed=555 + si * 131)
        for i, tids in enumerate(tl):
            all_t[i].append(tids)
    out_raw, out_ex = [], []
    by_cat = collections.defaultdict(lambda: [0, 0])
    for i, r in enumerate(rows):
        cands = []
        for tids in all_t[i]:
            m = A.eval_atomic(tids, r["dsl"], maps)
            key = m.get("dsl") if m.get("dsl") is not None else ("RAW", tuple(tids))
            cands.append((key, tids, m))
        cnt = collections.Counter(c[0] for c in cands)
        best_key = min(cnt.keys(), key=lambda kk: (-cnt[kk], next(si for si, c in enumerate(cands) if c[0] == kk)))
        chosen_raw = next(c for c in cands if c[0] == best_key)
        out_raw.append(bool(chosen_raw[2]["semantic_ok"]))
        # apply rule contract to the selected winner (contract applies after decoding/voting)
        if rule_on:
            bd = chosen_raw[2].get("dsl") if chosen_raw[2].get("dsl") is not None else None
            if bd is not None:
                corr = apply_rule_contract(bd, r["user"])
                try:
                    ct = A.encode_dsl_atomic(corr, maps)
                    mfin = A.eval_atomic(ct, r["dsl"], maps)
                except Exception:
                    mfin = chosen_raw[2]
            else:
                mfin = chosen_raw[2]
        else:
            mfin = chosen_raw[2]
        out_ex.append(bool(mfin["semantic_ok"]))
        by_cat[r["category"]][0] += int(bool(mfin["semantic_ok"]))
        by_cat[r["category"]][1] += 1
    bc = {k: round(v[0] / v[1], 4) for k, v in sorted(by_cat.items())}
    n = len(rows)
    return dict(semantic=round(sum(out_ex) / n, 4), raw_model_semantic=round(sum(out_raw) / n, 4),
                by_cat=bc, raw_bool=[1 if x else 0 for x in out_ex])


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    from math import comb
    k = min(b, c)
    ck = comb(n, k)
    return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)
    suite = json.load(open("/mnt/data/tzh_rsi_148/fixed_exam_suite.json", encoding="utf-8"))

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    model = PeftModel.from_pretrained(base, "/mnt/data/tzh_rsi_148/ckpt_sft0")
    model.eval(); model.config.use_cache = True

    configs = [
        ("C01_base", (0, 0, 1, 0.0)),
        ("C02_rule_only", (0, 1, 1, 0.0)),
        ("C03_prompt1_only", (1, 0, 1, 0.0)),
        ("C04_prompt4_only", (4, 0, 1, 0.0)),
        ("C05_prompt1_plus_rule", (1, 1, 1, 0.0)),
        ("C06_prompt4_plus_rule", (4, 1, 1, 0.0)),
        ("C07_vote3_T06_no_rule", (0, 0, 3, 0.6)),
        ("C08_vote3_T06_plus_rule", (0, 1, 3, 0.6)),
        ("C09_prompt4_vote3_plus_rule", (4, 1, 3, 0.6)),
    ]
    out = dict(note="Configs C01/C02 already measured under identical frozen SFT0 4bit setup in harness_rsi_results.json (C01 recomputed here as consistency check)",
               configs={})
    for cname, cfg in configs:
        d = {}
        for sname, rows in suite.items():
            d[sname] = eval_cfg(model, tok, rows, maps, cfg)
        out["configs"][cname] = dict(cfg=list(cfg), exams=d)
        json.dump(out, open("/mnt/data/tzh_rsi_148/harness_ablation_results.json", "w"), ensure_ascii=False, indent=2)
        print(f"[ABL {cname}] " + ", ".join(f"{s}={d[s]['semantic']}" for s in suite), flush=True)

    # McNemar vs C02 rule-only for each later config on each exam
    mcn = {}
    base_raw = out["configs"]["C02_rule_only"]["exams"]
    for cname, _ in configs[2:]:
        mcn[cname] = {}
        for sname in suite:
            ra = out["configs"][cname]["exams"][sname]["raw_bool"]
            rb = base_raw[sname]["raw_bool"]
            bw = sum(1 for x, y in zip(ra, rb) if x == 1 and y == 0)
            cl = sum(1 for x, y in zip(ra, rb) if x == 0 and y == 1)
            mcn[cname][sname] = dict(b_win=bw, c_lose=cl, p=mcnemar_p(bw, cl))
    out["mcnemar_vs_C02_rule_only"] = mcn
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open("/mnt/data/tzh_rsi_148/harness_ablation_results.json", "w"), ensure_ascii=False, indent=2)
    print("HARNESS_ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
