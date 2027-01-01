# -*- coding: utf-8 -*-
"""Curriculum order ablation for continual self-evolution on 4-bit Llama-3.1-8B QLoRA (148 GPU0).

Order B->N: minimal-pair direction grounding (base) then new-skill teaching (with base replay)
Order N->B: new-skill teaching then minimal-pair direction grounding (with new-skill replay)
Equal row & optimizer-step budgets from the exact same SFT0 adapter init. Evaluated on fixed Exam A/B/C.
"""
import os, sys, json, time, random, gc

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training

import atomic_dsl as A
import rsi_dsl_data as D
import rsi_common as R

BASE = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"


def load_sft0_4bit_trainable(tok_unused=None):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    m = PeftModel.from_pretrained(base, "/mnt/data/tzh_rsi_148/ckpt_sft0", is_trainable=True)
    return base, m


def build_base_rows(exam_u, exam_ins, n=800, seed=20271701):
    # reuse build_minimal_rows generator from run_minimal_pair_sft (pure data func, no model load on import)
    from run_minimal_pair_sft import build_minimal_rows
    rows = build_minimal_rows(exam_u, exam_ins, n_pairs=n // 2, seed=seed)
    # keep half handoff-direction and half lateral/front axis (already alternating 2:2)
    return rows[:n]


def clean_eval_4bit(ck_dir, suite, maps, tok):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    b = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    m = PeftModel.from_pretrained(b, ck_dir)
    m.eval(); m.config.use_cache = True
    ev = R.eval_model_on_suite(m, tok, suite, maps, tag_prefix="curriculum_clean_reload")
    del m, b; gc.collect(); torch.cuda.empty_cache()
    return ev


def run_one_order(order_name, s1_rows, s2_rows, suite, maps, tok, tag_seed):
    t0 = time.time()
    base, m = load_sft0_4bit_trainable()
    R.set_gc(m, True)
    tr1 = R.lora_sft_train(m, tok, s1_rows, maps, lr=5e-5, epochs=1, bs=2, accum=4, numeric_w=2.0, seed=tag_seed)
    tr2 = R.lora_sft_train(m, tok, s2_rows, maps, lr=5e-5, epochs=1, bs=2, accum=4, numeric_w=2.0, seed=tag_seed + 1)
    ck = f"/mnt/data/tzh_rsi_148/ckpt_{order_name}"
    os.makedirs(ck, exist_ok=True)
    R.save_adapter(m, ck)
    del m, base; gc.collect(); torch.cuda.empty_cache()
    ev = clean_eval_4bit(ck, suite, maps, tok)
    return dict(order=order_name, s1_rows=len(s1_rows), s2_rows=len(s2_rows), train_info=[tr1, tr2], eval=ev,
                wall_s=round(time.time() - t0, 1))


def main():
    suite = json.load(open("/mnt/data/tzh_rsi_148/fixed_exam_suite.json", encoding="utf-8"))
    exam_u = set(r["user"] for s in suite.values() for r in s)
    exam_ins = set(r["instruction"] for s in suite.values() for r in s)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)

    base_rows = build_base_rows(exam_u, exam_ins, n=800)
    # new-skill teaching rows from dedicated function with exam exclusion
    new_all = D.build_newskill_teaching(n_total=1400, seed=20271709, exclude_instrs=list(exam_ins), exclude_users=list(exam_u))
    # verify zero overlap with exam
    assert all(r["instruction"] not in exam_ins and r["user"] not in exam_u for r in new_all)
    new_rows = new_all[:500]

    # B->N: stage1 800 base, stage2 500 new + 125 base replay = 625 -> total 1425; make equal total budget 1425 each
    s1_bn = list(base_rows)
    rng = random.Random(20271711)
    b_rep = rng.sample(base_rows, 125)
    s2_bn = list(new_rows) + b_rep
    rng.shuffle(s2_bn)

    # N->B: stage1 625? Keep exact same total and replay ratio: stage1 500 new + 125? For clean equal budget use:
    # Order N->B: stage1 = 625 rows (500 new + 125 extra new? No: stage1 625 new rows!) then stage2 800 base -> total 1425!
    new_rows_s1 = new_all[500:1125]  # 625 fresh new-skill rows (never seen in B->N? B->N saw 500 of new_rows, different rows in s1 fine)
    s1_nb = list(new_rows_s1)
    s2_nb = list(base_rows) + rng.sample(new_all[:500], 0)  # 800 base rows
    # add 0 extra so total 625+800=1425 exact equal budget and matched replay of stage1 task in stage2? Add 125 new replay to s2 and take 1125? Keep simple equal 1425:
    # Better symmetric design: BOTH orders use stage1=800 rows of primary pool and stage2=500 rows other pool + 125 replay of stage1 = 625, total 1425.
    # For N->B primary base=800, other new=500 -> stage1 = base 800? No N->B primary is NEW first -> set stage1 = new 800, stage2 = base 500 + 125 new replay:
    new_s1_full = new_all[:800]
    base_s2_half = rng.sample(base_rows, 500)
    s1_nb = list(new_s1_full)
    s2_nb = list(base_s2_half) + rng.sample(new_s1_full, 125)
    rng.shuffle(s2_nb)
    # Symmetrize B->N: stage1 = base 800, stage2 = new 500 + 125 base replay -> s2_bn already 500 new + 125 base!
    # Totals: B->N = 800 + (500+125)=1425; N->B = 800 + (500+125)=1425 — EXACTLY symmetric structure (only pool sizes 800/500 swapped symmetrically)!

    out = dict(experiment="Curriculum order ablation B->N vs N->B from identical SFT0 adapter (4bit QLoRA, matched symmetric budgets: 800 primary stage1, 500 other + 125 replay stage2)",
               arms={})
    out["arms"]["Order_B_to_N"] = run_one_order("Order_B_to_N", s1_bn, s2_bn, suite, maps, tok, 6101)
    out["arms"]["Order_N_to_B"] = run_one_order("Order_N_to_B", s1_nb, s2_nb, suite, maps, tok, 6201)
    json.dump(out, open("/mnt/data/tzh_rsi_148/curriculum_order_results.json", "w"), ensure_ascii=False, indent=2)
    print("CURRICULUM_ORDER_DONE", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
