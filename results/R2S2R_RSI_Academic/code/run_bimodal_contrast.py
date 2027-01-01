# -*- coding: utf-8 -*-
"""Bimodal contrastive minimal pairs: direction-word contrast vs scene-x position contrast.
Tests whether position minimal pairs (identical instruction, only scene object x flips) teach causal position->arm grounding,
and whether BiMP (direction+position) achieves high sensitivity on BOTH pathways simultaneously.
Matched budget to MP: 1040 contrastive rows + 1040 sft_core replay = 2080 rows, fresh LoRA on 4bit base, lr=1e-4, bs=2 accum=4."""
import os, sys, json, time, random, gc, re

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training

import atomic_dsl as A
import rsi_common as R
from run_minimal_pair_sft import build_minimal_rows
from run_direction_sensitivity import build_suite, parse_choice

BASE = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
ROOT = "/mnt/data/tzh_rsi_148"
OUT_JSON = os.path.join(ROOT, "bimodal_contrast_results.json")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def build_position_minimal_rows(exam_u, exam_ins, n_pairs=130, seed=20273201):
    """Create exact pairs with IDENTICAL instruction string, differing ONLY in target object's scene x position (negative vs positive x)."""
    rng = random.Random(seed)
    core = D_core_sft_clean(exam_u, exam_ins)
    # keep abs_direct and area core rows that have a clear PICK(L/R, obj, 0) and non-handoff
    cand = [r for r in core if "HANDOFF" not in r["dsl"] and r["dsl"].count("PICK(") == 1 and "OFFSET_FROM" not in r["dsl"]]
    rng.shuffle(cand)
    out = []
    for r in cand:
        if len(out) >= n_pairs * 2:
            break
        m = re.search(r"PICK\(([LR]), ([a-zA-Z0-9_]+), (\d+)\)", r["dsl"])
        if not m:
            continue
        o = m.group(2)
        # parse scene position line of object o: '  o: pos=(x, y) cm'
        mp = re.search(r"  " + re.escape(o) + r": pos=\(([-\d.]+), ([-\d.]+)\) cm", r["user"])
        if not mp:
            continue
        ox, oy = float(mp.group(1)), float(mp.group(2))
        if abs(ox) < 5.0:
            continue  # choose objects clearly away from center to avoid ambiguity
        user_l = r["user"][:mp.start(1)] + "-22.5" + r["user"][mp.end(1):]
        user_r = r["user"][:mp.start(1)] + "22.5" + r["user"][mp.end(1):]
        if user_l == r["user"] or user_r == r["user"]:
            continue
        lines = r["dsl"].split("\n")
        new_l, new_r = [], []
        for ln in lines:
            if ln.startswith("PICK("):
                new_l.append(re.sub(r"^PICK\([LR],", "PICK(L,", ln))
                new_r.append(re.sub(r"^PICK\([LR],", "PICK(R,", ln))
            elif ln.startswith("PLACE_"):
                new_l.append(re.sub(r"^PLACE_(IN|AT)\([LR],", r"PLACE_\1(L,", ln))
                new_r.append(re.sub(r"^PLACE_(IN|AT)\([LR],", r"PLACE_\1(R,", ln))
            else:
                new_l.append(ln); new_r.append(ln)
        dsl_ls, dsl_rs = "\n".join(new_l), "\n".join(new_r)
        if user_l in exam_u or user_r in exam_u:
            continue
        assert user_l.replace("-22.5", "X_POS") == user_r.replace("22.5", "X_POS")
        out.append(dict(user=user_l, instruction=r["instruction"], dsl=dsl_ls, category=r.get("category", "pos_mp")))
        out.append(dict(user=user_r, instruction=r["instruction"], dsl=dsl_rs, category=r.get("category", "pos_mp")))
    return out


def D_core_sft_clean(exam_u, exam_ins):
    import rsi_dsl_data as D
    rows = D.build_sft_core(n_total=6000, seed=20270110)
    out = []; seen = set()
    for r in rows:
        if r["user"] in exam_u or r["instruction"] in exam_ins or r["user"] in seen:
            continue
        seen.add(r["user"]); out.append(r)
    return out


def main():
    t_start = time.time()
    fm = int(torch.cuda.mem_get_info()[0] // (1024 * 1024))
    log("free MiB:", fm)
    assert fm >= 11000

    suite = json.load(open(f"{ROOT}/fixed_exam_suite.json", encoding="utf-8"))
    exam_u = set(r["user"] for s in suite.values() for r in s)
    exam_ins = set(r["instruction"] for s in suite.values() for r in s)
    cf_suite = build_suite(exam_u)
    # verify cf_suite user strings don't collide with training minimal pair users later (check per arm)

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    mp_all = build_minimal_rows(exam_u, exam_ins, n_pairs=260, seed=20271501)
    pos_big = []
    seen_p = set()
    for sd_p in (20273201, 20273277, 20273391, 20273455, 20273511, 20273623):
        for r in build_position_minimal_rows(exam_u, exam_ins, n_pairs=150, seed=sd_p):
            if r["user"] not in seen_p:
                seen_p.add(r["user"]); pos_big.append(r)
    log("pools:", len(mp_all), "dir rows;", len(pos_big), "pos rows")
    assert len(mp_all) >= 1040 and len(pos_big) >= 1040

    sft_core = json.load(open(f"{ROOT}/sft_core_rows.json", encoding="utf-8"))
    rep = random.Random(20271502).sample(sft_core, 1040)

    # Ensure contrastive training rows disjoint from cf_suite users (position contrast uses abs/area core templates, cf uses NPL_T - check explicitly)
    cf_users = set(r["user"] for s in cf_suite.values() for r in s)

    cf_users = set(r["user"] for s in cf_suite.values() for r in s)
    tr_pos = pos_big[:1040]
    tr_bimp = mp_all[:520] + pos_big[1040:1560] if len(pos_big) >= 1560 else mp_all[:520] + pos_big[:520]
    assert len(tr_pos) == 1040 and len(tr_bimp) == 1040

    arm_data = [("PosMP_PositionContrast", tr_pos), ("BiMP_DirPlusPos", tr_bimp)]
    out = dict(experiment="Position-only contrastive minimal pairs vs Bimodal direction+position minimal pairs, matched MP budget (1040 contrast + 1040 core replay = 2080 rows, fresh LoRA on 4bit base, lr=1e-4)", arms={})

    def run_one(name, c_rows):
        t0 = time.time()
        assert not (set(r["user"] for r in c_rows) & cf_users), "contrastive train user leaked into CF test suite"
        tr_rows = c_rows + list(rep)
        random.Random(20271503).shuffle(tr_rows)
        base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        m = get_peft_model(base, cfg)
        tr = R.lora_sft_train(m, tok, tr_rows, maps, lr=1e-4, epochs=1, bs=2, accum=4, numeric_w=2.0, seed=202)
        ck = f"{ROOT}/ckpt_bimodal_{name}"
        os.makedirs(ck, exist_ok=True)
        R.save_adapter(m, ck)
        del m, base; gc.collect(); torch.cuda.empty_cache()

        # clean reload eval 1: fixed Exam A/B/C
        b1 = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        m1 = PeftModel.from_pretrained(b1, ck); m1.eval(); m1.config.use_cache = True
        ev_exam = R.eval_model_on_suite(m1, tok, suite, maps, tag_prefix=f"{name}_exam")
        del m1, b1; gc.collect(); torch.cuda.empty_cache()

        # clean reload eval 2: counterfactual suite
        b2 = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        m2 = PeftModel.from_pretrained(b2, ck); m2.eval(); m2.config.use_cache = True
        ev_cf = R.eval_model_on_suite(m2, tok, cf_suite, maps, tag_prefix=f"{name}_cf")
        del m2, b2; gc.collect(); torch.cuda.empty_cache()

        h = ev_cf["HandoffFlip_Pairs"]["preds"]; n = ev_cf["ObjPosFlip_Pairs"]["preds"]
        pc_h = [parse_choice(x.get("pred")) for x in h]
        pc_n = [parse_choice(x.get("pred")) for x in n]
        lr_on_lr = sum(int(pc_h[2*i] is not None and pc_h[2*i][1] == "R") for i in range(100))
        rl_on_rl = sum(int(pc_h[2*i+1] is not None and pc_h[2*i+1][1] == "L") for i in range(100))
        flip_dir = sum(int(pc_h[2*i] is not None and pc_h[2*i+1] is not None and pc_h[2*i][1] != "N" and pc_h[2*i][1] != pc_h[2*i+1][1]) for i in range(100))
        arm_l = sum(int(pc_n[2*i] is not None and pc_n[2*i][0] == "L") for i in range(100))
        arm_r = sum(int(pc_n[2*i+1] is not None and pc_n[2*i+1][0] == "R") for i in range(100))
        flip_arm = sum(int(pc_n[2*i] is not None and pc_n[2*i+1] is not None and pc_n[2*i][0] is not None and pc_n[2*i+1][0] is not None and pc_n[2*i][0] != pc_n[2*i+1][0]) for i in range(100))
        cf_sum = dict(
            handoff_dir_LR_correct_rate=round(lr_on_lr / 100, 4), handoff_dir_RL_correct_rate=round(rl_on_rl / 100, 4),
            handoff_direction_flip_sensitivity=round(flip_dir / 100, 4),
            objpos_pickL_when_objLeft=round(arm_l / 100, 4), objpos_pickR_when_objRight=round(arm_r / 100, 4),
            objpos_arm_flip_sensitivity=round(flip_arm / 100, 4),
        )
        out["arms"][name] = dict(train_info=tr, eval_exam=ev_exam, eval_cf_summary=cf_sum, wall_s=round(time.time() - t0, 1))
        json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"[BIMODAL RESULT] {name}: Exam A/B/C={ev_exam['ExamA_CompNew']['semantic']:.4f}/{ev_exam['ExamB_NewTpl']['semantic']:.4f}/{ev_exam['ExamC_NewSkillTpl']['semantic']:.4f} | CF dir_sens={cf_sum['handoff_direction_flip_sensitivity']} pos_sens={cf_sum['objpos_arm_flip_sensitivity']} pickL={cf_sum['objpos_pickL_when_objLeft']} pickR={cf_sum['objpos_pickR_when_objRight']}")

    for name, cd in arm_data:
        log(f"=== START {name} ===")
        run_one(name, cd)

    out["total_wall_s"] = round(time.time() - t_start, 1)
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("BIMODAL_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc()
        raise
