# -*- coding: utf-8 -*-
"""Minimal-pair contrastive supervision QLoRA (4-bit) on 148 GPU1 to test surface-cue overfitting cure."""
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

# fresh generic minimal-pair instruction templates (NOT taken from Exam held-out pools)
LR_TPL = [
    "由左手抓起 {o} 转交给右手，放到坐标 ({x}, {y})。",
    "任务：左手取 {o}，移交右手后放置在 ({x}, {y})。",
    "From left hand to right hand: pick {o} and place at ({x}, {y}).",
    "左取右放任务——{o} 先由 L 手抓，交给 R 手落点 ({x}, {y})。",
]
RL_TPL = [
    "由右手抓起 {o} 转交给左手，放到坐标 ({x}, {y})。",
    "任务：右手取 {o}，移交左手后放置在 ({x}, {y})。",
    "From right hand to left hand: pick {o} and place at ({x}, {y}).",
    "右取左放任务——{o} 先由 R 手抓，交给 L 手落点 ({x}, {y})。",
]
LX_TPL = ["请把 {o} 摆放在 {ref} 的左方外 {d} 厘米处。", "Shift {o} {d} cm towards left relative to {ref}."]
FB_TPL = ["请把 {o} 摆放在 {ref} 的前方外 {d} 厘米处（靠近机械臂）。", "Shift {o} {d} cm towards front (robot side) relative to {ref}."]
BACK_TPL = ["请把 {o} 摆放在 {ref} 的后方外 {d} 厘米处（远离机械臂）。", "Shift {o} {d} cm towards back (away from robot) relative to {ref}."]


def build_minimal_rows(exam_u, exam_ins, n_pairs=260, seed=20271501):
    rng = random.Random(seed)
    rows = []
    idx = 0
    while len(rows) < n_pairs * 4:
        objs, pos, uscene = D.make_scene(rng)
        o = rng.choice(objs)
        oa = rng.choice(D.CLEAN_OBJ_NAME[o])
        if idx % 4 in (0, 1):
            # handoff LR vs RL on SAME scene, object and target coords
            x = round(rng.uniform(-20.0, 26.0), 1); y = round(rng.uniform(-10.0, 12.0), 1)
            i_lr = rng.choice(LR_TPL).format(o=oa, x=D.fmt(x), y=D.fmt(y))
            i_rl = rng.choice(RL_TPL).format(o=oa, x=D.fmt(x), y=D.fmt(y))
            dsl_lr = f"PICK(L, {o}, 0)\nHANDOFF_TO_R(L, R)\nPLACE_AT(R, {o}, ABS({D.fmt(x)}, {D.fmt(y)}))"
            dsl_rl = f"PICK(R, {o}, 0)\nHANDOFF_TO_L(R, L)\nPLACE_AT(L, {o}, ABS({D.fmt(x)}, {D.fmt(y)}))"
            pair = [(i_lr, dsl_lr, "mp_handoff_lr"), (i_rl, dsl_rl, "mp_handoff_rl")]
        else:
            # lateral vs front-back axis on SAME scene/ref/d
            ref = rng.choice(list(D.CLEAN_CONT_NAME.keys()))
            refn = rng.choice(D.CLEAN_CONT_NAME[ref])
            d = round(rng.uniform(3.0, 9.5), 1)
            mode = idx % 2  # front vs back paired with left/right alternately
            i_lr = rng.choice(LX_TPL).format(o=oa, ref=refn, d=D.fmt(d))
            i_fb = rng.choice(FB_TPL if mode == 0 else BACK_TPL).format(o=oa, ref=refn, d=D.fmt(d))
            arm = "L" if pos[o][0] < 0 else "R"
            dsl_lr = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, OFFSET_FROM({ref}, {D.fmt(-d)}, 0))"
            dy = -d if mode == 0 else d
            dsl_fb = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, OFFSET_FROM({ref}, 0, {D.fmt(dy)}))"
            pair = [(i_lr, dsl_lr, "mp_rel_lr"), (i_fb, dsl_fb, "mp_rel_fb")]
        for ins, dsl, cat in pair:
            u = uscene + "Instruction: " + ins
            if ins not in exam_ins and u not in exam_u:
                rows.append(dict(id=f"mp_{idx}_{len(rows)}", category=cat, instruction=ins, user=u, dsl=dsl))
        idx += 1
    # verify disjoint from Exam strings and internal instruction dedup not required but check count
    assert all(r["instruction"] not in exam_ins and r["user"] not in exam_u for r in rows)
    # verify every label exact via roundtrip check helper
    tok_tmp = None
    return rows[:n_pairs * 4]


def main():
    t0 = time.time()
    suite = json.load(open("/mnt/data/tzh_rsi_148/fixed_exam_suite.json", encoding="utf-8"))
    exam_u = set(r["user"] for s in suite.values() for r in s)
    exam_ins = set(r["instruction"] for s in suite.values() for r in s)
    sft_core = json.load(open("/mnt/data/tzh_rsi_148/sft_core_rows.json", encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)

    mp_rows = build_minimal_rows(exam_u, exam_ins, n_pairs=260)
    # verify labels clean via maps encode -> eval
    for r in mp_rows:
        tids = A.encode_dsl_atomic(r["dsl"], maps)
        assert A.eval_atomic(tids, r["dsl"], maps)["exact_ok"]

    rep = random.Random(20271502).sample(sft_core, len(mp_rows))
    all_tr = mp_rows + rep
    random.Random(20271503).shuffle(all_tr)
    print(f"[MP] train rows total={len(all_tr)} (minimal-pair={len(mp_rows)} + core replay={len(rep)})", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, cfg)
    tr = R.lora_sft_train(model, tok, all_tr, maps, lr=1e-4, epochs=1, bs=2, accum=4, numeric_w=2.0, seed=202)
    ck = "/mnt/data/tzh_rsi_148/ckpt_mp_sft"
    os.makedirs(ck, exist_ok=True)
    R.save_adapter(model, ck)
    del model, base; gc.collect(); torch.cuda.empty_cache()

    # clean reload on fresh 4bit base
    base2 = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    m2 = PeftModel.from_pretrained(base2, ck)
    m2.eval(); m2.config.use_cache = True
    ev = R.eval_model_on_suite(m2, tok, suite, maps, tag_prefix="mp_sft_clean_reload")

    # McNemar vs SFT0-4bit base_harness raw_bool from harness_rsi_results.json
    h = json.load(open("/mnt/data/tzh_rsi_148/harness_rsi_results.json", encoding="utf-8"))
    s0_raw = {s: h["exam_eval"]["base_harness"][s]["raw_bool"] for s in suite}
    mcn = {}
    for s in suite:
        mcn[s] = R.compare_semantic(ev[s]["raw_bool"], s0_raw[s])
    # also compute correct-direction win/loss counts explicitly
    mcn_clean = {}
    for s in suite:
        ra = ev[s]["raw_bool"]; rb = s0_raw[s]
        win = sum(1 for x, y in zip(ra, rb) if x == 1 and y == 0)
        loss = sum(1 for x, y in zip(ra, rb) if x == 0 and y == 1)
        mcn_clean[s] = dict(model_wins=win, model_losses=loss, p=mcn[s]["p"])
    out = dict(experiment="Minimal-pair contrastive QLoRA (4bit) vs core replay: tests surface-cue overfitting on handoff/offset direction",
               train_info=tr, n_mp=len(mp_rows), n_rep=len(rep), eval=ev, mcn_vs_sft0_4bit=mcn_clean,
               wall_s=round(time.time() - t0, 1))
    json.dump(out, open("/mnt/data/tzh_rsi_148/minimal_pair_sft_results.json", "w"), ensure_ascii=False, indent=2)
    print(f"MINIMAL_PAIR_SFT_DONE sem={[ev[s]['semantic'] for s in suite]} mcn={mcn_clean}", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
