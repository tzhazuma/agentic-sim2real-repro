# -*- coding: utf-8 -*-
"""Counterfactual minimal-pair causal sensitivity test (direction word flip & object position flip).
Zero training; clean 4bit reload of 5 existing Llama adapters on 148 GPU3."""
import os, sys, json, time, random, gc, re

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

import atomic_dsl as A
import rsi_common as R

BASE = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
ROOT = "/mnt/data/tzh_rsi_148"
OUT_JSON = os.path.join(ROOT, "direction_sensitivity_results.json")

# Held-out paraphrase templates (disjoint from SFT0 core and Exam A/B/C templates)
LR_T = [
    "从左手把 {o} 交接给右手，最后放在 ({x}, {y}) 厘米处。",
    "Transfer {o} with the left arm first, then hand it to the right arm to place at ({x}, {y}).",
    "左手抓取 {o} 移交右手，目标点坐标为 ({x}, {y})。",
    "Pick {o} using the left hand and hand over to the right hand, placing at ({x}, {y}).",
    "将 {o} 从左侧手臂转交至右侧手臂后，放置于 ({x}, {y})。",
]
RL_T = [
    "从右手把 {o} 交接给左手，最后放在 ({x}, {y}) 厘米处。",
    "Transfer {o} with the right arm first, then hand it to the left arm to place at ({x}, {y}).",
    "右手抓取 {o} 移交左手，目标点坐标为 ({x}, {y})。",
    "Pick {o} using the right hand and hand over to the left hand, placing at ({x}, {y}).",
    "将 {o} 从右侧手臂转交至左侧手臂后，放置于 ({x}, {y})。",
]
NPL_T = [
    "请把 {o} 放到桌面坐标 ({tx}, {ty}) 位置。",
    "Move {o} to tabletop point ({tx}, {ty}) directly.",
    "将 {o} 直接放置到 ({tx}, {ty}) 厘米坐标点。",
    "Place {o} at the exact coordinates ({tx}, {ty}) on the table.",
]


def build_suite(exam_u):
    rng = random.Random(20273101)
    objs = ["red_block", "blue_block", "yellow_block", "orange_block", "bread"]
    h_rows = []
    n_rows = []
    used_u = set()
    i = 0
    while len(h_rows) < 200:
        o = objs[i % len(objs)]
        ox = round(rng.uniform(-28, 28), 1); oy = round(rng.uniform(-8, 12), 1)
        # scene string in exact standard format (5 objects + 4 containers)
        xs = [ox] + [round(ox + d, 1) for d in (-18, 18, -9, 9)]
        names = [o] + [x for x in objs if x != o]
        scene_objs = "\n".join(f"  {nm}: pos=({xv}, {round(oy + (k*3)%7 - 3, 1)}) cm" for k, (nm, xv) in enumerate(zip(names, xs)))
        user_scene = f"Scene on table (origin center, +x right, +y away from robot):\n{scene_objs}\nContainers (cm): white_basket=(7.1,1.0), yellow_basket=(-32.0,28.0), white_bag=(34.0,26.0), orange_box=(-29.0,-26.0)"
        x = round(rng.uniform(-18, 18), 1); y = round(rng.uniform(-8, 12), 1)
        xs_s, ys_s = (f"{x:.1f}", f"{y:.1f}")
        t_idx = i % len(LR_T)
        ins_lr = LR_T[t_idx].format(o=o.replace("_", " "), x=xs_s, y=ys_s)
        ins_rl = RL_T[t_idx].format(o=o.replace("_", " "), x=xs_s, y=ys_s)
        u_lr = user_scene + "\nInstruction: " + ins_lr
        u_rl = user_scene + "\nInstruction: " + ins_rl
        if u_lr in exam_u or u_rl in exam_u or u_lr in used_u or u_rl in used_u:
            i += 1
            continue
        used_u.add(u_lr); used_u.add(u_rl)
        dsl_lr = f"PICK(L, {o}, 0)\nHANDOFF_TO_R(L, R)\nPLACE_AT(R, {o}, ABS({x:g}, {y:g}))"
        dsl_rl = f"PICK(R, {o}, 0)\nHANDOFF_TO_L(R, L)\nPLACE_AT(L, {o}, ABS({x:g}, {y:g}))"
        h_rows.append(dict(id=f"h_lr_{i}", category="pair_lr", instruction=ins_lr, user=u_lr, dsl=dsl_lr))
        h_rows.append(dict(id=f"h_rl_{i}", category="pair_rl", instruction=ins_rl, user=u_rl, dsl=dsl_rl))
        i += 1

    i = 0
    while len(n_rows) < 200:
        o = objs[i % len(objs)]
        ox_l, ox_r = -22.5, 22.5
        others = [x for x in objs if x != o]
        def mk_scene(ox):
            positions = [ox] + [-12, -5, 10, 18][:len(others)]
            ls = [f"  {o}: pos=({ox}, 3.0) cm"] + [f"  {nm}: pos=({px}, {-6 + k*4}) cm" for k, (nm, px) in enumerate(zip(others, positions[1:]))]
            return "Scene on table (origin center, +x right, +y away from robot):\n" + "\n".join(ls) + "\nContainers (cm): white_basket=(7.1,1.0), yellow_basket=(-32.0,28.0), white_bag=(34.0,26.0), orange_box=(-29.0,-26.0)"
        tx = round(rng.uniform(-15, 15), 1); ty = round(rng.uniform(-6, 10), 1)
        t = NPL_T[i % len(NPL_T)].format(o=o.replace("_", " "), tx=f"{tx:.1f}", ty=f"{ty:.1f}")
        u_l = mk_scene(ox_l) + "\nInstruction: " + t
        u_r = mk_scene(ox_r) + "\nInstruction: " + t
        if u_l in exam_u or u_r in exam_u or u_l in used_u or u_r in used_u:
            i += 1
            continue
        used_u.add(u_l); used_u.add(u_r)
        dsl_l = f"PICK(L, {o}, 0)\nPLACE_AT(L, {o}, ABS({tx:g}, {ty:g}))"
        dsl_r = f"PICK(R, {o}, 0)\nPLACE_AT(R, {o}, ABS({tx:g}, {ty:g}))"
        n_rows.append(dict(id=f"n_l_{i}", category="pos_left", instruction=t, user=u_l, dsl=dsl_l))
        n_rows.append(dict(id=f"n_r_{i}", category="pos_right", instruction=t, user=u_r, dsl=dsl_r))
        i += 1

    # interleave pair_lr/pair_rl in SAME order as run_cb outputs (eval_model_on_suite preserves input row order per suite list)
    return {"HandoffFlip_Pairs": h_rows, "ObjPosFlip_Pairs": n_rows}


def parse_choice(pred_str):
    if not pred_str:
        return None
    m = re.search(r"PICK\(([LR]),", pred_str)
    p_arm = m.group(1) if m else None
    if "HANDOFF_TO_R(" in pred_str:
        hdir = "R"   # final rightward handoff (L->R)
    elif "HANDOFF_TO_L(" in pred_str:
        hdir = "L"   # final leftward handoff (R->L)
    else:
        hdir = "N"   # no handoff
    return p_arm, hdir


def main():
    free_mb = int(torch.cuda.mem_get_info()[0] // (1024 * 1024))
    print("free MiB:", free_mb, flush=True)
    assert free_mb >= 11000

    exam_suite = json.load(open(f"{ROOT}/fixed_exam_suite.json", encoding="utf-8"))
    exam_u = set(r["user"] for s in exam_suite.values() for r in s)
    suite = build_suite(exam_u)
    # verify template disjointness from training SFT core users
    sft_rows = json.load(open(f"{ROOT}/sft_core_rows.json", encoding="utf-8")) if os.path.exists(f"{ROOT}/sft_core_rows.json") else []
    tr_u = set(r["user"] for r in sft_rows)
    overlap = sum(1 for s in suite.values() for r in s if r["user"] in tr_u)
    print("train user overlap with counterfactual suite:", overlap, flush=True)
    assert overlap == 0

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    ckpts = [
        ("SFT0", f"{ROOT}/ckpt_sft0"),
        ("CorrSFT", f"{ROOT}/ckpt_r1_sft"),
        ("MP_MinPair", f"{ROOT}/ckpt_mp_sft"),
        ("AnchorCPD", f"{ROOT}/ckpt_r2_anchor_cpd"),
        ("R3Mix_SFT", f"{ROOT}/ckpt_r3_corr_sft_mix"),
    ]
    out = dict(experiment="Counterfactual minimal-pair causal sensitivity (handoff direction word flip and object x-position flip), clean 4bit reload", arms={})

    for name, ck in ckpts:
        t0 = time.time()
        b = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        m = PeftModel.from_pretrained(b, ck)
        m.eval(); m.config.use_cache = True
        ev = R.eval_model_on_suite(m, tok, suite, maps, tag_prefix=f"cf_{name}")
        del m, b; gc.collect(); torch.cuda.empty_cache()

        h = ev["HandoffFlip_Pairs"]["preds"]  # interleaved pair_lr (even idx), pair_rl (odd idx) as appended
        n = ev["ObjPosFlip_Pairs"]["preds"]
        assert len(h) == 200 and h[0]["category"] == "pair_lr" and h[1]["category"] == "pair_rl"
        assert len(n) == 200 and n[0]["category"] == "pos_left" and n[1]["category"] == "pos_right"

        lr_on_lr = 0; rl_on_rl = 0; sem_lr = 0; sem_rl = 0; flip_dir = 0; pred_hr = 0; pred_hl = 0; pred_nh = 0
        for i in range(100):
            pl = parse_choice(h[2 * i].get("pred"))
            pr = parse_choice(h[2 * i + 1].get("pred"))
            if pl and pl[1] == "R":
                lr_on_lr += 1
            if pr and pr[1] == "L":
                rl_on_rl += 1
            if pl and pl[1] != "N" and pr and pl[1] != pr[1]:
                flip_dir += 1
            for p in (pl, pr):
                if p is None or p[1] == "N":
                    pred_nh += 1
                elif p[1] == "R":
                    pred_hr += 1
                else:
                    pred_hl += 1
            sem_lr += int(bool(h[2 * i].get("semantic")))
            sem_rl += int(bool(h[2 * i + 1].get("semantic")))

        arm_l_on_left = 0; arm_r_on_right = 0; flip_arm = 0; sem_pos_l = 0; sem_pos_r = 0
        for i in range(100):
            pl = parse_choice(n[2 * i].get("pred"))
            pr = parse_choice(n[2 * i + 1].get("pred"))
            if pl and pl[0] == "L":
                arm_l_on_left += 1
            if pr and pr[0] == "R":
                arm_r_on_right += 1
            if pl and pr and pl[0] is not None and pr[0] is not None and pl[0] != pr[0]:
                flip_arm += 1
            sem_pos_l += int(bool(n[2 * i].get("semantic")))
            sem_pos_r += int(bool(n[2 * i + 1].get("semantic")))

        summ = dict(
            handoff_dir_LR_correct_rate=round(lr_on_lr / 100, 4),
            handoff_dir_RL_correct_rate=round(rl_on_rl / 100, 4),
            handoff_dir_semantic_LR=round(sem_lr / 100, 4),
            handoff_dir_semantic_RL=round(sem_rl / 100, 4),
            handoff_direction_flip_sensitivity=round(flip_dir / 100, 4),
            handoff_output_prior_HR_HL_NH=[round(pred_hr / 200, 3), round(pred_hl / 200, 3), round(pred_nh / 200, 3)],
            objpos_pickL_when_objLeft=round(arm_l_on_left / 100, 4),
            objpos_pickR_when_objRight=round(arm_r_on_right / 100, 4),
            objpos_arm_flip_sensitivity=round(flip_arm / 100, 4),
            objpos_semantic_LRpos=round(sem_pos_l / 100, 4),
            objpos_semantic_RRpos=round(sem_pos_r / 100, 4),
            wall_s=round(time.time() - t0, 1),
        )
        out["arms"][name] = dict(summary=summ, eval=ev)
        json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[CF RESULT] {name}: {json.dumps(summ)}", flush=True)

    print("CF_SENSITIVITY_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc()
        raise
