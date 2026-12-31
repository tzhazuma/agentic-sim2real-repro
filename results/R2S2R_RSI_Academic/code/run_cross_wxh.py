# -*- coding: utf-8 -*-
"""Cross weight-evolution x harness-evolution transfer on fixed Exam A/B/C (frozen weights, 4bit Llama on 148).

Tests whether harness evolved on SFT0 zero-shot transfers to a different evolved weight checkpoint (R1 CorrSFT),
and whether weight and harness improvements stack orthogonally.
"""
import os, sys, json, time, random, re, collections, math

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import atomic_dsl as A
import dsl_parser as P
import rsi_common as R

BASE = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
SYS0 = R.SYS_ATOMIC
SYS_VARIANTS = {
    0: SYS0,
    1: SYS0 + " CRITICAL HANDOFF DISTINCTION: <HANDOFF_R> means left hand gives object to right hand (L->R), after it right hand holds and places; <HANDOFF_L> means right hand gives to left hand (R->L), after it left hand holds and places. Only emit handoff if instruction explicitly asks for handoff/pass between hands.",
    2: SYS0 + " CRITICAL COORDINATE RULES: first number after OFFSET_FROM ref is dx (left<0, right>0), second number is dy (front/towards robot <0, back/away from robot >0). Do not swap dx and dy signs.",
    3: SYS0 + " TASK COUNT RULE: read the instruction and count independent placement sub-tasks. If there are two sub-tasks (step1 and step2), output TWO complete <S> ... units in order before <E>. If one task, output ONE <S> unit.",
    4: SYS0 + " HANDOFF R->L vs L->R: 左臂拿起交给右臂 / left to right -> <HANDOFF_R> with L pick R place. 右臂拿起交给左臂 / right to left -> <HANDOFF_L> with R pick L place. Non-handoff tasks pick and place with the arm on the object's x side.",
}


def apply_rule_contract(pred_dsl, user):
    try:
        blocks = re.split(r"\n(?=PICK\()", pred_dsl.strip())
        out_b = []
        for blk in blocks:
            b_lines = [x.strip() for x in blk.strip().splitlines() if x.strip()]
            if not b_lines:
                continue
            m_pick = re.match(r"PICK\(([LR]), ([a-zA-Z0-9_]+), (\d+)\)", b_lines[0])
            if not m_pick:
                out_b.append(blk)
                continue
            obj = m_pick.group(2)
            has_hr = any("HANDOFF_TO_R" in x for x in b_lines)
            has_hl = any("HANDOFF_TO_L" in x for x in b_lines)
            has_h = has_hr or has_hl
            if has_hr:
                b_lines[0] = re.sub(r"^PICK\([LR],", "PICK(L,", b_lines[0])
            elif has_hl:
                b_lines[0] = re.sub(r"^PICK\([LR],", "PICK(R,", b_lines[0])
            b_lines = [re.sub(r"^PLACE_(IN|AT)\(([LR]),", lambda m: "PLACE_" + m.group(1) + ("(R," if has_hr else "(L,"), x) if (x.startswith("PLACE") and (has_hr or has_hl)) else x for x in b_lines]
            if not has_h:
                mpos = re.search(re.escape(obj) + r": pos=\(([-\d.]+),\s*([-\d.]+)\)", user)
                if mpos:
                    arm = "L" if float(mpos.group(1)) < 0 else "R"
                    b_lines[0] = re.sub(r"^PICK\([LR],", f"PICK({arm},", b_lines[0])
                    b_lines = [re.sub(r"^PLACE_(IN|AT)\([LR],", lambda m: f"PLACE_{m.group(1)}({arm},", x) if x.startswith("PLACE") else x for x in b_lines]
            # numeric clamps
            new_b = []
            for x in b_lines:
                if x.startswith("PLACE"):
                    ms = list(re.finditer(r"-?\d+\.?\d*", x))
                    # avoid replacing container/object names; ABS and OFFSET_FROM numbers at end
                    if "OFFSET_FROM" in x and len(ms) >= 2:
                        m1, m2 = ms[-2], ms[-1]
                        dx = max(-22.0, min(22.0, float(m1.group(0))))
                        dy = max(-22.0, min(22.0, float(m2.group(0))))
                        x = x[:m1.start()] + f"{dx:.1f}" + x[m1.end():m2.start()] + f"{dy:.1f}" + x[m2.end():]
                    elif "ABS(" in x and len(ms) >= 2:
                        m1, m2 = ms[-2], ms[-1]
                        ax = max(-42.0, min(42.0, float(m1.group(0))))
                        ay = max(-32.0, min(32.0, float(m2.group(0))))
                        x = x[:m1.start()] + f"{ax:.1f}" + x[m1.end():m2.start()] + f"{ay:.1f}" + x[m2.end():]
                new_b.append(x)
            out_b.append("\n".join(new_b))
        return "\n".join(out_b)
    except Exception:
        return pred_dsl


def build_p(tok, user, sys_prompt):
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]
    ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(ptxt, add_special_tokens=False)["input_ids"]


def run_h(model, tok, rows, maps, h, batch_size=16):
    sys_mode, rule_on, temp, k_vote = h
    sp = SYS_VARIANTS.get(sys_mode, SYS0)
    all_t = [[] for _ in rows]
    temps = [0.0] + [max(temp, 0.3)] * (k_vote - 1)
    for si, ts in enumerate(temps):
        pids = [build_p(tok, r["user"], sp) for r in rows]
        tl = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=batch_size, temperature=ts, seed=1234 + si * 97)
        for i, tids in enumerate(tl):
            all_t[i].append(tids)
    res = []
    for i, r in enumerate(rows):
        cands = []
        for tids in all_t[i]:
            m = A.eval_atomic(tids, r["dsl"], maps)
            cands.append((m.get("dsl") if m.get("dsl") is not None else ("RAW", tuple(tids)), tids, m))
        if rule_on:
            nc = []
            for key, tids, m in cands:
                bd = m.get("dsl") if m.get("dsl") is not None else None
                if bd is None:
                    nc.append((key, tids, m)); continue
                corr = apply_rule_contract(bd, r["user"])
                try:
                    ct = A.encode_dsl_atomic(corr, maps)
                    m2 = A.eval_atomic(ct, r["dsl"], maps)
                    nc.append((m2.get("dsl"), ct, m2))
                except Exception:
                    nc.append((key, tids, m))
            cands = nc
        cnt = collections.Counter(c[0] for c in cands)
        best_key = min(cnt.keys(), key=lambda kk: (-cnt[kk], next(si for si, c in enumerate(cands) if c[0] == kk)))
        chosen = next(c for c in cands if c[0] == best_key)
        mfin = A.eval_atomic(chosen[1], r["dsl"], maps)
        res.append(bool(mfin["semantic_ok"]))
    return res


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
    hres = json.load(open("/mnt/data/tzh_rsi_148/harness_rsi_results.json", encoding="utf-8"))
    h_ev = tuple(hres["h_evolved"])
    print("Loaded h_ev from harness search:", h_ev, flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
    out = dict(h_ev=list(h_ev), combos={}, mcnemar=[])

    harnesses = [("H_base", (0, 0, 0.0, 1)), ("H_rule_only", (0, 1, 0.0, 1)), ("H_evolved", h_ev)]
    weights = [("W_sft0", "/mnt/data/tzh_rsi_148/ckpt_sft0"), ("W_r1_corrSFT", "/mnt/data/tzh_rsi_148/ckpt_r1_sft")]
    for wname, wdir in weights:
        model = PeftModel.from_pretrained(base, wdir)
        model.eval(); model.config.use_cache = True
        for hname, h in harnesses:
            d = {}
            for sname, rows in suite.items():
                rb = run_h(model, tok, rows, maps, h)
                d[sname] = dict(semantic=round(sum(rb) / len(rb), 4), raw_bool=[1 if x else 0 for x in rb])
            out["combos"][f"{wname}__{hname}"] = d
            print(f"[XW] {wname} {hname}: " + ", ".join(f"{s}={d[s]['semantic']}" for s in suite), flush=True)
            json.dump(out, open("/mnt/data/tzh_rsi_148/cross_wxh_results.json", "w"), ensure_ascii=False, indent=2)
        # unhook adapter to next? load separate PeftModel wrappers on same base not allowed simultaneously cleanly -> keep separate by del
        # PeftModel.from_pretrained on already-peft base stacks adapters! Instead use set_adapter / load_adapter properly:
        del model
        # remove adapter from base to avoid stacking
        # In transformers/peft, PeftModel.from_pretrained(base,...) modifies base in place (injects adapter). So reload base between weight sets!
        del base
        import gc; gc.collect(); torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        if wname == weights[-1][0]:
            break

    # paired McNemar comparisons
    pairs = [
        ("W_sft0__H_evolved", "W_sft0__H_base"),
        ("W_r1_corrSFT__H_evolved", "W_r1_corrSFT__H_base"),
        ("W_r1_corrSFT__H_evolved", "W_sft0__H_evolved"),
        ("W_r1_corrSFT__H_base", "W_sft0__H_base"),
    ]
    for a, b in pairs:
        mcn = {}
        for s in suite:
            ra = out["combos"][a][s]["raw_bool"]; rb = out["combos"][b][s]["raw_bool"]
            bw = sum(1 for x, y in zip(ra, rb) if y == 1 and x == 0)
            cl = sum(1 for x, y in zip(ra, rb) if x == 1 and y == 0)
            mcn[s] = dict(b_win=bw, c_lose=cl, p=mcnemar_p(bw, cl))
        out["mcnemar"].append(dict(a=a, b=b, tests=mcn))
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open("/mnt/data/tzh_rsi_148/cross_wxh_results.json", "w"), ensure_ascii=False, indent=2)
    print("CROSS_WXH_DONE", flush=True)


if __name__ == "__main__":
    main()
