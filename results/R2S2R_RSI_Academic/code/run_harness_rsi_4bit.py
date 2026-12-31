# -*- coding: utf-8 -*-
"""Round 3 (Harness-level RSI with frozen weights) on 4-bit Llama-3.1-8B (parallel on 148 GPU).

SearchEvo-style single-ledger-component edits + three-state admission gate (adopt/reject/rollback)
+ DynaHarness-style regression check on a held-out verification pool, zero-shot transfer to fixed Exam A/B/C.
"""
import os, sys, json, time, math, random, copy, gc, re, argparse, collections

ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", default="/mnt/data/tzh_rsi_148")
ap.add_argument("--adapter", default="/mnt/data/tzh_rsi_148/ckpt_sft0")
ap.add_argument("--base", default="/home/tangzh/specdec/models/Llama-3.1-8B-Instruct")
ap.add_argument("--out", default="/mnt/data/tzh_rsi_148/harness_rsi_results.json")
ap.add_argument("--max-gens", type=int, default=14)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

sys.path.insert(0, args.code_dir)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import atomic_dsl as A
import rsi_dsl_data as D
import rsi_common as R

SYS0 = R.SYS_ATOMIC
SYS_VARIANTS = {
    0: SYS0,
    1: SYS0 + " CRITICAL HANDOFF DISTINCTION: <HANDOFF_R> means left hand gives object to right hand (L->R), after it right hand holds and places; <HANDOFF_L> means right hand gives to left hand (R->L), after it left hand holds and places. Only emit handoff if instruction explicitly asks for handoff/pass between hands.",
    2: SYS0 + " CRITICAL COORDINATE RULES: first number after OFFSET_FROM ref is dx (left<0, right>0), second number is dy (front/towards robot <0, back/away from robot >0). Do not swap dx and dy signs.",
    3: SYS0 + " TASK COUNT RULE: read the instruction and count independent placement sub-tasks. If there are two sub-tasks (step1 and step2), output TWO complete <S> ... units in order before <E>. If one task, output ONE <S> unit.",
    4: SYS0 + " HANDOFF R->L vs L->R: 左臂拿起交给右臂 / left to right -> <HANDOFF_R> with L pick R place. 右臂拿起交给左臂 / right to left -> <HANDOFF_L> with R pick L place. Non-handoff tasks pick and place with the arm on the object's x side.",
}


def ledger_valid(h):
    # h = (sys_mode, rule_check, decoding_temp, self_consistency_k)
    if h[0] not in SYS_VARIANTS or h[1] not in (0, 1):
        return False
    if h[2] not in (0.0, 0.4, 0.8) or h[3] not in (1, 3, 5):
        return False
    if h[3] > 1 and h[2] == 0.0:
        return False  # dependency contract: voting requires stochastic diversity
    return True


def neighbors(h):
    out = []
    for s in sorted(SYS_VARIANTS):
        if s != h[0]:
            out.append((s, h[1], h[2], h[3]))
    out.append((h[0], 1 - h[1], h[2], h[3]))
    for t in (0.0, 0.4, 0.8):
        if t != h[2]:
            cand = (h[0], h[1], t, h[3])
            if ledger_valid(cand):
                out.append(cand)
    for k in (1, 3, 5):
        if k != h[3]:
            cand = (h[0], h[1], h[2], k)
            if ledger_valid(cand):
                out.append(cand)
    return [c for c in out if ledger_valid(c)]


def apply_rule_contract(dsl_str):
    """Generic physical execution contract (no exam templates):
    - holder-chain consistency: handoff determines PICK arm and final PLACE arm
    - default arm by object x sign when no handoff (x from scene block in prompt; pass via closure)
    - broad workspace plausibility clamp on ABS / OFFSET_FROM numbers
    """
    import dsl_parser as P
    res = P.parse_dsl(dsl_str)
    if not res.get("ok"):
        return dsl_str
    # use canonical regex transformations on canonical parsed DSL lines
    lines = [l.strip() for l in dsl_str.strip().splitlines() if l.strip()]
    out_lines = []
    cur_holder = None
    i = 0
    # dsl_str is multi-line canonical: pairs of PICK(...) then PLACE_... (handoff line may sit between)
    # process unit by unit
    text = dsl_str.strip()
    blocks = re.split(r"\n(?=PICK\()", text)
    fixed_blocks = []
    for blk in blocks:
        b_lines = [x.strip() for x in blk.strip().splitlines() if x.strip()]
        if not b_lines:
            continue
        m_pick = re.match(r"PICK\(([LR]), ([a-zA-Z0-9_]+), (\d+)\)", b_lines[0])
        if not m_pick:
            fixed_blocks.append(blk)
            continue
        arm, obj, g = m_pick.group(1), m_pick.group(2), m_pick.group(3)
        has_hr = any("HANDOFF_TO_R" in x for x in b_lines)
        has_hl = any("HANDOFF_TO_L" in x for x in b_lines)
        new_lines = [f"PICK({arm}, {obj}, {g})"]
        for ln in b_lines[1:]:
            if ln.startswith("HANDOFF"):
                new_lines.append(ln)
        if has_hr:
            pick_arm, place_arm = "L", "R"
            new_lines[0] = f"PICK(L, {obj}, {g})"
        elif has_hl:
            pick_arm, place_arm = "R", "L"
            new_lines[0] = f"PICK(R, {obj}, {g})"
        else:
            pick_arm = place_arm = cur_holder  # placeholder replaced by caller if scene known
        # place line: last non-handoff line
        place_lines = [x for x in b_lines if x.startswith("PLACE")]
        if place_lines:
            pl = place_lines[0]
            if has_hr:
                pl = re.sub(r"^PLACE_(IN|AT)\([LR],", lambda m: f"PLACE_{m.group(1)}(R,", pl)
            elif has_hl:
                pl = re.sub(r"^PLACE_(IN|AT)\([LR],", lambda m: f"PLACE_{m.group(1)}(L,", pl)
            # clamp numbers inside ABS/OFFSET_FROM
            def clamp_num(mm):
                tag = mm.group(0)
                return tag
            nums = re.findall(r"-?\d+\.\d", pl)
            if "OFFSET_FROM" in pl and len(nums) >= 2:
                # last two numbers are dx, dy
                dx, dy = float(nums[-2]), float(nums[-1])
                dx = max(-22.0, min(22.0, dx))
                dy = max(-22.0, min(22.0, dy))
                # rebuild pl with rounded values replacing last two numeric literals
                matches = list(re.finditer(r"-?\d+\.\d", pl))
                m1, m2 = matches[-2], matches[-1]
                pl2 = pl[:m1.start()] + f"{dx:.1f}" + pl[m1.end():m2.start()] + f"{dy:.1f}" + pl[m2.end():]
                pl = pl2
            elif "ABS" in pl and len(nums) >= 2:
                x, y = float(nums[-2]), float(nums[-1])
                x = max(-42.0, min(42.0, x))
                y = max(-32.0, min(32.0, y))
                matches = list(re.finditer(r"-?\d+\.\d", pl))
                m1, m2 = matches[-2], matches[-1]
                pl = pl[:m1.start()] + f"{x:.1f}" + pl[m1.end():m2.start()] + f"{y:.1f}" + pl[m2.end():]
            new_lines.append(pl)
        fixed_blocks.append("\n".join(new_lines))
    return "\n".join(fixed_blocks)


def apply_rule_contract_full(pred_dsl, user):
    """Apply holder-chain contract plus scene-derived default-arm contract when no handoff."""
    fixed = apply_rule_contract(pred_dsl)
    blocks = re.split(r"\n(?=PICK\()", fixed.strip())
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
        has_h = any("HANDOFF" in x for x in b_lines)
        if not has_h:
            mpos = re.search(re.escape(obj) + r": pos=\(([-\d.]+),\s*([-\d.]+)\)", user)
            if mpos:
                ox = float(mpos.group(1))
                arm = "L" if ox < 0 else "R"
                b_lines[0] = re.sub(r"^PICK\([LR],", f"PICK({arm},", b_lines[0])
                b_lines = [re.sub(r"^PLACE_(IN|AT)\([LR],", lambda m: f"PLACE_{m.group(1)}({arm},", x) if x.startswith("PLACE") else x for x in b_lines]
        out_b.append("\n".join(b_lines))
    return "\n".join(out_b)


def plan_to_tids(dsl_str, maps):
    try:
        return A.encode_dsl_atomic(dsl_str, maps)
    except Exception:
        return None


def run_harness_rollout(model, tok, rows, maps, h, batch_size=16):
    sys_mode, rule_on, temp, k_vote = h
    sys_prompt = SYS_VARIANTS[sys_mode]
    all_tids_per_row = [[] for _ in rows]
    # sample 0 greedy (temp=0), samples 1..k-1 at temperature max(temp, 0.3)
    temps = [0.0] + [max(temp, 0.3)] * (k_vote - 1)
    for si, t_s in enumerate(temps):
        pids = [R.build_prompt_ids(tok, r["user"], sys_prompt=sys_prompt) if False else build_p(tok, r["user"], sys_prompt) for r in rows]
        # Note: rsi_common.build_prompt_ids has fixed SYS_ATOMIC; write local builder supporting custom sys_prompt
        tids_list = R.run_cb_atomic(model, tok, pids, maps, max_new=44, batch_size=batch_size, temperature=t_s, seed=1234 + si * 97)
        for i, tids in enumerate(tids_list):
            all_tids_per_row[i].append(tids)

    preds_info = []
    for idx, r in enumerate(rows):
        cands = []
        for si, tids in enumerate(all_tids_per_row[idx]):
            m = A.eval_atomic(tids, r["dsl"], maps)
            key = m.get("dsl") if m.get("dsl") is not None else ("RAW", tuple(tids))
            cands.append((key, tids, m))
        if rule_on:
            # apply contract to each candidate before voting; re-evaluate with official evaluator on re-encoded corrected DSL
            new_cands = []
            for key, tids, m in cands:
                base_dsl = m.get("dsl") if m.get("dsl") is not None else None
                if base_dsl is None:
                    new_cands.append((key, tids, m))
                    continue
                corr = apply_rule_contract_full(base_dsl, r["user"])
                ct = plan_to_tids(corr, maps)
                if ct is None:
                    new_cands.append((key, tids, m))
                else:
                    m2 = A.eval_atomic(ct, r["dsl"], maps)
                    new_cands.append((m2.get("dsl") if m2.get("dsl") is not None else ("RAW", tuple(ct)), ct, m2))
            cands = new_cands
        # majority vote by canonical DSL key, tie-break lowest sample index (greedy first)
        cnt = collections.Counter(c[0] for c in cands)
        best_key = None
        best_tuple = (0, 10 ** 9)
        seen = {}
        for si, c in enumerate(cands):
            cnt_k = cnt[c[0]]
            sc = (-cnt_k, si)
            if best_key is None or sc < best_tuple:
                best_tuple = sc
                best_key = c[0]
        chosen = next(c for c in cands if c[0] == best_key)
        m_final = A.eval_atomic(chosen[1], r["dsl"], maps)
        preds_info.append(dict(id=r["id"], category=r["category"], semantic=bool(m_final["semantic_ok"]),
                              exact=bool(m_final["exact_ok"]), syntax=bool(m_final["syntax_ok"]), n_tokens=len(chosen[1])))
    return preds_info


def build_p(tok, user, sys_prompt):
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]
    ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(ptxt, add_special_tokens=False)["input_ids"]


def summarize_eval(rows, preds):
    by_cat = {}
    cats = sorted(set(r["category"] for r in rows))
    for c in cats:
        idx = [i for i, r in enumerate(rows) if r["category"] == c]
        by_cat[c] = round(sum(1 for i in idx if preds[i]["semantic"]) / len(idx), 4)
    sem = round(sum(1 for p in preds if p["semantic"]) / len(preds), 4)
    return sem, by_cat


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, device_map="cuda", local_files_only=True)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    model.config.use_cache = True
    print(f"[HarnessRSI] 4bit model loaded on {next(model.parameters()).device}, alloc GB={torch.cuda.memory_allocated()/1e9:.2f}", flush=True)

    suite = json.load(open(os.path.join(args.code_dir, "fixed_exam_suite.json"), encoding="utf-8"))
    exam_users = set(r["user"] for s in suite.values() for r in s)

    def make_val(n_core, n_new, seed):
        rng = random.Random(seed)
        out = []
        while len(out) < n_core + n_new:
            if len(out) < n_core:
                k = D.CORE_KINDS[len(out) % len(D.CORE_KINDS)]
                r = D.make_row(rng, k, D.POOL_CORE_SFT, f"hv_{seed}")
            else:
                k = D.NEW_KINDS[(len(out) - n_core) % len(D.NEW_KINDS)]
                r = D.make_row(rng, k, D.NEW_SKILL_SFT_TPL, f"hv_{seed}")
            if r["user"] in exam_users:
                continue
            out.append(r)
        return out

    if args.smoke:
        pg_s = make_val(12, 8, 20271001)
        res = {}
        for h in [(0, 0, 0.0, 1), (1, 1, 0.0, 1), (0, 0, 0.4, 3)]:
            t1 = time.time()
            pr = run_harness_rollout(model, tok, pg_s, maps, h, batch_size=8)
            s, bc = summarize_eval(pg_s, pr)
            print("SMOKE H=", h, "sem=", s, "by_cat=", bc, "wall=", round(time.time() - t1, 1), flush=True)
        return

    n_s_core, n_s_new = 96, 64   # 160 search prompts
    n_c_core, n_c_new = 96, 64   # 160 check prompts (held-out admission verification pool)
    pg_s = make_val(n_s_core, n_s_new, 20271001)
    pg_c = make_val(n_c_core, n_c_new, 20271002)
    both_val = pg_s + pg_c
    ns = len(pg_s)

    cache = {}

    def eval_h(h):
        if h in cache:
            return cache[h]
        pr = run_harness_rollout(model, tok, both_val, maps, h, batch_size=16)
        ps, pc = pr[:ns], pr[ns:]
        ss, bcs = summarize_eval(pg_s, ps)
        sc, bcc = summarize_eval(pg_c, pc)
        # balanced score across 8 categories on each pool (macro-category mean prevents majority-class bias)
        mac_s = round(sum(bcs.values()) / len(bcs), 5)
        mac_c = round(sum(bcc.values()) / len(bcc), 5)
        entry = dict(search_sem=ss, search_macro=mac_s, search_by_cat=bcs,
                     check_sem=sc, check_macro=mac_c, check_by_cat=bcc,
                     preds_s=[1 if x["semantic"] else 0 for x in ps],
                     preds_c=[1 if x["semantic"] else 0 for x in pc])
        cache[h] = entry
        return entry

    visited = set()
    hist = []
    no_adopt = 0
    start_gen = 1
    if os.path.exists(args.out) and not args.smoke:
        prev = json.load(open(args.out, encoding="utf-8"))
        prev_hist = prev.get("history", [])
        if prev_hist:
            h_curr = tuple(prev["h_evolved"])
            # recompute current metrics (cache is fresh per process) and mark all prior h/h_tried visited
            for rec in prev_hist:
                if "h" in rec and rec["h"]:
                    visited.add(tuple(rec["h"]))
                if "h_curr" in rec and rec["h_curr"]:
                    visited.add(tuple(rec["h_curr"]))
                for item in rec.get("h_tried", []):
                    visited.add(tuple(item[0]))
                hist.append(rec)
            start_gen = max(1, int(prev_hist[-1].get("gen", 1)))
            no_adopt = sum(1 for r in prev_hist if r.get("action") == "REJECT_ROLLBACK") if prev_hist[-1].get("action") != "ADOPT" else 0
            # count trailing non-adopt gens
            no_adopt = 0
            for r in reversed(prev_hist):
                if r.get("action") == "ADOPT" or r.get("action") == "init":
                    break
                if r.get("action") == "REJECT_ROLLBACK":
                    no_adopt += 1
            e_curr = eval_h(h_curr)
            visited.add(h_curr)
            print(f"[Resume] from gen={start_gen} h_curr={h_curr} s_mac={e_curr['search_macro']} visited={len(visited)} trailing_rejects={no_adopt}", flush=True)
        else:
            h_curr = (0, 0, 0.0, 1)
            e_curr = eval_h(h_curr)
            visited = {h_curr}
            hist = [dict(gen=0, action="init", h=list(h_curr), search_macro=e_curr["search_macro"], check_macro=e_curr["check_macro"], search_sem=e_curr["search_sem"])]
    else:
        h_curr = (0, 0, 0.0, 1)
        e_curr = eval_h(h_curr)
        visited = {h_curr}
        hist = [dict(gen=0, action="init", h=list(h_curr), search_macro=e_curr["search_macro"], check_macro=e_curr["check_macro"], search_sem=e_curr["search_sem"])]

    for g in range(start_gen, args.max_gens + 1):
        cands = [n for n in neighbors(h_curr) if n not in visited]
        random.Random(3000 + g).shuffle(cands)
        cands = cands[:5]
        if not cands:
            hist.append(dict(gen=g, action="CONVERGED_NO_NEW_NEIGHBORS", h_curr=list(h_curr),
                             search_macro=e_curr["search_macro"], check_macro=e_curr["check_macro"]))
            print(f"[Convergence] no unvisited single-component neighbors left of h={h_curr}; local search reached fixed point.", flush=True)
            break
        gen_results = []
        for nc in cands:
            visited.add(nc)
            e = eval_h(nc)
            gen_results.append((nc, e))
        # candidate with best search_macro (must exceed current by >= 0.01 absolute)
        gen_results.sort(key=lambda x: x[1]["search_macro"], reverse=True)
        best_c, best_e = gen_results[0]
        # three-state gate + DynaHarness regression check on held-out Check pool
        delta_s = round(best_e["search_macro"] - e_curr["search_macro"], 5)
        delta_c = round(best_e["check_macro"] - e_curr["check_macro"], 5)
        if delta_s >= 0.01 and delta_c >= -0.015:
            action = "ADOPT"
            h_curr, e_curr = best_c, best_e
            no_adopt = 0
        else:
            action = "REJECT_ROLLBACK"
            no_adopt += 1
        rec = dict(gen=g, action=action, h_prev=list(h_curr) if action != "ADOPT" else None, h_tried=[(list(a), round(b["search_macro"], 4), round(b["check_macro"], 4)) for a, b in gen_results],
                   delta_search_macro=delta_s, delta_check_macro=delta_c,
                   h_curr=list(h_curr), search_macro=e_curr["search_macro"], check_macro=e_curr["check_macro"])
        hist.append(rec)
        print(f"[Gen {g}] {action} delta_s={delta_s} delta_c={delta_c} -> h={h_curr} s_mac={e_curr['search_macro']} c_mac={e_curr['check_macro']}", flush=True)
        json.dump(dict(history=hist, h_init=[0, 0, 0.0, 1], h_evolved=list(h_curr)), open(args.out, "w"), ensure_ascii=False, indent=2)
        if no_adopt >= args.patience:
            print(f"[Convergence] {no_adopt} consecutive generations rejected by three-state gate -> stopping harness search.", flush=True)
            break

    # zero-shot transfer evaluation on isolated fixed Exam A/B/C (frozen SFT0 weights)
    h_ev = h_curr
    exam_res = {}
    for hname, h in [("base_harness", (0, 0, 0.0, 1)), ("evolved_harness", h_ev)]:
        er = {}
        for sname, rows in suite.items():
            pr = run_harness_rollout(model, tok, rows, maps, h, batch_size=16)
            s, bc = summarize_eval(rows, pr)
            er[sname] = dict(semantic=s, exact=round(sum(1 for p in pr if p["exact"]) / len(pr), 4),
                             syntax=round(sum(1 for p in pr if p["syntax"]) / len(pr), 4),
                             tok_mean=round(float(np.mean([p["n_tokens"] for p in pr])), 3) if False else round(sum(p["n_tokens"] for p in pr) / len(pr), 3),
                             by_cat=bc, raw_bool=[1 if p["semantic"] else 0 for p in pr])
        exam_res[hname] = er
    # McNemar between base and evolved harness on Exam
    def mcnemar_p(b, c):
        n = b + c
        if n == 0:
            return 1.0
        k = min(b, c)
        from math import comb
        ck = comb(n, k)
        return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    mcn = {}
    for sname in suite:
        ra = exam_res["base_harness"][sname]["raw_bool"]
        rb = exam_res["evolved_harness"][sname]["raw_bool"]
        b = sum(1 for x, y in zip(ra, rb) if y == 1 and x == 0)
        c = sum(1 for x, y in zip(ra, rb) if x == 1 and y == 0)
        mcn[sname] = dict(b_win=b, c_lose=c, p=mcnemar_p(b, c))

    out = dict(
        experiment="Harness-level RSI with frozen weights (4bit Llama-3.1-8B + clean SFT0 adapter): SearchEvo single-ledger edits + three-state gate + DynaHarness regression gate",
        backbone=args.base, adapter=args.adapter, quantization="nf4 4bit bnb compute bf16",
        val_pools=dict(search="160 prompts (96 core + 64 new-skill teaching tpl, seed 20271001)", check="160 prompts (seed 20271002) disjoint from Search",
                      note="Macro score = unweighted mean of 8 per-category semantic accuracies (6 core + 2 new skills). Exam never used during search/admission."),
        h_init=(0, 0, 0.0, 1), h_evolved=h_ev,
        history=hist, exam_eval=exam_res, mcnemar_exam_evolved_vs_base=mcn,
        total_wall_s=round(time.time() - t0, 1),
    )
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"HARNESS_RSI_DONE h_ev={h_ev} exam_base={[exam_res['base_harness'][s]['semantic'] for s in suite]} exam_evo={[exam_res['evolved_harness'][s]['semantic'] for s in suite]} mcn={mcn}", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
