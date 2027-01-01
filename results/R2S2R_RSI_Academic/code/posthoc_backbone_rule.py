import json, re, sys, os
from math import comb

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import p5_tokens as T

src = open(r"C:\Users\tzh03\piper_hier_bridge\run_harness_rsi_4bit.py", encoding="utf-8").read()
i0 = src.index("def apply_rule_contract(")
i1 = src.index("def plan_to_tids(")
ns = {"re": re}
exec(src[i0:i1], ns)
fn = ns["apply_rule_contract_full"]

R = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"

def _wl(a, b):
    w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    ck = comb(n, k)
    pv = min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    return w, l, pv

def eval_preds(ev):
    items = ev["preds"]
    raw_with = []
    raw_syn_with = []
    bc = {}
    ok_with = 0
    ok_alone_saved = 0
    ok_alone_re = 0
    for p in items:
        pd = p.get("pred") or ""
        gt = p["gt"]
        try:
            ok_alone_re += int(bool(T.eval_symbols(T.encode_dsl(pd), gt, tol=0.5)["semantic_ok"]))
        except Exception:
            pass
        ok_alone_saved += int(bool(p.get("semantic")))
        r_ok = False; s_ok = False
        if pd:
            cd = fn(pd, p["user"])
            try:
                enc = T.encode_dsl(cd)
                es = T.eval_symbols(enc, gt, tol=0.5)
                r_ok = bool(es["semantic_ok"])
                s_ok = True
            except Exception:
                r_ok = False; s_ok = False
        ok_with += int(r_ok)
        raw_with.append(1 if r_ok else 0)
        raw_syn_with.append(1 if s_ok else 0)
        c = bc.setdefault(p["category"], [0, 0, 0])
        c[0] += int(r_ok); c[1] += 1
        c[2] += int(s_ok)
    n = len(items)
    alone_b = [1 if p.get("semantic") else 0 for p in items]
    w, l, pv = _wl(raw_with, alone_b)
    return dict(
        n=n, alone=round(ok_alone_saved / n, 4), alone_recomputed=round(ok_alone_re / n, 4),
        with_rule=round(ok_with / n, 4), syntax_with_rule=round(sum(raw_syn_with) / n, 4),
        by_cat={k: round(x[0] / x[1], 4) for k, x in bc.items()},
        raw_alone=alone_b, raw_with=raw_with,
        mc_vs_alone=dict(w=w, l=l, p=pv),
    )

models = [
    ("Llama-3.1-8B", "rsi_sft0_results.json", "rsi_round1_results.json"),
    ("Qwen3.5-4B", "qwen35_4b_sft0_results.json", "qwen35_4b_round1_results.json"),
    ("Qwen3.5-9B", "qwen35_9b_sft0_results.json", "qwen35_9b_round1_results.json"),
    ("Gemma-4-E4B", "gemma4_e4b_sft0_results.json", "gemma4_e4b_round1_results.json"),
    ("Gemma-4-12B", "gemma4_12b_sft0_results.json", "gemma4_12b_round1_results.json"),
]

out = {"note": "Same Llama-evolved rule contract (h=(0,1,0,1) evolved on frozen Llama SFT0) applied post-hoc to saved predictions of other backbones, zero re-evolution and zero extra GPU inference", "models": {}}
for cn, fs0, fr1 in models:
    p0 = os.path.join(R, fs0); p1 = os.path.join(R, fr1)
    mres = {}
    if os.path.exists(p0):
        j = json.load(open(p0, encoding="utf-8"))
        ev = j.get("results") or j.get("eval")
        if ev:
            mres["SFT0"] = {s: eval_preds(ev[s]) for s in ev if isinstance(ev[s], dict) and "preds" in ev[s]}
    if os.path.exists(p1):
        j = json.load(open(p1, encoding="utf-8"))
        for an, ad in j.get("arms", {}).items():
            ev = ad.get("eval", {})
            if ev:
                mres[an] = {s: eval_preds(ev[s]) for s in ev if isinstance(ev[s], dict) and "preds" in ev[s]}
    if mres:
        out["models"][cn] = mres
        print("==", cn)
        for st, exs in mres.items():
            if all(k in exs for k in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")):
                a = exs["ExamA_CompNew"]; b = exs["ExamB_NewTpl"]; c = exs["ExamC_NewSkillTpl"]
                print(f"  {st:14s} alone={a['alone']:.4f}/{b['alone']:.4f}/{c['alone']:.4f} -> rule={a['with_rule']:.4f}/{b['with_rule']:.4f}/{c['with_rule']:.4f} (recomp diff {abs(a['alone']-a['alone_recomputed']):.4f})")

print("base written")

# Cross-model paired comparisons against Llama MP+rule (best Llama Exam-B Pareto point)
mp_p = os.path.join(R, "mp_plus_rule_eval.json")
if os.path.exists(mp_p) and "Qwen3.5-9B" in out["models"]:
    mp = json.load(open(mp_p, encoding="utf-8"))["with_rule"]
    out["cross_model_vs_mp_rule"] = {}
    for qtag in ("SFT0", "CorrSFT"):
        qex = out["models"]["Qwen3.5-9B"].get(qtag)
        if not qex:
            continue
        out["cross_model_vs_mp_rule"][f"Qwen9B_{qtag}_plus_rule_vs_Llama_MP_plus_rule"] = {
            s: dict(ours=round(qex[s]["with_rule"], 4), mp=mp[s]["semantic"],
                    w=_wl(qex[s]["raw_with"], mp[s]["raw_bool"])[0], l=_wl(qex[s]["raw_with"], mp[s]["raw_bool"])[1],
                    p=_wl(qex[s]["raw_with"], mp[s]["raw_bool"])[2])
            for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")
        }
tot_w = tot_l = 0; n_cells = 0; n_up = 0; n_flat = 0; n_down = 0
for mk, mres in out["models"].items():
    for st, exs in mres.items():
        for s, d in exs.items():
            if d["alone"] < 0.05:
                continue
            n_cells += 1
            tot_w += d["mc_vs_alone"]["w"]; tot_l += d["mc_vs_alone"]["l"]
            if d["with_rule"] > d["alone"]:
                n_up += 1
            elif d["with_rule"] == d["alone"]:
                n_flat += 1
            else:
                n_down += 1
out["non_degenerate_summary"] = dict(criterion="pure-model semantic >= 0.05", n_cells=n_cells, n_strict_up=n_up, n_tie=n_flat, n_down=n_down, total_w=tot_w, total_l=tot_l)
json.dump(out, open(os.path.join(R, "backbone_rule_transfer.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("updated summary:", out["non_degenerate_summary"])

print("saved backbone_rule_transfer.json")
