# -*- coding: utf-8 -*-
"""Exact weight-space Model Soup (LoRA delta linear combination via exact rank concatenation)
vs layered rule-contract composition. Runs on 148 GPU3 (CUDA_VISIBLE_DEVICES=3)."""
import os, sys, json, time, gc, re, shutil
from math import comb

sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import save_file

import atomic_dsl as A
import rsi_common as R
import p5_tokens as PT

BASE = "/home/tangzh/specdec/models/Llama-3.1-8B-Instruct"
ROOT = "/mnt/data/tzh_rsi_148"
OUT_JSON = os.path.join(ROOT, "adapter_soup_results.json")
EXAMS = ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def mc(a, b):
    w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = w + l
    if n == 0:
        return dict(w=w, l=l, p=1.0)
    k = min(w, l); ck = comb(n, k)
    pv = min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= ck) / float(2 ** n))
    return dict(w=w, l=l, p=pv)


def load_tensors_from(ck_dir):
    tensors = {}
    with safe_open(os.path.join(ck_dir, "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k).float()
    cfg = json.load(open(os.path.join(ck_dir, "adapter_config.json"), encoding="utf-8"))
    return tensors, cfg


def build_exact_soup(components, out_dir):
    """components: list of (ck_dir, weight w_i for delta contribution). Creates rank-R adapter with alpha=R so scaling=1."""
    parts = [(t, c, float(w)) for (d, w) in components for (t, c) in [load_tensors_from(d)]]
    cfg0 = dict(parts[0][1])
    keys_a = sorted(k for k in parts[0][0] if k.endswith(".lora_A.weight"))
    merged = {}
    tot_r = sum(int(c["r"]) for _, c, _ in parts)
    for ka in keys_a:
        kb = ka.replace("lora_A.weight", "lora_B.weight")
        A_list = []; B_list = []
        for t, c, w in parts:
            assert ka in t and kb in t, f"missing key {ka} in soup component"
            sc = float(c.get("lora_alpha", 32)) / float(c["r"])
            Ai = t[ka]; Bi = t[kb]
            assert Ai.shape[0] == int(c["r"])
            A_list.append(Ai)
            B_list.append(float(w) * sc * Bi)
        Ac = torch.cat(A_list, dim=0)
        Bc = torch.cat(B_list, dim=1)
        merged[ka] = Ac.contiguous()
        merged[kb] = Bc.contiguous()
    cfg0["r"] = int(tot_r)
    cfg0["lora_alpha"] = int(tot_r)  # scaling = lora_alpha/r = 1.0 exactly
    cfg0["base_model_name_or_path"] = BASE
    os.makedirs(out_dir, exist_ok=True)
    json.dump(cfg0, open(os.path.join(out_dir, "adapter_config.json"), "w"), indent=2)
    save_file(merged, os.path.join(out_dir, "adapter_model.safetensors"))
    return tot_r


def main():
    t0_all = time.time()
    free_mb = int(torch.cuda.mem_get_info()[0] // (1024 * 1024))
    log("free MiB:", free_mb)
    assert free_mb >= 12000, f"too little free GPU memory: {free_mb}"

    suite = json.load(open(f"{ROOT}/fixed_exam_suite.json", encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)

    src = open(f"{ROOT}/run_harness_rsi_4bit.py", encoding="utf-8").read()
    i0 = src.index("def apply_rule_contract("); i1 = src.index("def plan_to_tids(")
    ns = {"re": re}; exec(src[i0:i1], ns)
    fn_rule = ns["apply_rule_contract_full"]

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    out = dict(experiment="Exact delta-weight LoRA model soup vs layered rule contract (zero gradient training, clean 4bit reload evaluation)", soups={}, reference_sft0=None)
    jobs = [
        ("SFT0-CorrSFT 50/50", [(f"{ROOT}/ckpt_sft0", 0.5), (f"{ROOT}/ckpt_r1_sft", 0.5)]),
        ("SFT0-CorrSFT 70/30", [(f"{ROOT}/ckpt_sft0", 0.7), (f"{ROOT}/ckpt_r1_sft", 0.3)]),
        ("MP-CorrSFT 50/50", [(f"{ROOT}/ckpt_mp_sft", 0.5), (f"{ROOT}/ckpt_r1_sft", 0.5)]),
        ("SFT0-MP-CorrSFT 40/30/30", [(f"{ROOT}/ckpt_sft0", 0.4), (f"{ROOT}/ckpt_mp_sft", 0.3), (f"{ROOT}/ckpt_r1_sft", 0.3)]),
        ("MP-AnchorCPD 50/50", [(f"{ROOT}/ckpt_mp_sft", 0.5), (f"{ROOT}/ckpt_r2_anchor_cpd", 0.5)]),
        ("SFT0-R3Mix 50/50", [(f"{ROOT}/ckpt_sft0", 0.5), (f"{ROOT}/ckpt_r3_corr_sft_mix", 0.5)]),
    ]

    def eval_ck_clean(ck_dir, tag_prefix):
        b = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        m = PeftModel.from_pretrained(b, ck_dir)
        m.eval(); m.config.use_cache = True
        ev = R.eval_model_on_suite(m, tok, suite, maps, tag_prefix=tag_prefix)
        del m, b; gc.collect(); torch.cuda.empty_cache()
        return ev

    # Reference SFT0 clean reload for paired tests
    log("evaluating reference ckpt_sft0 clean reload")
    ref_ev = eval_ck_clean(f"{ROOT}/ckpt_sft0", "soup_ref_sft0")
    out["reference_sft0"] = ref_ev

    for name, comps in jobs:
        t1 = time.time()
        tag_safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
        ck_tmp = f"/dev/shm/tzh_soup_{tag_safe}"
        if os.path.exists(ck_tmp):
            shutil.rmtree(ck_tmp)
        rk = build_exact_soup(comps, ck_tmp)
        log(f"built exact soup {name} rank={rk}, evaluating clean reload")
        ev = eval_ck_clean(ck_tmp, f"soup_{tag_safe}")
        # posthoc rule contract on saved predictions
        r_rule = {}
        for s in EXAMS:
            ok = 0; n = len(ev[s]["preds"]); rw = []
            for p in ev[s]["preds"]:
                pd = p.get("pred") or ""
                rok = False
                if pd:
                    cd = fn_rule(pd, p["user"])
                    try:
                        rok = bool(PT.eval_symbols(PT.encode_dsl(cd), p["gt"], tol=0.5)["semantic_ok"])
                    except Exception:
                        rok = False
                ok += int(rok); rw.append(1 if rok else 0)
            r_rule[s] = dict(semantic=round(ok / n, 4), raw_with=rw, mc_vs_pure=mc(rw, ev[s]["raw_bool"]))
        mc_vs_ref = {s: mc(ev[s]["raw_bool"], ref_ev[s]["raw_bool"]) for s in EXAMS}
        out["soups"][name] = dict(components=[[os.path.basename(c[0]), c[1]] for c in comps], rank=rk, eval=ev, with_rule=r_rule, mc_vs_sft0=mc_vs_ref, wall_s=round(time.time() - t1, 1))
        json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"[SOUP RESULT] {name}: pure A/B/C={ev['ExamA_CompNew']['semantic']:.4f}/{ev['ExamB_NewTpl']['semantic']:.4f}/{ev['ExamC_NewSkillTpl']['semantic']:.4f} | rule={r_rule['ExamA_CompNew']['semantic']:.4f}/{r_rule['ExamB_NewTpl']['semantic']:.4f}/{r_rule['ExamC_NewSkillTpl']['semantic']:.4f}")
        shutil.rmtree(ck_tmp, ignore_errors=True)

    gc.collect(); torch.cuda.empty_cache()

    # Pareto analysis over all candidate points (pure and +rule) plus known single-weight references
    known = {
        "单权重SFT0+契约(4bit)": (0.9967, 0.8467, 0.0),
        "单权重MP+契约": (0.89, 0.8933, 0.39),
        "单权重CorrSFT+契约(4bit)": (0.8333, 0.7067, 0.81),
        "单权重R3Mix+契约(4bit)": (0.9933, 0.8567, 0.36),
        "MP纯权重": (0.59, 0.6033, 0.355),
    }
    for fn_c, kmap in (("cross_wxh_results.json", "SFT0"),):
        pass
    all_pts = {}
    for k, v in known.items():
        all_pts[k] = list(v)
    for name, sd in out["soups"].items():
        ev = sd["eval"]
        all_pts[f"Soup[{name}]·纯"] = [ev[s]["semantic"] for s in EXAMS]
        all_pts[f"Soup[{name}]·+契约"] = [sd["with_rule"][s]["semantic"] for s in EXAMS]

    def dominates(a, b):
        return all(x >= y - 1e-9 for x, y in zip(a, b)) and any(x > y + 1e-9 for x, y in zip(a, b))

    non_dom = [k for k, v in all_pts.items() if not any(dominates(v2, v) for k2, v2 in all_pts.items() if k2 != k)]
    soup_pts = [k for k in all_pts if k.startswith("Soup[")]
    soup_dominated_by_single = {}
    for sk in soup_pts:
        doms = [k for k in known if dominates(all_pts[k], all_pts[sk])]
        soup_dominated_by_single[sk] = doms
    out["pareto"] = dict(all_points=all_pts, non_dominated_keys=non_dom, soup_dominated_by_known_single=soup_dominated_by_single)
    out["total_wall_s"] = round(time.time() - t0_all, 1)
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("SOUP_DONE non_dominated=", non_dom)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc()
        sys.exit(1)
