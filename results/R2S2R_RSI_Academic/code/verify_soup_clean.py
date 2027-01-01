# -*- coding: utf-8 -*-
"""Independent fresh-base reload verification for Model Soup results.
Rebuilds 3 representative soups deterministically and evaluates each on a BRAND-NEW 4bit base model,
comparing raw_bool arrays element-by-element against adapter_soup_results.json."""
import os, sys, json, gc
sys.path.insert(0, "/mnt/data/tzh_rsi_148")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

import rsi_common as R
from run_adapter_soup import build_exact_soup, ROOT, BASE, EXAMS

CHECKS = [
    ("SFT0-CorrSFT 50/50", [(f"{ROOT}/ckpt_sft0", 0.5), (f"{ROOT}/ckpt_r1_sft", 0.5)]),
    ("MP-CorrSFT 50/50", [(f"{ROOT}/ckpt_mp_sft", 0.5), (f"{ROOT}/ckpt_r1_sft", 0.5)]),
    ("SFT0-R3Mix 50/50", [(f"{ROOT}/ckpt_sft0", 0.5), (f"{ROOT}/ckpt_r3_corr_sft_mix", 0.5)]),
]

def main():
    out_p = os.path.join(ROOT, "adapter_soup_results.json")
    j = json.load(open(out_p, encoding="utf-8"))
    assert len(j.get("soups", {})) >= 6, "main soup run not finished yet"
    suite = json.load(open(f"{ROOT}/fixed_exam_suite.json", encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    maps = R.build_llama_maps(tok)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    ver = {}
    for name, comps in CHECKS:
        tmp = f"/dev/shm/verify_soup_{abs(hash(name)) % 100000}"
        build_exact_soup(comps, tmp)
        # fresh base per model
        b = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="cuda", local_files_only=True)
        m = PeftModel.from_pretrained(b, tmp)
        m.eval(); m.config.use_cache = True
        ev = R.eval_model_on_suite(m, tok, suite, maps, tag_prefix="soup_verify_fresh")
        orig = j["soups"][name]["eval"]
        rec = {}
        for s in EXAMS:
            matches = sum(1 for a, b2 in zip(ev[s]["raw_bool"], orig[s]["raw_bool"]) if int(a) == int(b2))
            rec[s] = dict(match=matches, n=len(orig[s]["raw_bool"]), semantic_fresh=ev[s]["semantic"], semantic_orig=orig[s]["semantic"])
        ver[name] = rec
        print("VERIFY", name, rec, flush=True)
        del m, b; gc.collect(); torch.cuda.empty_cache()
        import shutil; shutil.rmtree(tmp, ignore_errors=True)
    j["clean_fresh_base_verification"] = ver
    json.dump(j, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SOUP_VERIFY_DONE", flush=True)

if __name__ == "__main__":
    main()
