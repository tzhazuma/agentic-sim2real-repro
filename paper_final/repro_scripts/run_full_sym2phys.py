import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, r"D:\paper_v2_build")
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import run_symbolic_to_phys as S
import p5_tokens as T

def sem(d, g):
    try:
        return int(T.eval_symbols(T.encode_dsl(d), g, tol=0.5)["semantic_ok"])
    except Exception:
        return 0

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "strat"
    S.build_eval_xml()
    src = Path(r"C:\Users\tzh03\piper_hier_bridge\paper_reviews\run_offline_rule_ablation.py").read_text(encoding="utf-8")
    ns = {}
    exec(src[:src.index('out = {"models"')], ns)
    apply_variant = ns["apply_variant"]
    R = ns["R"]

    MODELS = [
        ("Llama-3.1-8B", "rsi_sft0_results.json"),
        ("Qwen3.5-4B", "qwen35_4b_sft0_results.json"),
        ("Qwen3.5-9B", "qwen35_9b_sft0_results.json"),
        ("Gemma-4-E4B", "gemma4_e4b_sft0_results.json"),
        ("Gemma-4-12B", "gemma4_12b_sft0_results.json"),
    ]
    # GT oracle once on all 300 (independent of model predictions; for a model's subset use its own idx)
    all_out = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        # compute GT baseline for needed idxs once
        m0 = MODELS[0][0]
        j0 = json.loads((R / MODELS[0][1]).read_text(encoding="utf-8"))
        all_items0 = j0["results"]["ExamA_CompNew"]["preds"]
        idxs = list(range(len(all_items0))) if mode == "full" else [int(i * len(all_items0) / 120) for i in range(120)]
        gt_tasks = [(i, all_items0[i].get("user") or "", all_items0[i]["gt"], all_items0[i]["gt"], all_items0[i]["gt"]) for i in idxs]
        gt_res = list(ex.map(S.eval_task, gt_tasks))
        gt_by_idx = {r["idx"]: r["gt"] for r in gt_res}
        gt_sr = sum(gt_by_idx.values()) / len(gt_by_idx)
        print(f"GT oracle physical SR on {len(idxs)} prompts = {gt_sr*100:.2f}% (wall {time.time()-t0:.1f}s)", flush=True)

        if mode == "strat":
            mname, fn = MODELS[0]
            items = json.loads((R / fn).read_text(encoding="utf-8"))["results"]["ExamA_CompNew"]["preds"]
            tasks = []
            for i in idxs:
                it = items[i]
                pred = it.get("pred") or ""
                full = apply_variant(pred, it.get("user") or "", holder=True, spatial=True, clamp=True)
                tasks.append((i, it.get("user") or "", it["gt"], pred, full))
            res = list(ex.map(S.eval_task, tasks))
            so = sum(sem(t[3], t[2]) for t in tasks) / len(tasks)
            sf = sum(sem(t[4], t[2]) for t in tasks) / len(tasks)
            off_sr = sum(r["off"] for r in res) / len(res)
            full_sr = sum(r["full"] for r in res) / len(res)
            print(f"{mname} subset n={len(tasks)}: sem off={so*100:.1f}% full={sf*100:.1f}%; PHYS off={off_sr*100:.1f}% full={full_sr*100:.1f}%; GT={gt_sr*100:.1f}%", flush=True)
            Path(r"D:\sym2phys_eval\strat120_v2.json").write_text(json.dumps({"gt_sr": gt_sr, "sem_off": so, "sem_full": sf, "phys_off": off_sr, "phys_full": full_sr, "rows": res}, indent=2), encoding="utf-8")
        else:
            # Full run: evaluate off and full for all 5 backbones on all 300 prompts
            summary = {"gt_phys_sr": gt_sr, "gt_n": len(idxs), "models": {}}
            gt_rows_for_err = {r["idx"]: r["gt"] for r in gt_res}
            for mname, fn in MODELS:
                items = json.loads((R / fn).read_text(encoding="utf-8"))["results"]["ExamA_CompNew"]["preds"]
                tasks = []
                for i in range(len(items)):
                    it = items[i]
                    pred = it.get("pred") or ""
                    full = apply_variant(pred, it.get("user") or "", holder=True, spatial=True, clamp=True)
                    tasks.append((i, it.get("user") or "", it["gt"], pred, full))
                tm = time.time()
                res = list(ex.map(S.eval_task, tasks))
                so = sum(sem(t[3], t[2]) for t in tasks) / len(tasks)
                sf = sum(sem(t[4], t[2]) for t in tasks) / len(tasks)
                off_sr = sum(r["off"] for r in res) / len(res)
                full_sr = sum(r["full"] for r in res) / len(res)
                # error subtype breakdown physical off vs full
                b, c = 0, 0
                for a_r, b_r in zip(res, res):
                    if a_r["full"] == 1 and a_r["off"] == 0: b += 1
                    if a_r["full"] == 0 and a_r["off"] == 1: c += 1
                # exact McNemar
                import math
                nn = b + c
                pval = 1.0 if nn == 0 else min(1.0, 2.0 * sum(math.comb(nn, k) for k in range(min(b, c) + 1)) / (2 ** nn))
                Path(rf"D:\sym2phys_eval\items_{mname.replace(".", "_")}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                summary["models"][mname] = {"n": len(res), "sem_off": round(so*100, 2), "sem_full": round(sf*100, 2), "phys_off": round(off_sr*100, 2), "phys_full": round(full_sr*100, 2), "phys_b_win": b, "phys_c_lose": c, "mcnemar_p": pval, "wall_s": round(time.time()-tm, 1)}
                print(mname, summary["models"][mname], flush=True)
            Path(r"D:\paper_v2_build\..\..\\sym2phys_eval\full_sym2phys_results.json".replace("..\\..\\", "")) if False else None
            Path(r"D:\sym2phys_eval\full_sym2phys_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            import shutil
            shutil.copy2(r"D:\sym2phys_eval\full_sym2phys_results.json", r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package\evidence\symbolic_to_phys_results.json")
            print("saved full results")
