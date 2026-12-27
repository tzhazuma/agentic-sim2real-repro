# -*- coding: utf-8 -*-
"""Compute consolidated statistical summaries across all round experiments (run after JSONs exist)."""
import os, json, math
import numpy as np
from scipy import stats

BR = r"C:\Users\tzh03\piper_hier_bridge"
RES = r"C:\Users\tzh03\Downloads\复现结果"


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n, 0.5).pvalue)


def paired_mcnemar_from_lists(a, b):
    # a, b: equal-length bool lists; discordant b= a True & b False (a wins), c= a False & b True (b wins)
    bcnt = sum(1 for x, y in zip(a, b) if x and not y)
    ccnt = sum(1 for x, y in zip(a, b) if not x and y)
    return {"b_first_only": bcnt, "c_second_only": ccnt, "p": round(mcnemar_exact(bcnt, ccnt), 6)}


def compute_all():
    out = {}
    # 1) Strict vision baseline bc_init full sets vs GT pi0 (E1 init_eval)
    full_bc_p = os.path.join(BR, "bc_strict_vision_clean_e1sets.json")
    if os.path.exists(full_bc_p):
        bc = json.load(open(full_bc_p))["results"]
        out["bc_init_strict_vision_full"] = {
            s: bc[f"{s}|vision_clean"]["success_rate"] for s in ("E_mid", "E_hard", "E_ood")
        }
        out["bc_init_strict_vision_counts"] = {
            s: [bc[f"{s}|vision_clean"]["n_ok"], bc[f"{s}|vision_clean"]["n"]] for s in ("E_mid", "E_hard", "E_ood")
        }

    # 2) Vision matrix across evolved seeds + obs noise FT variants
    mat_p = os.path.join(BR, "vision_all_ckpts_matrix.json")
    if os.path.exists(mat_p):
        m = json.load(open(mat_p))["results_by_ckpt"]
        bc_r = m.get("bc_init", {})
        evo_agg = {}
        for grp in ("E", "U"):
            rates = {"E_hard|vision_clean": [], "E_ood|vision_clean": []}
            seeds_used = []
            for s in range(5):
                lbl = f"seed{s}_{grp}_r3"
                if lbl in m and "E_hard|vision_clean" in m[lbl]:
                    seeds_used.append(s)
                    for k in rates:
                        rates[k].append(m[lbl][k]["success_rate"])
            evo_agg[grp] = {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4), "per_seed": v}
                            for k, v in rates.items() if v}
            evo_agg[grp]["seeds"] = seeds_used
        out["vision_matrix_evo_group_stats"] = evo_agg
        # paired E vs U per-seed (only seeds where both exist)
        both_seeds = sorted(set(evo_agg["E"].get("seeds", [])) & set(evo_agg["U"].get("seeds", [])))
        for k in ("E_hard|vision_clean", "E_ood|vision_clean"):
            ev = [m[f"seed{s}_E_r3"][k]["success_rate"] for s in both_seeds]
            uv = [m[f"seed{s}_U_r3"][k]["success_rate"] for s in both_seeds]
            if len(both_seeds) >= 2:
                t_res = stats.ttest_rel(ev, uv)
                out.setdefault("vision_matrix_paired_E_vs_U", {})[k] = {
                    "n_seeds": len(both_seeds), "mean_diff": round(float(np.mean(np.array(ev) - np.array(uv))), 4),
                    "t_stat": round(float(t_res.statistic), 3), "p_t": round(float(t_res.pvalue), 5),
                }
        # obs-noise FT variants vs bc_init on exact subsets
        obs_cmp = {}
        for lbl in sorted(k for k in m if "noiseFT" in k):
            if lbl not in m or "E_hard|vision_clean" not in m[lbl]:
                continue
            d = {}
            for sname in ("E_mid", "E_hard", "E_ood"):
                k = f"{sname}|vision_clean"
                if k not in m[lbl] or k not in bc_r:
                    continue
                vb = m[lbl][k]; cb = bc_r[k]
                nn = min(vb["n"], cb["n"])
                # bc_init sliced to n
                b_tr = cb["trials"][:nn]
                v_tr = vb["trials"][:nn]
                d[sname] = {
                    "variant_sr": vb["success_rate"], "bc_init_sr": round(sum(b_tr) / nn, 4), "n": nn,
                    "paired_mcnemar": paired_mcnemar_from_lists(v_tr, b_tr),
                }
            obs_cmp[lbl] = d
        out["obs_noise_ft_vs_bc_init"] = obs_cmp

    # 3) E1 GT-obs self-evolution results (E1 subagent output or remote summary pulled)
    for p in [
        os.path.join(RES, "P2_自进化_DAgger低方差", "dagger_evolution_results.json"),
        os.path.join(RES, "P2_自进化_DAgger低方差", "dagger_evo_results.json"),
    ]:
        if os.path.exists(p):
            try:
                d = json.load(open(p, encoding="utf-8"))
                out["e1_result_file"] = p
                out["e1_top_keys"] = list(d.keys()) if isinstance(d, dict) else type(d).__name__
            except Exception as e:
                out["e1_read_err"] = str(e)
            break

    # 4) Hybrid stack comparisons
    hb_p = os.path.join(BR, "hybrid_eval_bc_init.json")
    if os.path.exists(hb_p):
        hb = json.load(open(hb_p))
        out["hybrid_bc_init_summary"] = hb["summary"]
    # planner metrics on 60
    lb_p = os.path.join(BR, "lora_base_outputs.json")
    qw_p = os.path.join(BR, "qwen3vl_outputs_v2.json")
    if os.path.exists(lb_p) and os.path.exists(qw_p):
        lb = json.load(open(lb_p))
        qw = json.load(open(qw_p))
        out["planners_60"] = {}
        for tag, src in (("lora_llama8b", lb["lora"]["results"]), ("base_llama8b", lb["base"]["results"]), ("qwen3vl_4b_zero", qw["results"])):
            out["planners_60"][tag] = {
                "n": len(src),
                "syntax": round(sum(x["syntax_ok"] for x in src) / len(src), 4),
                "semantic": round(sum(x["semantic_ok"] for x in src) / len(src), 4),
                "exact": round(sum(x["exact_ok"] for x in src) / len(src), 4),
            }
        out["planners_60"]["lora_llama8b"]["gen_s_per_item_batch8"] = lb["lora"]["summary"]["mean_gen_s_per_item"]
        out["planners_60"]["base_llama8b"]["gen_s_per_item_batch8"] = lb["base"]["summary"]["mean_gen_s_per_item"]
        out["planners_60"]["qwen3vl_4b_zero"]["mean_http_latency_s"] = qw.get("mean_lat")

    # 5) E3 summary compact
    e3_p = os.path.join(RES, "免实验室相对视觉伺服_E3", "e3_relative_servo_results.json")
    if os.path.exists(e3_p):
        e3 = json.load(open(e3_p, encoding="utf-8"))
        out["e3_summary"] = {
            "A_offsets_m": e3["experiment_A"]["levels_m"],
            "A_G1_sr": [e3["experiment_A"]["G1"][k]["success_rate"] for k in sorted(e3["experiment_A"]["G1"].keys())],
            "A_G2_sr": [e3["experiment_A"]["G2"][k]["success_rate"] for k in sorted(e3["experiment_A"]["G2"].keys())],
            "A_G1_keys": sorted(e3["experiment_A"]["G1"].keys()),
            "A_G2_total": f"{sum(e3['experiment_A']['G2'][k]['n_success'] for k in e3['experiment_A']['G2'])}/{sum(e3['experiment_A']['G2'][k]['n'] for k in e3['experiment_A']['G2'])}",
            "B_G2_total": f"{sum(e3['experiment_B']['G2'][k]['n_success'] for k in e3['experiment_B']['G2'])}/{sum(e3['experiment_B']['G2'][k]['n'] for k in e3['experiment_B']['G2'])}",
            "critical_points": e3["critical_points"],
        }

    outp = os.path.join(BR, "consolidated_stats.json")
    json.dump(out, open(outp, "w"), indent=2, ensure_ascii=False)
    print("saved", outp)
    print(json.dumps(out.get("vision_matrix_evo_group_stats"), ensure_ascii=False, indent=1))
    print(json.dumps(out.get("vision_matrix_paired_E_vs_U"), ensure_ascii=False, indent=1))
    for k, v in out.get("obs_noise_ft_vs_bc_init", {}).items():
        print(k, {s: (round(v[s]["variant_sr"], 3), round(v[s]["bc_init_sr"], 3), v[s]["paired_mcnemar"]["p"]) for s in d})
    return out


if __name__ == "__main__":
    compute_all()
