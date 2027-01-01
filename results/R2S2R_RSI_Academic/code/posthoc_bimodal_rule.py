# -*- coding: utf-8 -*-
"""Post-hoc rule contract on saved bimodal_contrast predictions + figure for BiMP vs PosMP vs MP."""
import json, re, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import p5_tokens as T

R = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
src = open(r"C:\Users\tzh03\piper_hier_bridge\run_harness_rsi_4bit.py", encoding="utf-8").read()
i0 = src.index("def apply_rule_contract("); i1 = src.index("def plan_to_tids(")
ns = {"re": re}; exec(src[i0:i1], ns)
fn_rule = ns["apply_rule_contract_full"]

p = os.path.join(R, "bimodal_contrast_results.json")
j = json.load(open(p, encoding="utf-8"))
A = j["arms"]
for k, ad in A.items():
    rw_out = {}
    for s, ev in ad["eval_exam"].items():
        ok = 0; n = len(ev["preds"]); raw = []
        for pr in ev["preds"]:
            pd = pr.get("pred") or ""
            rok = False
            if pd:
                cd = fn_rule(pd, pr["user"])
                try:
                    rok = bool(T.eval_symbols(T.encode_dsl(cd), pr["gt"], tol=0.5)["semantic_ok"])
                except Exception:
                    rok = False
            ok += int(rok); raw.append(1 if rok else 0)
        rw_out[s] = dict(semantic=round(ok / max(1, n), 4), raw_bool=raw)
    ad["with_rule"] = rw_out

# MP reference
mp_res = json.load(open(os.path.join(R, "minimal_pair_sft_results.json"), encoding="utf-8"))
mp_rule = json.load(open(os.path.join(R, "mp_plus_rule_eval.json"), encoding="utf-8"))["with_rule"]
ds = json.load(open(os.path.join(R, "direction_sensitivity_results.json"), encoding="utf-8"))["arms"]

j["references_mp"] = dict(
    exam_alone={s: mp_res["eval"][s]["semantic"] for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")},
    exam_rule={s: mp_rule[s]["semantic"] for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")},
    cf=ds["MP_MinPair"]["summary"],
    sft0_cf=ds["SFT0"]["summary"],
)
json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4), dpi=180)
cols = ["#94A3B8", "#10B981", "#2563EB"]
# Left: causal sensitivities comparison (SFT0, MP ref, PosMP, BiMP)
labels_l = ["SFT0 参照", "MP 方向最小对", "PosMP 位置最小对", "BiMP 双通路对比"]
d_sens = [j["references_mp"]["sft0_cf"]["handoff_direction_flip_sensitivity"]*100,
          j["references_mp"]["cf"]["handoff_direction_flip_sensitivity"]*100,
          A["PosMP_PositionContrast"]["eval_cf_summary"]["handoff_direction_flip_sensitivity"]*100,
          A["BiMP_DirPlusPos"]["eval_cf_summary"]["handoff_direction_flip_sensitivity"]*100]
p_sens = [j["references_mp"]["sft0_cf"]["objpos_arm_flip_sensitivity"]*100,
          j["references_mp"]["cf"]["objpos_arm_flip_sensitivity"]*100,
          A["PosMP_PositionContrast"]["eval_cf_summary"]["objpos_arm_flip_sensitivity"]*100,
          A["BiMP_DirPlusPos"]["eval_cf_summary"]["objpos_arm_flip_sensitivity"]*100]
x = np.arange(4); w = 0.36
b1 = axes[0].bar(x - w/2, d_sens, width=w, color="#2563EB", label="方向词翻转敏感度")
b2 = axes[0].bar(x + w/2, p_sens, width=w, color="#10B981", label="位置→取臂翻转敏感度")
for bars in (b1, b2):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=9, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(labels_l, fontsize=9.5)
axes[0].set_ylim(0, 118); axes[0].grid(axis="y", alpha=0.25)
axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_ylabel("因果敏感度 (%)")
axes[0].set_title("反事实因果敏感度：双通路干预效果", fontsize=12, fontweight="bold")

# Right: Exam A/B/C pure model comparison (SFT0 ref? Use MP ref, PosMP, BiMP)
labels_r = ["MP 方向最小对\n(纯模型)", "PosMP 位置最小对\n(纯模型)", "BiMP 双通路对比\n(纯模型)"]
exs = [("ExamA_CompNew", "Exam A"), ("ExamB_NewTpl", "Exam B"), ("ExamC_NewSkillTpl", "Exam C")]
xr = np.arange(3); wr = 0.24
for mi, (lbl, vals) in enumerate([
    ("Exam A", [j["references_mp"]["exam_alone"]["ExamA_CompNew"]*100, A["PosMP_PositionContrast"]["eval_exam"]["ExamA_CompNew"]["semantic"]*100, A["BiMP_DirPlusPos"]["eval_exam"]["ExamA_CompNew"]["semantic"]*100]),
    ("Exam B", [j["references_mp"]["exam_alone"]["ExamB_NewTpl"]*100, A["PosMP_PositionContrast"]["eval_exam"]["ExamB_NewTpl"]["semantic"]*100, A["BiMP_DirPlusPos"]["eval_exam"]["ExamB_NewTpl"]["semantic"]*100]),
    ("Exam C", [j["references_mp"]["exam_alone"]["ExamC_NewSkillTpl"]*100, A["PosMP_PositionContrast"]["eval_exam"]["ExamC_NewSkillTpl"]["semantic"]*100, A["BiMP_DirPlusPos"]["eval_exam"]["ExamC_NewSkillTpl"]["semantic"]*100]),
]):
    off = (mi - 1) * wr
    bars = axes[1].bar(xr + off, vals, width=wr, color=["#64748B", "#3B82F6", "#F59E0B"][mi], label=lbl)
    for b in bars:
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.0f}", ha="center", fontsize=8, fontweight="bold")
axes[1].set_xticks(xr); axes[1].set_xticklabels(labels_r, fontsize=9.5)
axes[1].set_ylim(0, 105); axes[1].grid(axis="y", alpha=0.25)
axes[1].legend(fontsize=9)
axes[1].set_ylabel("语义通过率 (%)")
axes[1].set_title("固定隔离考题 A/B/C（纯模型输出）", fontsize=12, fontweight="bold")

fig.suptitle("从因果诊断到干预闭环：显式对比不同因果维度能否同时修复对应通路", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
outp = os.path.join(R, "fig_bimodal_contrast.png")
plt.savefig(outp, bbox_inches="tight")
plt.close()
print("saved bimodal json enriched and figure:", outp)

# Pareto check against known single-weight reference points
known_pts = {
    "SFT0+契约(4bit)": (0.9967, 0.8467, 0.0),
    "MP+契约": (0.89, 0.8933, 0.39),
    "CorrSFT+契约(4bit)": (0.8333, 0.7067, 0.81),
    "R3Mix+契约(4bit)": (0.9933, 0.8567, 0.36),
    "MP纯权重": (0.59, 0.6033, 0.355),
}
def dom(a, b):
    return all(x >= y - 1e-9 for x, y in zip(a, b)) and any(x > y + 1e-9 for x, y in zip(a, b))

cand = dict(known_pts)
for k, ad in A.items():
    ev = ad["eval_exam"]; rw = ad["with_rule"]
    cand[f"{k}·纯"] = tuple(ev[s]["semantic"] for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl"))
    cand[f"{k}·+契约"] = tuple(rw[s]["semantic"] for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl"))
non_dom = [k for k, v in cand.items() if not any(dom(v2, v) for k2, v2 in cand.items() if k2 != k)]
j["pareto_check"] = dict(all_points={k: list(v) for k, v in cand.items()}, non_dominated=non_dom)
json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("non_dominated in bimodal comparison:", non_dom)

