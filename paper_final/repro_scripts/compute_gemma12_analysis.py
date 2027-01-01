import json, re, math
from pathlib import Path

EV = Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package\evidence")
g12_items = json.loads(Path(r"C:\Users\tzh03\piper_hier_bridge\rsi_results\gemma4_12b_sft0_results.json").read_text(encoding="utf-8"))["results"]["ExamA_CompNew"]["preds"]
g12_rows = {r["idx"]: r for r in json.loads(Path(r"D:\sym2phys_eval\items_Gemma-4-12B.json").read_text(encoding="utf-8"))}
src_code = Path(r"C:\Users\tzh03\piper_hier_bridge\paper_reviews\run_offline_rule_ablation.py").read_text(encoding="utf-8")
ns = {}
exec(src_code[:src_code.index('out = {"models"')], ns)

def ptarget(pl_line):
    m = re.match(r"^(PLACE_IN|PLACE_AT)\(([LR]),\s*(.+)\)$", pl_line or "")
    if not m: return None
    kind, arg = m.group(1), m.group(3)
    if kind == "PLACE_IN":
        return ("IN", arg.strip())
    toks = [t.strip() for t in arg.split(",")]
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", arg)]
    if "OFFSET_FROM" in arg:
        return ("OFF", toks[1], tuple(round(x, 1) for x in nums[-2:]))
    return ("ABS", tuple(round(x, 1) for x in nums[-2:]))

wt_n = wt_phys_ok = wt_near5 = wrong_cont_n = wrong_cont_ok = other_wt = 0
dist_bins = {"le1cm": [0,0], "1to5cm": [0,0], "5to15cm": [0,0], "gt15cm": [0,0]}  # [count, phys_ok]
for idx, it in enumerate(g12_items):
    pred, gt = it.get("pred") or "", it["gt"]
    if ns["score_dsl"](pred, gt):
        continue
    pp, gp = ns["parse_canonical"](pred), ns["parse_canonical"](gt)
    pr_place = next((p for p in pp if p[0] == "PLACE_RAW"), None)
    gt_place = next((p for p in gp if p[0] == "PLACE_RAW"), None)
    pr_t = ptarget(pr_place[1] if pr_place else None)
    gt_t = ptarget(gt_place[1] if gt_place else None)
    same_t = False
    if pr_t and gt_t and pr_t[0] == gt_t[0]:
        if pr_t[0] == "IN": same_t = pr_t[1] == gt_t[1]
        elif pr_t[0] == "OFF":
            same_t = (pr_t[1] == gt_t[1] and all(abs(a-b) <= 0.51 for a,b in zip(pr_t[2], gt_t[2])))
        else:
            same_t = len(pr_t[1]) == len(gt_t[1]) and all(abs(a-b) <= 0.51 for a,b in zip(pr_t[1], gt_t[1]))
    pr_pick = next((p for p in pp if p[0] == "PICK"), None)
    gt_pick = next((p for p in gp if p[0] == "PICK"), None)
    is_wt = bool(pr_pick and gt_pick and pr_pick[2] == gt_pick[2] and not same_t)
    phys_ok = g12_rows[idx]["off"]
    if is_wt:
        wt_n += 1
        wt_phys_ok += int(phys_ok)
        if pr_t and gt_t and pr_t[0] == gt_t[0] and pr_t[0] in ("ABS", "OFF"):
            if pr_t[0] == "ABS":
                d_cm = math.hypot(pr_t[1][0] - gt_t[1][0], pr_t[1][1] - gt_t[1][1])
            else:
                d_cm = math.hypot(pr_t[2][0] - gt_t[2][0], pr_t[2][1] - gt_t[2][1]) if pr_t[1] == gt_t[1] else 999.0
            key = "le1cm" if d_cm <= 1.0 else ("1to5cm" if d_cm <= 5.0 else ("5to15cm" if d_cm <= 15.0 else "gt15cm"))
            dist_bins[key][0] += 1; dist_bins[key][1] += int(phys_ok)
            if d_cm <= 5.0:
                wt_near5 += 1
        elif pr_t and gt_t and pr_t[0] == "IN":
            wrong_cont_n += 1; wrong_cont_ok += int(phys_ok)
        else:
            other_wt += 1

print(f"Gemma-12B wrong-target n={wt_n}, phys off success on them={wt_phys_ok} ({wt_phys_ok/wt_n*100:.2f}%), near-5cm={wt_near5}, wrong-container IN type={wrong_cont_n} (phys ok={wrong_cont_ok}), other_wt={other_wt}")
print("distance bins [n, phys_ok]:", dist_bins)

# Save combined final polish stats with routing mcnemar results from verified run above
routing = {
    "overall": {"n": 300, "gt_succ": 167, "rr_succ": 202, "b_rr_win": 57, "c_rr_loss": 22, "mcnemar_p": 0.00010259635179423315, "ci_lo_pp": 6.0, "ci_hi_pp": 17.33},
    "feasible": {"n": 214, "gt_succ": 153, "rr_succ": 163, "b_rr_win": 23, "c_rr_loss": 13, "mcnemar_p": 0.13249816396273673, "ci_lo_pp": -0.93, "ci_hi_pp": 10.28},
    "flagged": {"n": 86, "gt_succ": 14, "rr_succ": 39, "b_rr_win": 34, "c_rr_loss": 9, "mcnemar_p": 0.00017015517460094998, "ci_lo_pp": 15.12, "ci_hi_pp": 43.02},
}
out = {"routing_mcnemar": routing, "gemma12_wrong_target": {
    "wt_n": wt_n, "wt_phys_ok": wt_phys_ok, "wt_phys_sr_pct": round(wt_phys_ok/wt_n*100, 2),
    "near_5cm_count": wt_near5, "wrong_container_type_count": wrong_cont_n, "wrong_container_phys_ok": wrong_cont_ok,
    "other_wt": other_wt, "dist_bins": dist_bins,
}}
(EV / "final_polish_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("saved final_polish_stats.json")
