# -*- coding: utf-8 -*-
"""Offline rule-component ablation & error decomposition on saved model predictions."""
import json, re, sys
from pathlib import Path

BR = Path(r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, str(BR))
import p5_tokens as T

R = BR / "rsi_results"
MODELS = [
    ("Llama-3.1-8B", "rsi_sft0_results.json", "rsi_round1_results.json"),
    ("Qwen3.5-4B", "qwen35_4b_sft0_results.json", "qwen35_4b_round1_results.json"),
    ("Qwen3.5-9B", "qwen35_9b_sft0_results.json", "qwen35_9b_round1_results.json"),
    ("Gemma-4-E4B", "gemma4_e4b_sft0_results.json", "gemma4_e4b_round1_results.json"),
    ("Gemma-4-12B", "gemma4_12b_sft0_results.json", "gemma4_12b_round1_results.json"),
]


def parse_lines(txt):
    lines = [x.strip() for x in (txt or "").strip().splitlines() if x.strip()]
    out = []
    for ln in lines:
        m = re.match(r"^(PICK)\(([LR]),\s*([a-zA-Z0-9_]+),\s*(\d+)\)$", ln)
        if m:
            out.append(["PICK", m.group(1), m.group(2), m.group(3)])
            continue
        m = re.match(r"^(HANDOFF_TO_[LR])\(.*\)$", ln)
        if m:
            out.append(["HANDOFF", m.group(1)[-1]])
            continue
        m = re.match(r"^(PLACE_IN|PLACE_AT)\(([LR]),\s*(.+)\)$", ln)
        if m:
            out.append(["PLACE", m.group(2), m.group(3)])
            continue
        out.append(["OTHER", ln])
    return out


def render_parsed(parsed):
    # canonical multi-block text for encode_dsl compatibility
    out = []
    for st in parsed:
        if st[0] == "PICK":
            out.append(f"PICK({st[1]}, {st[2]}, {st[3]})")
        elif st[0] == "HANDOFF":
            out.append(f"HANDOFF_TO_{st[1]}({st[1]})" if False else (f"HANDOFF_TO_R(L, R)" if st[1] == "R" else "HANDOFF_TO_L(R, L)"))
        elif st[0] == "PLACE":
            out.append(f"{st[0] if isinstance(st[0], str) and st[0].startswith('PLACE') else 'PLACE_IN'}")
        else:
            out.append(str(st[-1]))
    return "\n".join(out)


def format_canonical(parsed, raw_blocks_meta):
    # Keep original raw lines for PLACE args (args string exact) so canonical grammar stays intact
    lines = []
    for st in parsed:
        if st[0] == "PICK":
            lines.append(f"PICK({st[1]}, {st[2]}, {st[3]})")
        elif st[0] == "HANDOFF":
            lines.append("HANDOFF_TO_R(L, R)" if st[1] == "R" else "HANDOFF_TO_L(R, L)")
        elif st[0] == "PLACE_RAW":
            lines.append(st[1])
        else:
            lines.append(st[1])
    return "\n".join(lines)


def parse_canonical(raw):
    out = []
    for ln in [x.strip() for x in (raw or "").strip().splitlines() if x.strip()]:
        m = re.match(r"^PICK\(([LR]),\s*([a-zA-Z0-9_]+),\s*(\d+)\)$", ln)
        if m:
            out.append(["PICK", m.group(1), m.group(2), m.group(3)])
            continue
        if ln.startswith("HANDOFF_TO_R"):
            out.append(["HANDOFF", "R"])
            continue
        if ln.startswith("HANDOFF_TO_L"):
            out.append(["HANDOFF", "L"])
            continue
        if ln.startswith("PLACE_"):
            out.append(["PLACE_RAW", ln])
            continue
        out.append(["OTHER", ln])
    return out


def apply_variant(raw, user, holder=True, spatial=False, clamp=False):
    parsed = parse_canonical(raw)
    if not parsed or any(p[0] == "OTHER" for p in parsed):
        # still apply if lines start PICK etc.? keep non-holder lines unchanged
        pass
    # group into blocks starting with PICK
    blocks = []
    cur = []
    for p in parsed:
        if p[0] == "PICK" and cur:
            blocks.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if cur:
        blocks.append(cur)

    new_blocks = []
    cur_holder = None
    for b in blocks:
        pick = b[0]
        rest = b[1:]
        if pick[0] != "PICK":
            new_blocks.append("\n".join(p[1] if p[0] == "PLACE_RAW" else (f"PICK({p[1]}, {p[2]}, {p[3]})" if p[0] == "PICK" else "") for p in b if p[0] in ("PICK", "PLACE_RAW", "OTHER")))
            continue
        arm, obj, g = pick[1], pick[2], pick[3]
        has_hr = any(x[0] == "HANDOFF" and x[1] == "R" for x in rest)
        has_hl = any(x[0] == "HANDOFF" and x[1] == "L" for x in rest)
        if holder:
            if has_hr:
                pick_arm = "L"
            elif has_hl:
                pick_arm = "R"
            else:
                pick_arm = arm  # retain model pick arm if no handoff and not spatial
        else:
            pick_arm = arm
        place_arm = None
        if holder and has_hr:
            place_arm = "R"
        elif holder and has_hl:
            place_arm = "L"

        if spatial and not has_hr and not has_hl:
            mpos = re.search(re.escape(obj) + r": pos=\(([-\d.]+),\s*([-\d.]+)\)", user or "")
            if mpos:
                ox = float(mpos.group(1))
                pick_arm = "L" if ox < 0 else "R"
                place_arm = pick_arm

        lines_b = [f"PICK({pick_arm}, {obj}, {g})"]
        for x in rest:
            if x[0] == "HANDOFF":
                lines_b.append("HANDOFF_TO_R(L, R)" if x[1] == "R" else "HANDOFF_TO_L(R, L)")
            elif x[0] == "PLACE_RAW":
                pl = x[1]
                if place_arm is not None:
                    pl = re.sub(r"^(PLACE_(?:IN|AT))\([LR],", lambda m: f"{m.group(1)}({place_arm},", pl)
                if clamp:
                    nums = list(re.finditer(r"-?\d+\.\d", pl))
                    if "OFFSET_FROM" in pl and len(nums) >= 2:
                        m1, m2 = nums[-2], nums[-1]
                        dx = max(-22.0, min(22.0, float(m1.group(0))))
                        dy = max(-22.0, min(22.0, float(m2.group(0))))
                        pl = pl[:m1.start()] + f"{dx:.1f}" + pl[m1.end():m2.start()] + f"{dy:.1f}" + pl[m2.end():]
                    elif "ABS" in pl and len(nums) >= 2:
                        m1, m2 = nums[-2], nums[-1]
                        xx = max(-42.0, min(42.0, float(m1.group(0))))
                        yy = max(-32.0, min(32.0, float(m2.group(0))))
                        pl = pl[:m1.start()] + f"{xx:.1f}" + pl[m1.end():m2.start()] + f"{yy:.1f}" + pl[m2.end():]
                lines_b.append(pl)
        new_blocks.append("\n".join(lines_b))
    return "\n".join(new_blocks)


def score_dsl(dsl, gt):
    try:
        return bool(T.eval_symbols(T.encode_dsl(dsl), gt, tol=0.5)["semantic_ok"])
    except Exception:
        return False


def parse_place_target(pl_line):
    m = re.match(r"^(PLACE_IN|PLACE_AT)\(([LR]),\s*(.+)\)$", pl_line)
    if not m:
        return None
    kind, arg = m.group(1), m.group(3)
    if kind == "PLACE_IN":
        return ("IN", arg.strip())
    nums = tuple(round(float(x), 1) for x in re.findall(r"-?\d+(?:\.\d+)?", arg))
    if "OFFSET_FROM" in arg:
        ref = arg.split(",")[2].strip() if len(arg.split(",")) >= 3 else arg.split("OFFSET_FROM")[-1].strip()
        # ref token before two floats
        toks = [t.strip() for t in arg.split(",")]
        ref = toks[1] if len(toks) >= 2 else ""
        return ("OFF", ref, tuple(round(x, 1) for x in nums[-2:]))
    return ("ABS", nums)


out = {"models": {}, "summary_components": {}}
for mname, f0, f1 in MODELS:
    p = R / f0
    if not p.exists():
        continue
    j = json.loads(p.read_text(encoding="utf-8"))
    ev = j.get("results") or j.get("eval") or {}
    mout = {}
    for ex_name in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl"):
        items = ev.get(ex_name, {}).get("preds") or []
        if not items:
            continue
        counts = {v: 0 for v in ("off", "holder", "holder_clamp", "holder_spatial", "full")}
        n = len(items)
        err_types = Counter = {"ok_alone": 0, "syntax_fail": 0, "wrong_object": 0, "wrong_target": 0, "pure_arm_only": 0, "other": 0}
        fixed_types = {"syntax_fail": 0, "wrong_object": 0, "wrong_target": 0, "pure_arm_only": 0, "other": 0}
        for it in items:
            pred, gt, user = it.get("pred") or "", it.get("gt") or "", it.get("user") or ""
            variants = {
                "off": pred,
                "holder": apply_variant(pred, user, holder=True, spatial=False, clamp=False),
                "holder_clamp": apply_variant(pred, user, holder=True, spatial=False, clamp=True),
                "holder_spatial": apply_variant(pred, user, holder=True, spatial=True, clamp=False),
                "full": apply_variant(pred, user, holder=True, spatial=True, clamp=True),
            }
            oks = {k: score_dsl(v, gt) for k, v in variants.items()}
            for k, ok in oks.items():
                counts[k] += int(ok)
            # classify original error if off wrong
            if oks["off"]:
                err_types["ok_alone"] += 1
                continue
            pp = parse_canonical(pred)
            gp = parse_canonical(gt)
            gt_pick = next((p for p in gp if p[0] == "PICK"), None)
            pr_pick = next((p for p in pp if p[0] == "PICK"), None)
            gt_place = next((p for p in gp if p[0] == "PLACE_RAW"), None)
            pr_place = next((p for p in pp if p[0] == "PLACE_RAW"), None)
            if not pp or any(p[0] == "OTHER" for p in pp) or pr_pick is None or gt_pick is None:
                et = "syntax_fail"
            elif pr_pick[2] != gt_pick[2]:
                et = "wrong_object"
            else:
                # same object: compare placement target ignoring arm
                gt_t = parse_place_target(gt_place[1]) if gt_place else None
                pr_t = parse_place_target(pr_place[1]) if pr_place else None

                same_t = False
                if gt_t and pr_t and gt_t[0] == pr_t[0]:
                    if gt_t[0] == "IN":
                        same_t = gt_t[1] == pr_t[1]
                    elif gt_t[0] == "OFF":
                        same_t = (gt_t[1] == pr_t[1] and all(abs(a - b) <= 0.51 for a, b in zip(gt_t[2], pr_t[2])))
                    else:
                        same_t = len(gt_t[1]) == len(pr_t[1]) and all(abs(a - b) <= 0.51 for a, b in zip(gt_t[1], pr_t[1]))
                if not same_t:
                    et = "wrong_target"
                else:
                    # same target type and argument, check arm or handoff difference
                    et = "pure_arm_only" if (pr_pick[1] != gt_pick[1] or len(pp) != len(gp)) else "other"
            err_types[et] += 1
            if oks["full"]:
                fixed_types[et] += 1
        mout[ex_name] = {"n": n, **{k: round(v / n, 4) for k, v in counts.items()},
                         "err_types": err_types, "fixed_by_full": fixed_types}
    out["models"][mname] = mout
    ex_a = mout.get("ExamA_CompNew", {})
    print(mname, "ExamA:", {k: ex_a.get(k) for k in ("off", "holder", "holder_clamp", "holder_spatial", "full")}, "err:", ex_a.get("err_types"), "fixed:", ex_a.get("fixed_by_full"))

# also CorrSFT variant summary (from round1 results arm names CorrSFT)
for mname, f1 in [(m[0], m[2]) for m in MODELS]:
    p = R / f1
    if not p.exists():
        continue
    j = json.loads(p.read_text(encoding="utf-8"))
    arms = j.get("arms") or {}
    for aname, ad in arms.items():
        ev = ad.get("eval") or {}
        if "ExamC_NewSkillTpl" in ev and "preds" in ev["ExamC_NewSkillTpl"]:
            items = ev["ExamC_NewSkillTpl"]["preds"]
            off = sum(score_dsl(i["pred"], i["gt"]) for i in items) / max(1, len(items))
            full = sum(score_dsl(apply_variant(i["pred"], i["user"], True, True, True), i["gt"]) for i in items) / max(1, len(items))
            out["summary_components"].setdefault(mname, {})[aname] = {"ExamC_off": round(off, 4), "ExamC_full": round(full, 4)}

out_path = Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package\evidence\rule_component_ablation.json")
out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

# LaTeX component ablation table
lines = [
    r"\begin{table}[h]", r"\centering", r"\footnotesize",
    r"\caption{Rule component ablation on saved SFT0 predictions (semantic accuracy \%). Spatial default encodes the tabletop task convention; holder-chain consistency is a causal grammar invariant.}",
    r"\label{tab:rule_components}",
    r"\begin{tabular}{lcccccc}", r"\toprule",
    r"Backbone & Off & Holder only & Holder+Clamp & Holder+Spatial & Full rule & Exam C (Off$\to$Full) \\", r"\midrule",
]
for mname, mout in out["models"].items():
    a = mout["ExamA_CompNew"]
    c = mout["ExamC_NewSkillTpl"]
    lines.append(f"{mname} & {a['off']*100:.1f} & {a['holder']*100:.1f} & {a['holder_clamp']*100:.1f} & {a['holder_spatial']*100:.1f} & {a['full']*100:.1f} & {c['off']*100:.1f}$\\to${c['full']*100:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package\tables\tab_rule_components.tex").write_text("\n".join(lines), encoding="utf-8")
print("SAVED rule_component_ablation.json and tab_rule_components.tex")
