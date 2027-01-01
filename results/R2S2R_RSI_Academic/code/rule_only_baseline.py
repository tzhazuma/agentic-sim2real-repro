# -*- coding: utf-8 -*-
"""Deterministic general-cue rule-only instruction parser (ZERO model calls, NEVER reads GT inside parser).
Measures construct validity of Exam A/B/C and checks shortcut-learning hypothesis on handoff direction words."""
import json, re, sys

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
import rsi_dsl_data as D
import p5_tokens as T

OBJ_ALIASES = [(a, k) for k, al in D.CLEAN_OBJ_NAME.items() for a in al]
CONT_ALIASES = [(a, k) for k, al in D.CLEAN_CONT_NAME.items() for a in al]


def find_mentions(text, alias_list):
    out = []
    low = text.lower()
    for a, key in alias_list:
        pos = 0
        la = a.lower()
        while True:
            i = low.find(la, pos)
            if i < 0:
                break
            out.append((i, i + len(a), key))
            pos = i + len(a)
    # deduplicate overlaps: keep longest match at overlapping positions
    out.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    kept = []
    for s, e, k in out:
        if not any(s < e2 and e > s2 for s2, e2, _ in kept):
            kept.append((s, e, k))
    kept.sort(key=lambda x: x[0])
    return [k for _, _, k in kept]


def scene_pos_of(obj_id, user):
    m = re.search(re.escape(obj_id) + r": pos=\(([-\d.]+),\s*([-\d.]+)\)", user)
    return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)


def explicit_arm(text, obj_id, user):
    # general lexical cues for left/right arm
    if re.search(r"左臂|左手|left hand|left arm", text, re.I):
        return "L"
    if re.search(r"右臂|右手|right hand|right arm", text, re.I):
        return "R"
    return None


def handoff_dir(text):
    t = text.lower()
    # explicit L->R cues vs R->L cues from general directional lexicon
    lr_cue = bool(re.search(r"左臂.*递给?右臂|左手.*右手|left hand.*right hand|left.*to right|from left to right|左到右|由\s*l\s*转\s*r|\bL\s*转\s*R", t, re.I))
    rl_cue = bool(re.search(r"右到左|反向交接|right arm.*left arm|right hand.*left hand|right.*to left|from right to left", t, re.I))
    m_rl = re.search(r"R\s*手先抓.*?转交\s*L\s*手", t, re.I)
    m_lr = re.search(r"L\s*手先抓.*?转交\s*R\s*手", t, re.I)
    if m_lr:
        lr_cue = True
    if m_rl:
        rl_cue = True
    # also "left arm to left"? generic "X 到 Y" near 交接/传递/递
    if not (lr_cue or rl_cue):
        m = re.search(r"(左|右|left)\s*(?:臂|手)?\s*(?:到|to|→|->)\s*(左|右|left|right)", t, re.I)
    if rl_cue and not lr_cue:
        return ("R", "L")
    if lr_cue and not rl_cue:
        return ("L", "R")
    return None


def fmt_num(x):
    v = float(x)
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.1f}"


def parse_segment(seg, user):
    seg = seg.strip()
    if not seg:
        return None
    hd = handoff_dir(seg)
    mentions_objs = find_mentions(seg, OBJ_ALIASES)
    mentions_cont = find_mentions(seg, CONT_ALIASES)
    all_mentions = sorted(find_mentions(seg, OBJ_ALIASES + CONT_ALIASES))

    # ABS coordinates: pairs (x, y) or x=..., y=...
    m_xy = re.search(r"x\s*=\s*(-?\d+(?:\.\d+)?)\s*[,，、\s]+\s*y\s*=\s*(-?\d+(?:\.\d+)?)", seg, re.I)
    pair = None
    if m_xy:
        pair = (float(m_xy.group(1)), float(m_xy.group(2)))
    else:
        mp = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)", seg)
        if mp:
            pair = (float(mp.group(1)), float(mp.group(2)))

    # OFFSET relative cues
    m_off = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:cm|厘米)", seg, re.I)
    off_val = float(m_off.group(1)) if m_off else None
    dx, dy = 0.0, 0.0
    low = seg.lower()
    if re.search(r"左|left|leftward", low):
        dx = -abs(off_val) if off_val is not None else -5.0
    elif re.search(r"右|right|rightward", low):
        dx = abs(off_val) if off_val is not None else 5.0
    if re.search(r"朝向机械臂|靠近机械臂|front toward robot|toward robot|机械臂侧", low):
        dy = -abs(off_val) if off_val is not None else -5.0
    elif re.search(r"behind|后方|后侧|远离机械臂|away from robot", low):
        dy = abs(off_val) if off_val is not None else 5.0

    # AREA cue
    is_left_area = bool(re.search(r"左区|左边分区|左侧分区|left.*area|left.*zone", low))
    is_right_area = bool(re.search(r"右区|右边分区|右侧分区|right.*area|right.*zone", low))

    is_place_in = bool(mentions_cont and (re.search(r"丢进|放进|放入|收进|收纳|into|inside|in\b|容器|收纳空间", seg, re.I)) and not is_left_area and not is_right_area and pair is None and off_val is None and not re.search(r"以.*为基准|与.*保持", seg))

    # choose object to pick:
    obj = None
    if mentions_objs:
        obj = mentions_objs[0]
    elif all_mentions:
        obj = all_mentions[0]
    else:
        return None

    pick_arm = explicit_arm(seg, obj, user)
    place_arm = None
    if hd is not None:
        pick_arm, place_arm = hd

    lines = []
    use_arm = pick_arm or explicit_arm(seg, obj, user) or ("L" if scene_pos_of(obj, user)[0] < 0 else "R")
    lines.append(f"PICK({use_arm}, {obj}, 0)")
    if hd is not None:
        lines.append(f"HANDOFF_{'TO_R' if hd == 'L' and hd[0]=='L' else ('TO_R' if hd[1]=='R' else 'TO_L')}"[:0] or f"HANDOFF_TO_{hd[1]}({hd[0]}, {hd[1]})")
        if place_arm and place_arm != use_arm:
            pass
    p_arm = place_arm or use_arm
    if is_place_in and mentions_cont:
        cont = mentions_cont[-1] if mentions_cont[0] != obj else (mentions_cont[1] if len(mentions_cont) > 1 else mentions_cont[-1])
        # pick the container mention not equal to obj if first was reference
        cont = next((c for c in mentions_cont if c != obj), mentions_cont[0])
        lines.append(f"PLACE_IN({p_arm}, {cont})")
    elif is_left_area or is_right_area:
        lines.append(f"PLACE_AT({p_arm}, {obj}, AREA({'left_area' if is_left_area else 'right_area'}))")
    elif pair is not None:
        lines.append(f"PLACE_AT({p_arm}, {obj}, ABS({fmt_num(pair[0])}, {fmt_num(pair[1])}))")
    elif off_val is not None and mentions_cont + mentions_objs:
        # reference entity = mention closest after '基准'/'参照'/'of' or second mention
        ref = None
        m_ref = re.search(r"(?:以|参考|参照)\s*(.+?)\s*(?:为基准|为参照)", seg)
        if m_ref:
            rm = find_mentions(m_ref.group(1), OBJ_ALIASES + CONT_ALIASES)
            if rm:
                ref = rm[0]
        if ref is None:
            m_of = re.search(r"\b(?:of|from)\s+(.+)", seg, re.I)
            if m_of:
                rm = find_mentions(m_of.group(1), OBJ_ALIASES + CONT_ALIASES)
                if rm:
                    ref = rm[0]
        if ref is None:
            others = [c for c in all_mentions if c != obj]
            if not others:
                # second mention of same object id if repeated or fallback
                others = all_mentions[1:]
            if others:
                ref = others[0]
        if ref:
            lines.append(f"PLACE_AT({p_arm}, {obj}, OFFSET_FROM({ref}, {fmt_num(dx)}, {fmt_num(dy)}))")
    elif mentions_cont:
        cont = next((c for c in mentions_cont if c != obj), mentions_cont[0])
        lines.append(f"PLACE_IN({p_arm}, {cont})")
    else:
        return None
    return lines


def parse_rule_only(instruction, user):
    """Parse instruction string into DSL lines using general lexical/spatial cues only."""
    # split two-step sequences on explicit sequencing delimiters
    segs = re.split(r"(?:；|;|。)?\s*(?:第\s*2\s*步|第二步|然后|而后|接着|and then)\s*[：:，,]?\s*|第一[，,]\s*.*?；", instruction)
    # simpler robust step split:
    parts = re.split(r"(?:第\s*2\s*步|第二步|；\s*然后|；\s*第二|先完成[：:]\s*.*?\s*；\s*然后[：:])", instruction)
    if len(parts) < 2:
        parts = re.split(r"(?:；|;\s*)\s*(?=(?:第|把|将|请|Set|Place|Move|帮|劳))", instruction)
    lines = []
    if len(parts) >= 2:
        for p in parts[:2]:
            ls = parse_segment(p, user)
            if ls:
                lines.extend(ls)
    else:
        ls = parse_segment(instruction, user)
        if ls:
            lines = ls
    return "\n".join(lines)


def main():
    suite = json.load(open(r"C:\Users\tzh03\piper_hier_bridge\rsi_results\fixed_exam_suite.json", encoding="utf-8"))
    out = {}
    for sname, rows in suite.items():
        ok_sem = ok_syn = 0; n = len(rows)
        bc = {}
        for r in rows:
            pred = parse_rule_only(r["instruction"], r["user"])
            try:
                enc = T.encode_dsl(pred)
                es = T.eval_symbols(enc, r["dsl"], tol=0.5)
                syn = bool(es.get("syntax_ok", True))
                sem = bool(es["semantic_ok"])
            except Exception:
                # fallback check using atomic_dsl parser
                try:
                    import atomic_dsl as A
                    maps = A.build_llama_maps if False else None
                    ok_s, ok_m = False, False
                    # use dsl_parser if available
                    import dsl_parser as P
                    pr = P.parse_dsl(pred)
                    syn = bool(pr.get("ok"))
                    sem = False
                    if syn:
                        # use official semantic via T if available else skip
                        es = T.eval_symbols(T.encode_dsl(pred), r["dsl"], tol=0.5)
                        sem = bool(es["semantic_ok"])
                except Exception:
                    syn, sem = False, False
            ok_syn += int(syn); ok_sem += int(sem)
            c = bc.setdefault(r["category"], [0, 0, 0])
            c[0] += int(sem); c[1] += int(syn); c[2] += 1
        out[sname] = dict(n=n, semantic=round(ok_sem / n, 4), syntax=round(ok_syn / n, 4),
                          by_cat={k: dict(sem=round(v[0] / v[2], 4), syn=round(v[1] / v[2], 4), n=v[2]) for k, v in bc.items()})
    res = dict(note="Deterministic general-cue rule-only parser, zero model calls, GT used only after parsing for scoring", results=out)
    json.dump(res, open(r"C:\Users\tzh03\piper_hier_bridge\rsi_results\rule_only_baseline.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({s: out[s] for s in out}, open(r"C:\Users\tzh03\piper_hier_bridge\rsi_results\_rule_summary_clean.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("done rule-only baseline")


if __name__ == "__main__":
    main()
