# -*- coding: utf-8 -*-
"""Parsers for A (verbose JSON), B (compact DSL), C (direct joint JSON)."""
import re, json, math

ALIAS_DIRS = {
    "left": "left", "左": "left", "左侧": "left", "左边": "left", "向左": "left",
    "right": "right", "右": "right", "右侧": "right", "右边": "right", "向右": "right",
    "front": "front", "前": "front", "前方": "front", "前面": "front", "向下": "front", "下": "front",
    "back": "back", "后": "back", "后方": "back", "后面": "back", "向上": "back", "上": "back",
    "inside": "inside", "in": "inside", "内": "inside", "里面": "inside", "内部": "inside",
}


def norm_arm(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("l", "left", "左", "左臂", "left_arm", "arm_l", "arml"):
        return "L"
    if s in ("r", "right", "右", "右臂", "right_arm", "arm_r", "armr"):
        return "R"
    if "左" in s or "left" in s:
        return "L"
    if "右" in s or "right" in s:
        return "R"
    return None


def norm_obj(v):
    if v is None:
        return None
    if isinstance(v, dict):
        for k in ("name", "id", "object", "obj", "container", "target"):
            if k in v:
                return norm_obj(v[k])
        return None
    s = str(v).strip().lower()
    if "yellow" in s or "黄" in s:
        return "yellow_block"
    if "orange" in s or "橙" in s:
        return "orange_block"
    if "basket" in s or "篮" in s:
        return "white_basket"
    return None


def norm_dir(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ALIAS_DIRS:
        return ALIAS_DIRS[s]
    for key in ("left", "right", "front", "back", "inside"):
        if key in s:
            return key
    for ch, d in (("左", "left"), ("右", "right"), ("前", "front"), ("后", "back"), ("内", "inside")):
        if ch in s:
            return d
    return None


def _num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"[-+]?\d+(?:\.\d+)?", v)
        if m:
            return float(m.group(0))
    return None


def parse_offset_cm(v):
    """Parse offset, accept '5', '5cm', '0.05m'. Returns (cm, warning_or_None)."""
    if v is None:
        return None, None
    warn = None
    num = _num(v)
    if num is None:
        return None, None
    if isinstance(v, str):
        s = v.lower()
        if "cm" in s:
            return num, None
        if re.search(r"\d\s*m\b", s):
            return num * 100.0, None
    if 0 < num <= 0.5:
        warn = f"offset {num} interpreted as meters -> {num*100:.1f}cm"
        return num * 100.0, warn
    return num, warn


def _parse_xy(v):
    """Return [x_m, y_m] or None; auto-convert cm-scale values > 2."""
    if v is None:
        return None
    vals = None
    if isinstance(v, dict):
        x = _num(v.get("x")); y = _num(v.get("y"))
        if x is not None and y is not None:
            vals = [x, y]
    elif isinstance(v, (list, tuple)):
        if len(v) >= 2:
            x, y = _num(v[0]), _num(v[1])
            if x is not None and y is not None:
                vals = [x, y]
    elif isinstance(v, str):
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", v)
        if len(nums) >= 2:
            vals = [float(nums[0]), float(nums[1])]
    if vals is None:
        return None
    warn = None
    if max(abs(vals[0]), abs(vals[1])) > 2.0:
        vals = [vals[0] / 100.0, vals[1] / 100.0]
        warn = "xy interpreted as cm -> m"
    return vals, warn


def _autoclose_json(s):
    """Close a JSON object that merely misses trailing } / ] (common model truncation)."""
    stack = []
    in_str = False; esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if stack and ((ch == "}" and stack[-1] == "{") or (ch == "]" and stack[-1] == "[")):
                    stack.pop()
    out = s
    if in_str:
        out += '"'
    for ch in reversed(stack):
        out += "}" if ch == "{" else "]"
    return out


def extract_json(text):
    if not isinstance(text, str):
        return None, "non-string"
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s), None
    except Exception:
        pass
    i = s.find("{"); j = s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1]), None
        except Exception:
            pass
    if i >= 0:
        repaired = _autoclose_json(s[i:])
        try:
            return json.loads(repaired), None
        except Exception as e:
            return None, f"json_error: {e}"
    return None, "no_json_object"


def parse_a_output(text):
    warnings = []
    doc, err = extract_json(text)
    if doc is None:
        return {"ok": False, "steps": [], "error": err, "warnings": warnings}
    if not isinstance(doc, dict):
        return {"ok": False, "steps": [], "error": "top-level JSON not object", "warnings": warnings}
    raws = doc.get("steps")
    if raws is None and isinstance(doc.get("plan"), list):
        raws = doc.get("plan")
    if not isinstance(raws, list) or not raws:
        return {"ok": False, "steps": [], "error": "missing non-empty steps list", "warnings": warnings}
    steps = []
    for idx, raw in enumerate(raws):
        if not isinstance(raw, dict):
            return {"ok": False, "steps": [], "error": f"step {idx+1} not object", "warnings": warnings}
        action = str(raw.get("action", "")).lower()
        if action and not any(k in action for k in ("pick", "place", "move", "grasp")):
            return {"ok": False, "steps": [], "error": f"step {idx+1} unknown action {action}", "warnings": warnings}
        obj = norm_obj(raw.get("object") or raw.get("obj") or raw.get("target_object") or
                       raw.get("item") or raw.get("source_object") or raw.get("object_id"))
        if obj is None:
            return {"ok": False, "steps": [], "error": f"step {idx+1} unresolved object", "warnings": warnings}
        arm = norm_arm(raw.get("arm") or raw.get("robot_arm") or raw.get("arm_side"))
        if arm is None:
            arm = "L" if obj == "yellow_block" else "R"
            warnings.append(f"step {idx+1} missing arm, inferred {arm}")
        tgt_obj = raw.get("target") if isinstance(raw.get("target"), dict) else {}
        ttype_raw = str(raw.get("target_type") or raw.get("destination_type") or raw.get("type") or
                        tgt_obj.get("type") or "").lower()
        relation = raw.get("relation") or raw.get("relative_relation") or raw.get("direction") or \
            raw.get("rel") or tgt_obj.get("relation") or tgt_obj.get("direction")
        cont_raw = raw.get("container") or raw.get("target_container") or raw.get("target_container_or_pos") or \
            raw.get("destination") or tgt_obj.get("container") or tgt_obj.get("name") or tgt_obj.get("ref")
        offset_raw = raw.get("offset_cm")
        if offset_raw is None:
            offset_raw = raw.get("offset") if raw.get("offset") is not None else raw.get("off_cm")
        if offset_raw is None:
            offset_raw = raw.get("off") if raw.get("off") is not None else tgt_obj.get("offset_cm")
        xy_raw = raw.get("target_xy_m")
        if xy_raw is None:
            xy_raw = raw.get("target_xy") if raw.get("target_xy") is not None else raw.get("position_m")
        if xy_raw is None:
            xy_raw = raw.get("position") if raw.get("position") is not None else tgt_obj.get("xy_m")
        # some models put coordinates into target_container_or_pos
        if isinstance(cont_raw, (list, tuple, dict)) and xy_raw is None:
            xy_raw = cont_raw
            cont_raw = None
        # relation may encode "left:white_basket"
        rel_ref_raw = None
        if isinstance(relation, str) and ":" in relation:
            a, b = relation.split(":", 1)
            relation = a.strip(); rel_ref_raw = b.strip()

        # infer target type
        ttype = ttype_raw
        if not any(k in ttype for k in ("container", "relative", "absolute", "inside", "coord", "xy")):
            if xy_raw is not None:
                ttype = "absolute"
            elif norm_dir(relation) in ("left", "right", "front", "back"):
                ttype = "relative"
            elif cont_raw is not None:
                ttype = "container"
        is_rel = ("rel" in ttype) or (norm_dir(relation) in ("left", "right", "front", "back") and "container" not in ttype)
        is_abs = ("abs" in ttype) or ("xy" in ttype) or ("coord" in ttype) or (ttype in ("position", "point"))
        is_cont = ("contain" in ttype) or ("inside" in ttype) or ttype in ("container", "basket")

        if is_rel:
            dirn = norm_dir(relation)
            if dirn not in ("left", "right", "front", "back"):
                return {"ok": False, "steps": [], "error": f"step {idx+1} invalid relative direction {relation}", "warnings": warnings}
            ref = norm_obj(rel_ref_raw or raw.get("relative_to") or raw.get("reference") or raw.get("ref") or
                           cont_raw or raw.get("reference_object"))
            if ref is None:
                # Verbose A JSON sometimes leaves container=null for relative steps; resolve reference from its own explanation text.
                ctx = " ".join(str(x) for x in [doc.get("plan_zh"), doc.get("scene_analysis"), raw.get("explanation"),
                                                raw.get("arm_choice_reason"), raw.get("overall_note")] if x)
                has_basket = any(k in ctx for k in ("白色篮子", "白篮", "white_basket", "篮子", "basket"))
                has_self = any(k in ctx for k in ("初始位置", "自身", "当前位置", "原来位置", "原始位置"))
                if dirn in ("left", "right") and has_basket:
                    ref = "white_basket"
                elif dirn in ("front", "back") and has_self:
                    ref = obj
                elif has_basket:
                    ref = "white_basket"
                elif has_self:
                    ref = obj
            if ref is None:
                return {"ok": False, "steps": [], "error": f"step {idx+1} unresolved relative reference", "warnings": warnings}
            if not (rel_ref_raw or raw.get("relative_to") or raw.get("reference") or raw.get("ref") or
                    cont_raw or raw.get("reference_object")):
                warnings.append(f"step {idx+1} inferred relative reference from explanation: {ref}")
            off_cm, w = parse_offset_cm(offset_raw)
            if off_cm is None:
                return {"ok": False, "steps": [], "error": f"step {idx+1} missing offset_cm", "warnings": warnings}
            if w:
                warnings.append(f"step {idx+1} {w}")
            target = {"type": "relative", "ref": ref, "dir": dirn, "off_cm": round(float(off_cm), 2)}
        elif is_abs:
            parsed = _parse_xy(xy_raw)
            if parsed is None:
                return {"ok": False, "steps": [], "error": f"step {idx+1} missing/invalid target_xy_m", "warnings": warnings}
            xy, w = parsed
            if w:
                warnings.append(f"step {idx+1} {w}")
            target = {"type": "absolute", "xy_m": [round(xy[0], 4), round(xy[1], 4)]}
        else:
            cont = norm_obj(cont_raw)
            if cont != "white_basket":
                return {"ok": False, "steps": [], "error": f"step {idx+1} unresolved container {cont_raw}", "warnings": warnings}
            target = {"type": "container", "container": "white_basket"}
        jaw = _num(raw.get("jaw") if raw.get("jaw") is not None else tgt_obj.get("jaw"))
        steps.append({"arm": arm, "object": obj, "target": target, "jaw": float(jaw or 0.0)})
    return {"ok": True, "steps": steps, "error": None, "warnings": warnings}


_ARG_ORDER = {
    "PICK": ["arm", "obj", "jaw"],
    "PLACE_IN": ["arm", "container"],
    "PLACE_AT": ["arm", "rel", "off"],
    "PLACE_XY": ["arm", "x", "y"],
    "MOVE_XY": ["arm", "x", "y"],
}


def _parse_kv(argstr, cmd="PICK"):
    """Parse named args; also tolerate positional shorthand like PICK(L, yellow_block)."""
    kv = {}
    if not argstr.strip():
        return kv
    order = _ARG_ORDER.get(cmd, [])
    pos_idx = 0
    for part in argstr.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip().lower()
            v = v.strip().strip('"').strip("'")
            if not k:
                return None
            kv[k] = v
        else:
            if pos_idx >= len(order):
                return None
            kv[order[pos_idx]] = part.strip('"').strip("'")
            pos_idx += 1
    return kv


def _parse_dsl_line(line):
    s = line.strip().rstrip(";").strip()
    if not s or s.startswith("```") or s.startswith("#"):
        return None, "ignored"
    m = re.match(r"^([A-Za-z_]+)\s*\((.*)\)\s*$", s)
    if not m:
        return None, "not_command_syntax"
    cmd = m.group(1).upper()
    if cmd not in ("PICK", "PLACE_IN", "PLACE_AT", "PLACE_XY", "MOVE_XY"):
        return None, f"unknown_command_{cmd}"
    kv = _parse_kv(m.group(2), cmd)
    if kv is None:
        return None, "bad_args"
    return {"cmd": cmd, "kv": kv}, None


def parse_b_output(text):
    warnings = []
    if not isinstance(text, str):
        return {"ok": False, "steps": [], "error": "non-string", "warnings": warnings}
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    pending = None
    steps = []
    bad = []
    for ln, line in enumerate(lines, 1):
        parsed, err = _parse_dsl_line(line)
        if err == "ignored":
            continue
        if err:
            bad.append(f"line {ln}: {err} ({line.strip()[:60]})")
            continue
        cmd, kv = parsed["cmd"], parsed["kv"]
        if cmd == "PICK":
            arm = norm_arm(kv.get("arm")); obj = norm_obj(kv.get("obj") or kv.get("object"))
            if pending is not None:
                bad.append(f"line {ln}: PICK before previous PLACE")
                continue
            if arm not in ("L", "R") or obj not in ("yellow_block", "orange_block"):
                bad.append(f"line {ln}: PICK invalid arm/obj")
                continue
            jaw = _num(kv.get("jaw")) or 0.0
            pending = {"arm": arm, "object": obj, "jaw": float(jaw)}
        elif cmd in ("PLACE_IN", "PLACE_AT", "PLACE_XY", "MOVE_XY"):
            if pending is None:
                bad.append(f"line {ln}: {cmd} without PICK")
                continue
            arm = norm_arm(kv.get("arm"))
            if arm not in ("L", "R"):
                bad.append(f"line {ln}: {cmd} invalid arm")
                continue
            if arm != pending["arm"]:
                bad.append(f"line {ln}: {cmd} arm {arm} != PICK arm {pending['arm']}")
                continue
            if cmd == "PLACE_IN":
                cont = norm_obj(kv.get("container") or kv.get("obj"))
                if cont != "white_basket":
                    bad.append(f"line {ln}: PLACE_IN invalid container")
                    continue
                target = {"type": "container", "container": "white_basket"}
            elif cmd == "PLACE_AT":
                rel = kv.get("rel") or kv.get("relation") or ""
                ref_raw = kv.get("ref") or kv.get("reference")
                if ":" in rel:
                    d, r = rel.split(":", 1); ref_raw = r.strip(); rel = d.strip()
                dirn = norm_dir(rel)
                if dirn == "inside":
                    if norm_obj(ref_raw) != "white_basket":
                        bad.append(f"line {ln}: PLACE_AT inside invalid container")
                        continue
                    target = {"type": "container", "container": "white_basket"}
                else:
                    if dirn not in ("left", "right", "front", "back"):
                        bad.append(f"line {ln}: PLACE_AT invalid rel {rel}")
                        continue
                    ref = norm_obj(ref_raw)
                    if ref is None:
                        bad.append(f"line {ln}: PLACE_AT unresolved ref")
                        continue
                    off_cm, w = parse_offset_cm(kv.get("off") if kv.get("off") is not None else kv.get("offset"))
                    if off_cm is None:
                        bad.append(f"line {ln}: PLACE_AT missing off")
                        continue
                    if w:
                        warnings.append(f"line {ln}: {w}")
                    target = {"type": "relative", "ref": ref, "dir": dirn, "off_cm": round(float(off_cm), 2)}
            else:
                parsed_xy = _parse_xy([kv.get("x"), kv.get("y")]) if kv.get("x") is not None and kv.get("y") is not None else None
                if parsed_xy is None:
                    bad.append(f"line {ln}: {cmd} missing x/y")
                    continue
                xy, w = parsed_xy
                if w:
                    warnings.append(f"line {ln}: {w}")
                target = {"type": "absolute", "xy_m": [round(xy[0], 4), round(xy[1], 4)]}
            steps.append({"arm": pending["arm"], "object": pending["object"], "target": target, "jaw": pending["jaw"]})
            pending = None
        else:
            bad.append(f"line {ln}: unhandled {cmd}")
    if pending is not None:
        bad.append("unmatched PICK at end")
    if not steps:
        bad.append("no executable step")
    if bad:
        return {"ok": False, "steps": steps, "error": "; ".join(bad), "warnings": warnings}
    return {"ok": True, "steps": steps, "error": None, "warnings": warnings}


def parse_c_output(text):
    warnings = []
    doc, err = extract_json(text)
    if doc is None:
        return {"ok": False, "waypoints": [], "error": err, "warnings": warnings}
    if not isinstance(doc, dict):
        return {"ok": False, "waypoints": [], "error": "top-level JSON not object", "warnings": warnings}
    raws = doc.get("waypoints")
    if raws is None:
        raws = doc.get("trajectory") if doc.get("trajectory") is not None else doc.get("steps")
    if not isinstance(raws, list) or not raws:
        return {"ok": False, "waypoints": [], "error": "missing non-empty waypoints list", "warnings": warnings}
    if len(raws) > 4:
        return {"ok": False, "waypoints": [], "error": f"too many waypoints ({len(raws)} > 4)", "warnings": warnings}
    wps = []
    for idx, raw in enumerate(raws):
        if not isinstance(raw, dict):
            return {"ok": False, "waypoints": [], "error": f"waypoint {idx+1} not object", "warnings": warnings}
        q = raw.get("q_deg")
        if q is None:
            q = raw.get("q") if raw.get("q") is not None else raw.get("joints")
        if q is None:
            q = raw.get("angles_deg")
        if isinstance(q, str):
            q = [_num(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", q)]
        if not isinstance(q, (list, tuple)) or len(q) != 14:
            return {"ok": False, "waypoints": [], "error": f"waypoint {idx+1} q_deg must have 14 numbers, got {None if q is None else len(q)}", "warnings": warnings}
        vals = []
        for v in q:
            n = _num(v)
            if n is None or not math.isfinite(n):
                return {"ok": False, "waypoints": [], "error": f"waypoint {idx+1} non-numeric joint value", "warnings": warnings}
            vals.append(float(n))
        ticks = _num(raw.get("ticks") if raw.get("ticks") is not None else raw.get("steps"))
        ticks = 80 if ticks is None else int(round(ticks))
        if ticks != max(20, min(120, ticks)):
            warnings.append(f"waypoint {idx+1} ticks {ticks} clamped to [20,120]")
        wps.append({"q_deg": vals, "ticks": max(20, min(120, ticks))})
    return {"ok": True, "waypoints": wps, "error": None, "warnings": warnings}


def b_first_complete_command(cum_text, final=False):
    """Return first complete, syntactically valid DSL command line (for streaming TTFE)."""
    if not isinstance(cum_text, str):
        return None
    lines = cum_text.replace("\r\n", "\n").split("\n")
    complete = lines[:-1]
    if final and lines and lines[-1].strip():
        complete = lines
    for line in complete:
        parsed, err = _parse_dsl_line(line)
        if parsed is not None and not err:
            return line.strip()
    return None


def a_is_executable(cum_text):
    return parse_a_output(cum_text)["ok"]


def c_is_executable(cum_text):
    return parse_c_output(cum_text)["ok"]
