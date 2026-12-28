# -*- coding: utf-8 -*-
"""Shared DSL grammar, parser, canonicalizer, semantic comparator and geometry
constants for the P2 VLM (VLM/VLM planner) distillation LoRA experiment.

Used both on the 148 server (training/eval script) and locally (dataset
generation + MuJoCo execution test). Pure Python, no third-party dependency.
"""
import re

ARMS = ("L", "R")
OBJECTS = ("yellow_block", "orange_block", "blue_block", "red_block", "bread", "blue_box")
CONTAINERS = ("white_basket", "yellow_basket", "white_bag", "orange_box")
AREAS = ("left_area", "right_area")
VALID_NAMES = set(OBJECTS) | set(CONTAINERS) | set(AREAS)

# Sizes in cm: (sx, sy) for moveable objects; (sx, sy, wall_height) for containers.
SIZES_CM = {
    "yellow_block": (4.66, 5.60),
    "orange_block": (5.96, 5.72),
    "blue_block": (5.20, 5.20),
    "red_block": (5.20, 5.20),
    "bread": (5.60, 4.50),
    "blue_box": (6.00, 6.00),
    "white_basket": (33.04, 38.96, 10.0),
    "yellow_basket": (16.00, 16.00, 6.0),
    "white_bag": (16.00, 16.00, 8.0),
    "orange_box": (16.00, 16.00, 6.0),
}

# Fixed container centers on the table (cm). white_basket matches the 07 XML body.
CONTAINER_POS_CM = {
    "white_basket": (7.08, 1.04),
    "yellow_basket": (-32.0, 28.0),
    "white_bag": (34.0, 26.0),
    "orange_box": (-29.0, -26.0),
}
AREA_POS_CM = {
    "left_area": (-19.0, 15.0),
    "right_area": (32.0, 12.0),
}
# Drop slot offset (cm) inside a container per arm (keeps two blocks apart).
CONTAINER_ARM_DX_CM = {
    "white_basket": {"L": -5.0, "R": 5.0},
    "yellow_basket": {"L": -2.5, "R": 2.5},
    "white_bag": {"L": -2.5, "R": 2.5},
    "orange_box": {"L": -2.5, "R": 2.5},
}
HANDOFF_POS_CM = (-8.0, -2.0)  # x, y (cm) of the L->R handoff hand-over point above the white basket
HANDOFF_Z_M = 0.12

SYSTEM_PROMPT = (
    "You are a bimanual tabletop planning expert for a dual-arm PiPER robot "
    "(arm L = left, arm R = right). Convert the scene description and the user "
    "instruction into the compact planning DSL. Output ONLY DSL lines.\n"
    "\n"
    "DSL grammar (one command per line):\n"
    "  PICK(<arm>, <object>, <grasp>)        grasp: 0 = top-down grasp\n"
    "  PLACE_IN(<arm>, <container>)          put the held object into the container\n"
    "  PLACE_AT(<arm>, <object>, <target>)   place <object> on the table at target:\n"
    "      OFFSET_FROM(<ref>, <dx>, <dy>)    dx<0: |dx| cm gap outside ref's left wall;\n"
    "                                        dx>0: gap outside ref's right wall (aligned in y);\n"
    "                                        dx=0, dy<0: |dy| cm gap in front of ref (towards -y);\n"
    "                                        dx=0, dy>0: gap behind ref (towards +y).\n"
    "                                        If ref is the moved object itself, offsets are\n"
    "                                        measured from its initial position.\n"
    "      ABS(<x>, <y>)                     absolute table position in cm\n"
    "      AREA(left_area) | AREA(right_area)  predefined table-side drop zones\n"
    "  HANDOFF_TO_R(L, R) / HANDOFF_TO_L(R, L)  pass the held object between arms\n"
    "\n"
    "Rules:\n"
    "- Arm L handles objects with x < 0 and arm R handles objects with x >= 0, unless the "
    "instruction names an arm.\n"
    "- Each PICK is followed by exactly one PLACE_IN or PLACE_AT on the same arm, or by a "
    "HANDOFF followed by PLACE_IN / PLACE_AT on the receiving arm.\n"
    "- For multi-object tasks, emit one pick-and-place unit per object in the stated order.\n"
    "- Coordinates are in cm; origin is the table center, +x right, +y back (away from robot).\n"
    "- No explanations, no numbering, no code fences."
)

RE_PICK = re.compile(r"^PICK\(\s*([LR])\s*,\s*([a-z_]+)\s*,\s*([01])\s*\)$")
RE_PLACE_IN = re.compile(r"^PLACE_IN\(\s*([LR])\s*,\s*([a-z_]+)\s*\)$")
RE_PLACE_AT = re.compile(r"^PLACE_AT\(\s*([LR])\s*,\s*([a-z_]+)\s*,\s*(.+?)\s*\)$")
RE_HANDOFF = re.compile(r"^HANDOFF_TO_([LR])\(\s*([LR])\s*,\s*([LR])\s*\)$")
RE_OFFSET = re.compile(
    r"^OFFSET_FROM\(\s*([a-z_]+)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)$")
RE_ABS = re.compile(r"^ABS\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)$")
RE_AREA = re.compile(r"^AREA\(\s*(left_area|right_area)\s*\)$")


def fmt_num(v):
    s = "%.1f" % float(v)
    if s.endswith(".0"):
        s = s[:-2]
    return s


def clean_output(text):
    """Strip surrounding whitespace and an optional single fenced code block."""
    t = (text or "").strip()
    m = re.fullmatch(r"```[a-zA-Z0-9_]*\s*\n(.*?)\n?```", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    return t


def _parse_target(tstr):
    m = RE_OFFSET.match(tstr)
    if m:
        ref = m.group(1)
        if ref not in VALID_NAMES:
            return None, "unknown OFFSET ref %r" % ref
        return ("OFFSET_FROM", ref, round(float(m.group(2)), 1), round(float(m.group(3)), 1)), None
    m = RE_ABS.match(tstr)
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        if abs(x) > 200 or abs(y) > 200:
            return None, "ABS out of range"
        return ("ABS", round(x, 1), round(y, 1)), None
    m = RE_AREA.match(tstr)
    if m:
        return ("AREA", m.group(1)), None
    return None, "bad target %r" % tstr


def parse_dsl(text, strict=True):
    """Parse model output into structured steps.

    Returns dict(ok, steps, error, n_lines). `steps` is a list of canonical
    tuples. With strict=True the whole output must consist of valid DSL lines
    forming valid pick/place (or pick/handoff/place) units.
    """
    t = clean_output(text)
    if not t:
        return dict(ok=False, steps=[], error="empty output", n_lines=0)
    raw_lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    n_lines = len(raw_lines)
    parsed = []
    for i, ln in enumerate(raw_lines):
        m = RE_PICK.match(ln)
        if m:
            arm, obj, grasp = m.group(1), m.group(2), int(m.group(3))
            if obj not in OBJECTS:
                return dict(ok=False, steps=[], error="line %d: unknown object %r" % (i + 1, obj), n_lines=n_lines)
            parsed.append(("PICK", arm, obj, grasp))
            continue
        m = RE_PLACE_IN.match(ln)
        if m:
            arm, cont = m.group(1), m.group(2)
            if cont not in CONTAINERS:
                return dict(ok=False, steps=[], error="line %d: unknown container %r" % (i + 1, cont), n_lines=n_lines)
            parsed.append(("PLACE_IN", arm, cont))
            continue
        m = RE_PLACE_AT.match(ln)
        if m:
            arm, obj, tstr = m.group(1), m.group(2), m.group(3)
            if obj not in OBJECTS:
                return dict(ok=False, steps=[], error="line %d: unknown object %r" % (i + 1, obj), n_lines=n_lines)
            tgt, err = _parse_target(tstr)
            if err:
                return dict(ok=False, steps=[], error="line %d: %s" % (i + 1, err), n_lines=n_lines)
            parsed.append(("PLACE_AT", arm, obj, tgt))
            continue
        m = RE_HANDOFF.match(ln)
        if m:
            dst, a, b = m.group(1), m.group(2), m.group(3)
            if a == b or dst != b or ("L" if a == "R" else "R") != b:
                return dict(ok=False, steps=[], error="line %d: bad handoff %r" % (i + 1, ln), n_lines=n_lines)
            parsed.append(("HANDOFF", a, b))
            continue
        return dict(ok=False, steps=[], error="line %d: syntax error %r" % (i + 1, ln[:80]), n_lines=n_lines)

    # structural validation: units
    steps = []
    i = 0
    while i < len(parsed):
        st = parsed[i]
        if st[0] != "PICK":
            return dict(ok=False, steps=[], error="unit must start with PICK", n_lines=n_lines)
        arm, obj = st[1], st[2]
        steps.append(st)
        i += 1
        holder = arm
        obj_for_place = obj
        if i < len(parsed) and parsed[i][0] == "HANDOFF":
            hs = parsed[i]
            if hs[1] != holder:
                return dict(ok=False, steps=[], error="HANDOFF arm mismatch", n_lines=n_lines)
            holder = hs[2]
            steps.append(hs)
            i += 1
        if i >= len(parsed) or parsed[i][0] not in ("PLACE_IN", "PLACE_AT"):
            return dict(ok=False, steps=[], error="PICK not followed by placement", n_lines=n_lines)
        ps = parsed[i]
        if ps[1] != holder:
            return dict(ok=False, steps=[], error="placement arm %s != holder %s" % (ps[1], holder), n_lines=n_lines)
        if ps[0] == "PLACE_AT" and ps[2] != obj_for_place:
            return dict(ok=False, steps=[], error="PLACE_AT object %s != picked %s" % (ps[2], obj_for_place), n_lines=n_lines)
        steps.append(ps)
        i += 1
    # optional quick syntax errors inside numbers checked above
    return dict(ok=True, steps=steps, error=None, n_lines=n_lines)


def lenient_extract(text):
    """Best-effort: find first contiguous run of valid DSL lines inside text."""
    t = (text or "").strip()
    if not t:
        return None
    lines = [ln.strip() for ln in t.splitlines()]
    # strip fences/labels
    cand = []
    started = False
    best = None
    for ln in lines:
        if not ln:
            if started:
                break
            continue
        line_ok = bool(
            RE_PICK.match(ln) or RE_PLACE_IN.match(ln) or RE_PLACE_AT.match(ln) or RE_HANDOFF.match(ln))
        if line_ok:
            started = True
            cand.append(ln)
        elif started:
            break
    if not cand:
        return None
    res = parse_dsl("\n".join(cand))
    return res if res["ok"] else None


def normalize_text(text):
    """Exact-match normalization: strip fences, lowercase, collapse whitespace."""
    t = clean_output(text).lower()
    lines = [" ".join(ln.split()) for ln in t.splitlines() if ln.strip()]
    return "\n".join(lines)


def seq_semantic_equal(a_steps, b_steps, tol=0.5):
    if len(a_steps) != len(b_steps):
        return False
    for a, b in zip(a_steps, b_steps):
        if len(a) != len(b) or a[0] != b[0]:
            return False
        if a[0] == "PICK":
            if a[1] != b[1] or a[2] != b[2] or a[3] != b[3]:
                return False
        elif a[0] == "PLACE_IN":
            if a[1] != b[1] or a[2] != b[2]:
                return False
        elif a[0] == "HANDOFF":
            if a[1] != b[1] or a[2] != b[2]:
                return False
        elif a[0] == "PLACE_AT":
            if a[1] != b[1] or a[2] != b[2]:
                return False
            ta, tb = a[3], b[3]
            if ta[0] != tb[0]:
                return False
            if ta[0] == "OFFSET_FROM":
                if ta[1] != tb[1] or abs(ta[2] - tb[2]) > tol or abs(ta[3] - tb[3]) > tol:
                    return False
            elif ta[0] == "ABS":
                if abs(ta[1] - tb[1]) > tol or abs(ta[2] - tb[2]) > tol:
                    return False
            else:
                if ta[1] != tb[1]:
                    return False
    return True


def eval_prediction(pred_text, teacher_dsl, tol=0.5):
    """Compute all metrics for one prediction vs the teacher label."""
    teacher = parse_dsl(teacher_dsl)
    assert teacher["ok"], "teacher DSL invalid: %s" % teacher_dsl
    res = parse_dsl(pred_text)
    strict_syntax = bool(res["ok"])
    sem_ok = False
    if strict_syntax:
        sem_ok = seq_semantic_equal(res["steps"], teacher["steps"], tol=tol)
        n_steps = len(res["steps"])
    else:
        len_res = lenient_extract(pred_text)
        n_steps = len(len_res["steps"]) if len_res else 0
    exact_ok = normalize_text(pred_text) == normalize_text(teacher_dsl)
    return dict(
        syntax_ok=strict_syntax, semantic_ok=bool(sem_ok), exact_ok=bool(exact_ok),
        gen_steps=n_steps, error=res.get("error"),
    )


def resolve_target_xy_cm(arm, obj, target, init_xy_cm):
    """Rule-engine geometry decoder (cm). init_xy_cm: initial (x, y) of all objects.
    Returns (tx, ty, kind). Container positions are the fixed constants.
    """
    osx, osy = SIZES_CM[obj][:2]
    kind = target[0]
    if kind == "AREA":
        return AREA_POS_CM[target[1]][0], AREA_POS_CM[target[1]][1], kind
    if kind == "ABS":
        return float(target[1]), float(target[2]), kind
    if kind == "OFFSET_FROM":
        ref, dx, dy = target[1], float(target[2]), float(target[3])
        if ref in CONTAINERS:
            rx, ry = CONTAINER_POS_CM[ref]
        elif ref in init_xy_cm:
            rx, ry = float(init_xy_cm[ref][0]), float(init_xy_cm[ref][1])
        else:
            raise KeyError("unknown ref %r" % ref)
        rsx, rsy = SIZES_CM[ref][:2]
        if dx < 0:
            return rx - rsx / 2.0 - osx / 2.0 + dx, ry + dy, kind
        if dx > 0:
            return rx + rsx / 2.0 + osx / 2.0 + dx, ry + dy, kind
        if dy < 0:
            return rx, ry - rsy / 2.0 - osy / 2.0 + dy, kind
        if dy > 0:
            return rx, ry + rsy / 2.0 + osy / 2.0 + dy, kind
        return rx, ry, kind
    raise ValueError("unknown target %r" % (target,))


def resolve_place_in_xy_cm(arm, container):
    cx, cy = CONTAINER_POS_CM[container]
    return cx + CONTAINER_ARM_DX_CM[container][arm], cy
