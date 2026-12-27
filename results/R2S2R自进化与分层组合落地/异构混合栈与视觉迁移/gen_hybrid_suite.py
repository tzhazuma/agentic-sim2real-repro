# -*- coding: utf-8 -*-
import os, sys, json
import numpy as np
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148VLM蒸馏\scripts")
from eval_vision_sets import bounds_at, sample_from_bounds, D0
import dsl_parser as P

IN_TEMPLATES = [
    "Put the yellow block into the white basket.",
    "Place the yellow brick inside the big white basket.",
    "Kindly relocate the yellow block into the white basket.",
    "Can you tuck the yellow block inside the white basket?",
    "Move the yellow block and drop it in the white basket.",
    "Transfer the yellow cube into the white basket please.",
    "Please put yellow_block in white_basket.",
    "I need the yellow block placed inside the white basket.",
]
AT_TEMPLATES_ABS = [
    "Place the yellow block at table position ({x:.0f}, {y:.0f}) cm.",
    "Move the yellow block and put it down at ({x:.0f}, {y:.0f}) cm on the table.",
    "Put the yellow brick on the table at ({x:.0f}, {y:.0f}).",
]
AT_TEMPLATES_OFF = [
    "Put the yellow block {dx:.0f} cm to the right of the white basket.",
    "Place the yellow block {dx:.0f} cm beside the white basket along x.",
    "Move the yellow block to the position offset by ({dx:.0f}, {dy:.0f}) cm from the white basket.",
]

def render_user(objects, instruction):
    lines = [
        "Arms: L (left arm only)",
        "Scene (cm; origin=table center, +x right, +y back):",
        "Objects: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1])) for k, v in sorted(objects.items())),
        "Containers: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1])) for k, v in P.CONTAINER_POS_CM.items()),
        "Areas: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1])) for k, v in P.AREA_POS_CM.items()),
        "Instruction: " + instruction,
    ]
    return "\n".join(lines)

def main():
    r = np.random.default_rng(20261228)
    rows = []
    # 30 PLACE_IN: 15 from D(0.5) E_mid, 15 from D(1.0) E_hard
    for grp, b, n in [("in_mid", bounds_at(0.5), 15), ("in_hard", bounds_at(1.0), 15)]:
        cnt = 0
        while cnt < n:
            params = sample_from_bounds(r, b)
            bx, by, yaw, tx, ty = params
            # keep block sufficiently far from basket center so task is a real transport
            if abs(bx - tx) < 0.16 and abs(by - ty) < 0.14:
                continue
            instr = IN_TEMPLATES[len(rows) % len(IN_TEMPLATES)]
            # teacher DSL uses white_basket constant position in scene prompt (nominal), physics randomizes basket in MuJoCo:
            # Note: to keep VLM scene description consistent with physics for PLACE_IN, container symbol is enough (rule engine resolves perceived basket pose at execution).
            teacher = "PICK(L, yellow_block, 0)\nPLACE_IN(L, white_basket)"
            objs_cm = {"yellow_block": [round(bx*100, 1), round(by*100, 1)]}
            rows.append(dict(id=f"hy_{len(rows):02d}", category=grp, mode="PLACE_IN", params=params,
                             instruction=instr, user=render_user(objs_cm, instr),
                             teacher_dsl=teacher, target_xy=None))
            cnt += 1
    # 30 PLACE_AT: ABS and OFFSET_FROM basket
    for i in range(30):
        params = sample_from_bounds(r, bounds_at(0.7))
        bx, by, yaw, tx, ty = params
        if i % 2 == 0:
            for _ in range(200):
                gx = float(r.uniform(-22.0, 14.0)); gy = float(r.uniform(-13.0, 13.0))
                # target at least 9cm from initial block and 12cm from basket center, and reachable by L arm
                if np.hypot(gx - bx*100, gy - by*100) > 9.0 and np.hypot(gx - tx*100, gy - ty*100) > 13.0 and gx < 16.0:
                    break
            target_xy_m = [gx/100.0, gy/100.0]
            instr = AT_TEMPLATES_ABS[i % len(AT_TEMPLATES_ABS)].format(x=round(gx), y=round(gy))
            teacher = f"PICK(L, yellow_block, 0)\nPLACE_AT(L, yellow_block, ABS({P.fmt_num(round(gx,1))}, {P.fmt_num(round(gy,1))}))"
            kind = "at_abs"
        else:
            dx = float(r.choice([-18.0, -15.0, 16.0, 19.0]))
            dy = float(r.choice([-10.0, -6.0, 6.0, 10.0]))
            # compute rule-engine resolved target from basket ACTUAL position (cm) vs nominal? Teacher DSL uses OFFSET_FROM(white_basket, dx, dy)
            # Rule engine resolves using perceived basket center -> set target_xy dynamically at runtime, store (dx, dy) here.
            target_xy_m = None
            instr = AT_TEMPLATES_OFF[i % len(AT_TEMPLATES_OFF)].format(dx=abs(dx), dy=dy)
            if dx < 0:
                instr = f"Place the yellow block {abs(dx):.0f} cm to the left of the white basket."
            teacher = f"PICK(L, yellow_block, 0)\nPLACE_AT(L, yellow_block, OFFSET_FROM(white_basket, {P.fmt_num(dx)}, {P.fmt_num(dy)}))"
            kind = "at_offset"
            params_target_rel = [dx/100.0, dy/100.0]
        objs_cm = {"yellow_block": [round(bx*100, 1), round(by*100, 1)]}
        # include basket at its actual position in the prompt so ABS/OFFSET references are consistent with scene
        objs_cm_prompt = dict(objs_cm)
        # use nominal container prompt format (render_user already includes white_basket nominal) plus actual note not needed for symbol resolution
        row = dict(id=f"hy_{len(rows):02d}", category=kind, mode="PLACE_AT", params=params,
                   instruction=instr, user=render_user(objs_cm_prompt, instr),
                   teacher_dsl=teacher, target_xy=target_xy_m)
        if i % 2 == 1:
            row["offset_rel_basket_m"] = params_target_rel
        rows.append(row)
    out = r"C:\Users\tzh03\piper_hier_bridge\hybrid_testset.json"
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", len(rows), "tasks ->", out)

if __name__ == "__main__":
    main()
