# -*- coding: utf-8 -*-
"""Generate the 50-task held-out test set for the hierarchical stack experiment.

5 categories x 10 tasks.  All instructions use paraphrase templates that do NOT
appear in the P2 training/val templates (gen_dataset.py).  The scene always
contains 4 objects (yellow_block, blue_box on the left; orange_block, red_block
on the right) whose initial positions are randomised +-2.5 cm around nominal
anchors, plus the 4 standard containers.

Run: python gen_testset.py --out ../testset.json
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsl_parser as P  # noqa: E402

ALL_OBJECTS = ["yellow_block", "blue_box", "orange_block"]
NOMINAL = {
    "yellow_block": (-25.0, -12.0),
    "blue_box": (-28.0, 13.0),
    "orange_block": (30.5, 1.5),
}
JITTER_CM = 2.2
OBJS_L = ["yellow_block", "blue_box"]
OBJS_R = ["orange_block"]
# scene contains the large white_basket only (other containers stay in the
# prompt text as in training, but are not physically instantiated)
SCENE_CONTAINERS = ["white_basket"]

OBJ_ZH = {
    "yellow_block": ["黄色积木", "黄块", "黄色方块", "黄积木", "黄色木块"],
    "orange_block": ["橙色积木", "橙块", "橙色方块", "橙积木", "橙色木块"],
    "blue_box": ["蓝色小盒", "蓝盒", "蓝色盒子", "蓝盒子", "蓝色小箱子"],
}
OBJ_EN = {
    "yellow_block": ["yellow block", "yellow cube", "yellow brick"],
    "orange_block": ["orange block", "orange cube", "orange brick"],
    "blue_box": ["blue box", "small blue box", "blue caddy"],
}
CONT_ZH = {
    "white_basket": ["白色篮子", "白篮", "大白筐", "白色收纳篮", "白色大篮子"],
    "yellow_basket": ["黄色篮子", "黄篮", "黄色小篮子", "黄色圆篮"],
    "white_bag": ["白色袋子", "白袋", "白色手提袋", "白色收纳袋"],
    "orange_box": ["橙色盒子", "橙盒", "橙色收纳盒", "橙色方盒"],
}
CONT_EN = {
    "white_basket": ["white basket", "big white basket", "white hamper"],
    "yellow_basket": ["yellow basket", "small yellow basket"],
    "white_bag": ["white bag", "white tote bag"],
    "orange_box": ["orange box", "orange storage box"],
}
AREA_ZH = {
    "left_area": ["左侧区域", "左边区域", "桌面左边的空位", "左区"],
    "right_area": ["右侧区域", "右边区域", "桌面右边的空位", "右区"],
}
AREA_EN = {
    "left_area": ["left area", "left-side zone"],
    "right_area": ["right area", "right-side zone"],
}
ARM_ZH = {"L": "左", "R": "右"}
ARM_EN = {"L": "left", "R": "right"}


def fill(tmpl, fields):
    out = tmpl
    for k, v in fields.items():
        out = out.replace("{" + k + "}", str(v))
    assert "{" not in out and "}" not in out, out
    return out


def render_subphrase(rng, op, lang):
    arm = op["arm"]
    oz = rng.choice(OBJ_ZH[op["obj"]])
    oe = rng.choice(OBJ_EN[op["obj"]])
    k = op["kind"]
    if k == "inside":
        cz = rng.choice(CONT_ZH[op["container"]])
        ce = rng.choice(CONT_EN[op["container"]])
        if lang == "zh":
            pool = ["把{obj}收进{cont}里", "将{obj}放进{cont}中",
                    "用{arm}臂把{obj}送到{cont}里面", "把{obj}安置到{cont}里"]
            return fill(rng.choice(pool), dict(obj=oz, cont=cz, arm=ARM_ZH[arm]))
        pool = ["tuck the {obj} into the {cont}", "put the {obj} away in the {cont}",
                "move the {obj} into the {cont}"]
        return fill(rng.choice(pool), dict(obj=oe, cont=ce))
    if k == "relative":
        ref, dx, dy = op["target"][1], op["target"][2], op["target"][3]
        g = int(abs(dx if dx != 0 else dy))
        if ref == op["obj"]:
            if lang == "zh":
                if dy < 0:
                    pool = ["把{obj}移到出发点正前方 {g} cm 处", "把{obj}向前挪 {g} cm 放在桌面"]
                else:
                    pool = ["把{obj}移到出发点正后方 {g} cm 处", "把{obj}向后挪 {g} cm 放在桌面"]
                return fill(rng.choice(pool), dict(obj=oz, g=g))
            if dy < 0:
                pool = ["shift the {obj} {g} cm in front of its starting point",
                        "put the {obj} {g} cm ahead of where it begins"]
            else:
                pool = ["shift the {obj} {g} cm behind its starting point",
                        "put the {obj} {g} cm behind where it begins"]
            return fill(rng.choice(pool), dict(obj=oe, g=g))
        cz = rng.choice(CONT_ZH[ref])
        ce = rng.choice(CONT_EN[ref])
        if lang == "zh":
            if dx < 0:
                pool = ["把{obj}摆在{cont}左壁外 {g} cm 的桌面空位", "将{obj}放在{cont}左侧外间隔 {g} cm 处"]
            else:
                pool = ["把{obj}摆在{cont}右壁外 {g} cm 的桌面空位", "将{obj}放在{cont}右侧外间隔 {g} cm 处"]
            return fill(rng.choice(pool), dict(obj=oz, cont=cz, g=g))
        if dx < 0:
            pool = ["set the {obj} on the table {g} cm outside the left wall of the {cont}",
                    "place the {obj} on the tabletop {g} cm to the left of the {cont}"]
        else:
            pool = ["set the {obj} on the table {g} cm outside the right wall of the {cont}",
                    "place the {obj} on the tabletop {g} cm to the right of the {cont}"]
        return fill(rng.choice(pool), dict(obj=oe, cont=ce, g=g))
    if k == "area":
        az = rng.choice(AREA_ZH[op["area"]])
        ae = rng.choice(AREA_EN[op["area"]])
        if lang == "zh":
            pool = ["把{obj}送到{area}", "将{obj}归置到{area}", "把{obj}移到{area}放好"]
            return fill(rng.choice(pool), dict(obj=oz, area=az))
        pool = ["deliver the {obj} to the {area}", "move the {obj} onto the {area}",
                "leave the {obj} in the {area}"]
        return fill(rng.choice(pool), dict(obj=oe, area=ae))
    raise ValueError(k)


def render_instruction(rng, ops, category):
    style = rng.choices(["zh", "en", "mix"], weights=[0.58, 0.26, 0.16])[0]
    if category == "two_step":
        o1, o2 = ops
        if style == "zh":
            s1, s2 = render_subphrase(rng, o1, "zh"), render_subphrase(rng, o2, "zh")
            pool = ["需要按顺序完成：{s1}，然后{s2}。", "请先后做两件事：{s1}，接着{s2}。",
                    "操作顺序为：{s1}；随后{s2}。"]
            return fill(rng.choice(pool), dict(s1=s1, s2=s2))
        if style == "en":
            s1, s2 = render_subphrase(rng, o1, "en"), render_subphrase(rng, o2, "en")
            pool = ["Do this first: {s1}. After that, {s2}.", "Sequence: {s1}, followed by {s2}.",
                    "Start with: {s1}. Then, {s2}."]
            return fill(rng.choice(pool), dict(s1=s1, s2=s2))
        if rng.random() < 0.5:
            s1, s2 = render_subphrase(rng, o1, "zh"), render_subphrase(rng, o2, "en")
        else:
            s1, s2 = render_subphrase(rng, o1, "en"), render_subphrase(rng, o2, "zh")
        pool = ["{s1} —— 完成后 {s2}。", "任务顺序 [{s1}] 然后 [{s2}]。"]
        return fill(rng.choice(pool), dict(s1=s1, s2=s2))

    op = ops[0]
    k = op["kind"]
    oz = rng.choice(OBJ_ZH[op["obj"]])
    oe = rng.choice(OBJ_EN[op["obj"]])
    arm = op["arm"]
    if k == "inside":
        cz = rng.choice(CONT_ZH[op["container"]])
        ce = rng.choice(CONT_EN[op["container"]])
        if style == "zh":
            pool = ["麻烦把{obj}收进{cont}里。", "能否将{obj}放进{cont}？", "我需要{obj}待在{cont}中。",
                    "请帮忙把{obj}安置到{cont}里面。", "把{obj}弄到{cont}里去。",
                    "用{arm}臂拾起{obj}，放进{cont}里。"]
            return fill(rng.choice(pool), dict(obj=oz, cont=cz, arm=ARM_ZH[arm]))
        if style == "en":
            pool = ["I'd like the {obj} placed inside the {cont}.",
                    "Kindly relocate the {obj} into the {cont}.",
                    "Please make sure the {obj} ends up in the {cont}.",
                    "Can you tuck the {obj} inside the {cont}?",
                    "Using the {arm} arm, move the {obj} into the {cont}."]
            return fill(rng.choice(pool), dict(obj=oe, cont=ce, arm=ARM_EN[arm]))
        pool = ["请把 {obj_en} 放进 {cont_zh}。", "{obj_zh}请收进 {cont_en} 里。",
                "帮我把 {obj_en} 放到 {cont_zh} 里面。"]
        return fill(rng.choice(pool), dict(obj_zh=oz, obj_en=oe, cont_zh=cz, cont_en=ce))
    if k == "relative":
        ref, dx, dy = op["target"][1], op["target"][2], op["target"][3]
        g = int(abs(dx if dx != 0 else dy))
        if ref == op["obj"]:
            if style == "zh":
                if dy < 0:
                    pool = ["把{obj}移到起始点正前方 {g} cm 的桌面位置。",
                            "将{obj}向前平移 {g} cm，放在它原来位置前面。"]
                else:
                    pool = ["把{obj}移到起始点正后方 {g} cm 的桌面位置。",
                            "将{obj}向后平移 {g} cm，放在它原来位置后面。"]
                return fill(rng.choice(pool), dict(obj=oz, g=g))
            if style == "en":
                if dy < 0:
                    pool = ["Shift the {obj} {g} cm forward, placing it on the table in front of its start point.",
                            "Put the {obj} on the table {g} cm ahead of its initial spot."]
                else:
                    pool = ["Shift the {obj} {g} cm backward, placing it on the table behind its start point.",
                            "Put the {obj} on the table {g} cm behind its initial spot."]
                return fill(rng.choice(pool), dict(obj=oe, g=g))
            if dy < 0:
                pool = ["把 {obj_en} 向前移 {g} cm 放到桌面", "{obj_zh} 朝前挪 {g}cm 放下"]
            else:
                pool = ["把 {obj_en} 向后方移 {g} cm 放下", "{obj_zh} 朝后挪 {g}cm 放下"]
            return fill(rng.choice(pool), dict(obj_zh=oz, obj_en=oe, g=g))
        cz = rng.choice(CONT_ZH[ref])
        ce = rng.choice(CONT_EN[ref])
        if style == "zh":
            if dx < 0:
                pool = ["在{cont}左壁外侧间隔 {g} cm 的桌面上放下{obj}。",
                        "请把{obj}摆到{cont}左侧外边 {g} cm 处（桌面上）。",
                        "将{obj}放在{cont}左边缘外 {g} 厘米的桌面空隙。"]
            else:
                pool = ["在{cont}右壁外侧间隔 {g} cm 的桌面上放下{obj}。",
                        "请把{obj}摆到{cont}右侧外边 {g} cm 处（桌面上）。",
                        "将{obj}放在{cont}右边缘外 {g} 厘米的桌面空隙。"]
            return fill(rng.choice(pool), dict(obj=oz, cont=cz, g=g))
        if style == "en":
            if dx < 0:
                pool = ["Leave the {obj} on the tabletop {g} cm clear of the left wall of the {cont}.",
                        "Position the {obj} on the table with a {g} cm gap outside the left side of the {cont}.",
                        "Set the {obj} down on the table, {g} cm away from the left side of the {cont}."]
            else:
                pool = ["Leave the {obj} on the tabletop {g} cm clear of the right wall of the {cont}.",
                        "Position the {obj} on the table with a {g} cm gap outside the right side of the {cont}.",
                        "Set the {obj} down on the table, {g} cm away from the right side of the {cont}."]
            return fill(rng.choice(pool), dict(obj=oe, cont=ce, g=g))
        if dx < 0:
            pool = ["{obj_zh}放到 {cont_en} 左外侧 {g} cm 的桌面", "把 {obj_en} 放在 {cont_zh} 左侧外 {g} cm 处"]
        else:
            pool = ["{obj_zh}放到 {cont_en} 右外侧 {g} cm 的桌面", "把 {obj_en} 放在 {cont_zh} 右侧外 {g} cm 处"]
        return fill(rng.choice(pool), dict(obj_zh=oz, obj_en=oe, cont_zh=cz, cont_en=ce, g=g))
    if k == "area":
        az = rng.choice(AREA_ZH[op["area"]])
        ae = rng.choice(AREA_EN[op["area"]])
        if style == "zh":
            pool = ["把{obj}送到{area}放好。", "让{obj}待在{area}里。", "将{obj}归置到{area}。",
                    "把{obj}移到{area}，放在那里。"]
            return fill(rng.choice(pool), dict(obj=oz, area=az))
        if style == "en":
            pool = ["Deliver the {obj} to the {area}.", "The {obj} should be moved onto the {area}.",
                    "Take the {obj} over to the {area} and leave it there."]
            return fill(rng.choice(pool), dict(obj=oe, area=ae))
        pool = ["把 {obj_en} 送到 {area_zh}。", "{obj_zh} → {area_en}"]
        return fill(rng.choice(pool), dict(obj_zh=oz, obj_en=oe, area_zh=az, area_en=ae))
    if k == "handoff":
        x, y = P.fmt_num(op["target"][1]), P.fmt_num(op["target"][2])
        if style == "zh":
            pool = ["左臂拾起{obj}并转交给右臂，右臂最终把它摆到桌面 ({x}, {y}) 处。",
                    "请让左臂抓起{obj}递给右臂，然后右臂将其安置在 ({x}, {y})。",
                    "先把左臂的{obj}交接给右臂，再由右臂落在桌面坐标 ({x}, {y})。",
                    "{obj}由左臂拿起后转交右臂，最后右臂放到 ({x}, {y}) 的位置。"]
            return fill(rng.choice(pool), dict(obj=oz, x=x, y=y))
        if style == "en":
            pool = ["Have the left arm lift the {obj} and transfer it to the right arm, which then sets it down on the table at ({x}, {y}).",
                    "The left arm should take the {obj} and hand it over to the right arm; the right arm finishes by placing it at ({x}, {y}).",
                    "Pass the {obj} from the left arm to the right arm, and let the right arm place it at ({x}, {y})."]
            return fill(rng.choice(pool), dict(obj=oe, x=x, y=y))
        pool = ["left arm 拿起 {obj_en} 交接给 right arm，最后放到 ({x}, {y})",
                "用左臂把 {obj_en} 交给右臂 handoff，再 place 到 ({x}, {y})"]
        return fill(rng.choice(pool), dict(obj_en=oe, x=x, y=y))
    raise ValueError(k)


def op_to_dsl(op):
    k = op["kind"]
    if k == "inside":
        return ["PICK(%s, %s, 0)" % (op["arm"], op["obj"]),
                "PLACE_IN(%s, %s)" % (op["arm"], op["container"])]
    if k == "relative":
        t = op["target"]
        return ["PICK(%s, %s, 0)" % (op["arm"], op["obj"]),
                "PLACE_AT(%s, %s, OFFSET_FROM(%s, %s, %s))" % (
                    op["arm"], op["obj"], t[1], P.fmt_num(t[2]), P.fmt_num(t[3]))]
    if k == "area":
        return ["PICK(%s, %s, 0)" % (op["arm"], op["obj"]),
                "PLACE_AT(%s, %s, AREA(%s))" % (op["arm"], op["obj"], op["area"])]
    if k == "abs":
        t = op["target"]
        return ["PICK(%s, %s, 0)" % (op["arm"], op["obj"]),
                "PLACE_AT(%s, %s, ABS(%s, %s))" % (op["arm"], op["obj"], P.fmt_num(t[1]), P.fmt_num(t[2]))]
    if k == "handoff":
        t = op["target"]
        return ["PICK(L, %s, 0)" % op["obj"], "HANDOFF_TO_R(L, R)",
                "PLACE_AT(R, %s, ABS(%s, %s))" % (op["obj"], P.fmt_num(t[1]), P.fmt_num(t[2]))]
    raise ValueError(k)


# ------------------------------------------------------------------ scene validity
def obj_radius(name):
    sx, sy = P.SIZES_CM[name][:2]
    return math.hypot(sx / 2.0, sy / 2.0)


def container_rect(name, pad=0.0):
    cx, cy = P.CONTAINER_POS_CM[name]
    sx, sy = P.SIZES_CM[name][:2]
    return (cx - sx / 2 - pad, cx + sx / 2 + pad, cy - sy / 2 - pad, cy + sy / 2 + pad)


def in_rect(x, y, r):
    return r[0] <= x <= r[1] and r[2] <= y <= r[3]


def check_objects(objects):
    names = list(objects.keys())
    for i, a in enumerate(names):
        ax, ay = objects[a]
        for c in SCENE_CONTAINERS:
            if in_rect(ax, ay, container_rect(c, pad=obj_radius(a) * 0.6)):
                return False
        for ar, (cx, cy) in P.AREA_POS_CM.items():
            if math.hypot(ax - cx, ay - cy) < obj_radius(a) + 5.0:
                return False
        for b in names[i + 1:]:
            bx, by = objects[b]
            if math.hypot(ax - bx, ay - by) < obj_radius(a) + obj_radius(b) + 2.0:
                return False
    return True


def check_ops(objects, ops):
    pos = {k: list(v) for k, v in objects.items()}
    placed = {}
    for op in ops:
        obj, arm = op["obj"], op["arm"]
        ox, oy = pos[obj]
        bx = -50.0 if op.get("pick_arm", arm) == "L" else 60.0
        d = math.hypot(ox - bx, oy)
        if not (10.0 <= d <= 60.0):
            return False
        if op["kind"] == "head":
            pass
        if op["kind"] == "handoff":
            hx, hy = P.HANDOFF_POS_CM
            if math.hypot(hx + 50.0, hy) > 58.0:
                return False
        if op["kind"] == "inside":
            cont = op["container"]
            tx, ty = P.resolve_place_in_xy_cm(arm, cont)
            sx_c, sy_c, _ = P.SIZES_CM[cont]
            osx, osy = P.SIZES_CM[obj][:2]
            cx, cy = P.CONTAINER_POS_CM[cont]
            if abs(tx - cx) + osx / 2 > sx_c / 2 - 1.0 or abs(ty - cy) + osy / 2 > sy_c / 2 - 1.0:
                return False
            if cont in placed:
                px, py, p_obj = placed[cont]
                if math.hypot(tx - px, ty - py) < (osx + P.SIZES_CM[p_obj][0]) / 2 + 2.0:
                    return False
            placed[cont] = (tx, ty, obj)
            pos[obj] = [tx, ty]
            continue
        tgt = ("AREA", op["area"]) if op["kind"] == "area" else op["target"]
        tx, ty, _ = P.resolve_target_xy_cm(arm, obj, tgt, {k: v for k, v in pos.items()})
        tx, ty = float(tx), float(ty)
        if not (-44 <= tx <= 50 and -32 <= ty <= 32):
            return False
        d = math.hypot(tx + 50.0, ty) if arm == "L" else math.hypot(tx - 60.0, ty)
        if not (10.0 <= d <= 60.0):
            return False
        for c in SCENE_CONTAINERS:
            if in_rect(tx, ty, container_rect(c, pad=obj_radius(obj) * 0.6)):
                return False
        for other, (qx, qy) in pos.items():
            if other == obj:
                continue
            if math.hypot(tx - qx, ty - qy) < obj_radius(obj) + obj_radius(other) + 3.0:
                return False
        pos[obj] = [tx, ty]
    return True


def sample_objects(rng):
    for _ in range(500):
        objs = {}
        for name in ALL_OBJECTS:
            nx, ny = NOMINAL[name]
            objs[name] = [round(nx + rng.uniform(-JITTER_CM, JITTER_CM), 1),
                          round(ny + rng.uniform(-JITTER_CM, JITTER_CM), 1)]
        if check_objects(objs):
            return objs
    raise RuntimeError("cannot sample objects")


def make_task(rng, idx, category):
    if category == "inside_single":
        arm = rng.choice(["L", "R"])
        obj = rng.choice(OBJS_L if arm == "L" else OBJS_R)
        cont = "white_basket"
        ops = [dict(kind="inside", arm=arm, obj=obj, container=cont)]
    elif category == "relative_single":
        r = rng.random()
        if r < 0.42:
            arm, obj, g = "L", rng.choice(OBJS_L), rng.randint(4, 8)
            ops = [dict(kind="relative", arm=arm, obj=obj,
                        target=("OFFSET_FROM", "white_basket", float(-g), 0.0))]
        elif r < 0.75:
            arm, obj, g = "R", rng.choice(OBJS_R), rng.randint(4, 8)
            ops = [dict(kind="relative", arm=arm, obj=obj,
                        target=("OFFSET_FROM", "white_basket", float(g), 0.0))]
        elif r < 0.9:
            arm, obj, g = "L", rng.choice(OBJS_L), rng.randint(4, 6)
            dy = rng.choice([-1.0, 1.0]) * g
            ops = [dict(kind="relative", arm=arm, obj=obj,
                        target=("OFFSET_FROM", obj, 0.0, float(dy)))]
        else:
            arm, obj, g = "R", rng.choice(OBJS_R), rng.randint(4, 6)
            ops = [dict(kind="relative", arm=arm, obj=obj,
                        target=("OFFSET_FROM", obj, 0.0, float(-g)))]
    elif category == "area_single":
        arm = rng.choice(["L", "R"])
        obj = rng.choice(OBJS_L if arm == "L" else OBJS_R)
        ops = [dict(kind="area", arm=arm, obj=obj,
                    area="left_area" if arm == "L" else "right_area")]
    elif category == "two_step":
        for _ in range(300):
            combo = rng.choices(["LR", "LL"], weights=[0.65, 0.35])[0]
            a1, a2 = ("L", "R") if combo == "LR" else (combo[0], combo[1])
            def sample_op(arm):
                kinds = ["inside", "relative", "relative", "area"]
                k = rng.choice(kinds)
                obj = rng.choice(OBJS_L if arm == "L" else OBJS_R)
                if k == "inside":
                    return dict(kind="inside", arm=arm, obj=obj, container="white_basket")
                if k == "relative":
                    if arm == "R" and rng.random() < 0.3:
                        g = rng.randint(4, 6)
                        return dict(kind="relative", arm=arm, obj=obj,
                                    target=("OFFSET_FROM", obj, 0.0, float(-g)))
                    g = rng.randint(4, 8)
                    dx = float(-g if arm == "L" else g)
                    return dict(kind="relative", arm=arm, obj=obj,
                                target=("OFFSET_FROM", "white_basket", dx, 0.0))
                return dict(kind="area", arm=arm, obj=obj,
                            area="left_area" if arm == "L" else "right_area")
            o1, o2 = sample_op(a1), sample_op(a2)
            if o1["obj"] == o2["obj"]:
                continue
            if a1 == a2 and o1["kind"] == "inside" and o2["kind"] == "inside" and o1["container"] == o2["container"]:
                continue
            if a1 == a2 and o1["kind"] == "relative" and o2["kind"] == "relative":
                if o1["target"][1] == "white_basket" and o2["target"][1] == "white_basket":
                    continue
            if any(op["kind"] == "relative" and op["target"][1] == op["obj"] for op in (o1, o2)) and a1 == a2:
                continue
            ops = [o1, o2]
            break
        else:
            raise RuntimeError("two_step sampling failed")
    elif category == "handoff":
        x = round(rng.uniform(29.0, 38.0), 1)
        y = round(rng.uniform(-16.0, -10.0), 1)
        ops = [dict(kind="handoff", arm="R", obj="blue_box", pick_arm="L",
                    target=("ABS", x, y))]
    else:
        raise ValueError(category)

    for _ in range(400):
        objects = sample_objects(rng)
        if check_ops(objects, ops):
            break
    else:
        raise RuntimeError("no valid objects for %s %s" % (category, ops))
    instr = render_instruction(rng, ops, category)
    # arms line following the training generator rules
    need = sorted({op.get("pick_arm", op["arm"]) for op in ops} | {op["arm"] for op in ops})
    if len(need) > 1 or category == "handoff":
        arms_line = "both (L, R)"
    else:
        arm = need[0]
        arms_line = "both (L, R)" if rng.random() < 0.72 else "only %s (%s arm only)" % (arm, arm)
    user = "\n".join([
        "Arms: " + arms_line,
        "Scene (cm; origin=table center, +x right, +y back):",
        "Objects: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                                for k, v in sorted(objects.items())),
        "Containers: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                                   for k, v in P.CONTAINER_POS_CM.items()),
        "Areas: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                              for k, v in P.AREA_POS_CM.items()),
        "Instruction: " + instr,
    ])
    dsl = "\n".join(sum([op_to_dsl(op) for op in ops], []))
    parsed = P.parse_dsl(dsl)
    assert parsed["ok"], (dsl, parsed)
    return dict(id="ht_%02d" % idx, category=category, arms_line=arms_line,
                objects=objects, instruction=instr, user=user, teacher_dsl=dsl,
                ops=ops, steps=[list(s) for s in parsed["steps"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testset.json"))
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--per_cat", type=int, default=10)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cats = ["inside_single", "relative_single", "area_single", "two_step", "handoff"]
    rows = []
    idx = 0
    for cat in cats:
        for _ in range(args.per_cat):
            rows.append(make_task(rng, idx, cat))
            idx += 1
    instrs = [r["instruction"] for r in rows]
    assert len(set(instrs)) == len(instrs)
    # verify no instruction overlaps with P2 train/val templates
    p2_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                          "P2_训练_148VLM蒸馏", "data")
    seen = set()
    for fn in ("train_dsl.jsonl", "val_dsl.jsonl"):
        p = os.path.join(p2_dir, fn)
        if os.path.exists(p):
            for ln in open(p, encoding="utf-8"):
                if ln.strip():
                    seen.add(json.loads(ln)["instruction"])
    overlap = [r for r in rows if r["instruction"] in seen]
    print("instruction overlap with P2 train/val:", len(overlap))
    json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", args.out, len(rows))
    for r in rows:
        print(r["id"], r["category"], "|", r["instruction"], "|", r["teacher_dsl"].replace("\n", " / "))


if __name__ == "__main__":
    main()
