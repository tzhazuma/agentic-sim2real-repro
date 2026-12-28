# -*- coding: utf-8 -*-
"""Generate the teacher dataset (train 1500 / val 200) for the P2 VLM planner
distillation experiment: scene description + natural-language instruction ->
compact planning DSL.

Run locally:
    python gen_dataset.py --out_dir ../data --n_train 1500 --n_val 200 --seed 20261226
"""
import argparse
import json
import math
import os
import random

import dsl_parser as P

# ---------------------------------------------------------------- scene bands
BANDS = {
    "yellow_block": {"x": (-30.0, -18.0), "y": (-4.0, 5.0)},
    "blue_block": {"x": (-28.0, -18.0), "y": (-11.0, -4.0)},
    "bread": {"x": (-30.0, -22.0), "y": (0.0, 7.0)},
    "blue_box": {"x": (-29.0, -18.0), "y": (-2.0, 8.0)},
    "orange_block": {"x": (31.5, 39.0), "y": (-4.0, 6.0)},
    "red_block": {"x": (31.5, 39.5), "y": (-14.0, -5.0)},
}
OBJS_L = ["yellow_block", "blue_block", "bread", "blue_box"]
OBJS_R = ["orange_block", "red_block"]
CONTS_L = ["white_basket", "yellow_basket", "orange_box"]
CONTS_R = ["white_basket", "white_bag"]
CONTS_ALL = list(P.CONTAINERS)
AREAS_L = ["left_area"]
AREAS_R = ["right_area"]

# ---------------------------------------------------------------- vocabulary
OBJ_ZH = {
    "yellow_block": ["黄色积木", "黄块", "黄色方块", "黄积木", "黄色木块"],
    "orange_block": ["橙色积木", "橙块", "橙色方块", "橙积木", "橙色木块"],
    "blue_block": ["蓝色积木", "蓝块", "蓝色方块", "蓝积木", "蓝色木块"],
    "red_block": ["红色积木", "红块", "红色方块", "红积木", "红色木块"],
    "bread": ["面包", "玩具面包", "小面包", "面包模型"],
    "blue_box": ["蓝色小盒", "蓝盒", "蓝色盒子", "蓝盒子", "蓝色小箱子"],
}
OBJ_EN = {
    "yellow_block": ["yellow block", "yellow block", "yellow cube", "yellow brick"],
    "orange_block": ["orange block", "orange block", "orange cube", "orange brick"],
    "blue_block": ["blue block", "blue block", "blue cube", "blue brick"],
    "red_block": ["red block", "red block", "red cube", "red brick"],
    "bread": ["bread", "toy bread", "bread roll", "little bread"],
    "blue_box": ["blue box", "blue box", "small blue box", "blue caddy"],
}
CONT_ZH = {
    "white_basket": ["白色篮子", "白篮", "大白筐", "白色收纳篮", "白色大篮子"],
    "yellow_basket": ["黄色篮子", "黄篮", "黄色小篮子", "黄色圆篮"],
    "white_bag": ["白色袋子", "白袋", "白色手提袋", "白色收纳袋"],
    "orange_box": ["橙色盒子", "橙盒", "橙色收纳盒", "橙色方盒"],
}
CONT_EN = {
    "white_basket": ["white basket", "white basket", "big white basket", "white hamper"],
    "yellow_basket": ["yellow basket", "yellow basket", "small yellow basket"],
    "white_bag": ["white bag", "white bag", "white tote bag"],
    "orange_box": ["orange box", "orange box", "orange storage box"],
}
AREA_ZH = {
    "left_area": ["左侧区域", "左边区域", "桌面左边的空位", "左区"],
    "right_area": ["右侧区域", "右边区域", "桌面右边的空位", "右区"],
}
AREA_EN = {
    "left_area": ["left area", "left area", "left-side zone"],
    "right_area": ["right area", "right area", "right-side zone"],
}


def pick_syn(rng, table, name):
    return rng.choice(table[name])


def sample_coord(rng, name):
    b = BANDS[name]
    x = round(rng.uniform(*b["x"]), 1)
    y = round(rng.uniform(*b["y"]), 1)
    return [x, y]


def obj_radius(name):
    sx, sy = P.SIZES_CM[name][:2]
    return math.hypot(sx / 2.0, sy / 2.0)


def container_rect(name, pad=0.0):
    cx, cy = P.CONTAINER_POS_CM[name]
    sx, sy = P.SIZES_CM[name][:2]
    return (cx - sx / 2 - pad, cx + sx / 2 + pad, cy - sy / 2 - pad, cy + sy / 2 + pad)


def point_in_rect(x, y, rect):
    return rect[0] <= x <= rect[1] and rect[2] <= y <= rect[3]


def check_scene(objects, ops, verbose=False):
    """Validate that the scene + task sequence is physically sane and reachable."""
    names = list(objects.keys())
    # 1) initial objects do not overlap each other / containers / area centers
    for i, a in enumerate(names):
        ax, ay = objects[a]
        for c in CONTS_ALL:
            if point_in_rect(ax, ay, container_rect(c, pad=obj_radius(a) * 0.55)):
                return False
        for ar, (cx, cy) in P.AREA_POS_CM.items():
            if math.hypot(ax - cx, ay - cy) < obj_radius(a) + 5.0:
                return False
        for b in names[i + 1:]:
            bx, by = objects[b]
            if math.hypot(ax - bx, ay - by) < obj_radius(a) + obj_radius(b) + 2.0:
                return False
    # 2) simulate ops, checking targets
    pos = {k: list(v) for k, v in objects.items()}
    placed_in_container = {}
    for op in ops:
        obj = op["obj"]
        arm = op["arm"]
        pick_arm = op.get("pick_arm", arm)
        ox, oy = pos[obj]
        bx = -50.0 if pick_arm == "L" else 60.0
        d = math.hypot(ox - bx, oy - 0.0)
        if not (10.0 <= d <= 60.0):
            if verbose:
                print("reach fail pick", op, d)
            return False
        if op["kind"] == "handoff":
            hx, hy = P.HANDOFF_POS_CM
            # P5 patch: (-8,-2) is 68 cm from the R base; P2's MuJoCo handoff
            # runs confirmed it is reachable (original 61 cm filter was stale).
            if math.hypot(hx + 50.0, hy) > 58.0 or math.hypot(hx - 60.0, hy) > 70.0:
                return False
        if op["kind"] == "inside":
            cont = op["container"]
            tx, ty = P.resolve_place_in_xy_cm(arm, cont)
            sx_c, sy_c, _ = P.SIZES_CM[cont]
            osx, osy = P.SIZES_CM[obj][:2]
            cx, cy = P.CONTAINER_POS_CM[cont]
            if abs(tx - cx) + osx / 2 > sx_c / 2 - 1.0 or abs(ty - cy) + osy / 2 > sy_c / 2 - 1.0:
                return False
            key = cont
            if key in placed_in_container:
                px, py, p_obj = placed_in_container[key]
                if math.hypot(tx - px, ty - py) < (osx + P.SIZES_CM[p_obj][0]) / 2 + 2.0:
                    if verbose:
                        print("container clash", op, placed_in_container[key])
                    return False
            placed_in_container[key] = (tx, ty, obj)
            pos[obj] = [tx, ty]
            continue
        tgt = ("AREA", op["area"]) if op["kind"] == "area" else op["target"]
        tx, ty, _ = P.resolve_target_xy_cm(arm, obj, tgt, {k: v for k, v in pos.items()})
        tx, ty = float(tx), float(ty)
        # table bounds
        if not (-44 <= tx <= 50 and -32 <= ty <= 32):
            return False
        # reach from arm base
        d = math.hypot(tx - (-50.0), ty - 0.0) if arm == "L" else math.hypot(tx - 60.0, ty - 0.0)
        if not (10.0 <= d <= 60.0):
            if verbose:
                print("reach fail place", op, tx, ty, d)
            return False
        # target must be outside all containers
        for c in CONTS_ALL:
            if point_in_rect(tx, ty, container_rect(c, pad=obj_radius(obj) * 0.55)):
                if verbose:
                    print("target inside container", op, c, tx, ty)
                return False
        # target must not collide with other objects' current positions
        for other, (qx, qy) in pos.items():
            if other == obj:
                continue
            if math.hypot(tx - qx, ty - qy) < obj_radius(obj) + obj_radius(other) + 3.0:
                if verbose:
                    print("target collides with", other, op, tx, ty, qx, qy)
                return False
        # must be on the table (not beyond white basket top edge is ok; just bounds)
        pos[obj] = [tx, ty]
    return True


# ---------------------------------------------------------------- templates
def obj_zh(rng, name):
    return pick_syn(rng, OBJ_ZH, name)


def obj_en(rng, name):
    return pick_syn(rng, OBJ_EN, name)


def cont_zh(rng, name):
    return pick_syn(rng, CONT_ZH, name)


def cont_en(rng, name):
    return pick_syn(rng, CONT_EN, name)


def area_zh(rng, name):
    return pick_syn(rng, AREA_ZH, name)


def area_en(rng, name):
    return pick_syn(rng, AREA_EN, name)


ARM_ZH = {"L": "左", "R": "右"}
ARM_EN = {"L": "left", "R": "right"}


def render_instruction(rng, op, split, style_keep=None):
    """Render a single-step instruction (also used for sub-phrases). Args: op dict."""
    kind = op["kind"]
    arm = op["arm"]
    oz, oe = obj_zh(rng, op["obj"]), obj_en(rng, op["obj"])
    if kind == "inside":
        cz, ce = cont_zh(rng, op["container"]), cont_en(rng, op["container"])
        zh_tr = [
            "把{obj}放进{cont}。", "把{obj}拿起来放到{cont}里。", "请将{obj}放入{cont}中。",
            "{obj}放到{cont}里面。", "把{obj}捡起来，放进{cont}。",
            "用{arm}臂把{obj}放入{cont}。", "用{arm}臂取{obj}投入{cont}。",
        ]
        zh_va = [
            "请把{obj}收到{cont}里面。", "将{obj}拾起并置入{cont}。", "把{obj}扔进{cont}。",
            "帮我把{obj}移到{cont}内部。", "请用{arm}臂把{obj}放进{cont}。",
        ]
        en_tr = [
            "Put the {obj} into the {cont}.", "Pick up the {obj} and place it in the {cont}.",
            "Place the {obj} inside the {cont}.", "With the {arm} arm, put the {obj} into the {cont}.",
        ]
        en_va = [
            "Could you drop the {obj} into the {cont}?", "Move the {obj} into the {cont}, please.",
            "Grab the {obj} and toss it into the {cont}.",
            "Using the {arm} arm, drop the {obj} in the {cont}.",
        ]
        mx_tr = ["用 {arm_en} 臂把 {obj_en} 放进 {cont_en}。", "把 {obj_en} 拿起来投入 {cont_zh}。",
                 "{ARM}臂取 {obj_en} 放到 {cont_zh} 里。"]
        mx_va = ["{obj_zh} → 放进 {cont_en}", "把 {obj_en} 放入 {cont_zh} 里",
                 "用{arm}臂把 {obj_en} 放进 {cont_en} 里。"]
        fields = dict(obj=oz, cont=cz, arm=ARM_ZH[arm], obj_en=oe, cont_en=ce, arm_en=ARM_EN[arm], ARM=arm)
        return _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields)
    if kind == "relative":
        tgt = op["target"]
        ref, dx, dy = tgt[1], tgt[2], tgt[3]
        g = int(abs(dx if dx != 0 else dy))
        if ref == op["obj"] and dy < 0:  # front of own start
            zh_tr = ["把{obj}放到它初始位置正前方 {g} cm 的桌面上。",
                     "把{obj}往正前方挪 {g} cm 放到桌面上。"]
            zh_va = ["把{obj}移到它原来位置正前方 {g} cm 处。",
                     "将{obj}放到其起始点前面 {g} cm 的桌面空位。"]
            en_tr = ["Move the {obj} to a spot {g} cm in front of its starting position.",
                     "Place the {obj} {g} cm ahead of where it started."]
            en_va = ["Relocate the {obj} to {g} cm directly ahead of where it started.",
                     "Shift the {obj} {g} cm forward from its original spot on the table."]
            mx_tr = ["{obj_en} 往前 {g}cm 放下", "把 {obj_en} 放到初始位置前方 {g} cm"]
            mx_va = ["{obj_zh} 移到自身前方 {g}cm 桌面处", "{obj_en} → front {g}cm"]
            fields = dict(obj=oz, g=g, obj_en=oe)
            return _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields)
        if ref == op["obj"] and dy > 0:  # back of own start
            zh_tr = ["把{obj}放到它初始位置正后方 {g} cm 的桌面上。",
                     "把{obj}往正后方挪 {g} cm 放到桌面上。"]
            zh_va = ["把{obj}移到它原来位置正后方 {g} cm 处。",
                     "将{obj}放到其起始点后面 {g} cm 的桌面空位。"]
            en_tr = ["Move the {obj} to a spot {g} cm behind its starting position.",
                     "Place the {obj} {g} cm to the back of where it started."]
            en_va = ["Relocate the {obj} to {g} cm directly behind where it started.",
                     "Shift the {obj} {g} cm backward from its original spot on the table."]
            mx_tr = ["{obj_en} 往后 {g}cm 放下", "把 {obj_en} 放到初始位置后方 {g} cm"]
            mx_va = ["{obj_zh} 移到自身后方 {g}cm 桌面处", "{obj_en} → back {g}cm"]
            fields = dict(obj=oz, g=g, obj_en=oe)
            return _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields)
        ce, cz = cont_en(rng, ref), cont_zh(rng, ref)
        if dx < 0:
            zh_tr = [
                "把{obj}放到{cont}左侧外 {g} cm 处的桌面上。",
                "把{obj}放在{cont}左边外侧 {g}cm 的位置。",
                "把{obj}放到{cont}左边外边 {g} cm 处，不要碰到{cont}。",
            ]
            zh_va = [
                "将{obj}置于{cont}左壁外侧 {g} 厘米处的桌面空位。",
                "把{obj}挪到{cont}左边缘外间隔 {g} cm 的桌面上（不要碰篮）。",
            ]
            en_tr = [
                "Put the {obj} on the table {g} cm outside the left side of the {cont}.",
                "Place the {obj} {g} cm to the left of the {cont}, clear of it.",
            ]
            en_va = [
                "Set the {obj} down on the table with a {g} cm clearance to the left of the {cont}.",
                "Place the {obj} on the table on the left of the {cont} with a {g} cm gap.",
            ]
            mx_tr = ["把 {obj_en} 放到 {cont_en} 左侧外 {g}cm", "{obj_zh} 放在 {cont_en} left side 外 {g} cm"]
            mx_va = ["{obj_zh} 放 {cont_en} 左外侧 {g}cm 桌面", "{obj_en} → {g}cm outside left of {cont_zh}"]
            fields = dict(obj=oz, cont=cz, g=g, obj_en=oe, cont_en=ce)
            return _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields)
        else:
            zh_tr = [
                "把{obj}放到{cont}右侧外 {g} cm 处的桌面上。",
                "把{obj}放在{cont}右边外侧 {g}cm 的位置。",
                "把{obj}放到{cont}右边外边 {g} cm 处，不要碰到{cont}。",
            ]
            zh_va = [
                "将{obj}置于{cont}右壁外侧 {g} 厘米处的桌面空位。",
                "把{obj}挪到{cont}右边缘外间隔 {g} cm 的桌面上（不要碰篮）。",
            ]
            en_tr = [
                "Put the {obj} on the table {g} cm outside the right side of the {cont}.",
                "Place the {obj} {g} cm to the right of the {cont}, clear of it.",
            ]
            en_va = [
                "Set the {obj} down on the table with a {g} cm clearance to the right of the {cont}.",
                "Place the {obj} on the table on the right of the {cont} with a {g} cm gap.",
            ]
            mx_tr = ["把 {obj_en} 放到 {cont_en} 右侧外 {g}cm", "{obj_zh} 放在 {cont_en} right side 外 {g} cm"]
            mx_va = ["{obj_zh} 放 {cont_en} 右外侧 {g}cm 桌面", "{obj_en} → {g}cm outside right of {cont_zh}"]
            fields = dict(obj=oz, cont=cz, g=g, obj_en=oe, cont_en=ce)
            return _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields)
    if kind in ("area", "abs"):
        if kind == "area":
            az, ae = area_zh(rng, op["area"]), area_en(rng, op["area"])
            zh_tr = ["把{obj}放到{area}。", "把{obj}移到{area}的空位上。", "请把{obj}放到{area}里。"]
            zh_va = ["把{obj}拿到{area}放下。", "将{obj}转移至{area}。"]
            en_tr = ["Put the {obj} in the {area}.", "Move the {obj} to the {area}."]
            en_va = ["Drop the {obj} on the {area} of the table.", "Send the {obj} to the {area}."]
            mx_tr = ["把 {obj_en} 放到 {area_en}", "{obj_zh} → {area_en}"]
            mx_va = ["{obj_en} 移到 {area_zh}", "把 {obj_zh} 放到 {area_en} 区域"]
            fields = dict(obj=oz, area=az, obj_en=oe, area_en=ae)
        else:
            x, y = op["target"][1], op["target"][2]
            xs, ys = P.fmt_num(x), P.fmt_num(y)
            zh_tr = ["把{obj}放到桌面 ({x}, {y}) 处。", "把{obj}移到桌面坐标 x={x}, y={y} 的位置。"]
            zh_va = ["将{obj}置于桌面点 ({x}, {y})。", "把{obj}拿到桌面坐标 ({x}, {y}) 放下。"]
            en_tr = ["Place the {obj} at table position ({x}, {y}).", "Put the {obj} on the table at ({x}, {y})."]
            en_va = ["Set the {obj} down at the point ({x}, {y}) on the table.", "Move the {obj} to coordinates ({x}, {y})."]
            mx_tr = ["把 {obj_en} 放到 ({x}, {y}) 处", "{obj_zh} → table ({x}, {y})"]
            mx_va = ["{obj_en} 放桌面 ({x}, {y})", "把 {obj_zh} 移到 ({x}, {y})"]
            fields = dict(obj=oz, x=xs, y=ys, obj_en=oe)
        return _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields)
    raise ValueError(kind)


def _fill(tmpl, fields):
    out = tmpl
    for k, v in fields.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _fill_style(rng, split, zh_tr, zh_va, en_tr, en_va, mx_tr, mx_va, fields):
    zh = zh_tr if split == "train" else zh_va
    en = en_tr if split == "train" else en_va
    mx = mx_tr if split == "train" else mx_va
    style = rng.choices(["zh", "en", "mix"], weights=[0.56, 0.26, 0.18])[0]
    f = dict(fields)
    # aliases: en templates use {obj}/{cont}/{area} for the English synonyms,
    # mix templates use {obj_zh}/{cont_zh}/{area_zh} for the Chinese ones.
    f.setdefault("obj_zh", fields.get("obj", ""))
    f.setdefault("cont_zh", fields.get("cont", ""))
    f.setdefault("area_zh", fields.get("area", ""))
    if style == "en":
        pool = en
        if "obj_en" in fields:
            f["obj"] = fields["obj_en"]
        if "cont_en" in fields:
            f["cont"] = fields["cont_en"]
        if "area_en" in fields:
            f["area"] = fields["area_en"]
    elif style == "zh":
        pool = zh
    else:
        pool = mx
    out = _fill(rng.choice(pool), f).strip()
    assert "{" not in out and "}" not in out, "unfilled placeholder in: %r" % out
    return out


def render_subphrase(rng, op, lang, split):
    """Imperative sub-phrase without trailing punctuation for two-step instructions."""
    arm = op["arm"]
    oz, oe = obj_zh(rng, op["obj"]), obj_en(rng, op["obj"])
    if op["kind"] == "inside":
        cz, ce = cont_zh(rng, op["container"]), cont_en(rng, op["container"])
        if lang == "zh":
            pool = ["把{obj}放进{cont}", "把{obj}放入{cont}里", "将{obj}放进{cont}",
                    "用{arm}臂把{obj}放进{cont}", "把{obj}拿起来放入{cont}"]
            if split == "val":
                pool = ["将{obj}置入{cont}", "用{arm}臂把{obj}送到{cont}里", "把{obj}收进{cont}"]
            return _fill(rng.choice(pool), dict(obj=oz, cont=cz, arm=ARM_ZH[arm]))
        pool = ["put the {obj} into the {cont}", "place the {obj} in the {cont}",
                "pick up the {obj} and drop it into the {cont}"]
        if split == "val":
            pool = ["drop the {obj} into the {cont}", "move the {obj} into the {cont}"]
        return _fill(rng.choice(pool), dict(obj=oe, cont=ce))
    if op["kind"] == "relative":
        ref, dx, dy = op["target"][1], op["target"][2], op["target"][3]
        g = int(abs(dx if dx != 0 else dy))
        self_ref = (ref == op["obj"])
        cz = None if self_ref else cont_zh(rng, ref)
        ce = None if self_ref else cont_en(rng, ref)
        if lang == "zh":
            if ref == op["obj"]:
                if dy < 0:
                    pool = ["把{obj}放到它初始位置正前方 {g} cm 处", "把{obj}往正前方挪 {g} cm 放到桌面上"]
                    if split == "val":
                        pool = ["将{obj}移到原来位置正前方 {g} cm 处", "把{obj}放到起点前方 {g} cm 的桌面空位"]
                else:
                    pool = ["把{obj}放到它初始位置正后方 {g} cm 处", "把{obj}往正后方挪 {g} cm 放到桌面上"]
                    if split == "val":
                        pool = ["将{obj}移到原来位置正后方 {g} cm 处", "把{obj}放到起点后方 {g} cm 的桌面空位"]
            elif dx < 0:
                pool = ["把{obj}放到{cont}左侧外 {g} cm 处", "把{obj}放在{cont}左边外侧 {g}cm 的位置"]
                if split == "val":
                    pool = ["将{obj}放到{cont}左壁外侧 {g} 厘米处", "把{obj}放到{cont}左缘外 {g}cm 的桌面空位"]
            else:
                pool = ["把{obj}放到{cont}右侧外 {g} cm 处", "把{obj}放在{cont}右边外侧 {g}cm 的位置"]
                if split == "val":
                    pool = ["将{obj}放到{cont}右壁外侧 {g} 厘米处", "把{obj}放到{cont}右缘外 {g}cm 的桌面空位"]
            return _fill(rng.choice(pool), dict(obj=oz, cont=cz, g=g))
        else:
            if ref == op["obj"]:
                if dy < 0:
                    pool = ["place the {obj} {g} cm in front of its initial position",
                            "move the {obj} {g} cm ahead of where it started"]
                    if split == "val":
                        pool = ["set the {obj} {g} cm directly ahead of its start", "shift the {obj} {g} cm forward"]
                else:
                    pool = ["place the {obj} {g} cm behind its initial position",
                            "move the {obj} {g} cm behind where it started"]
                    if split == "val":
                        pool = ["set the {obj} {g} cm directly behind its start", "shift the {obj} {g} cm backward"]
            elif dx < 0:
                pool = ["place the {obj} {g} cm outside the left side of the {cont}",
                        "put the {obj} {g} cm to the left of the {cont}"]
                if split == "val":
                    pool = ["set the {obj} {g} cm clear to the left of the {cont}",
                            "put the {obj} on the table outside the left wall of the {cont} by {g} cm"]
            else:
                pool = ["place the {obj} {g} cm outside the right side of the {cont}",
                        "put the {obj} {g} cm to the right of the {cont}"]
                if split == "val":
                    pool = ["set the {obj} {g} cm clear to the right of the {cont}",
                            "put the {obj} on the table outside the right wall of the {cont} by {g} cm"]
            return _fill(rng.choice(pool), dict(obj=oe, cont=ce, g=g))
    if op["kind"] == "area":
        az, ae = area_zh(rng, op["area"]), area_en(rng, op["area"])
        if lang == "zh":
            pool = ["把{obj}放到{area}", "把{obj}移到{area}的空位", "把{obj}放到{area}里"]
            if split == "val":
                pool = ["将{obj}转移至{area}", "把{obj}拿到{area}放下"]
            return _fill(rng.choice(pool), dict(obj=oz, area=az))
        pool = ["place the {obj} in the {area}", "move the {obj} to the {area}"]
        if split == "val":
            pool = ["drop the {obj} on the {area}", "send the {obj} to the {area}"]
        return _fill(rng.choice(pool), dict(obj=oe, area=ae))
    if op["kind"] == "abs":
        x, y = P.fmt_num(op["target"][1]), P.fmt_num(op["target"][2])
        if lang == "zh":
            pool = ["把{obj}放到桌面 ({x}, {y}) 处", "把{obj}移到坐标 ({x}, {y})"]
            if split == "val":
                pool = ["将{obj}置于桌面点 ({x}, {y})", "把{obj}拿到 ({x}, {y}) 放下"]
            return _fill(rng.choice(pool), dict(obj=oz, x=x, y=y))
        pool = ["place the {obj} at table position ({x}, {y})", "put the {obj} on the table at ({x}, {y})"]
        if split == "val":
            pool = ["set the {obj} down at ({x}, {y})", "move the {obj} to coordinates ({x}, {y})"]
        return _fill(rng.choice(pool), dict(obj=oe, x=x, y=y))
    raise ValueError(op["kind"])


def render_two_step_instruction(rng, ops, split):
    o1, o2 = ops
    style = rng.choices(["zh", "en", "mix"], weights=[0.58, 0.28, 0.14])[0]
    if style == "zh":
        s1, s2 = render_subphrase(rng, o1, "zh", split), render_subphrase(rng, o2, "zh", split)
        if split == "train":
            pool = ["先{s1}，再{s2}。", "先{s1}，然后把{s2}。", "第一步：{s1}；第二步：{s2}。",
                    "依次操作：1) {s1}；2) {s2}。"]
        else:
            pool = ["按顺序操作：先{s1}，接着{s2}。", "请依次完成两件事：{s1}，之后{s2}。",
                    "先完成「{s1}」，再完成「{s2}」。", "依次执行：{s1}，随后{s2}。"]
        return _fill(rng.choice(pool), dict(s1=s1, s2=s2))
    if style == "en":
        s1, s2 = render_subphrase(rng, o1, "en", split), render_subphrase(rng, o2, "en", split)
        if split == "train":
            pool = ["First {s1}, then {s2}.", "Do these in order: 1) {s1}; 2) {s2}.",
                    "First, {s1}; afterwards, {s2}."]
        else:
            pool = ["Step 1: {s1}. Step 2: {s2}.",
                    "Carry out the following sequence: {s1}, and then {s2}.",
                    "To start, {s1}; once that is done, {s2}."]
        return _fill(rng.choice(pool), dict(s1=s1, s2=s2))
    # mixed: one sub-phrase each language
    if rng.random() < 0.5:
        s1, s2 = render_subphrase(rng, o1, "zh", split), render_subphrase(rng, o2, "en", split)
    else:
        s1, s2 = render_subphrase(rng, o1, "en", split), render_subphrase(rng, o2, "zh", split)
    if split == "train":
        pool = ["顺序：{s1} → {s2}。", "先 {s1}，然后 {s2}。", "{s1}; 接着 {s2}。"]
    else:
        pool = ["1) {s1}; 2) {s2}。", "{s1}，done 之后 {s2}。", "顺序执行 [{s1}] -> [{s2}]"]
    return _fill(rng.choice(pool), dict(s1=s1, s2=s2))


def render_handoff_instruction(rng, op, split):
    obj = op["obj"]
    oz, oe = obj_zh(rng, obj), obj_en(rng, obj)
    x, y = P.fmt_num(op["target"][1]), P.fmt_num(op["target"][2])
    style = rng.choices(["zh", "en", "mix"], weights=[0.6, 0.25, 0.15])[0]
    if style == "zh":
        if split == "train":
            pool = [
                "{obj}在左边，先用左臂拿起交给右臂，再放到桌面 ({x}, {y}) 处。",
                "左臂抓起{obj}递给右臂，让右臂把它放到桌面坐标 x={x}, y={y} 处。",
                "把{obj}从左边交接给右臂，然后放在 ({x}, {y})。",
                "先用左臂拿起{obj}交给右臂，放到右侧桌面 ({x}, {y}) 的位置。",
            ]
        else:
            pool = [
                "请左臂抓取{obj}并移交给右臂，由右臂把它放到桌面点 ({x}, {y})。",
                "{obj}放在左侧，需要左臂拿起后交给右臂，最后落在 ({x}, {y})。",
                "让左臂把左边的{obj}递给右臂，再由右臂放置到 ({x}, {y}) 处。",
            ]
        return _fill(rng.choice(pool), dict(obj=oz, x=x, y=y))
    if style == "en":
        if split == "train":
            pool = [
                "Pick up the {obj} with the left arm, hand it over to the right arm, and place it at table position ({x}, {y}).",
                "Grab the {obj} using the left arm, pass it to the right arm, then set it down at ({x}, {y}).",
                "The {obj} is on the left: use the left arm to lift it, hand it to the right arm, and put it at ({x}, {y}).",
            ]
        else:
            pool = [
                "Use the left arm to grab the {obj} and pass it to the right arm, which should then set it down at ({x}, {y}) on the table.",
                "Have the left arm pick the {obj} up and hand it to the right arm; the right arm then places it at ({x}, {y}).",
                "Take the {obj} with the left arm, transfer it to the right arm, and finish at table coordinates ({x}, {y}).",
            ]
        return _fill(rng.choice(pool), dict(obj=oe, x=x, y=y))
    if split == "train":
        pool = ["左臂拿 {obj} handoff 给右臂，然后放到 ({x}, {y})。",
                "用 left arm 把 {obj} 交给 right arm，再 place 到 ({x}, {y})。"]
    else:
        pool = ["L臂 PICK {obj} → 交接 R臂 → PLACE at ({x}, {y})。",
                "left arm 抓起 {obj} handoff 给右臂，最后放 ({x}, {y})。"]
    return _fill(rng.choice(pool), dict(obj=oe, x=x, y=y))


# ---------------------------------------------------------------- task builders
def build_inside(rng, split):
    if rng.random() < 0.5:
        arm, objs, conts = "L", OBJS_L, CONTS_L
    else:
        arm, objs, conts = "R", OBJS_R, CONTS_R
    obj = rng.choice(objs)
    cont = rng.choice(conts) if rng.random() < 0.4 else "white_basket"
    op = dict(kind="inside", arm=arm, obj=obj, container=cont)
    return [op], "inside_single"


def build_relative(rng, split):
    r_ = rng.random()
    if r_ < 0.7:
        arm = "L" if rng.random() < 0.5 else "R"
        obj = rng.choice(OBJS_L if arm == "L" else OBJS_R)
        g = rng.randint(4, 8)
        dx = -g if arm == "L" else g
        tgt = ("OFFSET_FROM", "white_basket", float(dx), 0.0)
        op = dict(kind="relative", arm=arm, obj=obj, target=tgt)
    elif r_ < 0.9:
        arm = "L" if rng.random() < 0.5 else "R"
        obj = rng.choice(OBJS_L if arm == "L" else OBJS_R)
        g = rng.randint(4, 6)
        tgt = ("OFFSET_FROM", obj, 0.0, float(-g))
        op = dict(kind="relative", arm=arm, obj=obj, target=tgt)
    else:
        arm = "L"
        obj = rng.choice(OBJS_L)
        g = rng.randint(4, 6)
        tgt = ("OFFSET_FROM", obj, 0.0, float(g))
        op = dict(kind="relative", arm=arm, obj=obj, target=tgt)
    return [op], "relative_single"


def build_area(rng, split):
    arm = "L" if rng.random() < 0.5 else "R"
    obj = rng.choice(OBJS_L if arm == "L" else OBJS_R)
    area = "left_area" if arm == "L" else "right_area"
    op = dict(kind="area", arm=arm, obj=obj, area=area)
    return [op], "area_single"


def sample_single_op(rng, arm, allow_relative=True, allow_area=True):
    objs = OBJS_L if arm == "L" else OBJS_R
    kinds = ["inside"]
    if allow_relative:
        kinds += ["relative", "relative"]
    if allow_area:
        kinds.append("area")
    if arm == "R" and allow_relative:
        kinds += ["relative_self"]
    k = rng.choice(kinds)
    obj = rng.choice(objs)
    if k == "inside":
        conts = CONTS_L if arm == "L" else CONTS_R
        cont = rng.choice(conts) if rng.random() < 0.45 else "white_basket"
        return dict(kind="inside", arm=arm, obj=obj, container=cont)
    if k == "relative":
        g = rng.randint(4, 8)
        dx = -g if arm == "L" else g
        return dict(kind="relative", arm=arm, obj=obj, target=("OFFSET_FROM", "white_basket", float(dx), 0.0))
    if k == "relative_self":
        g = rng.randint(4, 6)
        return dict(kind="relative", arm=arm, obj=obj, target=("OFFSET_FROM", obj, 0.0, float(-g)))
    area = "left_area" if arm == "L" else "right_area"
    return dict(kind="area", arm=arm, obj=obj, area=area)


def build_two_step(rng, split):
    combo = rng.choices(["LR", "LL", "RR"], weights=[0.6, 0.2, 0.2])[0]
    for _ in range(80):
        if combo == "LR":
            a1, a2 = "L", "R"
        elif combo == "LL":
            a1, a2 = "L", "L"
        else:
            a1, a2 = "R", "R"
        o1 = sample_single_op(rng, a1)
        o2 = sample_single_op(rng, a2)
        if o1["obj"] == o2["obj"]:
            continue
        # avoid same-arm same-container double placement
        if a1 == a2 and o1["kind"] == "inside" and o2["kind"] == "inside" and o1["container"] == o2["container"]:
            continue
        # avoid both being relative to white_basket on the same side/point
        if a1 == a2 and o1["kind"] == "relative" and o2["kind"] == "relative":
            if o1["target"][1] == "white_basket" and o2["target"][1] == "white_basket":
                continue
        ops = [o1, o2]
        # same object ref self-offset for two-step: disallow (confusing)
        bad = False
        for op in ops:
            if op["kind"] == "relative" and op["target"][1] == op["obj"] and a1 == a2:
                bad = True
        if bad:
            continue
        return ops, "two_step"
    return None, None


def build_handoff(rng, split):
    x = round(rng.uniform(29.0, 38.0), 1)
    y = round(rng.uniform(-16.0, -7.0), 1)
    op = dict(kind="handoff", arm="R", obj="blue_box", pick_arm="L",
              target=("ABS", x, y))
    return [op], "handoff"


# ---------------------------------------------------------------- DSL rendering
def op_to_dsl_lines(op):
    kind = op["kind"]
    if kind == "inside":
        arm, obj, cont = op["arm"], op["obj"], op["container"]
        return ["PICK(%s, %s, 0)" % (arm, obj), "PLACE_IN(%s, %s)" % (arm, cont)]
    if kind == "relative":
        arm, obj = op["arm"], op["obj"]
        t = op["target"]
        return ["PICK(%s, %s, 0)" % (arm, obj),
                "PLACE_AT(%s, %s, OFFSET_FROM(%s, %s, %s))" % (
                    arm, obj, t[1], P.fmt_num(t[2]), P.fmt_num(t[3]))]
    if kind == "area":
        return ["PICK(%s, %s, 0)" % (op["arm"], op["obj"]),
                "PLACE_AT(%s, %s, AREA(%s))" % (op["arm"], op["obj"], op["area"])]
    if kind == "abs":
        t = op["target"]
        return ["PICK(%s, %s, 0)" % (op["arm"], op["obj"]),
                "PLACE_AT(%s, %s, ABS(%s, %s))" % (op["arm"], op["obj"], P.fmt_num(t[1]), P.fmt_num(t[2]))]
    if kind == "handoff":
        t = op["target"]
        return ["PICK(L, %s, 0)" % op["obj"], "HANDOFF_TO_R(L, R)",
                "PLACE_AT(R, %s, ABS(%s, %s))" % (op["obj"], P.fmt_num(t[1]), P.fmt_num(t[2]))]
    raise ValueError(kind)


def render_user(arms_line, objects, instruction):
    lines = [
        "Arms: " + arms_line,
        "Scene (cm; origin=table center, +x right, +y back):",
        "Objects: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                                for k, v in sorted(objects.items())),
        "Containers: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                                   for k, v in P.CONTAINER_POS_CM.items()),
        "Areas: " + "; ".join("%s (%s, %s)" % (k, P.fmt_num(v[0]), P.fmt_num(v[1]))
                              for k, v in P.AREA_POS_CM.items()),
        "Instruction: " + instruction,
    ]
    return "\n".join(lines)


def sample_scene_and_ops(rng, builder, split, max_tries=800):
    for _ in range(max_tries):
        ops, cat = builder(rng, split)
        if ops is None:
            continue
        task_objs = []
        for op in ops:
            if op["obj"] not in task_objs:
                task_objs.append(op["obj"])
            if op["kind"] == "relative" and op["target"][1] in P.OBJECTS and op["target"][1] not in task_objs:
                # ref is own or another object (we only use own or container)
                pass
        n_dist = rng.choice([0, 1, 2, 2])
        remaining = [o for o in P.OBJECTS if o not in task_objs]
        rng.shuffle(remaining)
        dist = remaining[:n_dist]
        objects = {}
        for o in task_objs + dist:
            objects[o] = sample_coord(rng, o)
        if check_scene(objects, ops):
            # instruction
            if cat == "two_step":
                instr = render_two_step_instruction(rng, ops, split)
            elif cat == "handoff":
                instr = render_handoff_instruction(rng, ops[0], split)
            else:
                instr = render_instruction(rng, ops[0], split)
            # arms line
            need = sorted({op.get("pick_arm", op["arm"]) for op in ops} | {op["arm"] for op in ops})
            if len(need) > 1 or cat == "handoff":
                arms_line = "both (L, R)"
            else:
                arm = need[0]
                arms_line = ("both (L, R)" if rng.random() < 0.72 else "only %s (%s arm only)" % (arm, arm))
            return objects, ops, cat, instr, arms_line
    return None


BUILDERS = [
    (build_inside, 0.27),
    (build_relative, 0.24),
    (build_area, 0.10),
    (build_two_step, 0.24),
    (build_handoff, 0.15),
]


def make_split(rng, n, split, prefix, seen=None):
    cats = [b for b, _ in BUILDERS]
    weights = [w for _, w in BUILDERS]
    rows = []
    counts = {}
    idx = 0
    attempts = 0
    if seen is None:
        seen = set()
    while len(rows) < n and attempts < n * 80:
        attempts += 1
        builder = rng.choices(cats, weights=weights)[0]
        res = sample_scene_and_ops(rng, builder, split)
        if res is None:
            continue
        objects, ops, cat, instr, arms_line = res
        if instr in seen:
            continue
        seen.add(instr)
        dsl_lines = []
        for op in ops:
            dsl_lines += op_to_dsl_lines(op)
        dsl = "\n".join(dsl_lines)
        parsed = P.parse_dsl(dsl)
        assert parsed["ok"], (dsl, parsed)
        rec = dict(
            id="%s_%04d" % (prefix, idx),
            split=split,
            category=cat,
            arms_line=arms_line,
            objects=objects,
            instruction=instr,
            user=render_user(arms_line, objects, instr),
            dsl=dsl,
            ops=ops,
            steps=[list(s) for s in parsed["steps"]],
        )
        rows.append(rec)
        counts[cat] = counts.get(cat, 0) + 1
        idx += 1
    return rows, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    ap.add_argument("--n_train", type=int, default=1500)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng_tr = random.Random(args.seed)
    rng_va = random.Random(args.seed + 99991)
    train, ctr = make_split(rng_tr, args.n_train, "train", "tr")
    val, cva = make_split(rng_va, args.n_val, "val", "va",
                          seen=set(r["instruction"] for r in train))
    # verify no duplicate prompts and no instruction overlap between train/val
    tr_instr = set(r["instruction"] for r in train)
    va_instr = set(r["instruction"] for r in val)
    assert len(tr_instr) == len(train), "duplicate train instructions: %d/%d" % (len(tr_instr), len(train))
    print("overlap instructions train/val:", len(tr_instr & va_instr))
    for name, rows in (("train_dsl.jsonl", train), ("val_dsl.jsonl", val)):
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", path, len(rows), "%.2f MB" % (os.path.getsize(path) / 1e6))
    print("train cats:", ctr)
    print("val cats:", cva)
    # show a few examples
    for r in train[:3] + val[:3]:
        print("=" * 70)
        print(r["id"], r["category"], "|", r["arms_line"])
        print(r["user"])
        print("-> DSL:\n" + r["dsl"])


if __name__ == "__main__":
    main()
