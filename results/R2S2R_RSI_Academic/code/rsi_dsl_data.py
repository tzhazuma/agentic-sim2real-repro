# -*- coding: utf-8 -*-
"""Self-contained atomic-integer compact DSL datasets for simulation-only RSI experiments.

Uses official p5_tokens.py / dsl_parser.py / atomic_dsl.py (grammar & official eval_symbols).
All labels are verified by exact_ok on encode->decode and legal-token FSM replay.
"""
import random
import dsl_parser as P
import p5_tokens as T
import atomic_dsl as A

CLEAN_OBJ_NAME = {
    "yellow_block": ["黄色方块", "黄积木", "yellow block"],
    "orange_block": ["橙色方块", "橙积木", "orange block"],
    "blue_block": ["蓝色方块", "蓝积木", "blue block"],
    "red_block": ["红色方块", "红积木", "red block"],
    "bread": ["面包", "玩具面包", "bread"],
    "blue_box": ["蓝盒", "蓝色盒子", "blue box"],
}
CLEAN_CONT_NAME = {
    "white_basket": ["白色篮子", "大白篮", "white basket"],
    "yellow_basket": ["黄色篮子", "黄篮子", "yellow basket"],
    "white_bag": ["白色袋子", "白袋", "white bag"],
    "orange_box": ["橙色盒子", "橙盒", "orange box"],
}
AREA_CLEAN = {"left_area": ["左侧区域", "左区桌面", "左边分区"], "right_area": ["右侧区域", "右区桌面", "右边分区"]}


def fmt(v):
    v = float(v)
    if abs(v) < 1e-9:
        v = 0.0
    return P.fmt_num(v)


# ---------------- Training template pools (CORE initial SFT) ----------------
POOL_CORE_SFT = {
    "inside": [
        "把 {o} 放进 {c} 里。", "请把 {o} 放到 {c} 中。", "将 {o} 收纳进 {c}。", "帮我把 {o} 丢进 {c}。",
        "麻烦把 {o} 放入 {c} 内。", "Put {o} into {c}.", "Place {o} inside {c} please.",
    ],
    "rel_lr": [
        "把 {o} 放在 {ref} 左边外 {d} cm 处", "把 {o} 放在 {ref} 右边外 {d} cm 处",
        "请将 {o} 移到 {ref} 左侧 {d} 厘米的位置", "请将 {o} 移到 {ref} 右侧 {d} 厘米的位置",
        "Set {o} {d} cm to the left of {ref}", "Set {o} {d} cm to the right of {ref}",
        "{o} 放在 {ref} 左边 {d} cm 间隔处", "{o} 放在 {ref} 右边 {d} cm 间隔处",
    ],
    "handoff_lr": [
        "左臂拿起 {o} 交给右臂，放在 ({x}, {y})。", "请用左臂把 {o} 递给右臂，再放到 ({x}, {y}) 处。",
        "Left hand picks {o}, passes to right hand, place at ({x}, {y}).", "将 {o} 从左臂交接给右臂，最终放在 ({x}, {y})。",
        "左臂取 {o} 换手给右肢后落在 ({x}, {y})", "Pass {o} from left to right arm and place at ({x}, {y}).",
    ],
    "area": [
        "把 {o} 放到 {z} 去。", "请将 {o} 移至 {z} 放置。", "Move {o} to the {z}.", "将 {o} 归置到 {z}。",
    ],
    "abs_direct": [
        "把 {o} 直接放在桌面坐标 ({x}, {y})。", "将 {o} 移至绝对位置 ({x}, {y})。", "Place {o} at table coordinates ({x}, {y}).",
        "请把 {o} 摆到 ({x}, {y}) 这一点。", "桌面落点 ({x}, {y})，移动物体 {o}。",
    ],
}

# Handoff / two_step sub templates for composing 2-unit plans
TWO_CONN = [
    "先完成：{p1}；然后：{p2}。",
    "步骤 1：{p1}；步骤 2：{p2}。",
    "第一，{p1}。第二，{p2}。",
    "请依次执行两件事——第1步 {p1}；第2步 {p2}。",
    "{p1}，做完之后再做：{p2}",
]

# Exam A: core templates for compositional unseen instructions (templates seen in SFT, items disjoint)
# Exam B: HELDOUT_CORE_TPL — never trained core templates
POOL_CORE_HELDOUT = {
    "inside": [
        "收纳指令：目标 {o}，归置到 {c} 里侧。", "劳驾把 {o} 收进 {c} 内部。",
        "Instruction to tidy: put {o} into {c} container.", "将 {o} 放入名为 {c} 的收纳空间。",
    ],
    "rel_lr": [
        "以 {ref} 为参照物，在左侧 {d} 厘米外放置 {o}", "以 {ref} 为基准，向右平移让 {o} 离右沿外 {d} cm",
        "Relative placement: {o} sits {d} cm leftward of {ref}.", "要求 {o} 与 {ref} 的右侧保持外 {d} cm 间距。",
    ],
    "handoff_lr": [
        "传递任务：左手握取 {o} 交予右手，落点坐标 ({x}, {y})。",
        "Give {o} from the left hand over to the right hand at position ({x}, {y}).",
        "左臂到右臂的一次转交：{o}，终点 ({x}, {y})。",
        "双手协作指令（左手接右手递）：先将 {o} 由 L 转 R，再落于 ({x}, {y})。",
    ],
    "area": [
        "区域指令卡 -> 把 {o} 归入{z}区域。", "Move target {o} toward the {z} zone.",
        "分区安置：{o} 的目的地为{z}。",
    ],
    "abs_direct": [
        "坐标指令：{o} 的目标坐标为 x={x}, y={y}（单位 cm）。",
        "Place {o} directly onto ({x}, {y}) cm on the tabletop.",
        "把 {o} 移往绝对桌面点 x={x}cm、y={y}cm。",
    ],
}

# NEW SKILLS held out from initial SFT:
# rel_fb: front/back relative offsets (dy != 0; front = towards -y = dy<0, back = +y = dy>0 per SYSTEM_PROMPT)
# handoff_rl: R -> L handoff (HANDOFF_TO_L(R, L))
NEW_SKILL_SFT_TPL = {
    "rel_fb": [
        "把 {o} 放在 {ref} 正前方外 {d} cm 处（朝向机器人一侧）",
        "将 {o} 移到 {ref} 后方外 {d} cm 的位置（远离机器人一侧）",
        "Put {o} {d} cm in front of {ref} (towards robot).",
        "Position {o} {d} cm behind {ref} (away from robot).",
    ],
    "handoff_rl": [
        "右臂拿起 {o} 交给左臂，放在 ({x}, {y})。", "请用右臂把 {o} 递给左臂，再放到 ({x}, {y}) 处。",
        "Right hand picks {o}, passes to left hand, place at ({x}, {y}).",
    ],
}
# front = True means towards -y (towards robot, dy < 0); False means towards +y (away from robot, dy > 0)
REL_FB_DIR = {
    "把 {o} 放在 {ref} 正前方外 {d} cm 处（朝向机器人一侧）": True,
    "将 {o} 移到 {ref} 后方外 {d} cm 的位置（远离机器人一侧）": False,
    "Put {o} {d} cm in front of {ref} (towards robot).": True,
    "Position {o} {d} cm behind {ref} (away from robot).": False,
    "以 {ref} 为参照，将 {o} 置于其朝向机械臂侧外 {d} cm": True,
    "Placement card: {o} at {d} cm behind {ref} along y axis.": False,
    "沿前后方向摆放：{o} 距 {ref} 靠里一侧 {d} 厘米外。": False,
}
NEW_SKILL_HELDOUT_TPL = {
    "rel_fb": [
        "以 {ref} 为参照，将 {o} 置于其朝向机械臂侧外 {d} cm",
        "Placement card: {o} at {d} cm behind {ref} along y axis.",
        "沿前后方向摆放：{o} 距 {ref} 靠里一侧 {d} 厘米外。",
    ],
    "handoff_rl": [
        "反向交接指令：R 手先抓 {o} 转交 L 手，L 手放到 ({x}, {y})。",
        "Hand over {o} from right arm to left arm, finishing at ({x}, {y}).",
        "右到左传递落点任务：{o} 最终置于 ({x}, {y})。",
    ],
}


def make_scene(rng, objs=None):
    if objs is None:
        objs = rng.sample(list(CLEAN_OBJ_NAME.keys()), 5)
    xs = rng.sample([-26.0, -19.0, -13.0, 12.0, 18.0, 25.0], len(objs))
    scene_pos = {}
    lines = []
    for i, o in enumerate(objs):
        ox = round(xs[i] + rng.uniform(-1.2, 1.2), 1)
        oy = round(rng.uniform(-6.0, 9.0), 1)
        scene_pos[o] = (ox, oy)
        lines.append(f"  {o}: pos=({ox}, {oy}) cm")
    u = (
        "Scene on table (origin center, +x right, +y away from robot):\n"
        + "\n".join(lines)
        + "\nContainers (cm): white_basket=(7.1,1.0), yellow_basket=(-32.0,28.0), white_bag=(34.0,26.0), orange_box=(-29.0,-26.0)\n"
    )
    return objs, scene_pos, u


def _arm_for(x):
    return "L" if x < 0 else "R"


def _core_sub(rng, pool, o, all_objs, pos, forbid_kind=None):
    kind = forbid_kind or rng.choice(["rel_lr", "abs_direct", "inside"])
    oa = rng.choice(CLEAN_OBJ_NAME[o])
    arm = _arm_for(pos[o][0])
    if kind == "rel_lr":
        ref_choices = list(CLEAN_CONT_NAME.keys()) + [x for x in all_objs if x != o]
        ref = rng.choice(ref_choices)
        refn = rng.choice(CLEAN_CONT_NAME[ref] if ref in CLEAN_CONT_NAME else CLEAN_OBJ_NAME[ref])
        ref_dsl = ref
        side = rng.choice(["L", "R"])
        d = round(rng.uniform(3.0, 10.0), 1)
        tpool = [t for t in pool["rel_lr"] if ("左" in t or "left" in t.lower()) == (side == "L")]
        instr = rng.choice(tpool).format(o=oa, ref=refn, d=fmt(d)) + ("。" if not rng.choice(pool["rel_lr"]).endswith(".") else "")
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, OFFSET_FROM({ref_dsl}, {fmt(-d if side == 'L' else d)}, 0))"
        return instr, dsl
    if kind == "abs_direct":
        x = round(rng.uniform(-30, 32), 1); y = round(rng.uniform(-14, 16), 1)
        instr = rng.choice(pool["abs_direct"]).format(o=oa, x=fmt(x), y=fmt(y))
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, ABS({fmt(x)}, {fmt(y)}))"
        return instr, dsl
    c = rng.choice(list(CLEAN_CONT_NAME.keys()))
    instr = rng.choice(pool["inside"]).format(o=oa, c=rng.choice(CLEAN_CONT_NAME[c]))
    dsl = f"PICK({arm}, {o}, 0)\nPLACE_IN({arm}, {c})"
    return instr, dsl


def make_row(rng, kind, pool, prefix_id):
    objs, pos, u_scene = make_scene(rng)
    if kind == "inside":
        o = rng.choice(objs); oa = rng.choice(CLEAN_OBJ_NAME[o]); c = rng.choice(list(CLEAN_CONT_NAME.keys()))
        arm = _arm_for(pos[o][0])
        instr = rng.choice(pool["inside"]).format(o=oa, c=rng.choice(CLEAN_CONT_NAME[c]))
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_IN({arm}, {c})"
    elif kind == "rel_lr":
        o = rng.choice(objs); oa = rng.choice(CLEAN_OBJ_NAME[o]); arm = _arm_for(pos[o][0])
        ref_pool = list(CLEAN_CONT_NAME.keys()) + [x for x in objs if x != o]
        ref = rng.choice(ref_pool)
        refn = rng.choice(CLEAN_CONT_NAME[ref] if ref in CLEAN_CONT_NAME else CLEAN_OBJ_NAME[ref])
        side = rng.choice(["L", "R"])
        d = round(rng.uniform(3.0, 11.0), 1)
        tpool = [t for t in pool["rel_lr"] if ("左" in t or "left" in t.lower()) == (side == "L")]
        instr = rng.choice(tpool).format(o=oa, ref=refn, d=fmt(d))
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, OFFSET_FROM({ref}, {fmt(-d if side == 'L' else d)}, 0))"
    elif kind == "rel_fb":
        o = rng.choice(objs); oa = rng.choice(CLEAN_OBJ_NAME[o]); arm = _arm_for(pos[o][0])
        ref = rng.choice(list(CLEAN_CONT_NAME.keys()))
        refn = rng.choice(CLEAN_CONT_NAME[ref])
        is_front = rng.random() < 0.5  # front -> towards -y -> dy<0
        d = round(rng.uniform(3.0, 10.0), 1)
        cands = [t for t in pool["rel_fb"] if REL_FB_DIR[t] == is_front]
        assert cands, f"no template for front={is_front}"
        instr = rng.choice(cands).format(o=oa, ref=refn, d=fmt(d))
        dy = -d if is_front else d
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, OFFSET_FROM({ref}, 0, {fmt(dy)}))"
    elif kind == "handoff_lr":
        # pick an object, L->R
        o = rng.choice(objs)
        ox = pos[o][0]
        # handoff L->R defined for any object by explicit instruction "左臂..." overrides default
        oa = rng.choice(CLEAN_OBJ_NAME[o])
        x = round(rng.uniform(-8.0, 36.0), 1); y = round(rng.uniform(-13.0, 15.0), 1)
        instr = rng.choice(pool["handoff_lr"]).format(o=oa, x=fmt(x), y=fmt(y))
        dsl = f"PICK(L, {o}, 0)\nHANDOFF_TO_R(L, R)\nPLACE_AT(R, {o}, ABS({fmt(x)}, {fmt(y)}))"
    elif kind == "handoff_rl":
        o = rng.choice(objs); oa = rng.choice(CLEAN_OBJ_NAME[o])
        x = round(rng.uniform(-36.0, 8.0), 1); y = round(rng.uniform(-13.0, 15.0), 1)
        instr = rng.choice(pool["handoff_rl"]).format(o=oa, x=fmt(x), y=fmt(y))
        dsl = f"PICK(R, {o}, 0)\nHANDOFF_TO_L(R, L)\nPLACE_AT(L, {o}, ABS({fmt(x)}, {fmt(y)}))"
    elif kind == "area":
        o = rng.choice(objs); oa = rng.choice(CLEAN_OBJ_NAME[o]); arm = _arm_for(pos[o][0])
        a = rng.choice(["left_area", "right_area"])
        instr = rng.choice(pool["area"]).format(o=oa, z=rng.choice(AREA_CLEAN[a]))
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, AREA({a}))"
    elif kind == "abs_direct":
        o = rng.choice(objs); oa = rng.choice(CLEAN_OBJ_NAME[o]); arm = _arm_for(pos[o][0])
        x = round(rng.uniform(-28.0, 34.0), 1); y = round(rng.uniform(-14.0, 16.0), 1)
        instr = rng.choice(pool["abs_direct"]).format(o=oa, x=fmt(x), y=fmt(y))
        dsl = f"PICK({arm}, {o}, 0)\nPLACE_AT({arm}, {o}, ABS({fmt(x)}, {fmt(y)}))"
    elif kind == "two_step":
        o1, o2 = rng.sample(objs, 2)
        p1, l1 = _core_sub(rng, pool, o1, objs, pos)
        p2, l2 = _core_sub(rng, pool, o2, objs, pos)
        instr = rng.choice(TWO_CONN).format(p1=p1.rstrip("。"), p2=p2.rstrip("。"))
        dsl = l1 + "\n" + l2
    else:
        raise ValueError(kind)
    user = u_scene + "Instruction: " + instr
    return dict(id=f"{prefix_id}_{rng.getrandbits(40):x}", category=kind, instruction=instr, user=user, dsl=dsl)


CORE_KINDS = ["inside", "rel_lr", "handoff_lr", "area", "abs_direct", "two_step"]
NEW_KINDS = ["rel_fb", "handoff_rl"]


def build_fixed_suite(n_compo=300, n_tpl=300, n_new=200, n_newskill_train_probe=120):
    """Fixed isolated Exam sets generated once from dedicated seeds; strict overlap checks vs training."""
    # Exam A: core templates (seen in SFT) with fresh instruction & user strictly disjoint from deterministic SFT set
    sft_ref = build_sft_core(4800, seed=20270110)
    sft_ins_set = set(r["instruction"] for r in sft_ref)
    sft_user_set = set(r["user"] for r in sft_ref)
    rng_a = random.Random(20270101)
    exam_a = []
    guard = 0
    while len(exam_a) < n_compo and guard < n_compo * 50:
        guard += 1
        k = CORE_KINDS[len(exam_a) % len(CORE_KINDS)]
        r = make_row(rng_a, k, POOL_CORE_SFT, "exA")
        if r["instruction"] in sft_ins_set or r["user"] in sft_user_set:
            continue
        exam_a.append(r)
    assert len(exam_a) == n_compo
    # Exam B: completely held-out core paraphrase templates
    exam_b = []
    rng_b = random.Random(20270202)
    kb = list(POOL_CORE_HELDOUT.keys())
    for i in range(n_tpl):
        # map heldout pool key to generator kind
        k = {"inside": "inside", "rel_lr": "rel_lr", "handoff_lr": "handoff_lr", "area": "area", "abs_direct": "abs_direct"}[kb[i % len(kb)]]
        exam_b.append(make_row(rng_b, k, POOL_CORE_HELDOUT, "exB"))
    # Exam C: new skills held-out templates (never used for training)
    exam_c = []
    rng_c = random.Random(20270303)
    for i in range(n_new):
        if i % 2 == 0:
            exam_c.append(make_row(rng_c, "rel_fb", NEW_SKILL_HELDOUT_TPL, "exC"))
        else:
            exam_c.append(make_row(rng_c, "handoff_rl", NEW_SKILL_HELDOUT_TPL, "exC"))
    return dict(ExamA_CompNew=exam_a, ExamB_NewTpl=exam_b, ExamC_NewSkillTpl=exam_c)


def build_sft_core(n_total=4800, seed=20270110):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n_total:
        k = CORE_KINDS[len(rows) % len(CORE_KINDS)]
        rows.append(make_row(rng, k, POOL_CORE_SFT, "sft0"))
    return rows


def build_newskill_teaching(n_total=900, seed=20270404, exclude_instrs=None, exclude_users=None):
    """Teaching demonstrations for new skills using NEW_SKILL_SFT_TPL (disjoint from ExamC heldout templates)."""
    rng = random.Random(seed)
    ex_i = set(exclude_instrs or [])
    ex_u = set(exclude_users or [])
    rows = []
    guard = 0
    while len(rows) < n_total and guard < n_total * 30:
        guard += 1
        k = NEW_KINDS[len(rows) % len(NEW_KINDS)]
        r = make_row(rng, k, NEW_SKILL_SFT_TPL, "newskill")
        if r["instruction"] in ex_i or r["user"] in ex_u:
            continue
        rows.append(r)
    assert len(rows) == n_total
    return rows


def verify_labels(rows, maps):
    seen_u = set()
    for r in rows:
        assert r["user"] not in seen_u, f"duplicate user row in set: {r['id']}"
        seen_u.add(r["user"])
        tids = A.encode_dsl_atomic(r["dsl"], maps)
        # 1) exact roundtrip via official evaluator
        m = A.eval_atomic(tids, r["dsl"], maps)
        assert m["exact_ok"], (r["dsl"], m)
        # 2) FSM accepts every token & lands in done state
        g = A.AtomicGrammar(maps)
        for t in tids:
            assert t in g.legal_tids(), f"FSM rejected token {t} for {r['dsl']}"
            g.feed(t)
        assert g.done and not g.error, f"FSM not cleanly done for {r['dsl']}, error={g.error}"
        # 3) strict template decontamination if tagged
    return True
