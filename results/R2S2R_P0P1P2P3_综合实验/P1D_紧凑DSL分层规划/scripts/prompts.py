# -*- coding: utf-8 -*-
"""Prompt builders shared by A/B/C groups."""

def scene_block(task):
    ip = task["initial_pos"]
    y = ip["yellow_block"]; o = ip["orange_block"]; b = ip["white_basket"]
    return (
        "场景坐标约定：\n"
        "- 桌面为 z=0；x 正方向为画面右侧，y 正方向为画面上方/后方（远离观察者），z 向上。\n"
        "- 因此：画面左侧 = x 减小，画面右侧 = x 增大；前方 = 画面下方 = y 减小；后方 = 画面上方 = y 增大。\n"
        "- 左臂 L 基座在 (-0.50, 0, 0)，右臂 R 基座在 (0.60, 0, 0)；通常左侧物体由 L 臂抓，右侧物体由 R 臂抓；白篮内部偏左用 L，偏右用 R。\n"
        "- 当前场景物体（中心为世界坐标，单位 m）：\n"
        f"  yellow_block（黄色积木）：中心 ({y[0]:.4f}, {y[1]:.4f}, {y[2]:.4f})，尺寸 长x=0.0466、宽y=0.0560、高z=0.0514 m。\n"
        f"  orange_block（橙色积木）：中心 ({o[0]:.4f}, {o[1]:.4f}, {o[2]:.4f})，尺寸 长x=0.0596、宽y=0.0572、高z=0.0550 m。\n"
        f"  white_basket（白色篮子）：底面中心 ({b[0]:.4f}, {b[1]:.4f})，外尺寸 0.3304(x) x 0.3896(y) x 0.1000(z) m，壁厚 0.005 m，开口向上，可放入积木。\n"
    )


def build_prompt_a(task):
    return (
        "你是机器人上层任务规划器。请把下面的自然语言任务转成一份详细的长 JSON 计划。\n\n"
        + scene_block(task) +
        "\n任务指令：" + task["instruction"] + "\n\n"
        "严格只输出一个 JSON 对象（不要 Markdown 围栏，不要额外文字），字段如下：\n"
        "{\n"
        '  "plan_zh": "至少 80 字的中文详细计划说明，逐条解释先做什么、再做什么、每步目标在哪里",\n'
        '  "scene_analysis": "至少 40 字的中文场景分析，说明物体位置、可用机械臂及目标选择理由",\n'
        '  "steps": [\n'
        "    {\n"
        '      "step": 1,\n'
        '      "action": "pick_and_place",\n'
        '      "arm": "L 或 R",\n'
        '      "object": "yellow_block 或 orange_block",\n'
        '      "target_type": "container 或 relative 或 absolute",\n'
        '      "container": "target_type 为 container 或 relative 时填参考物体 ID（如 white_basket、yellow_block、orange_block），absolute 时填 null",\n'
        '      "relation": "container 时填 inside；relative 时填 left、right、front、back 之一；absolute 时填 null",\n'
        '      "offset_cm": 数字（container 填 0；relative 填间隙厘米数；absolute 填 0）,\n'
        '      "target_xy_m": [x, y] 或 null（仅 absolute 时填桌面目标中心米坐标，其它填 null）,\n'
        '      "arm_choice_reason": "一句话说明为什么选择该机械臂",\n'
        '      "explanation": "一句话说明这一步如何完成"\n'
        "    }\n"
        "  ],\n"
        '  "overall_note": "一句补充注意事项"\n'
        "}\n\n"
        "规则：\n"
        "1. 每个 step 表示一次完整的“抓取某物体并放到目标点”；涉及两个物体的任务按指令顺序写两个 step。\n"
        "2. relative 语义：把物体整体放到参考物体该方向的外侧，物体最近面与参考物外边界之间留 offset_cm 厘米间隙。"
        "left/right 沿 x 轴（参考物左侧/右侧外壁），front 沿 y 减小方向，back 沿 y 增大方向；"
        "参考物是黄色/橙色积木且正是被移动物体时，参考位置指它的初始位置。\n"
        "3. container 语义：把物体放进白色篮子内部；机械臂侧别会自动选安全投放点。涉及 left/right/front/back 相对位置时，target_type 必须填 relative 并填好 container/relation/offset_cm，不要改用 absolute 自行换算。\n"
        "4. absolute 语义：x,y 是桌面目标处物体中心的米坐标。\n"
        "5. 请把文字说明写得详细完整（plan_zh、scene_analysis、每步理由与解释都不要省略）。\n"
    )


def build_prompt_b(task):
    return (
        "你是机器人上层任务规划器。请把下面的自然语言任务翻译成紧凑 DSL 动作原语。\n\n"
        + scene_block(task) +
        "\n任务指令：" + task["instruction"] + "\n\n"
        "可用命令（每条命令独占一行）：\n"
        "PICK(arm=L|R, obj=<yellow_block|orange_block>, jaw=<角度，可省略>)\n"
        "PLACE_IN(arm=L|R, container=white_basket)\n"
        "PLACE_AT(arm=L|R, rel=<left|right|front|back>:<white_basket|yellow_block|orange_block>, off=<厘米数>)\n"
        "PLACE_XY(arm=L|R, x=<米>, y=<米>)\n\n"
        "规则：\n"
        "- 每个 PICK 后必须紧跟同一 arm 的一条放置命令（PLACE_IN / PLACE_AT / PLACE_XY）；两个物体时按任务顺序输出两组 PICK+放置。\n"
        "- PLACE_IN：把刚抓起的物体放进白色篮子内部。\n"
        "- PLACE_AT：rel=方向:参考物，把刚抓起的物体整体放到参考物该方向的外侧；off 是物体最近面与参考物外边界之间的间隙厘米数。"
        "left/right 沿 x 轴，front 沿 y 减小方向，back 沿 y 增大方向；参考物就是被移动物体本身时，指它的初始位置。\n"
        "- PLACE_XY：绝对桌面目标，x,y 为物体中心米坐标。\n"
        "- jaw 默认 0 度，只有确实需要扭转夹爪时才写。\n"
        "- 参数必须写参数名，例如 PICK(arm=L, obj=yellow_block) 或 PLACE_AT(arm=L, rel=left:white_basket, off=5)，不要省略 arm= 或 obj=。\n"
        "- 严格只处理任务指令提到的物体，不要添加任务未要求的额外动作。\n\n"
        "输出示例（单物体放入篮子，共两行）：\n"
        "PICK(arm=L, obj=yellow_block)\n"
        "PLACE_IN(arm=L, container=white_basket)\n\n"
        "输出要求：只输出命令本身，每行一条，不要 Markdown 围栏，不要编号，不要解释或空行以外的任何文字。"
    )


def build_prompt_c(task):
    return (
        "你是双臂机器人底层运动执行器。请不使用逆运动学工具，直接根据几何关系给出实现下面任务的目标关节角轨迹。\n\n"
        + scene_block(task) +
        "\n任务指令：" + task["instruction"] + "\n\n"
        "机器人参数：\n"
        "- 初始 home 关节角（度）：L 臂 [-10, 85, -65, 0, 40, 0]；R 臂 [10, 85, -65, 0, 40, 0]。\n"
        "- 关节范围（度）：L1/R1 [-150,124]，L2/R2 [0,180]，L3/R3 [-170,0]，L4/R4 [-97,97]，L5/R5 [-70,70]，L6/R6 [-120,120]。\n"
        "- 夹爪取值：0 = 完全闭合，1 = 完全张开（最大开口约 7 cm）。\n"
        "- 执行方式：仿真从初始 home 位姿开始，依次平滑插值执行你给出的最多 4 个路径点，每个路径点保持 ticks 个控制周期（每周期 0.03 s）。\n\n"
        "严格只输出一个 JSON 对象（不要 Markdown 围栏，不要额外文字），格式：\n"
        "{\n"
        '  "plan_zh": "中文说明你打算如何通过关节运动完成抓取和放置",\n'
        '  "waypoints": [\n'
        '    {"q_deg": [L1,L2,L3,L4,L5,L6,Lgrip,R1,R2,R3,R4,R5,R6,Rgrip], "ticks": 80}\n'
        "  ]\n"
        "}\n"
        "要求：waypoints 为 1~4 个；每个 q_deg 恰好 14 个数字（前 7 个是左臂 6 关节角+左夹爪，后 7 个是右臂 6 关节角+右夹爪）；"
        "ticks 取 40~120；所有角度单位为度。请直接算出能到达积木并完成放置的关节角序列。"
    )
