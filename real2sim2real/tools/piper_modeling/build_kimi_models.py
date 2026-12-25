# -*- coding: utf-8 -*-
import json, os

base = r"C:\Users\tzh03\piper_extract_local"
outdir = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模"
sam = json.load(open(r"C:\Users\tzh03\piper_det_out\perception_summary.json", encoding="utf-8"))["tasks"]
qs = json.load(open(os.path.join(base, "joint_states_ep0.json")))
gem = json.load(open(os.path.join(outdir, "gemini_piper_models.json"), encoding="utf-8"))
idx = json.load(open(os.path.join(base, "extract_index.json"), encoding="utf-8"))
text_map = {it["task"]: (it["task_text"][0], it["length"]) for it in idx if it["episode"] == "episode_000000"}

# Kimi's independent semantic/structural scene model per task.
# Geometry: s0 pixel bboxes taken from verified DINO+SAM3 masks on episode 0.
models = {
 "fold_the_towel": {
   "key": "towel",
   "task_zh": "双臂协作把蓝色毛巾对折：将底边折向顶边",
   "deformable": True,
   "objects": [
     {"id": "blue_towel", "role": "target", "color": "blue", "shape": "方形平铺毛巾（柔性布料）", "physical": "cloth", "size_note": "薄软织物，估计边长约 0.20-0.24 m"}
   ],
   "bimanual": {
     "left_arm": "在毛巾左侧配合右夹爪夹住对应角/边，协同抬起并向对折方向运动",
     "right_arm": "与左臂对称配合夹住底边两端，将底边带向顶边完成对折"
   },
   "phases": [
     {"name": "初始摊平与夹爪定位", "frac": [0.0, 0.30], "evidence": "夹爪行程从闭合(约0)张开到约90-100，移动到毛巾两侧"},
     {"name": "夹住底边并抬升", "frac": [0.35, 0.50], "evidence": "s1(35%)蓝毛巾宽211px高193px，双臂张开在两侧准备；50%起左右夹爪行程同时降到约0（闭拢夹布）"},
     {"name": "对折翻折与放下", "frac": [0.50, 0.85], "evidence": "夹爪闭合段 L:0.50-0.74, R:0.49-0.74，期间底边被带向顶边"},
     {"name": "松手撤离完成", "frac": [0.85, 1.0], "evidence": "s3(90%)蓝毛巾已折叠为扁长条，双臂松爪（gripA/gripB 升到约70度行程）"}
   ],
   "goal_predicate": "折叠后毛巾外接框沿折叠方向的长度比 < 0.55（对折），且双臂夹爪张开脱离毛巾",
   "outcome_note": "s0 毛巾像素框 [301,96,512,287]（宽211高191），s3 变为 [306,104,492,188]（宽186高84）：高度缩至 0.44 倍且位置留在原毛巾上半部（y 104-188），说明底边确实折向了顶边；面积从 34452 缩到 10122 px²（29.4%）。"
 },
 "fold_tshirt": {
   "key": "tshirt",
   "task_zh": "双臂把灰色T恤先对折一次，再对折一次成紧凑矩形",
   "deformable": True,
   "objects": [
     {"id": "grey_tshirt", "role": "target", "color": "grey", "shape": "平铺短袖T恤（有袖子轮廓）", "physical": "cloth", "size_note": "铺开后像素宽 482、高 433，估计衣身宽约 0.45-0.55 m"},
     {"id": "left_white_cable", "role": "cable_not_manipulated", "color": "white", "shape": "左臂白色线缆", "physical": "part_of_robot", "size_note": "属于机械臂随附线缆，不应作为操作目标"}
   ],
   "bimanual": {
     "left_arm": "夹住左侧衣角/袖口，参与第一次和第二次对折",
     "right_arm": "夹住右侧衣角/袖口，参与第一次对折，并在后段（夹爪闭合段 B:0.83-0.94）完成末端整理"
   },
   "phases": [
     {"name": "初始摊平", "frac": [0.0, 0.25], "evidence": "s0 T恤平铺铺满中部，双臂在两侧"},
     {"name": "第一次对折", "frac": [0.25, 0.65], "evidence": "左右夹爪闭合段高度重合 A:0.30-0.65, B:0.31-0.64"},
     {"name": "第二次对折成紧凑块", "frac": [0.65, 1.0], "evidence": "右臂在 0.83-0.94 再次闭爪整理；s3 面积缩到 19.9%"}
   ],
   "goal_predicate": "折叠后外接面积 / 初始外接面积 < 0.30，且形状呈紧凑矩形",
   "outcome_note": "s0 像素面积 165724 px²、s3 为 32986 px²，缩小到 19.9%（两次对折理论面积约 25%，考虑到边缘不规则，吻合良好）；外接框从 [107,46,589,479] 变为 [118,48,413,285]。"
 },
 "hand_blue_box": {
   "key": "handbox",
   "task_zh": "左夹爪拿起蓝色盒子，递给右夹爪，再由右夹爪放到桌面上",
   "deformable": False,
   "objects": [
     {"id": "blue_box", "role": "target", "color": "blue", "shape": "长方形敞口塑料盒", "physical": "rigid_container", "size_note": "像素框 100x147，按盒宽约 0.10 m 估计长约 0.15 m、高约 0.04-0.05 m"}
   ],
   "bimanual": {
     "left_arm": "先从桌面抓起蓝盒并抬到空中交接位置（闭爪行程 30%-57%）",
     "right_arm": "在空中接住左臂递来的蓝盒（闭爪行程 57%-88%），再放到桌面右侧并松开"
   },
   "phases": [
     {"name": "左臂接近并抓蓝盒", "frac": [0.19, 0.35], "evidence": "左夹爪在 0.30 闭拢并保持到 0.57"},
     {"name": "空中递交（交接）", "frac": [0.50, 0.60], "evidence": "左爪在 0.57 张开（gripA 从 7.7 升到 90.5），右爪恰在 0.57 闭拢（gripB 约 8.9）——交接窗口严丝合缝"},
     {"name": "右臂持盒移动到右侧", "frac": [0.60, 0.88], "evidence": "右夹爪闭合段 0.57-0.88，s2(65%) 盒已被右臂持到中部偏右"},
     {"name": "右臂放下并松爪", "frac": [0.88, 1.0], "evidence": "0.88 后右爪张开到约 96，蓝盒留在桌面右侧"}
   ],
   "goal_predicate": "蓝盒最终静止在桌面右侧（质心 u > 440 px 或世界 x 相对初始右移 > 0.15 m），且左右夹爪均松开不接触蓝盒",
   "outcome_note": "蓝盒质心从 (291,264) 移到 (497,253)，右移 206 px（约 20 cm），终态在桌面右侧静止。"
 },
 "move_basket_together": {
   "key": "movebasket",
   "task_zh": "双臂从相对两侧抓住黄色篮子，一起抬起，搬到桌面右侧并轻轻放下",
   "deformable": False,
   "objects": [
     {"id": "yellow_basket", "role": "target", "color": "yellow/tan", "shape": "圆形藤编空心篮", "physical": "rigid_container", "size_note": "直径像素约 175 px，估计外径约 0.18-0.20 m、高约 0.06-0.07 m"}
   ],
   "bimanual": {
     "left_arm": "抓篮子左侧外沿，同步抬升和搬运",
     "right_arm": "抓篮子右侧外沿，与左臂同步抬升、右移并放下"
   },
   "phases": [
     {"name": "张开接近篮沿", "frac": [0.22, 0.40], "evidence": "双臂夹爪从约 0 张开到 90-100 并下移靠近篮沿"},
     {"name": "双侧同抓与同步搬运", "frac": [0.41, 0.87], "evidence": "左右夹爪闭合段完全重合 A:0.41-0.87, B:0.42-0.87（同步抓持的量化铁证）"},
     {"name": "轻放并松开", "frac": [0.87, 1.0], "evidence": "0.87 后夹爪同时张开到约 88-99，篮子落于桌面右侧"}
   ],
   "goal_predicate": "黄篮质心相对初始右移 > 0.15 m（像素 dx > 150），且篮子倾覆角度小（保持水平）、双臂已松开",
   "outcome_note": "黄篮质心从 x≈193 移到 x≈481（SAM3 dx=+288 px，约右移 0.28-0.30 m），y 几乎不变（dy=+7.7 px），与‘搬到桌面右侧’完全一致。"
 },
 "put_block_in_bag": {
   "key": "bag",
   "task_zh": "左夹爪提起白色袋子并保持袋口张开，右夹爪捡起蓝色积木放进袋子里",
   "deformable": True,
   "objects": [
     {"id": "white_bag", "role": "goal_container_and_held_tool", "color": "white", "shape": "带提手购物袋（带卡通印花）", "physical": "soft_bag_container", "size_note": "像素宽约 370（贴左边缘有裁剪），估计袋身宽约 0.30 m；兼具目标容器与被左臂撑开工具双重角色"},
     {"id": "blue_block", "role": "target", "color": "blue", "shape": "蓝色异形小积木（T/凸字形）", "physical": "rigid_block", "size_note": "像素外接约 72x67 px，估计约 0.06 x 0.055 x 0.035 m"}
   ],
   "bimanual": {
     "left_arm": "先提起白色袋子的袋口并一直保持撑开（夹爪闭合段 0.43-1.00，一直持续到 episode 结束）",
     "right_arm": "在左臂撑开袋口后，从右侧抓起蓝积木（s1 时蓝块还在原位），移动并投入袋内，最后松爪（gripB 在 s3 回到 99.6 张开）"
   },
   "phases": [
     {"name": "左臂抓袋并提起撑开", "frac": [0.16, 0.43], "evidence": "s1(35%) 左夹爪 gripA=82.4（张开提袋手柄/边缘），蓝块仍停在 (531,314) 未动"},
     {"name": "右臂抓蓝块并移向袋口", "frac": [0.35, 0.65], "evidence": "左爪在 0.43 闭拢并持续保持到 1.0；s2(65%) 蓝块已不在原位，右爪 gripB=60.4（持物/移动中）"},
     {"name": "投块入袋与右臂松爪", "frac": [0.65, 1.0], "evidence": "s3(90%) 袋内下沿可见蓝色块，右爪已张开到 99.6，左爪仍闭持（-2.9）维持袋口"}
   ],
   "goal_predicate": "蓝块质心落入白袋开口内部 XY 区域且高度低于袋口上沿（被袋容纳），左臂保持提袋或按任务要求，右臂已脱离",
   "outcome_note": "蓝块 s0/s1 均在 (531,314) 未动，s2/s3 进入袋内（开放词汇检测器在 s3 把袋面蓝色卡通印花误识别为蓝块，说明块已离开原位置、遮挡增大）。"
 },
 "put_block_in_box": {
   "key": "box",
   "task_zh": "左夹爪打开橙色盒子的盖子，右夹爪捡起红色积木放进盒子里面",
   "deformable": False,
   "objects": [
     {"id": "orange_box_body", "role": "goal_container", "color": "orange", "shape": "敞口后可见的橙色方盒身", "physical": "rigid_container", "size_note": "闭合总外接像素 216x154，盒身估计约 0.20 x 0.14 x 0.09 m"},
     {"id": "orange_box_lid", "role": "articulated_or_removable_cover", "color": "orange", "shape": "带提手的独立橙盒盖（需被移除）", "physical": "rigid_lid", "size_note": "尺寸略大于盒身，s3 被左臂移到左上角 (x≈4..200, y≈58..177)"},
     {"id": "red_block", "role": "target", "color": "red", "shape": "红色小长方体块", "physical": "rigid_block", "size_note": "像素宽约 37，估计约 0.032 x 0.035 x 0.05 m"}
   ],
   "bimanual": {
     "left_arm": "先打开并移走橙盒的盖子（s1 左爪在盒上方操作，s2 盖子已被掀起移向左上），最后闭爪停在左侧",
     "right_arm": "在盖子打开后抓起红色积木（s2 红块仍在原处偏右、右臂靠近），放入敞口的橙盒身内"
   },
   "phases": [
     {"name": "左臂开盖", "frac": [0.15, 0.53], "evidence": "s1(35%) 左爪在橙盒盖上方；s2(65%) 盒盖已与盒身分离并被移到左上（两个橙色连通域）"},
     {"name": "右臂抓红块并放入盒", "frac": [0.50, 1.0], "evidence": "s3(90%) 敞口橙色盒身内可见红色积木，右臂在盒口上方收尾"}
   ],
   "goal_predicate": "盒盖不再覆盖盒口，且红块质心落入橙盒身内部 XY 区域、高度低于盒口平面",
   "outcome_note": "盒身 s0→s3 中心几乎不动（SAM3 dx=+3.0, dy=+23.4 px，仅约 2.4 cm），左移 ~200 px 的是被拿走的盒盖；红块进入盒身内。纯颜色跟踪若只跟最大橙色连通域，会误把盖子当成盒子（报出 -214 px 假位移）。"
 },
 "put_block_inside_basket": {
   "key": "basket2",
   "task_zh": "左夹爪捡起黄色积木放进中央大白篮子，右夹爪捡起橙色积木放进同一个篮子",
   "deformable": False,
   "objects": [
     {"id": "white_basket", "role": "goal_container", "color": "white", "shape": "长方形带提孔大塑料篮", "physical": "rigid_container", "size_note": "像素框约 299x350，估计约 0.28 x 0.33 m、高 0.10 m"},
     {"id": "yellow_block", "role": "target_left", "color": "yellow", "shape": "黄色小方块", "physical": "rigid_block", "size_note": "约 0.03-0.04 m 边长小立方块，位于白篮左侧"},
     {"id": "orange_block", "role": "target_right", "color": "orange", "shape": "橙色小方块", "physical": "rigid_block", "size_note": "约 0.03-0.04 m 边长小立方块，位于白篮右侧"}
   ],
   "bimanual": {
     "left_arm": "捡起左侧黄色积木放入白篮（s1 左爪张开 99.6 就位，s2 黄块已被提到篮口上方 (310,141) 附近，gripA=37.5 夹持方块）",
     "right_arm": "捡起右侧橙色积木放入同一白篮（s2/s3 右爪 gripB≈38 夹持橙块，s3 橙块已位于篮内偏右上位置）"
   },
   "phases": [
     {"name": "左臂先抓黄块", "frac": [0.10, 0.45], "evidence": "左夹爪在 s1(36%) 张开接近黄块，s2(65%) 黄块已在篮子上空、左爪行程约 37.5（夹持小方块的特征值）"},
     {"name": "右臂后抓橙块放入", "frac": [0.35, 1.0], "evidence": "s3(90%) 黄块已在篮内左中部 (366,237)，橙块在篮内右上方 (442,180) 由右臂送入"}
   ],
   "goal_predicate": "黄块与橙块质心同时落入白篮内部 XY 范围且 z 低于篮沿高度",
   "outcome_note": "黄块从篮外左侧 (139,215) 移入篮内 (366,237)，位移 +222 px；橙块从篮外右侧 (598,238) 移到篮内/篮口右上方 (442,180)。白篮基本不动（位移 12 px）。"
 },
 "put_bread_inside_the_basket_new": {
   "key": "bread",
   "task_zh": "左夹爪扶住篮子，右夹爪把面包放进篮子里",
   "deformable": False,
   "objects": [
     {"id": "yellow_basket", "role": "goal_container_stabilized", "color": "yellow/tan", "shape": "圆形藤编空心篮", "physical": "rigid_container", "size_note": "直径约 0.18-0.20 m，与 movebasket 中篮子同款"},
     {"id": "bread", "role": "target", "color": "golden_brown", "shape": "长条形/椭圆面包", "physical": "rigid_ellipsoid_like", "size_note": "估计约 0.11 x 0.06 x 0.05 m，位于篮子右侧"}
   ],
   "bimanual": {
     "left_arm": "伸入并扶住黄篮一侧外沿固定篮子（夹爪从 0.48 起闭拢到约 6.4 并保持到结束）",
     "right_arm": "在左臂扶稳篮子后，抓起右侧面包（s2 右爪 gripB=49.6 持面包）放入篮内并松手（s3 gripB 回到 99.6）"
   },
   "phases": [
     {"name": "左臂接近扶篮、右臂接近面包", "frac": [0.22, 0.48], "evidence": "s1(35%) 左爪张开 84.4 在篮沿，右爪张开 95.2 在面包处"},
     {"name": "左臂固定篮子 + 右臂抓面包", "frac": [0.48, 0.75], "evidence": "左夹爪闭合段 0.48-1.00（持续扶篮到结束），s2(65%) 面包已被右臂拿起"},
     {"name": "面包入篮、右手撤离", "frac": [0.75, 1.0], "evidence": "s3(90%) 面包在黄篮内部，右爪张开到 99.6，左爪仍扶篮（gripA=6.4）"}
   ],
   "goal_predicate": "面包质心位于黄篮内部 XY 范围且低于篮沿高度；黄篮整体位移保持很小（证明是被扶住而非一起拖走）",
   "outcome_note": "黄篮 s0→s3 位移仅 14 px（约 1.4 cm），而同款黄篮在 movebasket 任务中位移达 288 px——同样物体在不同任务中位移差 20 倍，定量验证了左臂‘扶住篮子’的语义。"
 }
}

# attach verified SAM3 s0 bboxes and centers
for t, m in models.items():
    tracks = sam[t]["tracks"]
    for o in m["objects"]:
        oid = o["id"]
        lookup = "orange_box" if oid == "orange_box_body" else oid
        if oid == "orange_box_lid":
            o["s0_note"] = "s0 与盒身闭合重叠，共享 orange_box 外接框"
            o["s0_bbox_sam3"] = tracks["orange_box"]["s0"]["bbox"]
            continue
        if oid == "left_white_cable":
            continue
        if lookup in tracks:
            o["s0_bbox_sam3"] = [round(x,1) for x in tracks[lookup]["s0"]["bbox"]]
            o["s0_center_uv"] = [round(tracks[lookup]["s0"]["u"],1), round(tracks[lookup]["s0"]["v"],1)]
    task_text, length = text_map[t]
    m["task_text_en"] = task_text
    m["episode0_length_frames"] = length
    m["episode0_fps"] = 30

out = {
    "model_author": "Kimi (scene structure/roles/phases authored from visual inspection + official instruction + proprioceptive gripper timing; s0 pixel boxes from visually verified DINO+SAM3 masks)",
    "tasks": models,
    "comparison_with_gemini_notes": {
        "arms_visible_at_s0": "客观黑色机械臂像素计数（左边缘 x<100、右边缘 x>540，阈值300px）：8个任务里只有 tshirt 在 s0 左右臂都可见，其余7个任务仅左臂可见。Gemini medium 和 low 均答对 7/8，仅在 hand_blue_box 上把右边缘53像素的零星噪点判为右臂可见。Kimi 早期若凭印象说‘8任务s0双臂都可见’是错的，以像素证据为准。",
        "bag_white_bag_role": "Gemini 把 white_bag 标为 goal_container，官方指令证实这是对的（蓝块最终放进袋子）；但白袋还需要左臂全程撑开（goal_container + 被持工具双重角色），Kimi 模型用复合角色显式表达这一点，对规划更有用。",
        "orange_box_lid": "Gemini 只建了单个 orange_box 刚体；真实任务左臂要拿掉的是独立盒盖（put_block_in_box）。Kimi 模型把盒身(orange_box_body)与可移除盒盖(orange_box_lid)拆开建模，并标记盒身基本不动、盖被移到左上。",
        "size_estimates_cm": "Gemini 对部分尺寸偏大（蓝毛巾给 30x30cm，像素 211x191 对应约 21x19cm@1mm/px；蓝块宽给 6cm，红块宽给 6.4cm，红块像素仅 37px 宽约 3.2cm——Gemini 把红块 bbox 高 61px 或透视高估进了尺寸，6.4x3.2x3.2 也提示它把一个维度读大了一倍）。Gemini 对蓝盒(16x10cm)、白篮(32x23cm)、面包(12x6x5cm)的尺寸估计比较合理。"
    }
}
json.dump(out, open(os.path.join(outdir, "kimi_piper_models.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved kimi_piper_models.json with", len(models), "tasks")
