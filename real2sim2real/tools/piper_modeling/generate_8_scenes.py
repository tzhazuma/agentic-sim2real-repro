# -*- coding: utf-8 -*-
import json, math, os, shutil, sys
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
import scene_lib as sl
FONT = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 14)

out_root = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
os.makedirs(out_root, exist_ok=True)
mesh_dst = os.path.join(out_root, "meshes")
os.makedirs(mesh_dst, exist_ok=True)
for fn in os.listdir(os.path.join(sl.BASE_LOCAL, "desc", "meshes")):
    if fn.lower().endswith(".stl"):
        shutil.copy2(os.path.join(sl.BASE_LOCAL, "desc", "meshes", fn), os.path.join(mesh_dst, fn))

sam = json.load(open(r"C:\Users\tzh03\piper_det_out\perception_summary.json", encoding="utf-8"))["tasks"]
qs = json.load(open(os.path.join(sl.BASE_LOCAL, "joint_states_ep0.json")))
view = dict(sl.DEFAULT_VIEW)
fy = 240.0 / math.tan(math.radians(view["fovy_deg"])/2.0)
scale_mm_per_px_at_table = view["cz"] / fy * 1000.0
print(f"view scale on table z=0: {scale_mm_per_px_at_table:.3f} mm/px (cz={view['cz']}m, fovy={view['fovy_deg']}deg)")

tasks_info = [
    ("fold_the_towel", "towel", "01_fold_towel"),
    ("fold_tshirt", "tshirt", "02_fold_tshirt"),
    ("hand_blue_box", "handbox", "03_hand_blue_box"),
    ("move_basket_together", "movebasket", "04_move_basket_together"),
    ("put_block_in_bag", "bag", "05_put_block_in_bag"),
    ("put_block_in_box", "box", "06_put_block_in_box"),
    ("put_block_inside_basket", "basket2", "07_put_block_inside_basket"),
    ("put_bread_inside_the_basket_new", "bread", "08_put_bread_in_basket"),
]

manifest = {
    "说明": {
        "坐标系": "桌面为 z=0 平面；世界 X 指向顶视图右方，世界 Y 指向顶视图上（远离桌前沿白墙方向）；左右臂 base_link 底面贴在桌面 z=0 上。",
        "比例尺": f"相机顶视高度 cz={view['cz']}m, fovy={view['fovy_deg']}°, 桌面上约 {scale_mm_per_px_at_table:.2f} mm/px。此比例尺与双臂基座间距为近似初值（±15%），请用户确认实物尺寸后可直接修改 manifest 中 view 的 cz（改 cz 即等比改比例尺）或改物体尺寸。",
        "场景包含": "每场景 XML 含：绿色桌垫、上方白墙背景、真实网格的左右 PiPER 六自由度机械臂（含位置执行器和夹指内摩擦垫）、以及按任务重建的三维物体/容器（空心容器带四壁或圆环壁，橙盒含独立带把手盒盖）。",
        "待用户确认重点": [
            "1) 桌面在画面里覆盖的实际物理宽/高是多少厘米（对应像素比例尺是否准确）；",
            "2) 左右机械臂基座在桌面上的实际间距与朝向（当前左臂在 x=-0.42m 朝 +X，右臂在 x=+0.42m 朝 -X，y=0.05m）；",
            "3) 各容器/积木/织物的实际长宽高与颜色形状是否符合实物（尤其白袋暂按刚性敞口盒近似、毛巾和T恤暂按薄板刚体近似初始形貌）。"
        ]
    },
    "view": view,
    "tasks": {}
}

preview_dir = os.path.join(out_root, "预览对比图")
os.makedirs(preview_dir, exist_ok=True)

def obj_xy_size(t, name, h):
    tr = sam[t]["tracks"][name]["s0"]
    bb = tr["bbox"]
    cx, cy, sx, sy = sl.footprint_from_bbox_px(bb, h, view)
    return cx, cy, sx, sy, bb

summary_rows = []
for t, key, fid in tasks_info:
    objs_xml = []
    obj_meta = []
    trs = sam[t]["tracks"]

    def meta(name, role, pos, dims, note=""):
        obj_meta.append({"id": name, "role": role, "pos_m": [round(float(p),4) for p in pos],
                         "size_m": [round(float(d),4) for d in dims], "note": note})

    if key == "towel":
        cx, cy, sx, sy, bb = obj_xy_size(t, "blue_towel", 0.004)
        objs_xml.append(sl.free_box_xml("blue_towel", cx, cy, 0.0, sx, sy, 0.004, "0.10 0.38 0.68 1", mass=0.08))
        meta("blue_towel", "target(毛巾,刚体薄板近似初始态)", [cx, cy, 0.002], [sx, sy, 0.004], "柔性布料在MuJoCo中先用薄盒表示初始外形")
    elif key == "tshirt":
        cx, cy, sx, sy, bb = obj_xy_size(t, "grey_tshirt", 0.004)
        # T-shape compound body: torso + sleeves
        torso_w = sx*0.62; sleeve_w = (sx - torso_w)/2
        rgba = "0.52 0.53 0.54 1"
        g = [
            f'<geom type="box" size="{torso_w/2:.4f} {sy/2:.4f} 0.002" pos="0 0 0.002" rgba="{rgba}"/>',
            f'<geom type="box" size="{sleeve_w/2:.4f} {sy*0.20/2:.4f} 0.002" pos="{-(torso_w/2+sleeve_w/2):.4f} {sy*0.28:.4f} 0.002" rgba="{rgba}"/>',
            f'<geom type="box" size="{sleeve_w/2:.4f} {sy*0.20/2:.4f} 0.002" pos="{(torso_w/2+sleeve_w/2):.4f} {sy*0.28:.4f} 0.002" rgba="{rgba}"/>',
        ]
        objs_xml.append(f'<body name="grey_tshirt" pos="{cx:.4f} {cy:.4f} 0"><freejoint/><inertial pos="0 0 0.003" mass="0.15" diaginertia="0.001 0.001 0.001"/>{"".join(g)}</body>')
        meta("grey_tshirt", "target(T恤,复合薄板近似)", [cx, cy, 0.002], [sx, sy, 0.004])
    elif key == "handbox":
        cx, cy, sx, sy, bb = obj_xy_size(t, "blue_box", 0.045)
        # measured footprint is outer rim; shrink inner by wall thickness automatically in hollow_box_xml
        h = 0.045
        cx, cy, sx, sy = sl.footprint_from_bbox_px(trs["blue_box"]["s0"]["bbox"], h, view)
        objs_xml.append(sl.hollow_box_xml("blue_box", cx, cy, sx, sy, h, "0.06 0.34 0.72 1", wt=0.004, bt=0.004, mass=0.12))
        meta("blue_box", "target(敞口蓝塑料盒)", [cx, cy, h/2], [sx, sy, h], f"像素框 {bb}，尺寸随相机比例尺缩放")
    elif key == "movebasket":
        cx, cy, sx, sy, bb = obj_xy_size(t, "yellow_basket", 0.065)
        r = (sx+sy)/4.0
        h = 0.065
        cx, cy, sx, sy = sl.footprint_from_bbox_px(trs["yellow_basket"]["s0"]["bbox"], h, view)
        r = (sx+sy)/4.0
        objs_xml.append(sl.round_basket_xml("yellow_basket", cx, cy, r, h, "0.84 0.66 0.30 1"))
        meta("yellow_basket", "target(圆形藤编空心篮)", [cx, cy, h/2], [2*r, 2*r, h])
    elif key == "bag":
        cx, cy, sx, sy, bb = obj_xy_size(t, "white_bag", 0.08)
        # bag lying flat-ish at s0: model bag footprint with low side walls (0.06m) representing bag body (note approximation)
        h_bag = 0.06
        objs_xml.append(sl.hollow_box_xml("white_bag", cx, cy, sx*0.85, sy*0.85, h_bag, "0.92 0.92 0.92 1", wt=0.005, bt=0.004, mass=0.10))
        meta("white_bag", "goal_container(白袋,敞口刚性盒近似)", [cx, cy, h_bag/2], [sx*0.85, sy*0.85, h_bag], "真实白袋为柔性袋且左臂撑开；导出场景用刚性敞口盒近似几何尺寸，袋面卡通印花未贴图")
        bx, by, bsx, bsy, _ = obj_xy_size(t, "blue_block", 0.035)
        objs_xml.append(sl.free_box_xml("blue_block", bx, by, 0.0, bsx, bsy, 0.035, "0.05 0.34 0.76 1", mass=0.08))
        meta("blue_block", "target(蓝积木,盒形近似)", [bx, by, 0.0175], [bsx, bsy, 0.035], "实际略呈T/凸字异形块，尺寸取像素外接框")
    elif key == "box":
        cx, cy, sx, sy, bb = obj_xy_size(t, "orange_box", 0.085)
        h_body = 0.068
        # use slightly inset body footprint vs outer bbox (handles add px)
        objs_xml.append(sl.hollow_box_xml("orange_box_body", cx, cy, sx*0.90, sy*0.86, h_body, "0.98 0.50 0.16 1", wt=0.005, bt=0.004, mass=0.20))
        meta("orange_box_body", "goal_container(橙盒身)", [cx, cy, h_body/2], [sx*0.90, sy*0.86, h_body])
        # separate lid with handle on top, initially resting on box body
        lid_h = 0.010
        lid_z = h_body + 0.0005
        rgba = "0.99 0.56 0.20 1"
        lx, ly = sx*0.86, sy*0.82
        lid_geoms = (
            f'<geom name="lid_plate" type="box" size="{lx/2:.4f} {ly/2:.4f} {lid_h/2:.4f}" pos="0 0 {lid_h/2:.4f}" rgba="{rgba}" friction="1.4 0.05 0.01"/>'
            f'<geom name="lid_handle" type="box" size="{lx*0.28:.4f} 0.010 0.008" pos="0 0 {lid_h+0.008:.4f}" rgba="{rgba}" friction="1.6 0.05 0.01"/>'
        )
        objs_xml.append(f'<body name="orange_box_lid" pos="{cx:.4f} {cy:.4f} {lid_z:.4f}"><freejoint/><inertial pos="0 0 0.008" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>{lid_geoms}</body>')
        meta("orange_box_lid", "可分离盒盖(带把手)", [cx, cy, lid_z+0.01], [lx, ly, 0.026], "s0初始盖在盒身上；episode中左臂把盖移到左上")
        rx, ry, rsx, rsy, _ = obj_xy_size(t, "red_block", 0.05)
        objs_xml.append(sl.free_box_xml("red_block", rx, ry, 0.0, rsx, rsy, 0.05, "0.85 0.08 0.06 1", mass=0.06))
        meta("red_block", "target(红色积木)", [rx, ry, 0.025], [rsx, rsy, 0.05])
    elif key == "basket2":
        cx, cy, sx, sy, bb = obj_xy_size(t, "white_basket", 0.10)
        h = 0.10
        cx, cy, sx, sy = sl.footprint_from_bbox_px(trs["white_basket"]["s0"]["bbox"], h, view)
        objs_xml.append(sl.hollow_box_xml("white_basket", cx, cy, sx, sy, h, "0.90 0.90 0.90 1", wt=0.005, bt=0.005, mass=0.35))
        meta("white_basket", "goal_container(大白塑料篮)", [cx, cy, h/2], [sx, sy, h])
        yx, yy, ysx, ysy, _ = obj_xy_size(t, "yellow_block", 0.04)
        sz_y = float(np.clip((ysx+ysy)/2, 0.025, 0.055))
        objs_xml.append(sl.free_box_xml("yellow_block", yx, yy, 0.0, ysx, ysy, sz_y, "0.92 0.72 0.10 1", mass=0.06))
        meta("yellow_block", "target_left(黄积木)", [yx, yy, sz_y/2], [ysx, ysy, sz_y])
        ox, oy, osx, osy, _ = obj_xy_size(t, "orange_block", 0.04)
        sz_o = float(np.clip((osx+osy)/2, 0.025, 0.055))
        objs_xml.append(sl.free_box_xml("orange_block", ox, oy, 0.0, osx, osy, sz_o, "0.92 0.38 0.08 1", mass=0.06))
        meta("orange_block", "target_right(橙积木)", [ox, oy, sz_o/2], [osx, osy, sz_o])
    elif key == "bread":
        cx, cy, sx, sy, bb = obj_xy_size(t, "yellow_basket", 0.065)
        h = 0.065
        cx, cy, sx, sy = sl.footprint_from_bbox_px(trs["yellow_basket"]["s0"]["bbox"], h, view)
        r = (sx+sy)/4.0
        objs_xml.append(sl.round_basket_xml("yellow_basket", cx, cy, r, h, "0.84 0.66 0.30 1"))
        meta("yellow_basket", "goal_container(黄藤篮)", [cx, cy, h/2], [2*r, 2*r, h])
        # bread orientation from bbox aspect: bread elongated roughly diagonal; estimate yaw from principal axis of color mask
        im = np.array(Image.open(os.path.join(sl.BASE_LOCAL, f"{t}_episode_000000", "top_s0.jpg")).convert("RGB")).astype(int)
        R,G,B = im[:,:,0], im[:,:,1], im[:,:,2]
        x1,y1,x2,y2 = [int(round(v)) for v in trs["bread"]["s0"]["bbox"]]
        sub = (R[y1:y2+1, x1:x2+1] > 165) & (G[y1:y2+1, x1:x2+1] > 105) & (B[y1:y2+1, x1:x2+1] < 110)
        ys, xs = np.where(sub)
        if len(xs) > 30:
            pts_w = np.array([sl.camera_px_to_world_xy(x1+px, y1+py, 0.025, view) for px, py in zip(xs, ys)])
            c_mean = pts_w.mean(axis=0)
            cov = np.cov((pts_w - c_mean).T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            v1 = eigvecs[:, -1]
            yaw_deg = math.degrees(math.atan2(v1[1], v1[0]))
            # extents along principal axes
            rel = pts_w - c_mean
            proj1 = rel @ v1; proj2 = rel @ np.array([-v1[1], v1[0]])
            l1 = max(0.05, float(np.percentile(proj1, 98) - np.percentile(proj1, 2)))
            l2 = max(0.035, float(np.percentile(proj2, 98) - np.percentile(proj2, 2)))
            bcx, bcy = float(c_mean[0]), float(c_mean[1])
        else:
            bcx, bcy = cx + 0.20, cy; l1, l2, yaw_deg = 0.11, 0.06, 0.0
        objs_xml.append(sl.free_box_xml("bread", bcx, bcy, 0.0, l1, l2, 0.048, "0.88 0.64 0.28 1", mass=0.09, yaw_deg=yaw_deg, friction="1.4 0.05 0.01"))
        meta("bread", "target(面包,长方块近似外廓)", [bcx, bcy, 0.024], [l1, l2, 0.048], f"按像素主成分方向旋转 {yaw_deg:.1f}°")

    xml_str = sl.build_scene_xml(key, "\n    ".join(objs_xml), view=view, include_robots=True, robot_collidable=True)
    scene_path = os.path.join(out_root, f"{fid}.xml")
    open(scene_path, "w", encoding="utf-8").write(xml_str)

    m = mujoco.MjModel.from_xml_path(scene_path)
    d = mujoco.MjData(m)
    # set arms to episode 0 s0 joint angles
    st = qs[key]["q"]["s0"]["state"]
    for side, pref, slc in [("L", "L_", slice(0,6)), ("R", "R_", slice(7,13))]:
        for j in range(6):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}joint{j+1}")
            d.qpos[m.jnt_qposadr[jid]] = np.deg2rad(st[slc.start+j])
        gv = st[6] if side == "L" else st[13]
        stroke = float(np.clip(gv/100.0, 0, 1.0))*0.035
        for jn, sgn in [("joint7", 1), ("joint8", -1)]:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}{jn}")
            d.qpos[m.jnt_qposadr[jid]] = sgn*stroke
    mujoco.mj_forward(m, d)
    # settle 0.5s under gravity so initial objects rest stably on table
    r = mujoco.Renderer(m, width=640, height=480)
    r.update_scene(d, camera="topcam")
    top_img = r.render()
    r.update_scene(d, camera="persp")
    persp_img = r.render()

    real_top = Image.open(os.path.join(sl.BASE_LOCAL, f"{t}_episode_000000", "top_s0.jpg")).convert("RGB")
    comp = Image.new("RGB", (1920, 480))
    comp.paste(real_top, (0, 0))
    comp.paste(Image.fromarray(top_img), (640, 0))
    comp.paste(Image.fromarray(persp_img), (1280, 0))
    dr = ImageDraw.Draw(comp)
    dr.rectangle([0, 0, 1919, 24], fill=(0,0,0))
    dr.text((8, 4), f"{fid}  真实视频顶视 s0", font=FONT, fill=(0,255,255))
    dr.text((648, 4), "MuJoCo 建模场景 顶视（双臂赋 s0 真实关节角）", font=FONT, fill=(0,255,255))
    dr.text((1288, 4), "MuJoCo 建模场景 三维斜视", font=FONT, fill=(0,255,255))
    comp_path = os.path.join(preview_dir, f"{fid}_对比.jpg")
    comp.save(comp_path, quality=90)

    manifest["tasks"][fid] = {
        "task_dir_on_server": t,
        "key": key,
        "xml_file": f"{fid}.xml",
        "task_text_en": qs[key]["task"],
        "objects": obj_meta,
        "s0_joint_angles_deg_L": st[0:6],
        "s0_joint_angles_deg_R": st[7:13],
        "preview_comparison_jpg": f"预览对比图/{fid}_对比.jpg",
    }
    summary_rows.append((fid, real_top, Image.fromarray(top_img), Image.fromarray(persp_img)))

# master contact sheet: 8 rows x 3 cols (scaled 480x360 each) -> 1440x2880, or split into 2 sheets of 4 tasks (1440x1440)
for half in range(2):
    sh = Image.new("RGB", (1440, 1440))
    dr = ImageDraw.Draw(sh)
    for r_i in range(4):
        fid, rt, mt, pt = summary_rows[half*4 + r_i]
        for c_i, im in enumerate((rt, mt, pt)):
            th = im.resize((480, 360))
            x, y = c_i*480, r_i*360
            sh.paste(th, (x, y))
            dr.rectangle([x, y, x+479, y+20], fill=(0,0,0))
            tag = ["真实视频 s0", "MuJoCo 顶视重建", "MuJoCo 斜视三维"][c_i]
            dr.text((x+5, y+2), f"{fid} | {tag}", font=FONT, fill=(255,255,0))
    sh.save(os.path.join(out_root, f"场景确认总览_{half+1}.jpg"), quality=90)

json.dump(manifest, open(os.path.join(out_root, "scenes_manifest.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("Exported 8 scenes to", out_root)
