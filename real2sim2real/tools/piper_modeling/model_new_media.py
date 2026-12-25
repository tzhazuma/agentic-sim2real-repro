# -*- coding: utf-8 -*-
"""
通用图片/视频场景建模工具：
输入一张或多张图片（或视频文件），调用 Antigravity CLI 里的 Gemini 模型识别物体、角色、像素框和估计尺寸，
按相机模型映射到桌面平面，自动生成含双臂 PiPER 网格模型与重建物体的 MuJoCo 场景 XML、预览对比图与 JSON 清单。

用法示例（Windows Python 3.14，需已安装 numpy、Pillow、mujoco；WSL 内需已配置 antigravity CLI）：
  python model_new_media.py --input 照片文件夹 --task "把红色积木放进白色篮子" --out 输出文件夹 --model gemini-helium-low
"""
import argparse, json, math, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco
import scene_lib as sl

FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"

COLOR_MAP = {
    "blue": "0.08 0.36 0.75 1", "red": "0.85 0.10 0.10 1", "green": "0.15 0.62 0.25 1",
    "yellow": "0.90 0.74 0.14 1", "orange": "0.96 0.50 0.16 1", "white": "0.90 0.90 0.90 1",
    "grey": "0.50 0.51 0.52 1", "gray": "0.50 0.51 0.52 1", "black": "0.16 0.16 0.17 1",
    "brown": "0.56 0.38 0.20 1", "tan": "0.80 0.62 0.32 1", "golden": "0.88 0.66 0.28 1",
    "purple": "0.55 0.30 0.70 1", "pink": "0.90 0.55 0.65 1", "cyan": "0.20 0.65 0.70 1",
}

def win_to_wsl(p):
    p = os.path.abspath(p)
    if re.match(r"^[A-Za-z]:", p):
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p

def general_px_to_world(u, v, W, H, z_plane, view):
    cz = view["cz"]
    fy = (H/2.0) / math.tan(math.radians(view["fovy_deg"])/2.0)
    th = math.radians(view.get("cam_yaw", 0.0))
    dx_c = (u - W/2.0)/fy; dy_c = (H/2.0 - v)/fy; dz_c = -1.0
    dx = math.cos(th)*dx_c - math.sin(th)*dy_c
    dy = math.sin(th)*dx_c + math.cos(th)*dy_c
    t = (z_plane - cz)/dz_c
    return dx*t, dy*t

def call_gemini(img_path, task_text, model_name, tmp_dir):
    os.makedirs(tmp_dir, exist_ok=True)
    prompt_path = os.path.join(tmp_dir, "prompt.txt")
    out_path = os.path.join(tmp_dir, "gemini_out.json")
    schema = """{
  "scene_summary_zh": "一句话描述画面场景",
  "arms_visible": {"left": true/false, "right": true/false},
  "objects": [
    {"id": "简短英文下划线名", "role": "target|goal_container|support|obstacle_or_other",
     "color_en": "blue/red/yellow/orange/white/grey/black/brown等英文单词",
     "shape_zh": "形状与是否空心容器/布料/盖子等描述",
     "bbox_1000": [x1, y1, x2, y2],
     "size_est_cm": [长, 宽, 高]}
  ],
  "expected_goal_state_zh": "任务目标状态"
}"""
    prompt = (
        (f"任务指令（帮助判断物体角色）：{task_text}\n" if task_text else "")
        + "请用读取工具查看当前目录下的 cur.jpg（只读这一张图，不要读其他文件或执行其他命令），只输出一个 JSON 对象。\n"
        + "识别桌面上与任务相关的物理物体（机械臂、线缆不算桌面目标物；若需要可写进 arms_visible）。\n"
        + "bbox_1000 是 0-1000 归一化整数像素框 [左,上,右,下]；size_est_cm 是估计真实物理尺寸 [长,宽,高] 厘米。\n"
        + "注意：scene_summary_zh 和 expected_goal_state_zh 各不超过 15 个字，shape_zh 不超过 12 个字；直接输出紧凑单行 JSON，不要换行缩进，总长控制在 700 字符以内。\n"
        + "JSON schema：\n" + schema
    )
    open(prompt_path, "w", encoding="utf-8").write(prompt)
    bridge = os.path.join(HERE, "agy_bridge_wsl.py")
    cmd = ["wsl.exe", "-e", "python3", win_to_wsl(bridge), model_name, win_to_wsl(img_path),
           win_to_wsl(prompt_path), win_to_wsl(out_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=150)
    if not os.path.exists(out_path):
        raise RuntimeError(f"agy bridge failed: {p.stdout[-400:]} {p.stderr[-400:]}")
    rec = json.load(open(out_path, encoding="utf-8"))
    if not rec.get("parsed"):
        raw = rec.get("raw_tail", "")
        # repair truncated JSON: cut after last complete object inside objects array, close array and root
        import re as _re
        raw_start = raw.find("{")
        if raw_start >= 0:
            sub = raw[raw_start:]
            arr_pos = sub.find('"objects"')
            if arr_pos >= 0:
                # find last complete '}' after '['
                lb = sub.find("[", arr_pos)
                last_obj_end = sub.rfind("}")
                if lb >= 0 and last_obj_end > lb:
                    candidate = sub[:last_obj_end+1]
                    # trim trailing comma if present after last object (rfind picks last }, safe)
                    candidate = candidate.rstrip().rstrip(",") + "]}"
                    try:
                        fixed = json.loads(candidate)
                        rec["parsed"] = fixed
                        rec["repaired_truncated_json"] = True
                    except Exception as e:
                        raise RuntimeError(f"JSON repair failed: {e}")
    if not rec.get("parsed"):
        raise RuntimeError(f"Gemini JSON parse failed: {rec.get('raw_tail')}")
    return rec

def build_objects_from_gemini(parsed, W, H, view):
    objs_xml = []
    meta_list = []
    objects = parsed.get("objects") or []
    # build containers first so lid rests on top if overlapping
    for o in objects:
        oid = str(o.get("id", "obj"))
        oid_safe = re.sub(r"[^a-zA-Z0-9_]", "_", oid)
        bb = o.get("bbox_1000")
        if not bb or len(bb) != 4:
            continue
        x1, y1, x2, y2 = [float(bb[0])/1000*W, float(bb[1])/1000*H, float(bb[2])/1000*W, float(bb[3])/1000*H]
        color = COLOR_MAP.get(str(o.get("color_en", "")).lower(), "0.65 0.65 0.65 1")
        role = str(o.get("role", "target"))
        shape = str(o.get("shape_zh", ""))
        size_cm = o.get("size_est_cm") or [10, 10, 5]
        h_est = float(np.clip(float(size_cm[2] if len(size_cm) >= 3 else size_cm[-1]) / 100.0, 0.015, 0.18))
        text_all = (oid + " " + shape).lower()

        is_lid = ("lid" in text_all or "盒盖" in shape or "盖子" in shape) and "box" not in oid
        is_round_basket = any(k in text_all for k in ["basket", "篮", "wicker"]) and ("圆" in shape or abs((x2-x1)-(y2-y1)) < 0.25*(x2-x1))
        is_container = (role == "goal_container" or role == "support") or (any(k in text_all for k in ["box", "basket", "bag", "盒", "篮", "袋", "箱", "container"]) and not is_lid)
        is_cloth = (not is_container) and any(k in text_all for k in ["towel", "tshirt", "t-shirt", "shirt", "毛巾", "t恤", "衣服", "抹布"])

        # physical dimensions from Gemini size_est_cm (position from pixel center back-projection)
        sx_phys = float(np.clip(size_cm[0]/100.0, 0.025, 0.65))
        sy_phys = float(np.clip(size_cm[1]/100.0, 0.025, 0.65))

        if is_lid:
            h_lid = 0.01
            cx, cy = general_px_to_world((x1+x2)/2, (y1+y2)/2, W, H, h_est, view)
            sx = sx_phys; sy = sy_phys
            g = (f'<geom type="box" size="{sx/2:.4f} {sy/2:.4f} {h_lid/2:.4f}" pos="0 0 {h_lid/2:.4f}" rgba="{color}"/>'
                 f'<geom type="box" size="{sx*0.25:.4f} 0.008 0.008" pos="0 0 {h_lid+0.008:.4f}" rgba="{color}"/>')
            z0 = min(h_est, 0.075)
            objs_xml.append(f'<body name="{oid_safe}" pos="{cx:.4f} {cy:.4f} {z0:.4f}"><freejoint/><inertial pos="0 0 0.008" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>{g}</body>')
            meta_list.append({"id": oid, "role": role, "pos_m": [round(cx,4), round(cy,4), round(z0,4)], "size_m": [round(sx,4), round(sy,4), h_lid], "geom_type": "lid"})
        elif is_cloth:
            z_top = 0.004
            cx, cy = general_px_to_world((x1+x2)/2, (y1+y2)/2, W, H, z_top, view)
            sx, sy = sx_phys, sy_phys
            objs_xml.append(sl.free_box_xml(oid_safe, cx, cy, 0.0, sx, sy, 0.004, color, mass=0.08))
            meta_list.append({"id": oid, "role": role, "pos_m": [round(cx,4), round(cy,4), 0.002], "size_m": [round(sx,4), round(sy,4), 0.004], "size_est_cm_gemini": size_cm, "geom_type": "thin_box_cloth_approx", "note": "柔性物体用薄盒近似初始外形"})
        elif is_container:
            h_box = float(np.clip(h_est, 0.03, 0.14))
            cx, cy = general_px_to_world((x1+x2)/2, (y1+y2)/2, W, H, h_box, view)
            sx, sy = sx_phys, sy_phys
            if is_round_basket:
                r = (sx+sy)/4.0
                objs_xml.append(sl.round_basket_xml(oid_safe, cx, cy, r, h_box, color))
                meta_list.append({"id": oid, "role": role, "pos_m": [round(cx,4), round(cy,4), round(h_box/2,4)], "size_m": [round(2*r,4), round(2*r,4), round(h_box,4)], "size_est_cm_gemini": size_cm, "geom_type": "round_open_basket"})
            else:
                wt = 0.005
                objs_xml.append(sl.hollow_box_xml(oid_safe, cx, cy, sx, sy, h_box, color, wt=wt, bt=0.004, mass=0.15))
                meta_list.append({"id": oid, "role": role, "pos_m": [round(cx,4), round(cy,4), round(h_box/2,4)], "size_m": [round(sx,4), round(sy,4), round(h_box,4)], "size_est_cm_gemini": size_cm, "geom_type": "rect_open_container"})
        else:
            z_top = h_est
            cx, cy = general_px_to_world((x1+x2)/2, (y1+y2)/2, W, H, z_top, view)
            sx, sy = sx_phys, sy_phys
            objs_xml.append(sl.free_box_xml(oid_safe, cx, cy, 0.0, sx, sy, h_box_or(h_est), color, mass=0.08))
            meta_list.append({"id": oid, "role": role, "pos_m": [round(cx,4), round(cy,4), round(h_box_or(h_est)/2,4)], "size_m": [round(sx,4), round(sy,4), round(h_box_or(h_est),4)], "size_est_cm_gemini": size_cm, "geom_type": "rigid_box_approx"})
    return "\n    ".join(objs_xml), meta_list

def h_box_or(h):
    return float(np.clip(h, 0.02, 0.12))

def extract_frames(input_path, work_dir, max_scenes=3):
    os.makedirs(work_dir, exist_ok=True)
    exts_img = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    exts_vid = {".mp4", ".mov", ".avi", ".mkv"}
    files = []
    if os.path.isdir(input_path):
        files = sorted([os.path.join(input_path, f) for f in os.listdir(input_path) if os.path.splitext(f)[1].lower() in exts_img | exts_vid])
    else:
        files = [input_path]
    out_frames = []
    for f in files:
        if len(out_frames) >= max_scenes:
            break
        ext = os.path.splitext(f)[1].lower()
        if ext in exts_img:
            im = Image.open(f).convert("RGB")
            outp = os.path.join(work_dir, f"input_{len(out_frames):02d}.jpg")
            im.save(outp, quality=92)
            out_frames.append((outp, im.size))
        elif ext in exts_vid:
            # extract 2 frames via ffmpeg if available on Windows PATH, else via WSL ffmpeg
            for frac_i, ts in enumerate([0.5, 4.0]):
                if len(out_frames) >= max_scenes:
                    break
                outp = os.path.join(work_dir, f"vid_{len(out_frames):02d}.jpg")
                # use WSL ffmpeg on win_to_wsl path (works on this machine)
                subprocess.run(["wsl.exe", "-e", "ffmpeg", "-y", "-ss", str(ts), "-i", win_to_wsl(f), "-frames:v", "1", "-q:v", "2", win_to_wsl(outp)],
                               capture_output=True, timeout=60)
                if os.path.exists(outp):
                    im = Image.open(outp)
                    out_frames.append((outp, im.size))
    return out_frames

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="图片/视频路径或文件夹")
    ap.add_argument("--task", default="", help="任务自然语言指令（可选，帮助判断物体角色）")
    ap.add_argument("--out", required=True, help="输出文件夹")
    ap.add_argument("--model", default="gemini-helium-low", help="Antigravity CLI 模型名，如 gemini-helium-low 或 gemini-helium-medium")
    ap.add_argument("--camera-height", type=float, default=1.05, help="顶视相机离桌面高度 cz（米），用于调节像素->米比例尺")
    ap.add_argument("--fovy", type=float, default=31.0, help="顶视相机垂直视场角（度）")
    ap.add_argument("--max-scenes", type=int, default=3, help="最多建模的场景数（多图/多帧时）")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    mdir = os.path.join(args.out, "meshes")
    os.makedirs(mdir, exist_ok=True)
    src_mesh = os.path.join(HERE, "meshes")
    if not os.path.isdir(src_mesh):
        src_mesh = os.path.join(sl.BASE_LOCAL, "desc", "meshes")
    for fn in os.listdir(src_mesh):
        if fn.lower().endswith(".stl"):
            shutil.copy2(os.path.join(src_mesh, fn), os.path.join(mdir, fn))

    view = dict(sl.DEFAULT_VIEW, cz=args.camera_height, fovy_deg=args.fovy)
    frames = extract_frames(args.input, os.path.join(args.out, "_extracted_frames"), args.max_scenes)
    manifest = {"view": view, "model": args.model, "task_text": args.task, "scenes": []}

    for idx, (fpath, (W, H)) in enumerate(frames):
        t0 = time.time()
        print(f"[{idx+1}/{len(frames)}] modeling {os.path.basename(fpath)} ({W}x{H}) ...", flush=True)
        try:
            rec = call_gemini(fpath, args.task, args.model, os.path.join(args.out, f"_gemini_{idx}"))
        except Exception as e:
            print("  Gemini call failed:", e, flush=True)
            continue
        parsed = rec["parsed"]
        objs_xml, meta_list = build_objects_from_gemini(parsed, W, H, view)
        scene_name = f"scene_{idx:02d}.xml"
        xml_str = sl.build_scene_xml(f"custom_{idx}", objs_xml, view=view, include_robots=True, robot_collidable=True)
        # build_scene_xml hardcodes 640x480 image size/camera px center; override global offwidth/height and camera pos via W,H
        xml_str = xml_str.replace('offwidth="640" offheight="480"', f'offwidth="{W}" offheight="{H}"')
        xml_str = xml_str.replace('pos="0 0 0.0"', 'pos="0 0 0.0"')
        # ensure camera centered on principal point at W,H: with cx=0 cam optical axis at image center (W/2,H/2) -> default formula matches
        spath = os.path.join(args.out, scene_name)
        open(spath, "w", encoding="utf-8").write(xml_str)

        m = mujoco.MjModel.from_xml_path(spath)
        d = mujoco.MjData(m)
        # put arms in neutral home pose
        from ik_controller import Q_HOME, DualPiperIK
        ik = DualPiperIK(m, d)
        ik.init_home()
        r = mujoco.Renderer(m, width=W, height=H)
        r.update_scene(d, camera="topcam"); top_im = r.render()
        # resize persp to W,H
        r2 = mujoco.Renderer(m, width=640, height=480)
        r2.update_scene(d, camera="persp"); p_im = r2.render()
        real_im = Image.open(fpath).convert("RGB")
        comp = Image.new("RGB", (W*3, H))
        comp.paste(real_im, (0, 0))
        comp.paste(Image.fromarray(top_im), (W, 0))
        comp.paste(Image.fromarray(p_im), (W*2, 0))
        if os.path.exists(FONT_PATH):
            dr = ImageDraw.Draw(comp)
            fnt = ImageFont.truetype(FONT_PATH, 20)
            dr.rectangle([0, 0, W*3, 28], fill=(0,0,0))
            dr.text((8, 4), "输入图像（真实）", font=fnt, fill=(0,255,255))
            dr.text((W+8, 4), f"MuJoCo 建模顶视 ({args.model})", font=fnt, fill=(0,255,255))
            dr.text((2*W+8, 4), "MuJoCo 建模三维斜视", font=fnt, fill=(0,255,255))
        comp_name = f"scene_{idx:02d}_对比.jpg"
        comp.save(os.path.join(args.out, comp_name), quality=90)

        manifest["scenes"].append({
            "scene_xml": scene_name, "source_frame": os.path.basename(fpath), "image_size": [W, H],
            "latency_s": rec["latency_s"], "scene_summary_zh": parsed.get("scene_summary_zh"),
            "arms_visible": parsed.get("arms_visible"), "expected_goal_state_zh": parsed.get("expected_goal_state_zh"),
            "objects": meta_list, "comparison_image": comp_name,
        })
        print(f"  done: {len(meta_list)} objects, gemini latency {rec['latency_s']}s -> {scene_name}", flush=True)

    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Saved manifest to", os.path.join(args.out, "manifest.json"), flush=True)

if __name__ == "__main__":
    main()
