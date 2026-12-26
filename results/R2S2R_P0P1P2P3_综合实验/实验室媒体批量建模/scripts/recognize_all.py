# -*- coding: utf-8 -*-
"""Batch structured recognition of all 85 lab photos + 16 video frames via Gemini (Antigravity CLI in WSL).
3 worker threads, isolated temp dir per call, up to 2 retries on parse failure.
"""
import os, sys, re, json, time, subprocess, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模"
IN_PHOTO_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
FRAME_DIR = os.path.join(OUT_DIR, "frames")
JSON_DIR = os.path.join(OUT_DIR, "per_image_json")
LOG_DIR = os.path.join(OUT_DIR, "scripts", "_rec_logs")
BRIDGE = os.path.join(OUT_DIR, "scripts", "agy_bridge_wsl.py")
MODEL = "gemini-helium-low"
WORKERS = 3
MAX_ATTEMPTS = 3  # 1 initial + up to 2 retries

os.makedirs(JSON_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def win_to_wsl(p):
    p = os.path.abspath(p)
    if re.match(r"^[A-Za-z]:", p):
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p


PROMPT = """请用读取工具查看当前目录下的 cur.jpg（只看这一张图，不要读其他文件或执行命令），然后只输出一个 JSON 对象，不要 markdown 代码块，不要解释，紧凑单行，总长不超过 1800 字符。
这是中国高校实验室里的手机实拍图（可能横拍/斜拍/手持特写/全景），用于把真实场景重建为 MuJoCo 三维场景。
要求：
1) 只提取"桌面上的独立可操作物体/容器，以及手中正在展示的物体"。忽略：机械臂机身与夹爪、显示器、键盘鼠标、纸张、线缆、墙面、地面、椅子、人手本身；背景里的大件杂物若不属于桌面操作对象也不要列出。最多 8 个物体。
2) bbox_1000 为 [左,上,右,下] 归一化 0-1000 整数像素框，框住该物体可见部分。
3) size_est_cm 为估计真实尺寸 [长,宽,高] 厘米（按常见物体估计，积木长条约 13x3x2，塑料杯约 7x7x9，收纳盒约 25x18x10，圆盘约 10x10x2）。
4) pos_xy_cm 是物体在桌面工作平面上的位置估计（厘米），以画面中主桌面/绿色垫子的中心为原点，x 向右为正，y 向桌面远端（画面上方）为正，范围 [-60,60]；看不清或手持特写可填 null。pos_confidence 填 high/medium/low。
5) view_angle.pitch_deg 是相机俯仰角：90=正俯拍垂直向下，45=斜向下 45 度，0=水平平视。type 选 top_down(接近正俯拍)/oblique(斜拍桌面)/handheld_closeup(手持物体特写)/panorama(工位全景)/arm_closeup(机械臂特写)。
6) scene_type 选 tabletop_layout / handheld_closeup / lab_panorama / arm_closeup。
7) keywords 给 4-8 个英文小写标签，描述主体、场景、颜色、动作（用于聚类），如 yellow_3d_print, held_in_hand, green_mat, robot_arm, red_camera_mount, blue_block, cup, lab_panorama。
8) 若画面是手持某物体特写：该物体必须放 objects[0] 且 held=true，role="held_object"。
JSON schema:
{"scene_type":"...","view_angle":{"type":"...","pitch_deg":45},"table_surface":"green_mat|wood_desk|mixed|none","scene_summary_zh":"不超过18字","keywords":["..."],"arms_visible":{"count":0,"mount_red":false},"objects":[{"id":"英文下划线名","role":"held_object|target|goal_container|tool|obstacle_or_other","held":false,"color_en":"blue","shape_zh":"不超过10字","bbox_1000":[0,0,0,0],"size_est_cm":[10,10,5],"pos_xy_cm":[0,0],"pos_confidence":"medium"}],"expected_goal_state_zh":"不超过12字"}"""


def photo_num(fn):
    m = re.search(r"_(\d+)_2\.jpg$", fn)
    return int(m.group(1)) if m else 10**9


def build_items():
    items = []
    photos = sorted([f for f in os.listdir(IN_PHOTO_DIR) if f.lower().endswith(".jpg")], key=photo_num)
    for fn in photos:
        num = photo_num(fn)
        path = os.path.join(IN_PHOTO_DIR, fn)
        with Image.open(path) as im:
            W, H = im.size
        items.append({
            "index": len(items), "key": f"photo_{num:03d}", "media_type": "photo",
            "input_file": fn, "path": path, "image_size": [W, H],
            "photo_number": num,
        })
    vmeta = json.load(open(os.path.join(FRAME_DIR, "video_frames_meta.json"), encoding="utf-8"))
    for m in vmeta:
        if not m.get("ok"):
            continue
        path = os.path.join(FRAME_DIR, m["frame_file"])
        with Image.open(path) as im:
            W, H = im.size
        items.append({
            "index": len(items), "key": f"video{m['video_idx']}_f{m['frame_idx']}",
            "media_type": "video_frame", "input_file": m["frame_file"], "path": path,
            "image_size": [W, H], "video": m["video"], "video_idx": m["video_idx"],
            "frame_idx": m["frame_idx"], "t_s": m["t_s"], "video_duration_s": m["duration_s"],
        })
    return items


def validate(parsed):
    if not isinstance(parsed, dict):
        return False
    if not isinstance(parsed.get("objects"), list) or len(parsed.get("objects")) == 0:
        return False
    if "scene_type" not in parsed:
        return False
    return True


def recognize_one(item):
    prompt_path = os.path.join(LOG_DIR, f"{item['key']}_prompt.txt")
    open(prompt_path, "w", encoding="utf-8").write(PROMPT)
    attempts = []
    parsed = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        out_json = os.path.join(LOG_DIR, f"{item['key']}_a{attempt}.json")
        if os.path.exists(out_json):
            os.remove(out_json)
        t0 = time.time()
        err = None
        rec = None
        try:
            p = subprocess.run(
                ["wsl.exe", "-e", "python3", win_to_wsl(BRIDGE), MODEL, win_to_wsl(item["path"]),
                 win_to_wsl(prompt_path), win_to_wsl(out_json)],
                capture_output=True, timeout=200)
            if os.path.exists(out_json):
                rec = json.load(open(out_json, encoding="utf-8"))
            else:
                err = f"no output json; rc={p.returncode}; stderr={(p.stderr or b'').decode('utf-8','replace')[-300:]}"
        except Exception as e:
            err = repr(e)
        wall = round(time.time() - t0, 2)
        ok = rec is not None and validate(rec.get("parsed"))
        attempt_rec = {
            "attempt": attempt,
            "wall_s": wall,
            "model_latency_s": rec.get("latency_s") if rec else None,
            "ok": ok,
            "repaired_truncated_json": bool(rec.get("repaired_truncated_json")) if rec else False,
            "error": err if not ok else None,
            "raw_tail": (rec.get("raw_tail") or "")[-400:] if (rec and not ok) else "",
        }
        attempts.append(attempt_rec)
        if ok:
            parsed = rec["parsed"]
            break
    return item, parsed, attempts


def main():
    items = build_items()
    print("total items:", len(items), "photos:", sum(1 for i in items if i["media_type"] == "photo"),
          "video frames:", sum(1 for i in items if i["media_type"] == "video_frame"), flush=True)
    # skip items already done (resume support)
    done = {}
    for it in items:
        out_file = os.path.join(JSON_DIR, f"{it['key']}.json")
        if os.path.exists(out_file):
            try:
                d = json.load(open(out_file, encoding="utf-8"))
                if d.get("parse_ok"):
                    done[it["key"]] = d
            except Exception:
                pass
    print("already done:", len(done), flush=True)
    todo = [it for it in items if it["key"] not in done]
    results = dict(done)
    lock = threading.Lock()
    counter = {"finished": len(done), "failed": 0, "repaired": 0}
    t_start = time.time()

    def worker(it):
        res = recognize_one(it)
        return res

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(worker, it) for it in todo]
        for fut in as_completed(futs):
            item, parsed, attempts = fut.result()
            ok = parsed is not None
            out_file = os.path.join(JSON_DIR, f"{item['key']}.json")
            # latency = successful attempt's model latency
            succ = [a for a in attempts if a["ok"]]
            lat = succ[-1]["model_latency_s"] if succ else None
            record = {
                "index": item["index"], "key": item["key"], "media_type": item["media_type"],
                "input_file": item["input_file"], "image_size": item["image_size"],
                "photo_number": item.get("photo_number"), "video": item.get("video"),
                "video_idx": item.get("video_idx"), "frame_idx": item.get("frame_idx"),
                "t_s": item.get("t_s"), "video_duration_s": item.get("video_duration_s"),
                "model": MODEL, "parse_ok": ok, "latency_s": lat, "attempts": attempts,
                "recognition": parsed,
            }
            json.dump(record, open(out_file, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            with lock:
                results[item["key"]] = record
                counter["finished"] += 1
                if not ok:
                    counter["failed"] += 1
                if any(a["repaired_truncated_json"] for a in attempts):
                    counter["repaired"] += 1
                print(f"[{counter['finished']:3d}/{len(items)}] {item['key']:12s} ok={ok} "
                      f"lat={lat}s attempts={len(attempts)} elapsed={time.time()-t_start:.0f}s", flush=True)
                prog = {"finished": counter["finished"], "total": len(items), "failed": counter["failed"],
                        "repaired": counter["repaired"], "elapsed_s": round(time.time() - t_start, 1)}
                json.dump(prog, open(os.path.join(OUT_DIR, "scripts", "_progress.json"), "w"), indent=2)

    # assemble all_annotations.json in canonical order
    all_recs = []
    for it in items:
        rec = results.get(it["key"])
        if rec is None:
            rec = {"index": it["index"], "key": it["key"], "media_type": it["media_type"],
                   "input_file": it["input_file"], "parse_ok": False, "recognition": None}
        all_recs.append(rec)
    json.dump(all_recs, open(os.path.join(OUT_DIR, "all_annotations.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    ok_recs = [r for r in all_recs if r.get("parse_ok")]
    lats = sorted(r["latency_s"] for r in ok_recs if r.get("latency_s") is not None)
    def pct(p):
        return lats[min(len(lats) - 1, int(round(p * (len(lats) - 1))))] if lats else None
    stats = {
        "total_items": len(items),
        "photos": sum(1 for i in items if i["media_type"] == "photo"),
        "video_frames": sum(1 for i in items if i["media_type"] == "video_frame"),
        "success": len(ok_recs),
        "failed": len(items) - len(ok_recs),
        "success_rate": round(len(ok_recs) / len(items), 4),
        "repaired_truncated_json_count": sum(1 for r in all_recs if any(a.get("repaired_truncated_json") for a in r.get("attempts", []))),
        "retried_items": sum(1 for r in all_recs if len(r.get("attempts", [])) > 1),
        "latency_s": {
            "mean": round(sum(lats) / len(lats), 2) if lats else None,
            "median": round(lats[len(lats) // 2], 2) if lats else None,
            "min": lats[0] if lats else None, "max": lats[-1] if lats else None,
            "p10": pct(0.10), "p90": pct(0.90),
        },
        "model": MODEL,
        "workers": WORKERS,
        "total_wall_s": round(time.time() - t_start + (0 if not done else 0), 1),
    }
    json.dump(stats, open(os.path.join(OUT_DIR, "recognition_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("DONE", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
