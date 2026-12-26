# -*- coding: utf-8 -*-
"""Build file_index.json (ordered original filename mapping, sha256 dedupe check) and add cluster_id to annotations."""
import os, sys, json, re, hashlib

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模"
IN_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
JSON_DIR = os.path.join(OUT_DIR, "per_image_json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    anns = json.load(open(os.path.join(OUT_DIR, "all_annotations.json"), encoding="utf-8"))
    clusters = json.load(open(os.path.join(OUT_DIR, "clusters_summary.json"), encoding="utf-8"))
    key2cluster, rep_keys = {}, set()
    for c in clusters["clusters"]:
        for k in c["members_keys"]:
            key2cluster[k] = c["cluster_id"]
        for r in c["representatives"]:
            rep_keys.add(r["key"])

    rows = []
    for a in anns:
        k = a["key"]
        if a["media_type"] == "photo":
            src_path = os.path.join(IN_DIR, a["input_file"])
            rel = os.path.join("实验室视频", a["input_file"])
        else:
            src_path = os.path.join(OUT_DIR, "frames", a["input_file"])
            rel = os.path.join("frames", a["input_file"])
        digest = sha256(src_path)
        rows.append({
            "index": a.get("index"),
            "key": k,
            "media_type": a["media_type"],
            "photo_number_in_filename": a.get("photo_number"),
            "input_file": a["input_file"],
            "input_relative_path": rel,
            "input_abs_path": src_path,
            "video_original": a.get("video"),
            "video_frame_idx": a.get("frame_idx"),
            "video_time_s": a.get("t_s"),
            "image_size": a.get("image_size"),
            "sha256": digest,
            "per_image_json": f"per_image_json/{k}.json",
            "cluster_id": key2cluster.get(k),
            "is_scene_representative": k in rep_keys,
            "parse_ok": a.get("parse_ok"),
            "latency_s": a.get("latency_s"),
            "scene_type": (a.get("recognition") or {}).get("scene_type"),
            "view_type": ((a.get("recognition") or {}).get("view_angle") or {}).get("type"),
            "pitch_deg": ((a.get("recognition") or {}).get("view_angle") or {}).get("pitch_deg"),
            "scene_summary_zh": (a.get("recognition") or {}).get("scene_summary_zh"),
            "objects": [
                {"id": o.get("id"), "role": o.get("role"), "held": bool(o.get("held")) or o.get("role") == "held_object",
                 "color_en": o.get("color_en"), "bbox_1000": o.get("bbox_1000")}
                for o in ((a.get("recognition") or {}).get("objects") or [])
            ],
        })

    # dedupe check by sha256
    by_hash = {}
    for r in rows:
        by_hash.setdefault(r["sha256"], []).append(r["key"])
    dups = {h: ks for h, ks in by_hash.items() if len(ks) > 1}

    photo_nums = sorted(r["photo_number_in_filename"] for r in rows if r["photo_number_in_filename"] is not None)
    missing_nums = [n for n in range(min(photo_nums), max(photo_nums) + 1) if n not in set(photo_nums)]
    files_in_folder = sorted(os.listdir(IN_DIR))
    photos_in_folder = [f for f in files_in_folder if f.lower().endswith(".jpg")]
    vids_in_folder = [f for f in files_in_folder if f.lower().endswith(".mp4")]

    index = {
        "description": "完整输入文件索引：保留原始微信文件名与编号，按编号排序；视频帧记录原始视频名与抽帧时间；sha256 用于核对是否重复。",
        "input_dir": IN_DIR,
        "folder_counts": {"total_files": len(files_in_folder), "jpg": len(photos_in_folder), "mp4": len(vids_in_folder)},
        "photo_number_range": [min(photo_nums), max(photo_nums)],
        "photo_number_note": "文件名编号实际为 _80_2 到 _167_2（并非 100~185），共 85 个 jpg，部分编号在原文件夹中缺失",
        "photo_numbers_missing_in_range": missing_nums,
        "duplicate_sha256_groups": dups,
        "n_items": len(rows),
        "items": rows,
    }
    json.dump(index, open(os.path.join(OUT_DIR, "file_index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # add cluster_id into all_annotations.json and per-image json
    for a in anns:
        k = a["key"]
        a["cluster_id"] = key2cluster.get(k)
        a["is_scene_representative"] = k in rep_keys
        json.dump(a, open(os.path.join(JSON_DIR, f"{k}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(anns, open(os.path.join(OUT_DIR, "all_annotations.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("items:", len(rows), "photos:", len(photos_in_folder), "videos:", len(vids_in_folder))
    print("photo numbers:", min(photo_nums), "-", max(photo_nums), "missing:", missing_nums)
    print("duplicate sha256 groups:", dups)
    print("cluster_id assigned:", sum(1 for r in rows if r["cluster_id"]))
    print("representatives:", len(rep_keys))


if __name__ == "__main__":
    main()
