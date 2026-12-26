# -*- coding: utf-8 -*-
"""Extract 4 evenly spaced frames from each video (first frame + 3 uniform) via WSL ffmpeg."""
import os, re, json, subprocess, sys

IN_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模\frames"
FFMPEG = "/home/linuxbrew/.linuxbrew/bin/ffmpeg"
FFPROBE = "/home/linuxbrew/.linuxbrew/bin/ffprobe"


def win_to_wsl(p):
    p = os.path.abspath(p)
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")


def run_wsl(args, timeout=120):
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    return subprocess.run(["wsl.exe", "-e"] + args, capture_output=True, text=True, timeout=timeout, env=env)


os.makedirs(OUT_DIR, exist_ok=True)
vids = sorted(f for f in os.listdir(IN_DIR) if f.lower().endswith(".mp4"))
meta = []
for vi, vf in enumerate(vids):
    src = os.path.join(IN_DIR, vf)
    tag = re.sub(r"[^0-9a-f]", "", os.path.splitext(vf)[0].lower())[:8]
    p = run_wsl([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", win_to_wsl(src)])
    dur = float(p.stdout.strip())
    # first frame + 3 evenly spaced frames across the clip
    times = [0.05, dur * 0.34, dur * 0.67, max(0.0, dur - 0.6)]
    for k, ts in enumerate(times):
        out = os.path.join(OUT_DIR, f"vid_{vi}_{tag}_f{k}.jpg")
        r = run_wsl([FFMPEG, "-y", "-ss", f"{ts:.3f}", "-i", win_to_wsl(src),
                     "-frames:v", "1", "-vf", "scale=1920:-2", "-q:v", "3", win_to_wsl(out)])
        meta.append({"video": vf, "video_idx": vi, "tag": tag, "frame_idx": k, "t_s": round(ts, 2),
                     "duration_s": round(dur, 2), "frame_file": os.path.basename(out),
                     "ok": os.path.exists(out) and os.path.getsize(out) > 5000})
    print(vi, vf, "dur", dur, "ok", [m["ok"] for m in meta if m["video"] == vf], flush=True)

json.dump(meta, open(os.path.join(OUT_DIR, "video_frames_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("frames:", sum(m["ok"] for m in meta), "/", len(meta))
