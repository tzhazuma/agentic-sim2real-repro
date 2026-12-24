#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通用 照片 / 视频 / LeRobot 数据集 → 场景建模 工具 (R2S2R 前端).

用法（在任意目录运行均可）：
  # 1) 照片文件夹（jpg/png）
  python model_media.py --images "C:/path/to/photos" --out "C:/out/model_out"

  # 2) 视频文件（用 149 服务器的 ffmpeg 抽帧）
  python model_media.py --video "C:/path/to/video.mp4" --out "C:/out/model_out" --n-frames 3

  # 3) LeRobot v2.1 数据集目录（本地已同步的目录）
  python model_media.py --lerobot "C:/path/to/datasets/piper" --out "C:/out/model_out" --episodes 2

  # 4) 直接从远端服务器拉 LeRobot 数据集 / 目录（提供能登录的 SSH 账号密码后自动跑）
  python model_media.py --ssh-host 10.19.x.x --ssh-user fourdvlab --ssh-pass <密码> \
      --lerobot-remote /home/fourdvlab/projects/piper_lerobot_v21/datasets/piper --out "C:/out/model_out"

  # 可选：--tasks "put cup in box" 给 VLM 提示任务；--cam-pos 0,-0.65,0.55 --cam-lookat 0,0,0.02 指定名义相机
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

R2S2R_DIR = Path(r"C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro\real2sim2real")
sys.path.insert(0, str(R2S2R_DIR))

from PIL import Image, ImageDraw  # noqa: E402

SSH_CTL = r"C:\Users\tzh03\Downloads\repro\_remote\ssh_ctl.py"
PY315 = r"C:\Program Files\Python315\python.exe"
QWEN_ENDPOINT = "http://10.19.138.148:8000/v1/chat/completions"
QWEN_MODEL = "qwen3-vl-4b-instruct"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def run_ssh(args: list[str], check: bool = True):
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    r = subprocess.run([PY315, SSH_CTL] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"ssh_ctl failed: {args[:3]} {r.stderr[-300:]}")
    return r.stdout


def vlm_propose_objects(image_path: Path, task_hint: str = "", max_objects: int = 4) -> list[dict]:
    """Ask Qwen3-VL on 148 to list tabletop objects as short English grounding phrases."""
    b64 = base64.b64encode(image_path.read_bytes()).decode()
    task_line = f"任务背景：{task_hint}。" if task_hint else ""
    prompt = (
        f"你是桌面机器人场景感知助手。{task_line}请观察这张机器人操作场景图片，列出台面上或桌面区域里"
        "可被机器人抓取、放置、推拉的独立物体（例如方块、杯子、碗、瓶子、盒子、盆、盘子等），"
        "优先选择体积大、轮廓完整、在画面里互不遮挡的最主要物体，不要罗列细小碎餐具，不要包含桌面本身、桌子腿、机械臂、背景家具。"
        f"最多 {max_objects} 个物体。"
        "只输出 JSON 数组，每项形如 {\"name\": \"简短英文下划线名\", \"text\": \"用于目标检测的英文短语，带颜色，如 red cube\"}。"
    )
    body = {
        "model": QWEN_MODEL, "temperature": 0.0, "max_tokens": 500,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(QWEN_ENDPOINT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.loads(opener.open(req, timeout=90).read().decode())
    txt = d["choices"][0]["message"]["content"]
    i, j = txt.find("["), txt.rfind("]")
    arr = json.loads(txt[i : j + 1])
    out = []
    for item in arr[:max_objects]:
        if isinstance(item, dict) and item.get("name") and item.get("text"):
            t = str(item["text"]).strip()
            if not t.endswith("."):
                t += "."
            out.append({"name": "".join(c if c.isalnum() or c == "_" else "_" for c in str(item["name"])),
                        "text": t})
    return out


def extract_video_local_or_remote(video_path: Path, out_dir: Path, n_frames: int, label: str) -> list[Path]:
    """Extract n_frames evenly spaced frames from a local video via ffmpeg on 149."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"mm_{label}_{int(time.time())}"
    rvid = f"/dev/shm/{tag}.mp4"
    rdir = f"/dev/shm/{tag}_frames"
    run_ssh(["put", "149", str(video_path), rvid])
    # get duration and extract evenly spaced N frames
    script = (
        f"rm -rf {rdir} && mkdir -p {rdir} && "
        f"dur=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 {rvid}) && "
        f"python3 -c \"import subprocess;d=float('$dur');n={n_frames};"
        "[subprocess.run(['ffmpeg','-y','-loglevel','error','-ss',f'{d*(0.15+0.7*i/max(1,n-1)):.2f}',"
        f"'-i','{rvid}','-frames:v','1',f'{rdir}/frame_{{i:03d}}.png']) for i in range(n)]\" && "
        f"cd /dev/shm && tar -cf {rdir}.tar -C {rdir} ."
    )
    run_ssh(["exec", "149", f"bash -lc '{script}'"])
    local_tar = out_dir / "_frames.tar"
    run_ssh(["get", "149", f"{rdir}.tar", str(local_tar)])
    run_ssh(["exec", "149", f"rm -rf {rvid} {rdir} {rdir}.tar"], check=False)
    import tarfile
    with tarfile.open(local_tar) as tf:
        tf.extractall(out_dir, filter="data")
    local_tar.unlink()
    return sorted(p for p in out_dir.glob("frame_*.png"))


def collect_frames_from_lerobot(root: Path, episodes: int, n_frames: int) -> list[tuple[str, Path]]:
    """Return (episode_camera_label, local video path) list from a local LeRobot v2.1 tree."""
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    vids = sorted((root / "videos").rglob("episode_*.mp4"))
    # group by episode index
    by_ep: dict[str, list[Path]] = {}
    for v in vids:
        ep_id = v.stem  # episode_000000
        by_ep.setdefault(ep_id, []).append(v)
    ep_ids = sorted(by_ep.keys())[:episodes]
    chosen = []
    for ep_id in ep_ids:
        cams = by_ep[ep_id]
        # prefer non-wrist external camera if available
        non_wrist = [c for c in cams if "wrist" not in str(c).lower() and "hand" not in c.parent.name.lower()]
        cam = non_wrist[0] if non_wrist else cams[0]
        chosen.append((f"{ep_id}_{cam.parent.name}", cam))
    return chosen, info


def model_single_frame(image_path: Path, out_sub: Path, cam_pos, cam_lookat, task_hint: str, max_objects: int = 4) -> dict:
    from r2s2r.open_vocab import perceive_candidates
    from r2s2r.scene_spec import CameraSpec
    from r2s2r.real_video import scene_from_features, revise_real, render_features_dynamic
    from r2s2r.verify import residual_px

    out_sub.mkdir(parents=True, exist_ok=True)
    Image.open(image_path).convert("RGB").save(out_sub / "input_frame.png")

    notes = []
    try:
        prompts = vlm_propose_objects(image_path, task_hint=task_hint, max_objects=max_objects)
    except Exception as e:  # noqa: BLE001
        prompts = []
        notes.append(f"VLM 物体提议失败，回退默认提示：{e}")
    if not prompts:
        from r2s2r.open_vocab import DEFAULT_PROMPTS
        prompts = DEFAULT_PROMPTS
        notes.append("使用默认色块提示")

    feats, raw = perceive_candidates(image_path, prompts=prompts, gpu="3",
                                     remote_dir=f"/dev/shm/tangzh_r2s2r_mm_{out_sub.name}_{int(time.time())}")
    json.dump({"vlm_prompts": prompts, "assigned_features": feats},
              open(out_sub / "perception.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # exclude robot/person/arm-like labels from object specs
    keep = {k: v for k, v in feats.items()
            if not any(w in k.lower() for w in ("arm", "robot", "gripper", "hand", "person", "table", "desk", "background"))}
    if not keep:
        keep = feats
    w, h = Image.open(image_path).size
    cam = CameraSpec(pos=list(cam_pos), lookat=list(cam_lookat), fovy=45.0, width=w, height=h)
    roles = {}
    names = list(keep.keys())
    if len(names) >= 2:
        roles = {"target": names[0], "goal_region": names[1]}
    spec0 = scene_from_features(keep, cam, exclude=(), roles=roles)
    palette = spec0.meta.get("palette", {})
    obs_feat = {o.color: {kk: keep[o.name][kk] for kk in ("u", "v", "area", "sqrt_area") if kk in keep[o.name]}
                for o in spec0.objects if o.name in keep}
    spec_rev, hist = revise_real(spec0, obs_feat, palette, iters=5) if spec0.objects else (spec0, [])
    res0 = residual_px(render_features_dynamic(spec0, palette)[0], obs_feat) if spec0.objects else {"mean_px": None, "centroid_px": None}
    res1 = residual_px(render_features_dynamic(spec_rev, palette)[0], obs_feat) if spec_rev.objects else {"mean_px": None, "centroid_px": None}

    spec0.save(str(out_sub / "scene_initial.json"))
    spec_rev.save(str(out_sub / "scene_revised.json"))
    json.dump(hist, open(out_sub / "revise_history.json", "w", encoding="utf-8"), indent=2)

    # overlay plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from r2s2r.verify import projected_centroids
        img = np.array(Image.open(image_path).convert("RGB"))
        p1 = projected_centroids(spec_rev)
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
        ax.imshow(img)
        for c, f in obs_feat.items():
            ax.plot(f["u"], f["v"], "o", ms=12, mfc="none", mec="white", mew=1.8)
            if c in p1:
                ax.plot(p1[c][0], p1[c][1], "x", ms=10, mew=2, color="magenta")
        ax.set_title("white circle = detected centroid, magenta x = modeled centroid", fontsize=9)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_sub / "overlay.png")
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        notes.append(f"绘图跳过：{e}")

    return {
        "frame": str(out_sub / "input_frame.png"),
        "vlm_prompts": prompts,
        "n_objects": len(spec0.objects),
        "object_names": [o.name for o in spec0.objects],
        "initial_residual_px": res0["mean_px"],
        "final_residual_px": res1["mean_px"],
        "final_centroid_px": res1["centroid_px"],
        "notes": notes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="", help="本地照片文件夹")
    ap.add_argument("--video", default="", help="本地视频 mp4 路径")
    ap.add_argument("--lerobot", default="", help="本地 LeRobot 数据集目录")
    ap.add_argument("--lerobot-remote", default="", help="远端服务器上的 LeRobot 数据集路径（配合 --ssh-host/--ssh-user/--ssh-pass）")
    ap.add_argument("--ssh-host", default="")
    ap.add_argument("--ssh-user", default="")
    ap.add_argument("--ssh-pass", default="")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--n-frames", type=int, default=3)
    ap.add_argument("--tasks", default="", help="任务描述提示（给 VLM）")
    ap.add_argument("--cam-pos", default="0.0,-0.65,0.55")
    ap.add_argument("--cam-lookat", default="0.0,0.0,0.02")
    ap.add_argument("--max-objects", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cam_pos = [float(v) for v in args.cam_pos.split(",")]
    cam_lookat = [float(v) for v in args.cam_lookat.split(",")]

    results = []
    if args.images:
        imgs = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXTS)
        for idx, p in enumerate(imgs[: args.episodes * args.n_frames]):
            print(f"[images] modeling {p.name} ...", flush=True)
            results.append(model_single_frame(p, out / f"sample_{idx:03d}", cam_pos, cam_lookat, args.tasks, args.max_objects))

    elif args.video:
        frames = extract_video_local_or_remote(Path(args.video), out / "_extracted", args.n_frames, "vid")
        for idx, p in enumerate(frames):
            print(f"[video] modeling frame {p.name} ...", flush=True)
            results.append(model_single_frame(p, out / f"frame_{idx:03d}", cam_pos, cam_lookat, args.tasks, args.max_objects))

    elif args.lerobot:
        chosen, info = collect_frames_from_lerobot(Path(args.lerobot), args.episodes, args.n_frames)
        meta_info = {"robot_type": info.get("robot_type"), "fps": info.get("fps"), "total_episodes": info.get("total_episodes")}
        json.dump(meta_info, open(out / "dataset_info.json", "w"), indent=2, ensure_ascii=False)
        for i, (label, vpath) in enumerate(chosen):
            frames = extract_video_local_or_remote(vpath, out / f"_ext_{label}", args.n_frames, label)
            for j, p in enumerate(frames):
                results.append(model_single_frame(p, out / f"{label}_f{j}", cam_pos, cam_lookat, args.tasks, args.max_objects))

    elif args.lerobot_remote:
        import paramiko
        # read remote info & video paths via SFTP/SSH, download only selected episode videos to local cache
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(hostname=args.ssh_host, username=args.ssh_user, password=args.ssh_pass,
                    port=args.ssh_port, timeout=15, allow_agent=False, look_for_keys=False)
        sftp = ssh.open_sftp()
        info_bytes = sftp.file(args.lerobot_remote.rstrip("/") + "/meta/info.json", "r").read()
        info = json.loads(info_bytes.decode("utf-8"))
        _, out_c, _ = ssh.exec_command(f"find {args.lerobot_remote.rstrip('/')} -name 'episode_*.mp4' | sort", timeout=30)
        all_vids = out_c.read().decode().split()
        by_ep: dict[str, list[str]] = {}
        for v in all_vids:
            by_ep.setdefault(os.path.basename(v).replace(".mp4", ""), []).append(v)
        ep_ids = sorted(by_ep.keys())[: args.episodes]
        for ep_id in ep_ids:
            cams = by_ep[ep_id]
            non_wrist = [c for c in cams if "wrist" not in c.lower()]
            pick = (non_wrist[0] if non_wrist else cams[0])
            local_v = out / "_remote_videos" / f"{ep_id}_{Path(pick).parent.name}.mp4"
            local_v.parent.mkdir(parents=True, exist_ok=True)
            sftp.get(pick, str(local_v))
            frames = extract_video_local_or_remote(local_v, out / f"_ext_{local_v.stem}", args.n_frames, local_v.stem)
            for j, p in enumerate(frames):
                results.append(model_single_frame(p, out / f"{local_v.stem}_f{j}", cam_pos, cam_lookat, args.tasks, args.max_objects))
        sftp.close(); ssh.close()

    # summary report
    lines = ["# 视频 / 照片 场景建模结果", ""]
    for i, r in enumerate(results):
        res0 = f"{r['initial_residual_px']:.2f}" if r["initial_residual_px"] is not None else "—"
        res1 = f"{r['final_residual_px']:.2f}" if r["final_residual_px"] is not None else "—"
        lines.append(f"- **样本 {i+1}**（`{os.path.basename(os.path.dirname(r['frame']))}`）：物体 {r['object_names']}；"
                     f"残差 {res0} → {res1} px；VLM 提议检测提示 {[p['text'] for p in r['vlm_prompts']]}")
    (out / "建模结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(results, open(out / "results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
