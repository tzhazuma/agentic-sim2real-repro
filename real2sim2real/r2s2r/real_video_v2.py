"""Real-video v2: occlusion-aware keyframe selection, multi-frame aggregation,
expansion + RSI on real-video scenes.

Builds on (does not modify) `real_video.py`, `real_video_policy.py`,
`latency_eval.py`, `expand.py` and `open_vocab.py`.

Stages (CLI `--stage`):
  perceive : open-vocab perception on 10 evenly spaced candidate frames / clip (cached)
  compare  : keyframe metrics -> single first / single clean / multi clean / multi random
             -> revise_real -> residual + cross-frame consistency + plots
  expand   : expand_layout on the revised real scene
  latency  : offline / rt_1.0 latency table on real scenes (n=4)
  rsi      : 4-generation frontier-seeking difficulty ladder on real scenes (rt_1.0)
  report   : REAL_VIDEO_V2_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import revise as _revise  # noqa: F401  (kept for parity with real_video)
from .expand import anchor_agreement, expand_layout
from .latency_eval import run_episode
from .open_vocab import DEFAULT_TOOLS_ROOT, perceive_remote
from .real_video import (NON_OBJECT_NAMES, register_palette, render_features_dynamic,
                         revise_real, scene_from_features)
from .real_video_policy import make_dynamic_graph, prepare_scene
from .rsi import Difficulty, escalate
from .scene_spec import CameraSpec, SceneSpec
from .verify import _z_vis, check_scene, projected_centroids, residual_px, scene_ok

DEFAULT_OUT = r"C:\Users\tzh03\Downloads\复现结果\Real2Sim2Real_framework\real_video_v2"
DEFAULT_FRAMES_ROOT = os.path.join(tempfile.gettempdir(), "r2s2r_v2_frames")
REMOTE_FRAMES_ROOT = "/data/tangzh/r2s2r_data/frames"
SSH_CTL = r"C:\Users\tzh03\Downloads\repro\_remote\ssh_ctl.py"
SSH_PYTHON = r"C:\Program Files\Python315\python.exe"
DEFAULT_GPU = "3"
K_SELECT = 4

# Nominal camera prior (same as real_video.py defaults); revise_real refines it.
CAM_POS = [0.0, -0.55, 0.45]
CAM_LOOKAT = [0.0, 0.05, 0.02]
CAM_FOVY = 45.0
# The simulator's default table is light grey (0.86,0.86,0.88). White/grey real objects would alias
# with it in the chromaticity detector, so a background class is always registered alongside the
# per-object colours (it never enters the obs_feat / residual, only absorbs table pixels).
TABLE_RGB = [219, 219, 224]
BG_KEY = "bg_table"

# Per-clip configuration: prompts (name, text), requested task roles, candidate frames.
CLIPS = {
    "aloha_unleashed_kitchen_stack": {
        "prompts": [("bowl", "bowl."), ("cup", "cup."), ("plate", "plate."), ("robot_arm", "robot arm.")],
        "objects": ["bowl", "cup"],
        "target": "cup", "goal": "bowl",
        "frames": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54],
        "camera_type": "handheld-ish",
        "note": "ALOHA Unleashed kitchen cleanup (4x). bowl/cup/plate are manipulated during the clip; "
                "target cup -> goal bowl as in v2. 'plate' is detected but excluded from modelling: its "
                "mean RGB is grey-green and aliases with the simulator's light-grey table.",
    },
    "aloha_unleashed_gear_insert": {
        "prompts": [("gear", "white gear."), ("socket", "socket."),
                    ("blue_part", "blue object."), ("robot_arm", "robot arm.")],
        "objects": ["gear", "socket", "blue_part"],
        "target": "gear", "goal": "socket",
        "frames": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54],
        "camera_type": "handheld-ish",
        "note": "Close-up gear insertion on fixture board. 'blue object.' sometimes latches the whole dark "
                "board (large area) and 'socket' sometimes latches the white gear; selection penalises "
                "low-confidence / oversized masks only via occlusion + missing, so check areas in features.",
    },
    "aloha_static_prep_tape_front": {
        "prompts": [("dispenser", "tape dispenser."), ("robot_arm", "robot arm.")],
        "objects": ["dispenser"],
        "target": "dispenser", "goal": "dispenser",
        "frames": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54],
        "camera_type": "fixed",
        "note": "Fixed front camera. Only the tape dispenser segments reliably (tape/roll prompts return the "
                "same mask); one object -> keyframe/multi-frame analysis only, no pick-place task.",
    },
    "aloha_static_open_cup_front": {
        "prompts": [("cup", "cup."), ("marker", "marker."), ("robot_arm", "robot arm.")],
        "objects": ["cup", "marker"],
        "target": "marker", "goal": "cup",
        "frames": [0, 4, 8, 12, 15, 19, 23, 27, 31, 35],
        "camera_type": "fixed",
        "note": "Fixed front camera, 36 frames. cup = round white object, marker = horizontal white bar; "
                "target marker -> goal cup.",
    },
    "bilibili_mobile_aloha_pickplace_demo": {
        "prompts": [("red_tray", "red tray."), ("robot_arm", "robot arm.")],
        "objects": ["red_tray"],
        "target": "red_tray", "goal": "red_tray",
        "frames": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54],
        "camera_type": "fixed overhead (new clip v2)",
        "note": "NEW clip from r2s2r_data_v2. Overhead view of a green tabletop with a red tray and tiny "
                "purple/yellow blocks; DINO+SAM3 reliably segments only the red tray (tiny blocks latch the "
                "tray or the green table: yellow_block/green_table area ~30k-85k) -> 1 object, keyframe/"
                "multi-frame analysis only.",
    },
    "bilibili_ultraarm_dualarm_sort": {
        "prompts": [("red_block", "red block."), ("green_block", "teal block."), ("robot_arm", "robot arm.")],
        "objects": ["red_block", "green_block"],
        "target": "red_block", "goal": "green_block",
        "frames": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54],
        "camera_type": "fixed close-up (new clip v2)",
        "note": "NEW clip from r2s2r_data_v2. White conveyor + red block + teal/green block; 'teal block.' "
                "segments the green block cleanly (the phrase 'green block.' latched a 30k-px background "
                "region). target red_block -> goal green_block.",
    },
    "mobile_aloha_cook_shrimp": {
        "prompts": [("pan", "pan."), ("plate", "orange plate."),
                    ("bottle", "bottle."), ("robot_arm", "robot arm.")],
        "objects": ["pan", "plate", "bottle"],
        "target": "plate", "goal": "pan",
        "frames": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54],
        "camera_type": "mobile/panning",
        "note": "Camera mounted on mobile base -> strong panning; pan on stove + orange plate + bottle. "
                "target plate -> goal pan.",
    },
}


# --------------------------------------------------------------------------- io helpers
def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _save_json(path, obj):
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _frame_path(frames_root: str, clip: str, idx: int) -> str:
    return os.path.join(frames_root, clip, f"frame_{idx:04d}.png")


def _frame_indices(frames_root: str, clip: str) -> list[int]:
    d = os.path.join(frames_root, clip)
    if not os.path.isdir(d):
        return []
    out = []
    for fn in os.listdir(d):
        if fn.startswith("frame_") and fn.endswith(".png"):
            try:
                out.append(int(fn[6:-4]))
            except ValueError:
                pass
    return sorted(out)


def ensure_frames(clip: str, frames_root: str, host: str = "149") -> None:
    """Fetch a clip's frames from 149 if not already local."""
    if _frame_indices(frames_root, clip):
        return
    local = _ensure_dir(os.path.join(frames_root, clip))
    py = SSH_PYTHON if os.path.exists(SSH_PYTHON) else "python"
    cwd = os.path.dirname(os.path.dirname(SSH_CTL))
    env = dict(os.environ)
    env["MSYS_NO_PATHCONV"] = "1"
    subprocess.run([py, SSH_CTL, "getdir", host, posixpath.join(REMOTE_FRAMES_ROOT, clip), local],
                   check=True, cwd=cwd, env=env, capture_output=True, text=True)


# --------------------------------------------------------------------------- stage: perceive
def _ssh_run(args, timeout=120):
    py = SSH_PYTHON if os.path.exists(SSH_PYTHON) else "python"
    cwd = os.path.dirname(os.path.dirname(SSH_CTL))
    env = dict(os.environ)
    env["MSYS_NO_PATHCONV"] = "1"
    env["SSH_TIMEOUT"] = str(int(timeout))
    last = None
    for attempt in range(10):
        r = subprocess.run([py, SSH_CTL] + args, capture_output=True, text=True, cwd=cwd,
                           encoding="utf-8", errors="replace", env=env, creationflags=0x08000000)
        if r.returncode == 0:
            return r.stdout
        last = r
        if r.returncode == 3221225794:  # 0xC0000142 DLL init failed: transient Windows spawn error
            time.sleep(0.4 + 0.25 * attempt)
            continue
        break
    raise RuntimeError(f"ssh_ctl {args[:2]} failed rc={last.returncode}: "
                       f"{(last.stdout or '')[-250:]} {(last.stderr or '')[-250:]}")


_SCRIPTS_LOCK = threading.Lock()
_SCRIPTS_DIR = {}


def _ensure_remote_scripts(host: str) -> str:
    """Upload the existing openvocab server scripts once per process (dedicated dir)."""
    with _SCRIPTS_LOCK:
        if host in _SCRIPTS_DIR:
            return _SCRIPTS_DIR[host]
        from . import open_vocab as _ov
        sdir = "/dev/shm/tangzh_r2s2r_batch/scripts"
        _ssh_run(["exec", host, f"mkdir -p {sdir}"])
        for f in _ov._server_files():
            _ssh_run(["put", host, _ov._lf_copy(f), posixpath.join(sdir, os.path.basename(f))])
        _SCRIPTS_DIR[host] = sdir
        return sdir


def _perceive_chunk(clip: str, frames: list[int], cfg: dict, out_dir: str, frames_root: str,
                    gpu: str, host: str, tag: str, retries: int = 2) -> dict:
    """Run several frames sequentially in ONE remote shell session (few SSH connections)."""
    sdir = _ensure_remote_scripts(host)
    base = f"/dev/shm/tangzh_r2s2r_batch/run_{clip}_{tag}"
    prompts = [{"name": n, "text": t} for n, t in cfg["prompts"]]
    fdir = _ensure_dir(os.path.join(out_dir, clip, "features"))
    idxs = " ".join(str(int(i)) for i in frames)
    cmd = (f"set -e; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES={gpu}; "
           f"for i in {idxs}; do f=$(printf %04d $i); "
           f"if [ ! -f {base}/out/frame_$f.json ]; then "
           f"bash {sdir}/openvocab_run.sh {DEFAULT_TOOLS_ROOT} {base}/img/frame_$f.png "
           f"{base}/prompts.json {base}/out/frame_$f.json \"\" >/dev/null 2>&1 || echo BATCH_FAIL $i; fi; done; "
           f"echo BATCH_DONE")
    last_err = None
    for attempt in range(retries + 1):
        ltmp = tempfile.mkdtemp(prefix="r2s2r_v2_up_")
        lout = tempfile.mkdtemp(prefix="r2s2r_v2_out_")
        try:
            _ssh_run(["exec", host, f"rm -rf {base}; mkdir -p {base}/img {base}/out"])
            _ensure_dir(os.path.join(ltmp, "img"))
            for idx in frames:
                shutil.copyfile(_frame_path(frames_root, clip, idx),
                                os.path.join(ltmp, "img", f"frame_{idx:04d}.png"))
            pj = os.path.join(ltmp, "prompts.json")
            _save_json(pj, prompts)
            _ssh_run(["putdir", host, os.path.join(ltmp, "img"), f"{base}/img"])
            _ssh_run(["put", host, pj, f"{base}/prompts.json"])
            t0 = time.time()
            out = _ssh_run(["exec", host, cmd], timeout=len(frames) * 80 + 180)
            _ssh_run(["getdir", host, f"{base}/out", lout])
            got = {}
            for idx in frames:
                p = os.path.join(lout, f"frame_{idx:04d}.json")
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as ff:
                        feats = json.load(ff)
                    _save_json(os.path.join(fdir, f"frame_{idx:04d}.json"), feats)
                    got[idx] = feats
            print(f"[{clip}] chunk {frames} -> {len(got)}/{len(frames)} in {time.time() - t0:.0f}s "
                  f"(fail_tags={out.count('BATCH_FAIL')})", flush=True)
            return got
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[{clip}] chunk {frames} attempt {attempt} failed: {e!r}", flush=True)
            time.sleep(12 * (attempt + 1))
        finally:
            shutil.rmtree(ltmp, ignore_errors=True)
            shutil.rmtree(lout, ignore_errors=True)
    print(f"[{clip}] chunk {frames} FAILED permanently: {last_err!r}", flush=True)
    return {}


def perceive_clip(clip: str, cfg: dict, out_dir: str, frames_root: str, workers: int = 2,
                  gpu: str = DEFAULT_GPU, force: bool = False, host: str = "148",
                  chunk: int = 5) -> dict:
    """Open-vocab perception on candidate frames; caches to <out>/<clip>/features_all.json."""
    ensure_frames(clip, frames_root, host="149")
    cdir = _ensure_dir(os.path.join(out_dir, clip))
    _ensure_dir(os.path.join(cdir, "features"))
    cache_path = os.path.join(cdir, "features_all.json")
    cache = _load_json(cache_path, {}) or {}
    todo = []
    for idx in cfg["frames"]:
        key = str(idx)
        if force or key not in cache or "error" in cache[key] or "u" not in (cache.get(key) or {}).get(cfg["objects"][0], {}):
            # retry if the first requested object is missing entirely (e.g. failed ssh upload)
            if not force and key in cache and isinstance(cache[key], dict) and "error" not in cache[key]:
                # a successful perception that legitimately lacks object[0] is kept
                if any(isinstance(cache[key].get(o), dict) and "u" in cache[key][o] for o in cfg["objects"]):
                    continue
            todo.append(idx)
    if not todo:
        print(f"[{clip}] perception cached ({len(cache)} frames)", flush=True)
        return cache

    chunks = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]

    def run_chunk(args):
        ci, fr = args
        return _perceive_chunk(clip, fr, cfg, out_dir, frames_root, gpu=gpu, host=host, tag=f"c{ci}")

    print(f"[{clip}] perceiving {len(todo)} frames in {len(chunks)} chunks, {workers} workers, GPU {gpu}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for got in ex.map(run_chunk, list(enumerate(chunks))):
            with _SCRIPTS_LOCK:
                for idx, feats in got.items():
                    cache[str(idx)] = feats
                _save_json(cache_path, cache)
    return cache


# --------------------------------------------------------------------------- stage: keyframe metrics
def _box_overlap_ratio(a: dict | None, b: dict | None) -> float:
    """Intersection area of two boxes / area of box b. Boxes: dict x1,y1,x2,y2 or [x1,y1,x2,y2]."""
    if not a or not b:
        return 0.0
    if isinstance(b, (list, tuple)):
        b = {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
    if isinstance(a, (list, tuple)):
        a = {"x1": a[0], "y1": a[1], "x2": a[2], "y2": a[3]}
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    ba = max(1e-6, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
    return float(ix * iy / ba)


def _feat_box(f: dict):
    if not isinstance(f, dict):
        return None
    if f.get("box"):
        b = f["box"]
        return {"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"]}
    if f.get("bbox"):
        b = f["bbox"]
        return {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
    return None


def _gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def _phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Global translation (dx, dy) px between two grayscale frames via phase correlation."""
    h, w = a.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    A = np.fft.rfft2((a - a.mean()) * win)
    B = np.fft.rfft2((b - b.mean()) * win)
    R = A * np.conj(B)
    R /= (np.abs(R) + 1e-6)
    r = np.fft.irfft2(R, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w if ix > w // 2 else ix
    return float(dx), float(dy), float(r[iy, ix])


def frame_metrics(clip: str, idx: int, feats: dict, cfg: dict, frames_root: str) -> dict:
    """Arm occlusion, inter-frame motion and camera-stability metrics for one candidate frame."""
    im_path = _frame_path(frames_root, clip, idx)
    idxs = _frame_indices(frames_root, clip)
    if (idx - 1) in idxs:
        prev_idx = idx - 1
    elif (idx + 1) in idxs:
        prev_idx = idx + 1
    else:
        prev_idx = idx
    ga = _gray(_frame_path(frames_root, clip, prev_idx))
    gb = _gray(im_path)
    diff = np.abs(gb - ga)
    mean_abs_diff = float(diff.mean())

    # camera shift between consecutive frames (prev -> current)
    dx, dy, peak = _phase_shift(ga, gb)
    cam_shift = float(np.hypot(dx, dy))

    # static-background diff: exclude arm/object boxes dilated by 10px
    h, w = ga.shape
    mask = np.ones((h, w), dtype=bool)
    for name, f in feats.items():
        if not isinstance(f, dict) or "u" not in f:
            continue
        b = _feat_box(f)
        if not b:
            continue
        x1 = max(0, int(np.floor(b["x1"])) - 10)
        y1 = max(0, int(np.floor(b["y1"])) - 10)
        x2 = min(w, int(np.ceil(b["x2"])) + 10)
        y2 = min(h, int(np.ceil(b["y2"])) + 10)
        mask[y1:y2, x1:x2] = False
    bg_diff = float(diff[mask].mean()) if mask.any() else float("nan")

    arm = feats.get("robot_arm")
    arm_ok = isinstance(arm, dict) and "u" in arm
    arm_box = _feat_box(arm) if arm_ok else None
    occ, scores, valid, lowconf = {}, {}, [], []
    for name in cfg["objects"]:
        f = feats.get(name)
        ok = isinstance(f, dict) and "u" in f
        if ok:
            valid.append(name)
            scores[name] = float(f.get("score", 0.0))
            if scores[name] < 0.45:
                lowconf.append(name)
            occ[name] = _box_overlap_ratio(arm_box, _feat_box(f))
        else:
            occ[name] = None
    occ_vals = [v for v in occ.values() if v is not None]
    # object-object image overlap (stacked / held-together configs are unattractive for pick-place frame selection)
    pair_iou = 0.0
    pairs = []
    for ii in range(len(valid)):
        for jj in range(ii + 1, len(valid)):
            a, b = valid[ii], valid[jj]
            ba, bb = _feat_box(feats[a]), _feat_box(feats[b])
            if not ba or not bb:
                continue
            inter = _box_overlap_ratio(ba, bb) * max(1e-6, (bb["x2"] - bb["x1"]) * (bb["y2"] - bb["y1"]))
            union = max(1e-6, (ba["x2"] - ba["x1"]) * (ba["y2"] - ba["y1"])
                        + (bb["x2"] - bb["x1"]) * (bb["y2"] - bb["y1"]) - inter)
            iou = float(inter / union)
            pairs.append([a, b, iou])
            pair_iou = max(pair_iou, iou)
    return {
        "pair_iou_max": pair_iou,
        "pairs": pairs,
        "frame": idx,
        "prev_frame": prev_idx,
        "arm_detected": bool(arm_ok),
        "arm_area": float(arm.get("area", 0.0)) if arm_ok else 0.0,
        "occlusion": occ,
        "mean_occlusion": float(np.mean(occ_vals)) if occ_vals else 1.0,
        "valid_objects": valid,
        "missing_objects": [n for n in cfg["objects"] if n not in valid],
        "scores": scores,
        "lowconf_objects": lowconf,
        "mean_abs_diff": mean_abs_diff,
        "bg_diff": bg_diff,
        "cam_shift_px": cam_shift,
        "cam_shift_peak": peak,
        "obj_uv": {n: [float(feats[n]["u"]), float(feats[n]["v"])] for n in valid},
        "obj_area": {n: float(feats[n].get("area", 0.0)) for n in valid},
    }


def analyse_keyframes(clip: str, cfg: dict, cache: dict, frames_root: str, k: int = K_SELECT,
                      seed: int = 0) -> dict:
    """Compute per-frame metrics, clean-score ranking, selected-clean and random keyframe sets."""
    per = {}
    for idx in cfg["frames"]:
        feats = cache.get(str(idx), {})
        if "error" in feats:
            feats = {}
        per[str(idx)] = frame_metrics(clip, idx, feats, cfg, frames_root)

    # area-sanity and duplicate-detection flags (DINO occasionally latches a board / the same mask)
    med_area = {}
    for o in cfg["objects"]:
        areas = [per[str(i)]["obj_area"][o] for i in cfg["frames"] if o in per[str(i)]["obj_area"]]
        med_area[o] = float(np.median(areas)) if areas else 0.0
    for m in per.values():
        outl = []
        for o, a in m["obj_area"].items():
            med = med_area.get(o, 0.0)
            if med > 0 and (a > 4.0 * med or a < 0.25 * med):
                outl.append(o)
        dups = set()
        valid = list(m["obj_uv"])
        for ii in range(len(valid)):
            for jj in range(ii + 1, len(valid)):
                a, b = valid[ii], valid[jj]
                uva, uvb = m["obj_uv"][a], m["obj_uv"][b]
                aa, ab = m["obj_area"][a], m["obj_area"][b]
                if np.hypot(uva[0] - uvb[0], uva[1] - uvb[1]) < 4.0 and max(aa, ab) > 0 and 0.8 < aa / ab < 1.2:
                    dups.update([a, b])
        m["area_outliers"] = outl
        m["duplicate_objects"] = sorted(dups)
        flagged = set(outl) | dups
        m["lowconf_objects"] = sorted(set(m["lowconf_objects"]) | flagged)

    med_diff = float(np.median([m["mean_abs_diff"] for m in per.values()])) + 1e-6
    med_shift = float(np.median([m["cam_shift_px"] for m in per.values()])) + 0.5
    n_obj = max(1, len(cfg["objects"]))
    for m in per.values():
        miss = len(m["missing_objects"]) / n_obj
        lowc = len(m["lowconf_objects"]) / n_obj
        arm_pen = 0.0 if m["arm_detected"] else 0.25
        motion_n = min(m["mean_abs_diff"] / med_diff, 3.0)
        shift_n = min(m["cam_shift_px"] / med_shift, 3.0)
        m["clean_score"] = float(1.5 * m["mean_occlusion"] + 1.2 * miss + 0.6 * lowc
                                 + 0.25 * arm_pen + 0.2 * motion_n + 0.2 * shift_n
                                 + 1.2 * m.get("pair_iou_max", 0.0))
        m["motion_norm"] = float(motion_n)
        m["shift_norm"] = float(shift_n)

    def pick(kk, strict):
        elig = [m for m in per.values()
                if (not strict) or (not m["missing_objects"] and not m["lowconf_objects"])]
        elig = sorted(elig, key=lambda m: (m["clean_score"], m["mean_abs_diff"]))
        return [m["frame"] for m in elig[:kk]]

    selected = pick(k, strict=True)
    if len(selected) < k:
        selected = pick(k, strict=False)
    rng = np.random.default_rng(seed + 17)
    rand = sorted(int(v) for v in rng.choice(cfg["frames"], size=min(k, len(cfg["frames"])), replace=False))

    shifts = [m["cam_shift_px"] for m in per.values()]
    bgs = [m["bg_diff"] for m in per.values() if np.isfinite(m["bg_diff"])]
    out = {
        "clip": clip,
        "requested_objects": cfg["objects"],
        "prompts": [{"name": n, "text": t} for n, t in cfg["prompts"]],
        "candidate_frames": cfg["frames"],
        "K": k,
        "selected_clean": selected,
        "random": rand,
        "per_frame": per,
        "camera_stability": {
            "camera_type": cfg["camera_type"],
            "median_cam_shift_px": float(np.median(shifts)),
            "max_cam_shift_px": float(np.max(shifts)),
            "median_bg_diff": float(np.median(bgs)) if bgs else float("nan"),
        },
        "selection_rule": "clean_score = 1.5*mean_arm_occlusion + 1.2*missing_frac + 0.6*lowconf_frac "
                          "+ 0.25*(arm not detected) + 0.2*min(motion/median,3) + 0.2*min(cam_shift/median,3) "
                          "+ 1.2*max_pairwise_object_box_iou (avoid stacked/held-together configs); "
                          "eligible frames require all requested objects detected with score>=0.45; "
                          "lowest-K selected, frames spaced by 6 video frames (candidates).",
    }
    return out


# --------------------------------------------------------------------------- aggregation & variants
def aggregate_features(feat_list: list[dict], obj_names: list[str]) -> dict:
    """Median-combine per-object features across frames (static-camera assumption)."""
    agg = {}
    for name in obj_names:
        rows = [f[name] for f in feat_list if isinstance(f.get(name), dict) and "u" in f[name]]
        if not rows:
            continue
        us = np.array([r["u"] for r in rows], float)
        vs = np.array([r["v"] for r in rows], float)
        areas = np.array([r.get("area", 0.0) for r in rows], float)
        sa = np.array([r.get("sqrt_area", np.sqrt(max(r.get("area", 0.0), 1e-6))) for r in rows], float)
        rgbs = np.array([r.get("mean_rgb", [128, 128, 128]) for r in rows], float)
        agg[name] = {
            "u": float(np.median(us)), "v": float(np.median(vs)),
            "area": float(np.median(areas)), "sqrt_area": float(np.median(sa)),
            "mean_rgb": [float(v) for v in rgbs.mean(axis=0)],
            "score": float(np.median([r.get("score", 0.0) for r in rows])),
            "n_frames": len(rows),
            "std_u": float(us.std()), "std_v": float(vs.std()),
        }
    return agg


def _obs_feat(feats: dict, palette: dict) -> dict:
    obs = {}
    for name, f in feats.items():
        key = f"obj_{name}"
        if key in palette and isinstance(f, dict) and "u" in f:
            obs[key] = {kk: f[kk] for kk in ("u", "v", "area", "sqrt_area") if kk in f}
    return obs


def _resolve_roles(objs: list[str], target: str, goal: str) -> tuple[str, str, dict]:
    names = list(objs)
    t_req, g_req = target, goal
    t = target if target in names else (names[0] if names else "")
    g = goal if goal in names else next((n for n in reversed(names) if n != t), t)
    fb = {"target_requested": t_req, "goal_requested": g_req, "target_used": t, "goal_used": g,
          "fallback": bool(t != t_req or g != g_req)}
    return t, g, fb


def _cross_frame(spec_rev: SceneSpec, clean_feats: dict[int, dict], clean_frames: list[int]) -> dict:
    """Per-object pixel spread across clean frames and revised-camera xy spread (mm)."""
    px_std, xy_mm = {}, {}
    for o in spec_rev.objects:
        uvs = []
        for idx in clean_frames:
            f = clean_feats.get(str(idx), {}).get(o.name)
            if isinstance(f, dict) and "u" in f:
                uvs.append((float(f["u"]), float(f["v"])))
        if len(uvs) < 2:
            continue
        uv = np.array(uvs, float)
        px_std[o.name] = float(np.hypot(uv[:, 0].std(), uv[:, 1].std()))
        z = _z_vis(o)
        xys = np.array([spec_rev.camera.backproject((u, v), z) for u, v in uvs], float)
        xy_mm[o.name] = float(np.hypot(xys[:, 0].std(), xys[:, 1].std()) * 1000.0)
    return {
        "px_std": px_std, "px_std_mean": float(np.mean(list(px_std.values()))) if px_std else float("nan"),
        "xy_spread_mm": xy_mm,
        "xy_spread_mm_mean": float(np.mean(list(xy_mm.values()))) if xy_mm else float("nan"),
        "clean_frames": clean_frames,
    }


def _make_variant_obs(variant: str, cache: dict, cfg: dict, key: dict) -> tuple[dict, list[int], str]:
    obj_names = cfg["objects"]
    clean = key["selected_clean"]
    frames = cfg["frames"]
    if variant == "single_first":
        idx = frames[0]
        return {n: cache[str(idx)][n] for n in obj_names if isinstance(cache.get(str(idx), {}).get(n), dict) and "u" in cache[str(idx)][n]}, [idx], f"frame_{idx:04d}.png"
    if variant == "single_clean":
        idx = clean[0]
        return {n: cache[str(idx)][n] for n in obj_names if isinstance(cache.get(str(idx), {}).get(n), dict) and "u" in cache[str(idx)][n]}, [idx], f"frame_{idx:04d}.png"
    if variant == "multi_clean":
        idxs = list(clean)
    elif variant == "multi_random":
        idxs = list(key["random"])
    else:
        raise ValueError(variant)
    fl = [cache[str(i)] for i in idxs if isinstance(cache.get(str(i)), dict) and "error" not in cache[str(i)]]
    agg = aggregate_features(fl, obj_names)
    return agg, idxs, f"frame_{idxs[0]:04d}.png"


def _plot_overlay(out_path: str, img_path: str, obs_feat: dict, spec_rev: SceneSpec, title: str,
                  clean_overlay: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = np.array(Image.open(img_path).convert("RGB"))
    proj = projected_centroids(spec_rev)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=130)
    ax.imshow(img)
    for key, f in obs_feat.items():
        name = key.replace("obj_", "", 1)
        ax.plot(f["u"], f["v"], "o", ms=12, mfc="none", mec="white", mew=1.8)
        ax.plot(proj.get(key, (np.nan, np.nan))[0], proj.get(key, (np.nan, np.nan))[1], "x",
                ms=9, mew=2, color="magenta")
        ax.text(f["u"] + 4, f["v"] - 6, name, color="white", fontsize=8,
                bbox=dict(facecolor="black", alpha=0.45, pad=0.8, lw=0))
    if clean_overlay:
        for name, uvs in clean_overlay.items():
            uv = np.array(uvs, float)
            ax.plot(uv[:, 0], uv[:, 1], "+", ms=6, color="cyan", mew=1.0)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    _ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path)
    plt.close(fig)


def _plot_keyframes(clip_dir: str, key: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = key["candidate_frames"]
    sel = set(key["selected_clean"])
    rnd = set(key["random"])
    objs = key["requested_objects"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), dpi=130, sharex=True)
    x = np.arange(len(frames))
    for o in objs:
        occ = [key["per_frame"][str(i)]["occlusion"].get(o) for i in frames]
        axes[0].plot(x, [np.nan if v is None else v for v in occ], "o-", label=f"{o} occ")
    axes[0].plot(x, [key["per_frame"][str(i)]["mean_occlusion"] for i in frames], "k--", lw=2,
                 label="mean occ")
    axes[0].set_ylabel("arm occlusion ratio")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=7, ncol=4)
    axes[0].grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(x, [key["per_frame"][str(i)]["mean_abs_diff"] for i in frames], "s-", color="tab:blue",
             label="mean abs diff (gray)")
    ax2.set_ylabel("mean abs diff", color="tab:blue")
    ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(x, [key["per_frame"][str(i)]["cam_shift_px"] for i in frames], "^-", color="tab:red",
              label="cam shift px")
    ax2b.set_ylabel("camera shift px", color="tab:red")
    for ax_ in (axes[0], ax2):
        for j, i in enumerate(frames):
            if i in sel:
                ax_.axvspan(j - 0.35, j + 0.35, color="tab:green", alpha=0.22)
            if i in rnd:
                ax_.plot(j, ax_.get_ylim()[1], marker="v", color="tab:orange", ms=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(i) for i in frames], fontsize=8)
    ax2.set_xlabel("candidate frame (green band = selected clean K, orange v = random K)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    fig.suptitle(f"{key['clip']}: keyframe metrics (clean score selects low-occlusion, low-motion frames)", fontsize=9)
    fig.tight_layout()
    _ensure_dir(os.path.join(clip_dir, "plots"))
    fig.savefig(os.path.join(clip_dir, "plots", "keyframe_scores.png"))
    plt.close(fig)


def _plot_cross_frame(clip_dir: str, clip: str, key: dict, cache: dict, frames_root: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = key["candidate_frames"]
    sel = set(key["selected_clean"])
    objs = key["requested_objects"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=130)
    for o in objs:
        us = [key["per_frame"][str(i)]["obj_uv"].get(o, [np.nan, np.nan])[0] for i in frames]
        vs = [key["per_frame"][str(i)]["obj_uv"].get(o, [np.nan, np.nan])[1] for i in frames]
        axes[0].plot(frames, us, "o-", ms=4, label=f"{o} u")
        axes[0].plot(frames, vs, "s--", ms=4, label=f"{o} v")
    for ax in axes:
        for j, i in enumerate(frames):
            if i in sel:
                ax.axvspan(i - 1.5, i + 1.5, color="tab:green", alpha=0.18)
    axes[0].set_xlabel("frame index (green = selected clean)")
    axes[0].set_ylabel("pixel coordinate")
    axes[0].set_title("object centroid trajectory (all candidates)", fontsize=9)
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(alpha=0.3)

    # right panel: centroids of selected clean frames overlaid on first clean frame
    idx0 = key["selected_clean"][0]
    img = np.array(Image.open(_frame_path(frames_root, clip, idx0)).convert("RGB"))
    axes[1].imshow(img)
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(objs))))
    for k, o in enumerate(objs):
        pts = []
        for i in key["selected_clean"]:
            f = cache.get(str(i), {}).get(o)
            if isinstance(f, dict) and "u" in f:
                pts.append((f["u"], f["v"]))
        if pts:
            pts = np.array(pts)
            axes[1].plot(pts[:, 0], pts[:, 1], "o-", ms=6, color=colors[k], label=o)
    axes[1].set_title(f"clean keyframes overlaid on frame {idx0}", fontsize=9)
    axes[1].legend(fontsize=7)
    axes[1].axis("off")
    fig.suptitle(f"{clip}: cross-frame object positions (pixel spread across clean K)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(clip_dir, "plots", "cross_frame.png"))
    plt.close(fig)


def compare_clip(clip: str, cfg: dict, cache: dict, key: dict, out_dir: str, frames_root: str,
                 iters: int = 4, tol: float = 2.0) -> dict:
    """Run revise_real for the four variants and collect residual + cross-frame consistency."""
    cdir = _ensure_dir(os.path.join(out_dir, clip))
    clean_feats = {str(i): cache.get(str(i), {}) for i in key["selected_clean"]}
    variants = ["single_first", "single_clean", "multi_clean", "multi_random"]
    rows = {}
    for variant in variants:
        feats, used_frames, ref_name = _make_variant_obs(variant, cache, cfg, key)
        vdir = _ensure_dir(os.path.join(cdir, "variants", variant))
        if not feats:
            rows[variant] = {"variant": variant, "error": "no object features", "frames_used": used_frames}
            continue
        names = list(feats.keys())
        t_used, g_used, role_fb = _resolve_roles(names, cfg["target"], cfg["goal"])
        palette = register_palette(feats, exclude=NON_OBJECT_NAMES)
        palette[BG_KEY] = list(TABLE_RGB)
        obs_feat = _obs_feat(feats, palette)
        img_h = Image.open(_frame_path(frames_root, clip, cfg["frames"][0])).size
        cam = CameraSpec(pos=list(CAM_POS), lookat=list(CAM_LOOKAT), fovy=CAM_FOVY,
                         width=img_h[0], height=img_h[1])
        spec0 = scene_from_features(feats, cam, exclude=NON_OBJECT_NAMES,
                                    roles={"target": t_used, "goal_region": g_used})
        # ensure task roles are valid
        spec0.task.target, spec0.task.goal_region = t_used, g_used
        spec0.meta["palette"] = dict(palette)
        sim0, st0 = render_features_dynamic(spec0, palette)
        r0 = residual_px(sim0, obs_feat)
        spec_rev, hist = revise_real(spec0, obs_feat, palette, iters=iters, tol=tol)
        spec_rev.meta["palette"] = dict(palette)
        sim1, st1 = render_features_dynamic(spec_rev, palette)
        r1 = residual_px(sim1, obs_feat)
        spec0.save(os.path.join(vdir, "scene_initial.json"))
        spec_rev.save(os.path.join(vdir, "scene_revised.json"))
        _save_json(os.path.join(vdir, "revise_history.json"), hist)

        cf = _cross_frame(spec_rev, clean_feats, key["selected_clean"])
        # per-object per-frame positions on the clean frames with the revised camera (for plotting)
        clean_pos = {}
        for o in spec_rev.objects:
            pts = []
            for i in key["selected_clean"]:
                f = clean_feats.get(str(i), {}).get(o.name)
                if isinstance(f, dict) and "u" in f:
                    pts.append([float(f["u"]), float(f["v"])])
            clean_pos[o.name] = pts
        img_used = _frame_path(frames_root, clip, used_frames[0])
        _plot_overlay(os.path.join(cdir, "plots", f"overlay_{variant}.png"), img_used, obs_feat, spec_rev,
                      f"{clip} / {variant}: o=obs, x=sim after revise (final {r1['mean_px']:.2f}px)",
                      clean_overlay=None if variant.startswith("single") else clean_pos)

        rows[variant] = {
            "variant": variant,
            "frames_used": used_frames,
            "reference_image": ref_name,
            "n_objects": len(spec_rev.objects),
            "objects": [o.name for o in spec_rev.objects],
            "requested_objects": cfg["objects"],
            "missing_objects": [n for n in cfg["objects"] if n not in names],
            "task_roles": role_fb,
            "palette": palette,
            "initial": {"combined_px": float(r0["mean_px"]), "centroid_px": float(r0["centroid_px"]),
                        "size_px": float(r0["size_px"])},
            "final": {"combined_px": float(r1["mean_px"]), "centroid_px": float(r1["centroid_px"]),
                      "size_px": float(r1["size_px"])},
            "revise_steps": len(hist),
            "revise_accepted": int(sum(1 for h in hist if h.get("accepted"))),
            "stable_initial": bool(st0), "stable_revised": bool(st1),
            "camera_pos_initial": [float(v) for v in spec0.camera.pos],
            "camera_pos_revised": [float(v) for v in spec_rev.camera.pos],
            "layout_xy": {o.name: [float(o.xy[0]), float(o.xy[1])] for o in spec_rev.objects},
            "half_m": {o.name: float(o.half) for o in spec_rev.objects},
            "cross_frame": cf,
        }
        print(f"  [{clip}/{variant}] init {r0['mean_px']:.2f}px (cen {r0['centroid_px']:.2f}, "
              f"size {r0['size_px']:.2f}) -> final {r1['mean_px']:.2f}px (cen {r1['centroid_px']:.2f}, "
              f"size {r1['size_px']:.2f}); px_std={cf['px_std_mean']:.2f}, "
              f"xy_spread={cf['xy_spread_mm_mean']:.1f}mm")

    _plot_keyframes(cdir, key)
    _plot_cross_frame(cdir, clip, key, cache, frames_root)
    _plot_compare(cdir, clip, rows)
    raw_spread = {}
    for o in cfg["objects"]:
        uvs = [key["per_frame"][str(i)]["obj_uv"][o] for i in key["selected_clean"]
               if o in key["per_frame"][str(i)]["obj_uv"]]
        if len(uvs) >= 2:
            uv = np.array(uvs, float)
            raw_spread[o] = float(np.hypot(uv[:, 0].std(), uv[:, 1].std()))
    compare = {
        "clip": clip,
        "camera_stability": key["camera_stability"],
        "selected_clean": key["selected_clean"],
        "random": key["random"],
        "variants": rows,
        "raw_px_spread_clean": raw_spread,
    }
    _save_json(os.path.join(cdir, "compare.json"), compare)
    return compare


def _plot_compare(clip_dir: str, clip: str, rows: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [v for v in rows if "error" not in rows[v]]
    if not names:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=130)
    x = np.arange(len(names))
    w = 0.38
    init = [rows[v]["initial"]["combined_px"] for v in names]
    fin = [rows[v]["final"]["combined_px"] for v in names]
    cen = [rows[v]["final"]["centroid_px"] for v in names]
    siz = [rows[v]["final"]["size_px"] for v in names]
    axes[0].bar(x - w / 2, init, w, label="initial", color="tab:gray")
    axes[0].bar(x + w / 2, fin, w, label="final", color="tab:green")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=20, fontsize=7)
    axes[0].set_ylabel("combined residual px"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[1].bar(x - w / 2, cen, w, label="centroid px", color="tab:blue")
    axes[1].bar(x + w / 2, siz, w, label="size px", color="tab:orange")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=20, fontsize=7)
    axes[1].set_ylabel("final residual component px"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    pxs = [rows[v]["cross_frame"]["px_std_mean"] for v in names]
    xys = [rows[v]["cross_frame"]["xy_spread_mm_mean"] for v in names]
    axes[2].bar(x - w / 2, pxs, w, label="px std", color="tab:purple")
    ax2 = axes[2].twinx()
    ax2.bar(x + w / 2, xys, w, label="xy spread mm", color="tab:red", alpha=0.7)
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, rotation=20, fontsize=7)
    axes[2].set_ylabel("px std"); ax2.set_ylabel("mm spread")
    axes[2].set_title("cross-frame consistency", fontsize=8)
    fig.suptitle(f"{clip}: single vs multi-frame variant comparison", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(clip_dir, "plots", "compare_variants.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- stage: expansion
def pick_eval_variant(clip: str, compare: dict) -> str | None:
    """Choose the revised variant used for expansion/latency/RSI."""
    cfg = CLIPS[clip]
    rows = compare["variants"]
    cands = []
    for v in ("multi_clean", "single_clean", "multi_random", "single_first"):
        r = rows.get(v)
        if not r or "error" in r:
            continue
        if r["missing_objects"]:
            continue
        cands.append((v, r["final"]["combined_px"]))
    if not cands:
        return None
    d = dict(cands)
    # prefer multi_clean unless a single frame is clearly (< 0.8x) better
    if "multi_clean" in d:
        sc = d.get("single_clean")
        if sc is None or d["multi_clean"] <= 1.25 * sc:
            return "multi_clean"
    return min(cands, key=lambda t: t[1])[0]


def expand_clip(clip: str, out_dir: str, variant: str, n: int = 12, sigma: float = 0.04,
                bound: float = 0.28, seed: int = 0) -> dict:
    edir = _ensure_dir(os.path.join(out_dir, "expansion"))
    spec_path = os.path.join(out_dir, clip, "variants", variant, "scene_revised.json")
    spec = SceneSpec.load(spec_path)
    src_checks = check_scene(spec, bound=0.30)
    scenes, stats = expand_layout(spec, n=n, seed=seed, sigma=sigma, bound=bound)
    anchors = [anchor_agreement(c, spec) for c in scenes]
    rec = {
        "clip": clip,
        "variant": variant,
        "n_requested": n,
        "sigma": sigma,
        "bound_param": bound,
        "bound_check": 0.30,
        "source_valid_checks": src_checks,
        "source_valid": bool(scene_ok(src_checks)),
        "source_objects": {o.name: {"xy": [float(o.xy[0]), float(o.xy[1])], "half": float(o.half),
                                    "kind": o.kind} for o in spec.objects},
        "stats": stats,
        "anchors": [float(a) for a in anchors],
        "scenes": [c.to_dict() for c in scenes],
    }
    out_path = os.path.join(edir, f"expansion_{clip}.json")
    _save_json(out_path, rec)
    print(f"  [expand/{clip}] variant={variant} generated={stats['generated']}/{n} "
          f"valid_rate={stats['valid_rate']:.2f} anchor_mean={stats['anchor_mean']:.3f} "
          f"source_valid={rec['source_valid']}")
    return rec


# --------------------------------------------------------------------------- stage: latency & RSI
def _load_eval_scene(clip: str, out_dir: str, variant: str) -> tuple[SceneSpec, dict, str, str, str]:
    cfg = CLIPS[clip]
    spec = SceneSpec.load(os.path.join(out_dir, clip, "variants", variant, "scene_revised.json"))
    palette = spec.meta.get("palette") or {}
    spec = prepare_scene(spec, cfg["target"], cfg["goal"])
    tcol = spec.obj(cfg["target"]).color
    gcol = spec.obj(cfg["goal"]).color
    return spec, palette, cfg["target"], cfg["goal"], (tcol, gcol)


def _safe_episode(env, protocol, t_think, seed, graph_factory, goal_name, amp, period,
                  T_budget=20.0, jitter=0.006) -> dict:
    try:
        return run_episode(env, protocol, t_think, seed=seed, T_budget=T_budget, amp=amp, period=period,
                           jitter=jitter, graph_factory=graph_factory, goal_name=goal_name)
    except Exception as e:  # noqa: BLE001
        return {"protocol": protocol, "t_think": t_think, "seed": seed, "success": False,
                "released": False, "time": T_budget, "at_score": 0.0,
                "final_dist_mm": float("nan"), "error": repr(e)}


def safe_evaluate(env, graph_factory, goal_name, protocols=("offline", "rt_1.0"),
                  think_times=(0.05, 0.3, 0.9), n_episodes: int = 4, seed: int = 0,
                  T_budget: float = 20.0, amp: float = 0.09, period: float = 6.0) -> list[dict]:
    rows = []
    for protocol in protocols:
        for t_think in think_times:
            eps = [_safe_episode(env, protocol, t_think, seed + k, graph_factory, goal_name, amp, period,
                                 T_budget=T_budget) for k in range(n_episodes)]
            sr = float(np.mean([e["success"] for e in eps]))
            at = float(np.mean([e["at_score"] for e in eps]))
            tm = float(np.mean([e["time"] for e in eps]))
            fd = float(np.nanmean([e["final_dist_mm"] for e in eps])) if any(
                np.isfinite(e["final_dist_mm"]) for e in eps) else float("nan")
            rel = float(np.mean([e.get("released", False) for e in eps]))
            errs = sum(1 for e in eps if e.get("error"))
            rows.append({"protocol": protocol, "t_think": t_think, "n": n_episodes,
                         "success_rate": sr, "at_score": at, "mean_time_s": tm,
                         "mean_final_dist_mm": fd, "release_rate": rel, "n_errors": errs,
                         "episodes": eps})
            print(f"  [{protocol:8s} think={t_think:4.2f}s] SR={sr:.2f} AT={at:.3f} release={rel:.2f} "
                  f"t={tm:.2f}s dist={fd:.1f}mm errs={errs}")
    return rows


def latency_clip(clip: str, out_dir: str, variant: str, n_episodes: int = 4,
                 think_times=(0.05, 0.3, 0.9), amp: float = 0.09, period: float = 6.0,
                 protocols=("offline", "rt_1.0")) -> dict:
    from .sim_world import SimEnv

    ldir = _ensure_dir(os.path.join(out_dir, "latency"))
    spec, palette, target, goal, (tcol, gcol) = _load_eval_scene(clip, out_dir, variant)
    env = SimEnv(spec)
    t0 = time.time()
    try:
        rows = safe_evaluate(env, make_dynamic_graph(palette, tcol, gcol), goal,
                             protocols=protocols, think_times=think_times, n_episodes=n_episodes,
                             seed=0, amp=amp, period=period)
    finally:
        env.close()
    rec = {"clip": clip, "variant": variant, "target": target, "goal": goal,
           "target_color": tcol, "goal_color": gcol,
           "target_half_m": float(spec.obj(target).half), "goal_half_m": float(spec.obj(goal).half),
           "target_height_m": float(spec.obj(target).z_rest + spec.obj(target).h),
           "amp": amp, "period": period, "n_episodes": n_episodes, "rows": rows,
           "elapsed_s": time.time() - t0}
    _save_json(os.path.join(ldir, f"latency_{clip}.json"), rec)
    print(f"[latency/{clip}] variant={variant} elapsed={time.time() - t0:.1f}s")
    return rec


def rsi_clip(clip: str, out_dir: str, variant: str, gens: int = 4, protocol: str = "rt_1.0",
             t_think: float = 0.3, n: int = 4, seed: int = 0, target_sr: float = 0.5) -> dict:
    from .sim_world import SimEnv

    rdir = _ensure_dir(os.path.join(out_dir, "rsi"))
    spec, palette, target, goal, (tcol, gcol) = _load_eval_scene(clip, out_dir, variant)
    gf = make_dynamic_graph(palette, tcol, gcol)
    env = SimEnv(spec)
    diff = Difficulty()
    rows, hard = [], []
    t0 = time.time()
    try:
        for g in range(gens):
            eps = [_safe_episode(env, protocol, t_think, seed + 100 * g + k, gf, goal,
                                 diff.amp, diff.period, jitter=diff.jitter) for k in range(n)]
            sr = float(np.mean([e["success"] for e in eps]))
            at = float(np.mean([e["at_score"] for e in eps]))
            fails = [e for e in eps if not e["success"]]
            reason = {"timeout": 0, "miss": 0, "error": 0}
            for e in fails:
                if e.get("error"):
                    reason["error"] += 1
                else:
                    reason["timeout" if e.get("released") is False else "miss"] += 1
            stats = {"sr": sr, "at": at, "n": n, "failures": len(fails), "reason": reason}
            next_diff, action = escalate(diff, stats, g, target_sr=target_sr)
            rows.append({"gen": g, "difficulty": diff.to_dict(), "sr": sr, "at": at,
                         "failures": len(fails), "reason": reason, "action": action,
                         "next_difficulty": next_diff.to_dict()})
            for e in eps:
                if not e["success"]:
                    hard.append({"gen": g, "difficulty": diff.to_dict(), "episode": e})
            print(f"  [rsi/{clip} gen {g}] diff(amp={diff.amp:.3f}, period={diff.period:.2f}s, "
                  f"jitter={diff.jitter:.3f}) SR={sr:.2f} AT={at:.3f} -> {action}")
            diff = next_diff
    finally:
        env.close()
    rec = {"clip": clip, "variant": variant, "target": target, "goal": goal,
           "protocol": protocol, "t_think": t_think, "n": n, "target_sr": target_sr,
           "gens": rows, "hard_cases": hard, "elapsed_s": time.time() - t0}
    _save_json(os.path.join(rdir, f"rsi_{clip}.json"), rec)
    return rec


# --------------------------------------------------------------------------- report (filled after results)
def write_report(out_dir: str) -> str:
    return _build_report(out_dir)


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        if np.isnan(v):
            return "nan"
        return f"{v:.{nd}f}"
    return str(v)


def _build_report(out_dir: str) -> str:
    """Compose REAL_VIDEO_V2_REPORT.md from the saved jsons."""
    out = out_dir
    lines: list[str] = []
    A = lines.append
    compares = {}
    keys = {}
    for clip in CLIPS:
        c = _load_json(os.path.join(out, clip, "compare.json"))
        k = _load_json(os.path.join(out, clip, "keyframes.json"))
        if c:
            compares[clip] = c
        if k:
            keys[clip] = k
    exps = {c: _load_json(os.path.join(out, "expansion", f"expansion_{c}.json")) for c in compares}
    lats = {c: _load_json(os.path.join(out, "latency", f"latency_{c}.json")) for c in compares}
    rsis = {c: _load_json(os.path.join(out, "rsi", f"rsi_{c}.json")) for c in compares}
    exps = {k: v for k, v in exps.items() if v}
    lats = {k: v for k, v in lats.items() if v}
    rsis = {k: v for k, v in rsis.items() if v}

    # combined machine-readable tables
    lat_table = []
    for clip, r in lats.items():
        if "error" in r:
            lat_table.append({"clip": clip, "error": r["error"]})
            continue
        for row in r["rows"]:
            lat_table.append({"clip": clip, "variant": r["variant"], "target": r["target"],
                              "goal": r["goal"], "protocol": row["protocol"], "t_think": row["t_think"],
                              "n": row["n"], "success_rate": row["success_rate"], "at_score": row["at_score"],
                              "mean_time_s": row["mean_time_s"], "mean_final_dist_mm": row["mean_final_dist_mm"],
                              "release_rate": row.get("release_rate"), "n_errors": row.get("n_errors", 0)})
    if lat_table:
        _save_json(os.path.join(out, "latency", "latency_table.json"), lat_table)
    rsi_summary = []
    for clip, r in rsis.items():
        if "error" in r:
            rsi_summary.append({"clip": clip, "error": r["error"]})
            continue
        rsi_summary.append({"clip": clip, "variant": r["variant"], "t_think": r["t_think"],
                            "protocol": r["protocol"],
                            "gens": [{"gen": g["gen"], "difficulty": g["difficulty"], "sr": g["sr"],
                                      "at": g["at"], "failures": g["failures"], "action": g["action"]}
                                     for g in r["gens"]],
                            "n_hard_cases": len(r["hard_cases"])})
    if rsi_summary:
        _save_json(os.path.join(out, "rsi", "rsi_summary.json"), rsi_summary)

    A("# Real2Sim2Real 真实视频 v2：关键帧选择 / 多帧聚合 / 扩充与 RSI（2026-12-24）\n")
    A("本模块 `r2s2r/real_video_v2.py` 在既有真实视频链路之上新增三部分："
      "(1) 遮挡感知关键帧选择；(2) 单帧 vs 多帧（中位数聚合）对比与跨帧一致性度量；"
      "(3) 真实修订场景上的布局扩充（`expand_layout`）与脚本策略延迟评测 / RSI 难度阶梯。"
      "感知为 148 上 Grounding DINO + SAM3（`open_vocab.perceive_remote`，GPU 3，10 帧/片段，全部缓存）。\n")

    A("## 0. 片段与任务角色配置\n")
    A("| 片段 | 候选帧 | 提示词（对象 + robot_arm） | target → goal | 相机 |")
    A("|---|---|---|---|---|")
    for clip, cfg in CLIPS.items():
        pr = ", ".join(f"{n}=\"{t}\"" for n, t in cfg["prompts"])
        A(f"| {clip} | {len(cfg['frames'])} 帧 ({cfg['frames'][0]}..{cfg['frames'][-1]}) | {pr} | "
          f"{cfg['target']} → {cfg['goal']} | {cfg['camera_type']} |")
    A("")
    for clip, cfg in CLIPS.items():
        A(f"- `{clip}`：{cfg['note']}")
    A("")

    # ---- Q1 keyframe selection
    A("## 1. 遮挡感知关键帧选择是否有效？\n")
    A("指标：机械臂 bbox 与物体 bbox 的交叠面积 / 物体 bbox 面积（逐对象，取均值）；"
      "帧间运动 = 相邻视频帧灰度平均绝对差；相机稳定性 = 相邻帧相位相关平移（px）。"
      "clean score 越低越干净（含漏检/低置信度/机械臂未检出惩罚）。\n")
    A("| 片段 | 相机类型 | 相机平移中位/最大 (px) | 选中 clean K 帧 | 随机 K 帧 | 选中帧平均遮挡 | 全体平均遮挡 | 选中帧平均帧间差 | 全体平均帧间差 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for clip, k in keys.items():
        pf = k["per_frame"]
        sel = k["selected_clean"]
        all_m = [pf[str(i)] for i in k["candidate_frames"]]
        def avg(items, key):
            vals = [m[key] for m in items if m.get(key) is not None and np.isfinite(m[key])]
            return float(np.mean(vals)) if vals else float("nan")
        A(f"| {clip} | {k['camera_stability']['camera_type']} | "
          f"{k['camera_stability']['median_cam_shift_px']:.2f} / {k['camera_stability']['max_cam_shift_px']:.2f} | "
          f"{sel} | {k['random']} | {avg([pf[str(i)] for i in sel], 'mean_occlusion'):.2f} | "
          f"{avg(all_m, 'mean_occlusion'):.2f} | {avg([pf[str(i)] for i in sel], 'mean_abs_diff'):.2f} | "
          f"{avg(all_m, 'mean_abs_diff'):.2f} |")
    A("")
    A("关键帧指标图/跨帧轨迹图见各片段 `plots/keyframe_scores.png`、`plots/cross_frame.png`。\n")

    # ---- Q2 multi-frame
    A("## 2. 多帧聚合 vs 单帧：残差、可辨识性与跨帧一致性\n")
    A("变体：`single_first`=第 0 帧（v2 基线）；`single_clean`=选中 clean 帧中得分最高的一帧；"
      "`multi_clean`=clean K 帧逐对象中位数聚合；`multi_random`=随机 K 帧中位数聚合（对照）。"
      "残差为 `revise_real` 前后对观测的 combined/centroid/size（px）。"
      "跨帧一致性：clean K 帧上物体像素位置标准差（px）与用修订后相机反投影得到的 xy 离散度（mm，含物体真实运动）。\n")
    for clip, c in compares.items():
        A(f"### {clip}（相机：{c['camera_stability']['camera_type']}，相机平移中位 {c['camera_stability']['median_cam_shift_px']:.2f} px）\n")
        A("| 变体 | 用帧 | 物体数 | 初始 combined | 修订后 combined | 质心 px | 尺寸 px | 接受步 | 像素离散 (px) | xy 离散 (mm) |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for v in ("single_first", "single_clean", "multi_clean", "multi_random"):
            r = c["variants"].get(v)
            if not r or "error" in r:
                A(f"| {v} | - | - | - | - | - | - | - | - | - |")
                continue
            cf = r["cross_frame"]
            A(f"| {v} | {r['frames_used']} | {r['n_objects']} | {r['initial']['combined_px']:.2f} | "
              f"{r['final']['combined_px']:.2f} | {r['final']['centroid_px']:.2f} | {r['final']['size_px']:.2f} | "
              f"{r['revise_accepted']}/{r['revise_steps'] - 1} | {cf['px_std_mean']:.2f} | {cf['xy_spread_mm_mean']:.1f} |")
        A("")
        # compact per-object detail for multi_clean vs single_clean
        mc, sc = c["variants"].get("multi_clean"), c["variants"].get("single_clean")
        if mc and sc and "error" not in mc and "error" not in sc:
            A(f"- 逐对象像素离散（clean K）：" + ", ".join(
                f"{o}={mc['cross_frame']['px_std'].get(o, float('nan')):.1f}px/xy={mc['cross_frame']['xy_spread_mm'].get(o, float('nan')):.0f}mm"
                for o in CLIPS[clip]["objects"]) + "。")
            A(f"- 物体半径估计 (m)：single_clean " + ", ".join(f"{o}={sc['half_m'].get(o, float('nan')):.3f}" for o in sc['half_m']) +
              "；multi_clean " + ", ".join(f"{o}={mc['half_m'].get(o, float('nan')):.3f}" for o in mc['half_m']) + "。")
            A(f"- 修订相机位置：single_clean {np.round(sc['camera_pos_revised'], 3).tolist()}；"
              f"multi_clean {np.round(mc['camera_pos_revised'], 3).tolist()}。\n")

    # ---- Q3 expansion
    A("## 3. 真实场景扩充（expand_layout）\n")
    if exps:
        A("| 片段 | 变体 | 源场景通过 check_scene(0.30) | 请求/生成 | 尝试次数 | 有效产出率 | anchor 均值/最小 |")
        A("|---|---|---|---|---|---|---|")
        for clip, r in exps.items():
            s = r["stats"]
            A(f"| {clip} | {r['variant']} | {r['source_valid']} | {s['requested']}/{s['generated']} | {s['attempts']} | "
              f"{s['valid_rate']:.2f} | {_fmt(s['anchor_mean'], 3)} / {_fmt(s['anchor_min'], 3)} |")
        A("")
        for clip, r in exps.items():
            failed = [c for c in r["source_valid_checks"] if not c["ok"]]
            if failed:
                A(f"- `{clip}` 源场景未通过：{failed}")
        A("")
    else:
        A("（无扩充结果）\n")

    # ---- Q3 latency
    A("## 4. 真实场景脚本策略延迟评测（n=4）\n")
    if lats:
        A("| 片段 | target→goal | target 半径/高 (m) | goal 半径 (m) | 协议 | think 0.05 | 0.3 | 0.9 |")
        A("|---|---|---|---|---|---|---|---|")
        for clip, r in lats.items():
            if "error" in r:
                A(f"| {clip} | - | - | - | ERROR | {r['error']} | | |")
                continue
            by = {}
            for row in r["rows"]:
                by[(row["protocol"], row["t_think"])] = row
            for proto in ("offline", "rt_1.0"):
                cells = []
                for tt in (0.05, 0.3, 0.9):
                    row = by.get((proto, tt))
                    cells.append("-" if not row else f"SR {row['success_rate']:.2f} / AT {row['at_score']:.2f}")
                A(f"| {clip} | {r['target']}→{r['goal']} | {r['target_half_m']:.3f} / {r['target_height_m']:.3f} | "
                  f"{r['goal_half_m']:.3f} | {proto} | " + " | ".join(cells) + " |")
        A("")
        A("诊断（released = 是否完成释放，n_errors = 策略异常/接地失败）：\n")
        A("| 片段 | 协议 | think | released | errors | 平均末距 (mm) |")
        A("|---|---|---|---|---|---|")
        for clip, r in lats.items():
            if "error" in r:
                continue
            for row in r["rows"]:
                if row["protocol"] == "rt_1.0":
                    A(f"| {clip} | {row['protocol']} | {row['t_think']:.2f} | {row['release_rate']:.2f} | "
                      f"{row['n_errors']} | {_fmt(row['mean_final_dist_mm'], 1)} |")
        A("")
    else:
        A("（无延迟评测结果）\n")

    # ---- Q3 rsi
    A("## 5. 真实场景 RSI 难度阶梯（rt_1.0，4 代）\n")
    if rsis:
        for clip, r in rsis.items():
            if "error" in r:
                A(f"- `{clip}` FAILED: {r['error']}")
                continue
            A(f"### {clip}（t_think={r['t_think']}s, n={r['n']}, target_sr={r['target_sr']}）\n")
            A("| 代 | amp (m) | period (s) | jitter (m) | 目标速度 (m/s) | SR | AT | 失败 | 动作 |")
            A("|---|---|---|---|---|---|---|---|---|")
            for row in r["gens"]:
                d = row["difficulty"]
                A(f"| {row['gen']} | {d['amp']:.3f} | {d['period']:.2f} | {d['jitter']:.3f} | {d['goal_speed_mps']:.3f} | "
                  f"{row['sr']:.2f} | {row['at']:.3f} | {row['failures']}/{r['n']} | {row['action']} |")
            A(f"- 难例数：{len(r['hard_cases'])}；失败原因统计：{r['gens'][0]['reason']} ... "
              f"{r['gens'][-1]['reason']}。\n")
            A("")
    else:
        A("（无 RSI 结果）\n")

    # ---- conclusions
    A("## 6. 结论与局限\n")
    A("### 6.1 遮挡感知关键帧选择有效吗？—— 有效，但前提是感知可靠，且须同时惩罚物体间重叠/重复检测\n")
    A("- **避免“沙盒全拒”的退化**：`aloha_unleashed_gear_insert` 第 0 帧 `socket` 与 `gear` 掩码完全重合"
      "（同 uv、同面积，DINO 重复检测同一目标），修订时两圆柱在仿真中重叠 → `check_scene` 的 `no_overlap` 永不通过，"
      "`single_first` 残差 25.72px 一步未动；关键帧选择把重复检测标为低置信并把 clean 帧选到 f18/f48/f54/f42，"
      "`single_clean` 7.59→6.03px（接受 2 步）。`mobile_aloha_cook_shrimp` 第 0 帧 plate/bottle 图像重叠，"
      "`single_first` 8.57px 一步未动，`single_clean` 8.08→3.43px。")
    A("- **必须显式惩罚物体间重叠（堆叠）**：`aloha_unleashed_kitchen_stack` 的碗/杯在 f30–f42 被叠放，"
      "按“遮挡+运动”排序会选中 f36；此时杯在碗内，仿真两物体重叠，所有修订步被沙盒拒绝（11.95px 不动）。"
      "在 clean score 中加入物体框 IoU 惩罚后，clean 帧首选 f6，`single_clean` 4.55→2.80px，`multi_clean` 4.20→2.02px。")
    A("- **反例 `aloha_static_open_cup_front`**：白色杯子/白色横条与白色机械臂同色，DINO+SAM3 在多数帧把夹爪识别成 "
      "`marker`（面积 1.2k–80k px 跳变）或把夹爪识别成 `cup`；关键帧选择只能在这些“错检但低遮挡”的帧里挑，"
      "所有变体残差 38–159px、xy 离散 141–685mm，修订相机飞到 (−0.56,−0.49,0.38) 等病态位置。"
      "关键帧选择不能替代可靠的分割/本体位姿先验。")
    A("- **新片段 `bilibili_ultraarm_dualarm_sort`** 再次复现同一模式：第 0 帧红/青块检测坐标完全重合（(0.006,−0.193)），"
      "`single_first` 54.44px 一步未动（`multi_random` 也因随机帧含 f0 重复而 9.97px 未动）；"
      "`single_clean` 6.86→2.47px，`multi_clean` 6.22→2.20px（clean 帧 [30,36,54,18]）。"
      "`bilibili_mobile_aloha_pickplace_demo`（静止红托盘，单物体）`single_first` 31.26→5.30px（f0 面积残差 54.6px），"
      "`single_clean` 4.50→1.65px，`multi_clean` 4.48→1.55px。")
    A("")
    A("### 6.2 多帧聚合是否优于单帧、是否降低噪声？—— 取决于物体/相机是否静止，收益有条件\n")
    A("- **静止物体 + 静止相机（tape）**：clean 帧间物体像素离散仅 3.35px / xy 4.7mm；`single_first` 已很好，"
      "`multi_clean` 12.11→2.33px ≈ `single_clean` 2.35px ≈ `single_first` 2.52px。随机 K 帧含 3 帧高遮挡/错检仍 2.48px，"
      "说明中位数聚合对离群帧有鲁棒性。")
    A("- **手持相机（kitchen, 相机平移中位 1.8px）**：`multi_clean` 初始残差 4.20px（single_first 5.19），"
      "修订后 2.02px / 质心 1.20px，优于 `single_clean` 2.80px，与 `single_first` 1.95px 基本持平；"
      "但碗/杯在片段中被真实移动（clean 帧像素离散 29.9px / xy 60mm），中位数会把不同构型混合，提升有限。")
    A("- **物体被操作移动（gear）**：clean 帧 f18→f48 gear 从 (349,256) 移到 (407,272)（约 60px），"
      "`multi_clean` 中位数把运动目标抹平为中间构型 10.91→10.64px，差于 `single_clean` 6.03px。"
      "**移动物体上多帧聚合反而有害**。")
    A("- **移动相机（shrimp，平移中位 2.6px、最大 11.2px）**：`multi_clean` 3.77px 略差于 `single_clean` 3.43px，"
      "与 `multi_random` 3.23px 持平；该片段相机运动幅度不大（≤11px），多帧未显著变坏，但也没有收益；"
      "若相机运动更大（如显著 pan），中位数混叠会更严重。")
    A("- **跨帧一致性**：tape 3.35px/4.7mm、new pickplace（静止红托盘）5.82px/12mm ≪ kitchen 29.9px/60mm ≈ gear 21.7px/35mm ≈ shrimp 19.0px/50mm"
      "（后几者包含真实物体运动/相机运动），open_cup 110px/156–685mm（错检）。新 sort 片段最说明问题：红块像素离散 2.0px（静止）、"
      "青块 129.1px（被机械臂搬运）→ 平均 65.6px；逐对象门控比全局门控更合理。建议只聚合物体位移 < ~5px 的帧，"
      "或对运动物体逐帧建模后做相机/布局联合拟合。")
    A("")
    A("### 6.3 真实场景扩充、延迟评测与 RSI\n")
    A("- **扩充**：kitchen `multi_clean` 12/12（有效产出率 0.86，anchor 1.00，源场景通过 check_scene）；"
      "open_cup 12/12（anchor 1.00，但源场景本身不可辨识）；gear `single_clean` 与 shrimp `multi_clean` 源场景 `in_bounds` 不通过"
      "（socket y=0.381、bottle y=0.311 超出默认 ±0.30 工作区，`expand_layout` 会把坐标 clip 回 ±0.28 再生成，"
      "因此仍生成 12/12 但已不是围绕原场景的小扰动）；shrimp 的 anchor 均值 0.806、最小 0.667——"
      "真实场景物体间距小（相对合成 4 物体场景），σ=0.04m 重采样更容易翻转相对方位符号。")
    A("- **延迟评测（n=4）**：kitchen 与 shrimp 真实修订场景 offline SR 1.00（AT 0.884/0.897），rt_1.0 think 0.05s 仍 1.00（AT 0.739/0.765），"
      "think 0.3/0.9s 降为 0，与合成场景同向（冻结协议不反映延迟）；gear 因 socket 靠近画面上缘（v≈102），"
      "目标盘 ±9cm 正弦运动会周期性地把 goal 推出视场，ground 报 `target/goal not visible`（offline 2/4 异常，SR 0.50；rt_1.0 0.05s 0.75）。"
      "open_cup 全协议 SR 0.00：场景病态（marker 半径 0.102m/高度 0.205m 超过 HOME_WP_Z=0.16，相机掠射导致 goal 反投影在 0.03–1.33m 间跳变），"
      "策略节点接地/平面假设均失效。")
    A("- **RSI 难度阶梯（rt_1.0, think=0.05s, n=4, 4 代）**：三个可辨识场景在 gen0 都是 SR 1.00，随后按 frontier-seeking 提速："
      "period 9.0→7.65→6.50→5.53s（速度 0.063→0.112 m/s）；kitchen 在 0.112 m/s 时 SR 0.00 触发回退（ease→6.36s），"
      "gear 在 0.112 m/s 为 0.50（hold 在 frontier），shrimp 在 0.112 m/s 仍 1.00（继续提速至 4.70s / 0.135 m/s），"
      "说明 frontier 在 ~0.11 m/s 附近、场景间可达难度不同。验收档 think=0.3s 下三场景 SR 都为 0（延迟表），阶梯在该档没有梯度，"
      "故阶梯在 0.05s 档运行；难例全部写入 `rsi/rsi_<clip>.json` 的 `hard_cases`（含失败 episode 的协议/种子/末距）。")
    A("- **新片段 `bilibili_ultraarm_dualarm_sort`**：扩充 valid_rate 0.29、anchor 均值 0.00（源场景 `in_bounds` 不通过：红块 x=−0.41；"
      "两块间距仅 ~0.09m，σ=0.04m 重采样/裁剪后相对方位全部翻转）；延迟 offline SR 0.00（已释放但末距 35.6mm > goal.half−5mm=26mm，"
      "小目标平台精度不足），rt_1.0 0.05s SR 0.50、0.3/0.9s 0.00；RSI 在 gen0–2 连续 SR=0 → ease 至 period 12.0s，gen3 SR=0.75 → "
      "escalate 回 10.2s，说明该场景 frontier 更低（小 goal 半径 0.031m），阶梯能自动回退找可行域。"
      "`bilibili_mobile_aloha_pickplace_demo` 与 tape 一样是单物体，仅做关键帧/多帧分析（无 pick-place 任务）。")
    A("")
    A("### 6.4 诚实局限\n")
    A("1. **物体尺度由掩码面积反推**：真实物体半径 0.03–0.10m 且假设为圆柱（h=r）；扁/高/大物体（如 open_cup 的横条、"
      "gear 的 socket）尺寸误差直接传给抓放高度。脚本策略 `grasp_z = z_rest+h+0.007`、`HOME_WP_Z=0.16` 对高物体（h>0.15m）会提前触发抓取/释放，"
      "大半径目标要求 `dist < goal.half-0.005` 才判成功，容易 miss。")
    A("2. **白对白/小目标感知瓶颈**：open_cup（白色物体）与 bilibili pickplace（小色块）上 DINO+SAM3 错检严重；"
      "真实场景的 DINO pbox 重叠度只作为遮挡代理，未使用掩码级遮挡。")
    A("3. **无真实标定**：相机先验固定 (0,−0.55,0.45)/45°，修订只能局部调整；远处物体被放到工作区外（gear/shrimp），"
      "真实布局的绝对尺度不可辨识，跨帧 xy 离散包含真实运动而非纯噪声。")
    A("4. **多帧聚合假设静态相机**：未做相机运动补偿（未做 homography/估计外参），因此只适合静态相机或小位移；"
      "下一步是选帧时加位移门控 + 每帧估计相对相机位姿后再联合拟合。")
    A("5. **新片段（r2s2r_data_v2）**：`bilibili_mobile_aloha_pickplace_demo`（只分割红托盘，小色块被 DINO 漏检/误检为托盘或绿桌）"
      "与 `bilibili_ultraarm_dualarm_sort`（红/青双块，但两块的词提示不稳定：'green block.' 匹配 30k px 背景，'teal block.' 才正确）"
      "已用同一管线完成感知/对比/扩充/延迟/RSI；`bilibili...pickplace` 只有 1 个可建模物体，不做 pick-place 评测。")
    A("")
    text = "\n".join(lines)
    path = os.path.join(out, "REAL_VIDEO_V2_REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("report ->", path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Real-video v2: keyframes, multi-frame, expansion + RSI")
    ap.add_argument("--stage", default="all",
                    choices=["perceive", "compare", "expand", "latency", "rsi", "report", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--frames-root", default=DEFAULT_FRAMES_ROOT)
    ap.add_argument("--clips", default="", help="comma-separated clip subset (default: all)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--gpu", default=DEFAULT_GPU)
    ap.add_argument("--force-perceive", action="store_true")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--eval-clips", default="aloha_unleashed_kitchen_stack,aloha_unleashed_gear_insert,"
                                           "mobile_aloha_cook_shrimp,aloha_static_open_cup_front")
    ap.add_argument("--rsi-think", type=float, default=0.3)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)

    clips = [c.strip() for c in args.clips.split(",") if c.strip()] or list(CLIPS)
    out = args.out
    _ensure_dir(out)
    _save_json(os.path.join(out, "config.json"), {"clips": CLIPS, "cam_prior": {
        "pos": CAM_POS, "lookat": CAM_LOOKAT, "fovy": CAM_FOVY}, "K": K_SELECT})

    stages = ["perceive", "compare", "expand", "latency", "rsi", "report"] if args.stage == "all" else [args.stage]

    if "perceive" in stages:
        for clip in clips:
            perceive_clip(clip, CLIPS[clip], out, args.frames_root, workers=args.workers,
                          gpu=args.gpu, force=args.force_perceive, chunk=args.chunk)
    if "compare" in stages:
        for clip in clips:
            cache = _load_json(os.path.join(out, clip, "features_all.json"), {}) or {}
            key = analyse_keyframes(clip, CLIPS[clip], cache, args.frames_root, seed=0)
            _save_json(os.path.join(out, clip, "keyframes.json"), key)
            print(f"[{clip}] selected clean={key['selected_clean']} random={key['random']} "
                  f"cam_stability={key['camera_stability']}")
            compare_clip(clip, CLIPS[clip], cache, key, out, args.frames_root, iters=args.iters)

    eval_clips = [c.strip() for c in args.eval_clips.split(",") if c.strip()]
    if "expand" in stages:
        for clip in eval_clips:
            compare = _load_json(os.path.join(out, clip, "compare.json"))
            if not compare:
                print(f"[expand/{clip}] skipped: no compare.json")
                continue
            variant = pick_eval_variant(clip, compare)
            if variant is None:
                print(f"[expand/{clip}] skipped: no complete variant")
                continue
            expand_clip(clip, out, variant)
    if "latency" in stages:
        for clip in eval_clips:
            compare = _load_json(os.path.join(out, clip, "compare.json"))
            if not compare:
                continue
            variant = pick_eval_variant(clip, compare)
            if variant is None:
                print(f"[latency/{clip}] skipped: no complete variant")
                continue
            try:
                latency_clip(clip, out, variant, n_episodes=args.episodes)
            except Exception as e:  # noqa: BLE001
                print(f"[latency/{clip}] FAILED: {e!r}")
                _save_json(os.path.join(out, "latency", f"latency_{clip}.json"),
                           {"clip": clip, "variant": variant, "error": repr(e)})
    if "rsi" in stages:
        for clip in eval_clips:
            compare = _load_json(os.path.join(out, clip, "compare.json"))
            if not compare:
                continue
            variant = pick_eval_variant(clip, compare)
            if variant is None:
                continue
            try:
                rsi_clip(clip, out, variant, gens=4, t_think=args.rsi_think, n=args.episodes)
            except Exception as e:  # noqa: BLE001
                print(f"[rsi/{clip}] FAILED: {e!r}")
                _save_json(os.path.join(out, "rsi", f"rsi_{clip}.json"),
                           {"clip": clip, "variant": variant, "error": repr(e)})
    if "report" in stages or args.report:
        write_report(out)


if __name__ == "__main__":
    main()
