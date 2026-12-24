"""Open-vocabulary perception for real videos (Grounding DINO + SAM3).

Real robot videos have no fixed colour palette, so the colour-blob perception in
`perception.py` is not enough. This module drives the open-robot-skills bundles
already deployed on the 148 server (Grounding DINO for text->box, SAM3 for
box->mask) and returns per-object features in the SAME schema as
`perception.detect_color_blobs` ({u, v, area, sqrt_area, bbox}), so the rest of
the pipeline (ingest / verify / revise) can consume them unchanged.

Two entry points:
  perceive_remote(...)  orchestrate over ssh (default: local Windows box -> 148)
  perceive_local(...)   run the driver directly on the host that has the bundles
"""
from __future__ import annotations

import json
import os
import posixpath
import subprocess
import sys
import tempfile

DEFAULT_PROMPTS = [
    {"name": "red_cube", "text": "red cube."},
    {"name": "green_plate", "text": "green plate."},
    {"name": "blue_cube", "text": "blue cube."},
    {"name": "yellow_cyl", "text": "yellow cylinder."},
]

DEFAULT_SSH_CTL = r"C:\Users\tzh03\Downloads\repro\_remote\ssh_ctl.py"
_PY315 = r"C:\Program Files\Python315\python.exe"  # has paramiko, which ssh_ctl needs
DEFAULT_SSH_PYTHON = _PY315 if os.path.exists(_PY315) else "python"
DEFAULT_TOOLS_ROOT = "/dev/shm/tangzh_other_official/open-robot-skills/tools"
DEFAULT_REMOTE_DIR = "/dev/shm/tangzh_r2s2r_openvocab"


def _server_files() -> list[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    srv = os.path.join(os.path.dirname(here), "server")
    return [os.path.join(srv, f) for f in ("openvocab_detect.py", "openvocab_segment.py", "openvocab_run.sh")]


def _lf_copy(path: str) -> str:
    """Return a temp copy of `path` with LF line endings (repo files may be CRLF on Windows)."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read().replace("\r\n", "\n").replace("\r", "\n")
    out = os.path.join(tempfile.gettempdir(), "r2s2r_" + os.path.basename(path))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return out


def perceive_remote(image_path: str, prompts=None, host: str = "148", gpu: str = "3",
                    ssh_ctl: str = DEFAULT_SSH_CTL, tools_root: str = DEFAULT_TOOLS_ROOT,
                    remote_dir: str = DEFAULT_REMOTE_DIR, mask_dir: bool = True,
                    ssh_python: str = DEFAULT_SSH_PYTHON, verbose: bool = False) -> dict:
    """Run DINO+SAM3 on `host` for one image; returns {name: features}."""
    prompts = prompts or DEFAULT_PROMPTS
    py = ssh_python  # interpreter that has paramiko (the ssh_ctl helper needs it)
    cwd = os.path.dirname(os.path.dirname(ssh_ctl)) if os.path.isabs(ssh_ctl) else None

    def run(args):
        r = subprocess.run([py] + args, capture_output=True, text=True, cwd=cwd,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"ssh_ctl failed: {args[:3]} ... {r.stdout[-400:]} {r.stderr[-400:]}")
        return r.stdout

    run([ssh_ctl, "exec", host, f"bash -lc 'mkdir -p {remote_dir}'"])
    for f in _server_files():
        run([ssh_ctl, "put", host, _lf_copy(f), posixpath.join(remote_dir, os.path.basename(f))])
    run([ssh_ctl, "put", host, image_path, posixpath.join(remote_dir, "input.png")])

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(prompts, tf)
        local_prompts = tf.name
    run([ssh_ctl, "put", host, local_prompts, posixpath.join(remote_dir, "prompts.json")])
    os.unlink(local_prompts)

    out_remote = posixpath.join(remote_dir, "features.json")
    masks = posixpath.join(remote_dir, "masks") if mask_dir else ""
    cmd = (f"bash -lc 'CUDA_VISIBLE_DEVICES={gpu} bash {remote_dir}/openvocab_run.sh "
           f"{tools_root} {remote_dir}/input.png {remote_dir}/prompts.json {out_remote} {masks}'")
    out = run([ssh_ctl, "exec", host, cmd])
    if verbose:
        print(out[-1500:])

    local_out = os.path.join(tempfile.gettempdir(), "r2s2r_openvocab_features.json")
    run([ssh_ctl, "get", host, out_remote, local_out])
    with open(local_out, encoding="utf-8") as f:
        return json.load(f)


def perceive_local(image_path: str, prompts=None, tools_root: str = DEFAULT_TOOLS_ROOT,
                   out_dir: str | None = None) -> dict:
    """Run the driver on the current host (must have the bundles installed)."""
    prompts = prompts or DEFAULT_PROMPTS
    out_dir = out_dir or tempfile.mkdtemp(prefix="r2s2r_openvocab_")
    os.makedirs(out_dir, exist_ok=True)
    pj = os.path.join(out_dir, "prompts.json")
    with open(pj, "w", encoding="utf-8") as f:
        json.dump(prompts, f)
    out = os.path.join(out_dir, "features.json")
    here = os.path.dirname(os.path.abspath(__file__))
    driver = os.path.join(os.path.dirname(here), "server", "openvocab_run.sh")
    subprocess.run(["bash", driver, tools_root, image_path, pj, out, os.path.join(out_dir, "masks")], check=True)
    with open(out, encoding="utf-8") as f:
        return json.load(f)


def features_to_xy(features: dict, cam, z_by_name: dict) -> dict:
    """Backproject feature centroids onto the table plane -> {name: [x, y]}."""
    out = {}
    for name, f in features.items():
        if "u" not in f:
            continue
        z = z_by_name.get(name, 0.02)
        out[name] = [float(v) for v in cam.backproject((f["u"], f["v"]), z)]
    return out


# ---------------------------------------------------------------------------
# Candidate-box perception + color-aware non-duplicating assignment
# (for real videos where top-1 per prompt collapses different prompts onto one object)
# ---------------------------------------------------------------------------
_COLOR_RGB_REF = {
    "purple": (135, 65, 175), "violet": (135, 65, 175),
    "red": (200, 40, 40), "blue": (45, 85, 210), "green": (35, 170, 65),
    "yellow": (230, 205, 40), "orange": (235, 130, 30), "white": (230, 230, 230),
    "black": (30, 30, 30), "pink": (225, 125, 155), "brown": (120, 75, 40),
    "silver": (185, 188, 190), "gray": (130, 130, 130), "grey": (130, 130, 130),
}


def _prompt_color_words(text: str) -> list[str]:
    low = text.lower()
    return [w for w in _COLOR_RGB_REF if w in low]


def _color_ok(mean_rgb, color_words, strict: bool = True) -> bool:
    if not color_words:
        return True
    r, g, b = mean_rgb
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(mx, 1.0)
    for w in color_words:
        if w in ("purple", "violet") and b > g + 25 and r > g + 15 and sat > 0.18:
            return True
        if w == "red" and r > g + 45 and r > b + 45:
            return True
        if w == "blue" and b > r + 30 and b > g + 20:
            return True
        if w == "green" and g > r + 25 and g > b + 25:
            return True
        if w == "yellow" and r > 140 and g > 130 and b < 120 and sat > 0.25:
            return True
        if w == "orange" and r > 150 and g > 80 and g < r - 25 and b < g - 20:
            return True
        if w == "pink" and r > 170 and b > g + 20 and r > b + 25:
            return True
        if w == "brown" and r > g + 15 and g > b + 5 and sat > 0.2:
            return True
        if w == "white" and sat < 0.14 and mx > 175:
            return True
        if w == "black" and mx < 70 and sat < 0.4:
            return True
        if w in ("gray", "grey", "silver") and sat < 0.14:
            return True
    return False


def _iou_box(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / max(ua, 1e-6)


def assign_prompts(cand_data: dict, iou_limit: float = 0.45) -> dict:
    """Assign a distinct, color-consistent box to each prompt.

    Order prompts by their best candidate's score, then greedily pick the highest
    scoring candidate that passes the color filter and does not overlap
    already-assigned boxes (IoU < iou_limit).
    Returns {name: {u,v,area,sqrt_area,mean_rgb,bbox,score,box,color_matched}}.
    """
    entries = []
    for name, d in cand_data.get("candidates", {}).items():
        cands = [c for c in d.get("boxes", []) if "u" in c]
        if not cands:
            continue
        cw = _prompt_color_words(d.get("prompt_text") or name.replace("_", " "))
        best_s = max(c["dino_score"] for c in cands)
        entries.append((best_s, name, cw, cands))
    entries.sort(key=lambda e: -e[0])

    out = {}
    assigned_boxes = []
    for _, name, cw, cands in entries:
        chosen = None
        # pass 1: color-consistent and non-overlapping
        for c in cands:
            if _color_ok(c.get("mean_rgb", [0, 0, 0]), cw) and all(_iou_box(c["box"], ab) < iou_limit for ab in assigned_boxes):
                chosen = c
                break
        # pass 2: non-overlapping even if color slightly off
        if chosen is None:
            for c in cands:
                if all(_iou_box(c["box"], ab) < iou_limit for ab in assigned_boxes):
                    chosen = c
                    break
        if chosen is not None:
            assigned_boxes.append(chosen["box"])
            f = {k: chosen[k] for k in ("u", "v", "area", "sqrt_area", "mean_rgb", "bbox", "box") if k in chosen}
            f["score"] = chosen["dino_score"]
            f["color_matched"] = _color_ok(chosen.get("mean_rgb", [0, 0, 0]), cw)
            out[name] = f
    return out


def perceive_candidates(image_path: str, prompts, host: str = "148", gpu: str = "3",
                        ssh_ctl: str = DEFAULT_SSH_CTL, tools_root: str = DEFAULT_TOOLS_ROOT,
                        remote_dir: str = DEFAULT_REMOTE_DIR, ssh_python: str = DEFAULT_SSH_PYTHON,
                        iou_limit: float = 0.45):
    """Run DINO top-K + SAM3 and return (assigned_features, raw_candidates_dict)."""
    py = ssh_python
    cwd = os.path.dirname(os.path.dirname(ssh_ctl)) if os.path.isabs(ssh_ctl) else None

    def run(args):
        r = subprocess.run([py] + args, capture_output=True, text=True, cwd=cwd,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"ssh_ctl failed: {args[:3]} ... {r.stdout[-400:]} {r.stderr[-400:]}")
        return r.stdout

    here = os.path.dirname(os.path.abspath(__file__))
    srv = os.path.join(os.path.dirname(here), "server")
    run([ssh_ctl, "exec", host, f"bash -lc 'mkdir -p {remote_dir}'"])
    for fn in ("openvocab_detect_cand.py", "openvocab_segment_cand.py", "openvocab_run_cand.sh"):
        run([ssh_ctl, "put", host, _lf_copy(os.path.join(srv, fn)), posixpath.join(remote_dir, fn)])
    run([ssh_ctl, "put", host, image_path, posixpath.join(remote_dir, "input.png")])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(prompts, tf)
        lp = tf.name
    run([ssh_ctl, "put", host, lp, posixpath.join(remote_dir, "prompts.json")])
    os.unlink(lp)
    out_remote = posixpath.join(remote_dir, "cand_features.json")
    cmd = (f"bash -lc 'CUDA_VISIBLE_DEVICES={gpu} bash {remote_dir}/openvocab_run_cand.sh "
           f"{tools_root} {remote_dir}/input.png {remote_dir}/prompts.json {out_remote}'")
    run([ssh_ctl, "exec", host, cmd])
    local_out = os.path.join(tempfile.gettempdir(), "r2s2r_cand_features_" + os.path.basename(remote_dir) + ".json")
    run([ssh_ctl, "get", host, out_remote, local_out])
    raw = json.load(open(local_out, encoding="utf-8"))
    return assign_prompts(raw, iou_limit=iou_limit), raw
