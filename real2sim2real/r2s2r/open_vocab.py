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
