"""Benchmark LLM/VLM models as the scene-modeling / environment-revision front end.

For 3 synthetic tabletop scenes (hidden ground-truth world rendered with sensor noise
into a "real" reference frame, nominal calibration perturbed) and 1 real-video scene
(open-vocabulary bowl/cup features) every model is asked to produce the scene JSON:

    {"objects":[{"name":..,"kind":..,"half":..,"xy":[x,y],"z_rest":..}],
     "camera_delta":[dx,dy,dz,dlx,dly], "target":.., "goal":..}

Modes: Text-Obs (features only) and Image+Text (features + reference frame).
Metrics: schema validity (first try / after 1 retry), object recall, layout error (mm)
against the hidden ground truth, camera position error (mm), simulated image residual
(px, verify.residual_px vs observed blobs) and latency. The rule-script baseline
(ingest only / ingest + revise_scene) is scored on the same seeds.

Usage (python needs mujoco+scipy; the module re-execs itself with Python314 if needed):
    cd real2sim2real
    python -m r2s2r.model_bench --out <results_dir>
    python -m r2s2r.model_bench --out <dir> --models qwen3-vl-4b,deepseek-v4.1-flash
    python -m r2s2r.model_bench --out <dir> --score-only      # rescore from cache
    python -m r2s2r.model_bench --out <dir> --force           # ignore cache, re-call APIs

Calls are cached in <out>/model_bench_cache.json (keyed by model|mode|case|try) so a
re-run only scores what is already there. Existing r2s2r modules are imported, not
modified.
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time

import numpy as np
from PIL import Image

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
DOWNLOADS = os.path.abspath(os.path.join(PKG_DIR, "..", "..", "..", ".."))
FRAMEWORK_DIR = os.path.join(DOWNLOADS, "复现结果", "Real2Sim2Real_framework")
DEFAULT_OUT = os.path.join(FRAMEWORK_DIR, "model_bench")
REAL_VIDEO_FEATURES = os.path.join(FRAMEWORK_DIR, "real_video_kitchen", "openvocab_features.json")
REAL_VIDEO_IMAGE = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "Temp", "aloha_kitchen.png")
CONFIG_TOML = os.path.expanduser(r"C:\Users\tzh03\.kimi-code\config.toml")
SSH_CTL = os.path.join(DOWNLOADS, "repro", "_remote", "ssh_ctl.py")
PY_MUJOCO = r"C:\Program Files\Python314\python.exe"
PY_PARAMIKO = r"C:\Program Files\Python315\python.exe"
REMOTE_DIR = "/data/tangzh/r2s2r_modelbench"
AGY_BIN = "/home/linuxbrew/.linuxbrew/Caskroom/antigravity-cli/1.6.3,6436761342181376/antigravity"
QWEN_ENDPOINT = "http://10.19.138.148:8000/v1"
QWEN_MODEL = "qwen3-vl-4b-instruct"

SEEDS = (0, 1, 2)


# --------------------------------------------------------------------------- models
def model_registry() -> list[dict]:
    return [
        {
            "id": "qwen3-vl-4b", "label": "Qwen3-VL-4B-Instruct", "provider": "qwen",
            "modes": ["text", "image"], "api_model": QWEN_MODEL, "endpoint": QWEN_ENDPOINT,
            "max_tokens": 2048, "notes": "local OpenAI-compatible server on 148 (server-resident, no per-call weight load)",
        },
        {
            "id": "deepseek-v4.1-flash", "label": "deepseek-v4.1-flash", "provider": "opencode",
            "modes": ["text", "image"], "api_model": "deepseek-v4.1-flash",
            "url": "https://opencode.ai/zen/go/v1/chat/completions", "config_provider": "opencode-go",
            "max_tokens": 65536, "curl_timeout": 660,
            "notes": "opencode-go chat/completions via curl.exe; reasoning model (~23k reasoning tokens, ~100-150 s per call; 4k/16k budgets returned empty content with finish_reason=length, so 32k is used)",
        },
        {
            "id": "gemini-helium-medium", "label": "Gemini Helium Medium (Antigravity CLI)", "provider": "agy",
            "modes": ["text", "image"], "api_model": "gemini-helium-medium", "max_tokens": 4096,
            "notes": "Antigravity CLI in WSL (`--print`, --output-format=json); wall latency includes ~7s WSL/CLI startup",
        },
        {
            "id": "gemini-helium-low", "label": "Gemini Helium Low (Antigravity CLI)", "provider": "agy",
            "modes": ["text", "image"], "api_model": "gemini-helium-low", "max_tokens": 4096,
            "notes": "Antigravity CLI in WSL, low effort (cheap/fast comparison)",
        },
                {
            "id": "muse-ember-1.1", "label": "muse-ember-1.1 (opencode-go, low thinking)", "provider": "opencode",
            "modes": ["text"], "api_model": "muse-ember-1.1",
            "url": "https://opencode.ai/zen/go/v1/chat/completions", "config_provider": "opencode-go",
            "max_tokens": 8192,
            "notes": "opencode-go chat/completions (muse-spark replacement); reasoning model: without reasoning_effort=low it exhausts 16k-32k budget on reasoning; run with reasoning_effort='low'",
        },
        {
            "id": "qwen4-basalt", "label": "Qwen4-35B-A3B (basalt, 149)", "provider": "basalt",
            "modes": ["text", "image"], "api_model": "qwen4-basalt", "max_tokens": 4096,
            "notes": "llama-swap on 149 (GPU1), NVFP4; on-demand load from disk; vision enabled (--vision dynamic)",
        },
        {
            "id": "muse-glimmer-1.5", "label": "Muse-Glimmer-1.5-30B (basalt, 149)", "provider": "basalt",
            "modes": ["text", "image"], "api_model": "muse-glimmer-1.5", "max_tokens": 4096,
            "notes": "llama-swap on 149, NVFP4; on-demand load from disk; vision enabled",
        },
        {
            "id": "mistral-5-nano", "label": "Mistral-5-Nano (basalt, 149)", "provider": "basalt",
            "modes": ["text", "image"], "api_model": "mistral-5-nano", "max_tokens": 4096,
            "notes": "llama-swap on 149 (GPU2,3), MXFP4; on-demand load from disk; vision enabled",
        },
        {
            "id": "mistral-large-4", "label": "mistral-large-4", "provider": "unavailable",
            "modes": ["text", "image"], "api_model": "mistral-large-4",
            "notes": "opencode-zen chat/completions",
            "error": "invalid_request_error: This model is from OpenCode API, which is billed from your balance, not your Go subscription. Your balance is empty.",
        },
        {
            "id": "muse-spark-1.3-contributor", "label": "muse-spark-1.3-contributor", "provider": "unavailable",
            "modes": ["text", "image"], "api_model": "muse-spark-1.3-contributor",
            "notes": "opencode-go Responses API",
            "error": "ModelDeprecated: muse-spark-1.3-contributor has been deprecated. Use muse-ember-1.1 instead.",
        },
    ]


# --------------------------------------------------------------------------- utils
def _clean(o):
    """Recursively replace NaN/Inf with None so JSON stays strict."""
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, np.generic):
        return _clean(o.item())
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


def call_key(model_id: str, mode: str, case_id: str, attempt: int) -> str:
    return f"{model_id}|{mode}|{case_id}|try{attempt}"


def _image_data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".") or "png"
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


# --------------------------------------------------------------------------- cases
def _case_bounds(case_type: str) -> dict:
    if case_type == "real_video":
        return {"xy": 0.6, "half_min": 0.003, "half_max": 0.15, "delta_max": 0.20}
    return {"xy": 0.25, "half_min": 0.003, "half_max": 0.10, "delta_max": 0.15}


def prepare_cases(out_dir: str) -> list[dict]:
    """Create (or reuse) the observation cases under <out>/cases/<case_id>/."""
    from .ingest import ingest_reference
    from .real_frames import make_nominal_calibration, make_true_world, render_real_frames
    from .scene_spec import CameraSpec
    from .real_video import NON_OBJECT_NAMES

    case_root = os.path.join(out_dir, "cases")
    cases = []
    for seed in SEEDS:
        cid = f"synthetic_seed{seed}"
        cdir = os.path.join(case_root, cid)
        frames_dir = os.path.join(cdir, "frames")
        frame_path = os.path.join(frames_dir, "frame_000.png")
        true_spec = make_true_world(seed)
        if not os.path.exists(frame_path):
            render_real_frames(true_spec, frames_dir, n_frames=3, seed=seed)
        cam_nom = make_nominal_calibration(true_spec.camera)
        spec0, obs = ingest_reference(frames_dir, cam_nom)
        features = []
        for o in spec0.objects:
            b = obs["blobs"][o.color]
            features.append({
                "name": o.name, "kind": o.kind, "color": o.color,
                "u": float(b["u"]), "v": float(b["v"]), "area": float(b["area"]),
                "sqrt_area": float(b["sqrt_area"]),
            })
        case = {
            "case_id": cid, "type": "synthetic", "seed": seed,
            "image": os.path.abspath(frame_path), "frames_dir": os.path.abspath(frames_dir),
            "nominal_cam": cam_nom.__dict__.copy(), "features": features,
            "true_scene": true_spec.to_dict(), "ingest_scene": spec0.to_dict(),
            "obs_blobs": obs["blobs"],
            "task": {"target": true_spec.task.target, "goal": true_spec.task.goal_region},
            "bounds": _case_bounds("synthetic"),
        }
        _write_json(os.path.join(cdir, "case.json"), case)
        cases.append(case)

    # ---- real-video observation case (open-vocabulary bowl/cup, no 3D ground truth)
    cid = "real_video_kitchen"
    cdir = os.path.join(case_root, cid)
    os.makedirs(cdir, exist_ok=True)
    img_dst = os.path.join(cdir, "image.png")
    if os.path.exists(REAL_VIDEO_IMAGE) and not os.path.exists(img_dst):
        shutil.copyfile(REAL_VIDEO_IMAGE, img_dst)
    feats_all = _read_json(REAL_VIDEO_FEATURES, {})
    features = []
    for name, f in feats_all.items():
        if name.lower() in NON_OBJECT_NAMES or "u" not in f:
            continue
        features.append({
            "name": name, "u": float(f["u"]), "v": float(f["v"]),
            "area": float(f.get("area", 0.0)), "sqrt_area": float(f.get("sqrt_area", math.sqrt(f.get("area", 0.0)))),
            "mean_rgb": [float(x) for x in f.get("mean_rgb", [])],
        })
    if os.path.exists(img_dst):
        w, h = Image.open(img_dst).size
    else:
        w, h = 640, 360
    cam_nom = CameraSpec(pos=[0.0, -0.55, 0.45], lookat=[0.0, 0.05, 0.02], fovy=45.0, width=int(w), height=int(h))
    case = {
        "case_id": cid, "type": "real_video", "seed": None,
        "image": os.path.abspath(img_dst) if os.path.exists(img_dst) else None,
        "nominal_cam": cam_nom.__dict__.copy(), "features": features,
        "task": {"target": "cup", "goal": "bowl"},
        "bounds": _case_bounds("real_video"),
    }
    _write_json(os.path.join(cdir, "case.json"), case)
    cases.append(case)
    return cases


# --------------------------------------------------------------------------- prompts
def build_prompt(case: dict, mode: str, provider: str | None = None) -> str:
    cam = case["nominal_cam"]
    is_rv = case["type"] == "real_video"
    feats = []
    for f in case["features"]:
        d = {"name": f["name"], "u": round(float(f["u"]), 2), "v": round(float(f["v"]), 2),
             "sqrt_area": round(float(f["sqrt_area"]), 2)}
        if f.get("kind"):
            d["kind"] = f["kind"]
        if f.get("mean_rgb"):
            d["mean_rgb"] = [round(float(x), 1) for x in f["mean_rgb"]]
        feats.append(d)
    cam_s = {"pos": [round(float(x), 4) for x in cam["pos"]],
             "lookat": [round(float(x), 4) for x in cam["lookat"]],
             "fovy": cam["fovy"], "width": cam["width"], "height": cam["height"]}
    L = []
    a = L.append
    a("You are the scene-modeling module of a tabletop robot Real2Sim pipeline.")
    a("Your job: turn the observations below into a metric 3D scene description as a single JSON object.")
    a("")
    a("Scene conventions")
    a("- The table is the plane z = 0; all lengths are in metres.")
    a("- World axes: +x to the right, +y away from the camera (towards the top of the image), +z up.")
    a("- The camera sits at `pos` and looks at `lookat`; fovy is the vertical field of view in degrees; the image is width x height pixels.")
    a("- Pinhole camera model used by this pipeline:")
    a("    z_c = normalize(pos - lookat); x_c = normalize(cross([0,0,1], z_c)); y_c = cross(z_c, x_c); R = [x_c, y_c, z_c] (columns)")
    a("    pc = R^T (P - pos); depth = -pc_z; f = (height/2) / tan(fovy/2)")
    a("    u = width/2 + f * pc_x / depth;   v = height/2 - f * pc_y / depth")
    a("- The nominal camera below is NOT exact: the true camera may differ by a few centimetres in position and in lookat.")
    a("")
    a("Nominal camera: " + json.dumps(cam_s))
    a("")
    a("Detected objects (one blob per object; u,v = blob centroid in pixels; sqrt_area = square root of the blob area in pixels):")
    a(json.dumps(feats))
    a("")
    a("The blob centroid corresponds to the visible centre of the object:")
    a("  cube:     z = z_rest + 0.5 * half")
    a("  cylinder: z = z_rest + 0.3 * h   (h = cylinder half-height; for these objects h = half)")
    a("  plate:    z = 0.004")
    a("")
    if not is_rv:
        a("Task: pick up the red cube (target) and place it on the green plate (goal).")
        a("")
        a("Estimate for every detected object:")
        a("- name: exactly the detected name (red_cube, blue_cube, yellow_cyl, green_plate)")
        a("- kind: cube | cylinder | plate")
        a("- half: cube half-side length / cylinder radius / plate radius, metres. Typical ranges: cube half 0.015-0.030; cylinder radius 0.015-0.045; plate radius 0.040-0.075.")
        a("- xy: [x, y] object centre on the table plane, metres; bounds x in [-0.25, 0.25], y in [-0.25, 0.25].")
        a("- z_rest: resting height of the object centre: cube = half; cylinder ~ 0.022; plate = 0.004.")
    else:
        a("Task: put the cup (target) into the bowl (goal).")
        a("")
        a("Estimate for every detected object (kind is not given for these open-vocabulary detections; use 'cylinder' for a cup/bowl/dish, 'cube' for a box, 'plate' for a flat plate):")
        a("- name: exactly the detected name (bowl, cup)")
        a("- kind: cube | cylinder | plate")
        a("- half: cube half-side length / cylinder radius / plate radius, metres. Typical ranges: cylinder radius 0.02-0.12; plate radius 0.04-0.15.")
        a("- xy: [x, y] object centre on the table plane, metres; bounds x in [-0.6, 0.6], y in [-0.6, 0.6].")
        a("- z_rest: resting height of the object centre: cylinder ~ half; cube = half; plate = 0.004.")
    a("")
    a("Also estimate the camera correction, shared by all objects:")
    a("- camera_delta: [dx, dy, dz, dlx, dly] such that pos_true = pos_nominal + [dx, dy, dz] and lookat_true = lookat_nominal + [dlx, dly, 0].")
    a("  Use [0.0, 0.0, 0.0, 0.0, 0.0] if you believe the nominal camera is already correct. Typical corrections are within +-0.05 m per component.")
    a("")
    a("Constraints: objects rest on the table and must not overlap: centre distance >= half_a + half_b + 0.01 m. Keep every xy inside the bounds.")
    a("")
    a("Method hints: a pixel (u,v) back-projects to the plane z = z_plane through")
    a("    d_cam = [(u - width/2)/f, -(v - height/2)/f, -1];  d_world = R d_cam;  P = pos + ((z_plane - pos_z) / d_world_z) * d_world.")
    a("With the nominal camera this gives a first estimate of xy; a single camera_delta must explain all objects consistently.")
    a("Apparent size (sqrt_area) shrinks with depth (sqrt_area ~ k / depth) and constrains both depth and object radii.")
    if mode == "image":
        a("")
        if provider == "agy":
            a("A reference image of this scene is saved at /tmp/r2s2r_bench_img.png (the same frame from which the blob centroids were measured). Open and inspect that image to verify object identities, shapes and relative sizes.")
        else:
            a("A reference image of this scene is attached (the same frame from which the blob centroids were measured). Use it to verify object identities, shapes and relative sizes.")
    a("")
    a("Return ONLY one JSON object (no prose, no markdown fences), exactly this structure:")
    a('{"objects":[{"name":"<detected name>","kind":"cube|cylinder|plate","half":0.02,"xy":[0.0,0.0],"z_rest":0.02}],"camera_delta":[0.0,0.0,0.0,0.0,0.0],"target":"<object name>","goal":"<object name>"}')
    a("Use the detected object names exactly as given.")
    return "\n".join(L)


# --------------------------------------------------------------------------- parsing / validation
def extract_json(text: str):
    """Best-effort extraction of the first JSON object from a model response."""
    if not text:
        return None
    s = text.strip()
    candidates = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", s, re.S):
        candidates.append(m.group(1).strip())
    candidates.append(s)
    dec = json.JSONDecoder()
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        for i, ch in enumerate(c):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(c[i:])
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue
    return None


def validate_prediction(obj, case: dict) -> tuple[bool, list[str]]:
    """Schema + range validation of a parsed model output against the case."""
    b = case.get("bounds") or _case_bounds(case["type"])
    errs: list[str] = []
    if not isinstance(obj, dict):
        return False, ["output is not a JSON object"]
    objs = obj.get("objects")
    if not isinstance(objs, list) or not objs:
        errs.append("'objects' must be a non-empty list")
        objs = []
    names: list[str] = []
    for i, o in enumerate(objs):
        if not isinstance(o, dict):
            errs.append(f"objects[{i}] is not a JSON object")
            continue
        nm = o.get("name")
        if not isinstance(nm, str) or not nm.strip():
            errs.append(f"objects[{i}].name must be a non-empty string")
        elif nm in names:
            errs.append(f"duplicate object name '{nm}'")
        else:
            names.append(nm)
        if o.get("kind") not in ("cube", "cylinder", "plate"):
            errs.append(f"objects[{i}].kind must be cube|cylinder|plate, got {o.get('kind')!r}")
        half = o.get("half")
        if not _is_num(half) or not (b["half_min"] <= float(half) <= b["half_max"]):
            errs.append(f"objects[{i}].half must be a number in [{b['half_min']}, {b['half_max']}], got {half!r}")
        xy = o.get("xy")
        if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(_is_num(v) for v in xy)):
            errs.append(f"objects[{i}].xy must be a list of two numbers, got {xy!r}")
        elif any(abs(float(v)) > b["xy"] for v in xy):
            errs.append(f"objects[{i}].xy out of bounds (|x|,|y| <= {b['xy']}): {xy!r}")
        zr = o.get("z_rest")
        if not _is_num(zr) or not (-0.001 <= float(zr) <= 0.2):
            errs.append(f"objects[{i}].z_rest must be a number in [0, 0.2], got {zr!r}")
    cd = obj.get("camera_delta")
    if not (isinstance(cd, (list, tuple)) and len(cd) == 5 and all(_is_num(v) for v in cd)):
        errs.append(f"'camera_delta' must be a list of 5 numbers [dx,dy,dz,dlx,dly], got {cd!r}")
    elif any(abs(float(v)) > b["delta_max"] for v in cd):
        errs.append(f"'camera_delta' entries must be within +-{b['delta_max']} m, got {cd!r}")
    for k in ("target", "goal"):
        v = obj.get(k)
        if not isinstance(v, str) or not v.strip():
            errs.append(f"'{k}' must be a non-empty string (an object name)")
        elif names and v not in names:
            errs.append(f"'{k}' ({v!r}) must be one of the object names {names}")
    return len(errs) == 0, errs


def _feedback(errors: list[str]) -> str:
    return ("Your previous answer was rejected:\n" + "\n".join(f"- {e}" for e in errors)
            + "\nReturn ONLY the corrected JSON object (same schema, no prose, no markdown fences).")


# --------------------------------------------------------------------------- providers
def _provider_config(name: str) -> dict:
    import tomllib
    with open(CONFIG_TOML, "rb") as f:
        cfg = tomllib.load(f)
    return cfg["providers"][name]


def _opener_for(url: str):
    import urllib.request
    from urllib.parse import urlparse
    host = urlparse(url).hostname or ""
    private = (host in ("localhost", "127.0.0.1", "::1") or host.startswith("10.")
               or host.startswith("192.168.") or host.startswith("172.16.") or host.startswith("172.17.")
               or host.startswith("172.18.") or host.startswith("172.19.") or host.startswith("172.2")
               or host.startswith("172.30.") or host.startswith("172.31."))
    if private:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def build_messages(prompt: str, image_path: str | None) -> list[dict]:
    if not image_path:
        return [{"role": "user", "content": prompt}]
    return [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
    ]}]


def _chat_messages(prompt: str, image_path: str | None, prev_text: str | None, errors: list[str] | None) -> list[dict]:
    msgs = build_messages(prompt, image_path)
    if prev_text is not None:
        msgs = msgs + [{"role": "assistant", "content": (prev_text or "")[:8000]},
                       {"role": "user", "content": _feedback(errors or ["invalid output"])}]
    return msgs


def _single_shot_prompt(prompt: str, prev_text: str | None, errors: list[str] | None) -> str:
    if prev_text is None:
        return prompt
    return (prompt + "\n\n---\nYour previous answer was:\n" + (prev_text or "")[:8000]
            + "\n\nIt was rejected for these reasons:\n"
            + "\n".join(f"- {e}" for e in (errors or ["invalid output"]))
            + "\n\nReturn ONLY the corrected JSON object (same schema, no prose, no markdown fences).")


def _responses_text(j: dict) -> str:
    if isinstance(j.get("output_text"), str) and j["output_text"]:
        return j["output_text"]
    parts = []
    for item in j.get("output") or []:
        if isinstance(item, dict) and item.get("type") == "message":
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text", ""))
    return "".join(parts)


def _call_qwen(model: dict, prompt: str, image_path: str | None, prev_text, errors, tmp_dir: str) -> dict:
    from .vlm_front import VLMClient
    msgs = _chat_messages(prompt, image_path, prev_text, errors)
    client = VLMClient(endpoint=model["endpoint"], model=model["api_model"], api_key="EMPTY",
                       timeout=180.0, retries=1, temperature=0.0, max_tokens=model.get("max_tokens", 2048))
    t = time.time()
    try:
        text = client.chat(msgs)
    except Exception as e:  # noqa: BLE001
        return {"text": None, "latency_s": time.time() - t, "error": f"{type(e).__name__}: {e}"[:400], "extra": {}}
    return {"text": text, "latency_s": time.time() - t, "error": None, "extra": {}}


def _curl_json(model: dict, body: dict, tmp_dir: str, timeout: int = 300) -> tuple[dict | None, float, str | None]:
    pr = _provider_config(model["config_provider"])
    hdrs = ["-H", "Authorization: Bearer " + pr["api_key"], "-H", "Content-Type: application/json",
            "-H", "User-Agent: opencode/1.17.20"]
    for k, v in (pr.get("custom_headers") or {}).items():
        hdrs += ["-H", f"{k}: {v}"]
    fd, tf = tempfile.mkstemp(prefix="r2s2r_req_", suffix=".json", dir=tmp_dir)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(body, f)
    t = time.time()
    try:
        r = subprocess.run(["curl.exe", "-s", "-m", str(timeout), model["url"], "-X", "POST"] + hdrs
                           + ["--data-binary", "@" + tf],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        return None, time.time() - t, f"curl timeout after {timeout}s"
    except Exception as e:  # noqa: BLE001
        return None, time.time() - t, f"{type(e).__name__}: {e}"[:300]
    finally:
        try:
            os.remove(tf)
        except OSError:
            pass
    dt = time.time() - t
    raw = (r.stdout or "").strip()
    if not raw:
        return None, dt, f"curl rc={r.returncode} empty output: {(r.stderr or '')[:200]}"
    try:
        j = json.loads(raw)
    except Exception:
        return None, dt, f"non-JSON response: {raw[:240]}"
    if isinstance(j, dict) and j.get("error"):
        return None, dt, f"api error: {json.dumps(j.get('error'), ensure_ascii=False)[:300]}"
    return j, dt, None


def _call_opencode(model: dict, prompt: str, image_path: str | None, prev_text, errors, tmp_dir: str) -> dict:
    msgs = _chat_messages(prompt, image_path, prev_text, errors)
    body = {"model": model["api_model"], "messages": msgs, "temperature": 0.0,
            "max_tokens": model.get("max_tokens", 4096)}
    j, dt, err = _curl_json(model, body, tmp_dir, timeout=model.get("curl_timeout", 300))
    if err:
        return {"text": None, "latency_s": dt, "error": err, "extra": {}}
    try:
        msg = j["choices"][0]["message"]
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        extra = {"finish_reason": j["choices"][0].get("finish_reason"),
                 "usage": j.get("usage"),
                 "reasoning_chars": len(msg.get("reasoning_content") or "")}
        return {"text": content if content is not None else "", "latency_s": dt, "error": None, "extra": extra}
    except Exception as e:  # noqa: BLE001
        return {"text": None, "latency_s": dt, "error": f"parse: {e}: {json.dumps(j)[:200]}", "extra": {}}


def _call_responses(model: dict, prompt: str, image_path: str | None, prev_text, errors, tmp_dir: str) -> dict:
    text_in = _single_shot_prompt(prompt, prev_text, errors)
    body = {"model": model["api_model"], "input": text_in, "max_output_tokens": model.get("max_tokens", 4096)}
    j, dt, err = _curl_json(model, body, tmp_dir, timeout=model.get("curl_timeout", 300))
    if err:
        return {"text": None, "latency_s": dt, "error": err, "extra": {}}
    try:
        text = _responses_text(j)
        extra = {"status": j.get("status"), "usage": j.get("usage"), "incomplete": j.get("incomplete_details")}
        if not text.strip():
            return {"text": "", "latency_s": dt, "error": f"empty output (status={j.get('status')})", "extra": extra}
        return {"text": text, "latency_s": dt, "error": None, "extra": extra}
    except Exception as e:  # noqa: BLE001
        return {"text": None, "latency_s": dt, "error": f"parse: {e}", "extra": {}}


AGY_RUNNER = """#!/bin/bash
BIN="__AGY_BIN__"
MODEL="$1"; PB64="$2"; IMG="$3"
printf '%s' "$PB64" | base64 -d > /tmp/r2s2r_bench_prompt.txt
rm -f /tmp/r2s2r_bench_img.png
if [ -n "$IMG" ]; then cp "$(wslpath -u "$IMG")" /tmp/r2s2r_bench_img.png; fi
cd /tmp && AGY_CLI_DISABLE_AUTO_UPDATE=true timeout 320 "$BIN" --model "$MODEL" --print-timeout=280s --output-format=json --disable-slash-commands --dangerously-skip-permissions --add-dir /tmp --print="$(cat /tmp/r2s2r_bench_prompt.txt)"
"""


def _to_wsl_path(p: str) -> str:
    p = os.path.abspath(p).replace("\\", "/")
    if len(p) > 1 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:]
    return p


def _parse_agy(stdout: str):
    for line in reversed([ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]):
        if line.startswith("{") and line.endswith("}"):
            try:
                j = json.loads(line)
            except Exception:
                continue
            if isinstance(j, dict) and ("response" in j or "status" in j):
                return j
    return None


def _call_agy(model: dict, prompt: str, image_path: str | None, prev_text, errors, tmp_dir: str) -> dict:
    text_in = _single_shot_prompt(prompt, prev_text, errors)
    # the runner must live on an ASCII Windows path so the /mnt/c/... path handed to WSL is clean
    runner = os.path.join(tempfile.gettempdir(), f"r2s2r_agy_runner_{os.getpid()}.sh")
    with open(runner, "w", encoding="utf-8", newline="\n") as f:
        f.write(AGY_RUNNER.replace("__AGY_BIN__", AGY_BIN))
    b64 = base64.b64encode(text_in.encode("utf-8")).decode("ascii")
    img = ""
    if image_path:
        ext = os.path.splitext(image_path)[1] or ".png"
        img = os.path.join(tempfile.gettempdir(), "r2s2r_bench_case" + ext)
        shutil.copyfile(image_path, img)
    t = time.time()
    try:
        r = subprocess.run(["wsl.exe", "bash", _to_wsl_path(runner),
                            model["api_model"], b64, img],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=380)
    except subprocess.TimeoutExpired:
        return {"text": None, "latency_s": time.time() - t, "error": "wsl/agy timeout after 380s", "extra": {}}
    dt = time.time() - t
    out = r.stdout or ""
    j = _parse_agy(out)
    if j is None:
        msg = (out + "\n" + (r.stderr or "")).strip()[:300]
        return {"text": None, "latency_s": dt, "error": f"agy unparseable output (rc={r.returncode}): {msg}", "extra": {}}
    text = j.get("response") or ""
    extra = {"status": j.get("status"), "duration_seconds": j.get("duration_seconds"),
             "usage": j.get("usage"), "finished_reason": j.get("finished_reason")}
    if j.get("status") != "SUCCESS" or not str(text).strip():
        return {"text": text if text else None, "latency_s": dt,
                "error": f"agy status={j.get('status')} error={str(j.get('error'))[:200]}", "extra": extra}
    return {"text": str(text), "latency_s": dt, "error": None, "extra": extra}


def invoke(model: dict, prompt: str, image_path: str | None, prev_text, errors, tmp_dir: str) -> dict:
    prov = model["provider"]
    if prov == "qwen":
        return _call_qwen(model, prompt, image_path, prev_text, errors, tmp_dir)
    if prov == "opencode":
        return _call_opencode(model, prompt, image_path, prev_text, errors, tmp_dir)
    if prov == "responses":
        return _call_responses(model, prompt, image_path, prev_text, errors, tmp_dir)
    if prov == "agy":
        return _call_agy(model, prompt, image_path, prev_text, errors, tmp_dir)
    raise ValueError(f"provider {prov} cannot be invoked directly")


# --------------------------------------------------------------------------- basalt remote runner (runs ON 149)
BASALT_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote runner for basalt (llama-swap) models on 149. Executed ON 149.

Usage: python3 basalt_runner.py jobs.json results.jsonl status.json
Loads each model once (warmup request, never aborted), then runs all jobs for that
model sequentially before moving to the next model (llama-swap unloads after 90s idle).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:18083"
AUTH = "Bearer basalt"


def _req(path, method="GET", body=None, timeout=60):
    url = BASE + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": AUTH, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat(mid, messages, max_tokens, timeout):
    body = {"model": mid, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stream": False}
    t = time.time()
    d = _req("/v1/chat/completions", "POST", body, timeout=timeout)
    return d, time.time() - t


def err_detail(e):
    if isinstance(e, urllib.error.HTTPError):
        try:
            return (e.read().decode("utf-8", "replace") or "")[:400]
        except Exception:
            return ""
    return repr(e)


def main():
    jobs_file, out_file, status_file = sys.argv[1], sys.argv[2], sys.argv[3]
    spec = json.load(open(jobs_file, encoding="utf-8"))
    total = sum(len(m["jobs"]) for m in spec["models"])
    status = {"done": False, "n_done": 0, "total": total, "models": {}, "t0": time.time()}

    def wstatus():
        tmp = status_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f)
        os.replace(tmp, status_file)

    out_f = open(out_file, "w", encoding="utf-8")
    wstatus()
    for m in spec["models"]:
        mid = m["id"]
        ms = {"state": "loading", "cold_load_s": None, "error": None, "already_loaded": False}
        status["models"][mid] = ms
        wstatus()
        # ---- warmup: triggers the on-demand load; never abort ----
        t0 = time.time()
        loaded = False
        err_msg = None
        n_other = 0
        for _attempt in range(80):
            try:
                chat(mid, [{"role": "user", "content": "ping"}], 8, timeout=1500)
                loaded = True
                ms["cold_load_s"] = round(time.time() - t0, 2)
                ms["state"] = "ready"
                ms["already_loaded"] = ms["cold_load_s"] < 15.0
                break
            except urllib.error.HTTPError as e:
                detail = err_detail(e)
                err_msg = "HTTP %s: %s" % (e.code, detail[:300])
                low = detail.lower()
                if e.code in (503, 429) or "loading" in low or "starting" in low:
                    time.sleep(4)
                    continue
                n_other += 1
                if n_other >= 3:
                    break
                time.sleep(3)
            except Exception as e:  # noqa: BLE001
                err_msg = "%s: %s" % (type(e).__name__, err_detail(e)[:300])
                n_other += 1
                if n_other >= 6:
                    break
                time.sleep(4)
        if not loaded:
            ms["state"] = "failed"
            ms["error"] = err_msg
            wstatus()
            for j in m["jobs"]:
                rec = {"key": j["key"], "model": mid, "text": None, "latency_s": None,
                       "error": "model load failed: " + str(err_msg)[:300]}
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                status["n_done"] += 1
            wstatus()
            continue
        wstatus()
        # ---- jobs sequentially, one model at a time ----
        for j in m["jobs"]:
            rec = {"key": j["key"], "model": mid}
            try:
                d, dt = chat(mid, j["messages"], j.get("max_tokens", 4096), timeout=900)
                msg = d["choices"][0]["message"]
                content = msg.get("content")
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                rec["text"] = content if content is not None else ""
                rec["latency_s"] = round(dt, 3)
                rec["extra"] = {"finish_reason": d["choices"][0].get("finish_reason"),
                                "usage": d.get("usage"),
                                "reasoning_chars": len(msg.get("reasoning_content") or "")}
                rec["error"] = None
            except Exception as e:  # noqa: BLE001
                rec["text"] = None
                rec["latency_s"] = None
                rec["error"] = ("%s: %s" % (type(e).__name__, err_detail(e)))[:400]
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            status["n_done"] += 1
            wstatus()
            time.sleep(0.5)
        ms["state"] = "done"
        wstatus()
        time.sleep(1.0)
    status["done"] = True
    wstatus()
    out_f.close()


if __name__ == "__main__":
    main()
'''


def _ssh_python() -> str:
    return PY_PARAMIKO if os.path.exists(PY_PARAMIKO) else sys.executable


def _ssh(args: list[str], timeout: int = 120) -> tuple[int, str, str]:
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    try:
        r = subprocess.run([_ssh_python(), SSH_CTL] + args, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, env=env)
        return r.returncode, r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired:
        return 1, "", "ssh_ctl timeout"


def _ssh_retry(args: list[str], log, tries: int = 8, delay: float = 20.0, timeout: int = 120):
    last = (1, "", "")
    for i in range(tries):
        rc, out, err = _ssh(args, timeout=timeout)
        if rc == 0:
            return rc, out, err
        last = (rc, out, err)
        tail = (err.strip().splitlines() or [""])[-1][:140]
        log(f"      ssh retry {i + 1}/{tries} failed (rc={rc}): {tail}")
        time.sleep(delay)
    return last


def _basalt_remote(api_model: str, jobs: list[dict], out_dir: str, log, poll_s: int = 20,
                   max_wait_s: int = 3600) -> tuple[list[dict], float | None, str | None]:
    """Upload jobs, start the remote runner detached, poll status, fetch results."""
    tmp_dir = os.path.join(out_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tag = f"{api_model}_{int(time.time())}"
    local_jobs = os.path.join(tmp_dir, f"jobs_{tag}.json")
    local_runner = os.path.join(tmp_dir, "basalt_runner.py")
    with open(local_runner, "w", encoding="utf-8", newline="\n") as f:
        f.write(BASALT_RUNNER_SRC)
    _write_json(local_jobs, {"models": [{"id": api_model, "jobs": jobs}]})
    r_jobs = f"{REMOTE_DIR}/jobs_{tag}.json"
    r_res = f"{REMOTE_DIR}/results_{tag}.jsonl"
    r_st = f"{REMOTE_DIR}/status_{tag}.json"
    r_log = f"{REMOTE_DIR}/log_{tag}.txt"

    rc, out, err = _ssh_retry(["exec", "149", f"mkdir -p {REMOTE_DIR}"], log, timeout=150)
    if rc != 0:
        return [], None, f"ssh mkdir failed: {err[-200:]}"
    for lp, rp in ((local_runner, f"{REMOTE_DIR}/basalt_runner.py"), (local_jobs, r_jobs)):
        rc, out, err = _ssh_retry(["put", "149", lp, rp], log, timeout=180)
        if rc != 0:
            return [], None, f"ssh put {os.path.basename(lp)} failed: {err[-200:]}"
    jb = os.path.basename(r_jobs)
    # idempotent launch: an ssh client timeout can happen AFTER the remote command ran, so
    # the retry must not start a second runner for the same job file (bracket trick keeps
    # pgrep from matching the wrapper shell itself)
    cmd = (f"cd {REMOTE_DIR} && if pgrep -f '[b]asalt_runner.py {jb}' > /dev/null; then echo already-running; "
           f"else nohup python3 basalt_runner.py {jb} {os.path.basename(r_res)} {os.path.basename(r_st)} "
           f"> log_{tag}.txt 2>&1 < /dev/null & echo launched; fi")
    # the background job may keep the exec channel open until the client timeout, so the
    # launch return code is not trusted: confirm via the status file (spaced out, with
    # generous ssh timeouts - sshd is frequently slow / rate-limited on this host)
    launched = False
    for _launch_try in range(3):
        rc, out, err = _ssh(["exec", "149", cmd], timeout=150)
        if "already-running" in out or "launched" in out:
            launched = True
        for _ in range(4):
            time.sleep(8)
            rc2, out2, err2 = _ssh(["exec", "149", f"test -f {r_st} && echo yes || echo no"], timeout=150)
            if rc2 == 0 and out2.strip().endswith("yes"):
                launched = True
                break
        if launched:
            break
    if not launched:
        return [], None, "ssh launch failed: remote status file never appeared"
    log(f"      basalt remote launched: {api_model} ({len(jobs)} jobs)")

    deadline = time.time() + max_wait_s
    sj = None
    last_key = None
    while time.time() < deadline:
        rc, out, err = _ssh_retry(["exec", "149", f"cat {r_st} 2>/dev/null || true"], log, tries=3, delay=10, timeout=170)
        try:
            sj = json.loads(out.strip()) if out.strip() else None
        except Exception:
            sj = None
        if isinstance(sj, dict):
            cur = (sj.get("models") or {}).get(api_model, {})
            key = (sj.get("n_done"), cur.get("state"), (sj.get("models") or {}).get("__x__"))
            if key != last_key:
                last_key = key
                log(f"      basalt {api_model}: {sj.get('n_done')}/{sj.get('total')} done, state={cur.get('state')}, "
                    f"cold_load_s={cur.get('cold_load_s')}")
            if sj.get("done"):
                break
        time.sleep(poll_s)
    else:
        return [], None, "timeout waiting for the remote basalt run"

    local_res = os.path.join(tmp_dir, f"results_{tag}.jsonl")
    rc, out, err = _ssh_retry(["get", "149", r_res, local_res], log, timeout=180)
    if rc != 0:
        return [], None, f"ssh get results failed: {err[-200:]}"
    recs = []
    with open(local_res, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
    # keep the remote run log locally for diagnostics
    try:
        _ssh(["get", "149", r_log, os.path.join(tmp_dir, f"log_{tag}.txt")], timeout=60)
    except Exception:
        pass
    cur = ((sj or {}).get("models") or {}).get(api_model, {})
    return recs, cur.get("cold_load_s"), cur.get("error")


# --------------------------------------------------------------------------- cache / orchestration
class Cache:
    def __init__(self, path: str):
        self.path = path
        data = _read_json(path, None)
        if not isinstance(data, dict):
            data = {}
        data.setdefault("calls", {})
        data.setdefault("meta", {})
        self.data = data

    def get(self, key: str):
        return self.data["calls"].get(key)

    def put(self, key: str, rec: dict):
        self.data["calls"][key] = rec
        self.save()

    def meta(self, key: str, default=None):
        return self.data["meta"].get(key, default)

    def set_meta(self, key: str, val):
        self.data["meta"][key] = val
        self.save()

    def save(self):
        # merge with what is on disk so concurrent runs (e.g. a remote basalt model and a
        # hosted model in another process) do not clobber each other's entries
        try:
            disk = _read_json(self.path, None)
        except Exception:
            disk = None
        if isinstance(disk, dict):
            for k, v in (disk.get("calls") or {}).items():
                cur = self.data["calls"].get(k)
                if cur is None or (isinstance(v, dict) and (v.get("ts") or 0) > (cur.get("ts") or 0)):
                    self.data["calls"][k] = v
            for k, v in (disk.get("meta") or {}).items():
                if k not in self.data["meta"]:
                    self.data["meta"][k] = v
        _write_json(self.path, self.data)


def _eval_text(rc: dict, case: dict):
    """(obj, text, errs) for a cached call record."""
    text = rc.get("text") or ""
    if rc.get("error") and not text:
        return None, text, [rc.get("error")]
    if not text.strip():
        return None, text, ["empty response"]
    obj = extract_json(text)
    if obj is None:
        return None, text, ["no JSON object found in the response"]
    ok, errs = validate_prediction(obj, case)
    return obj, text, ([] if ok else errs)


def _run_chat_model(model: dict, cases: list[dict], out_dir: str, cache: Cache, force: bool,
                    log, modes: list[str]):
    tmp_dir = os.path.join(out_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    cold_done = False
    for mode in modes:
        for case in cases:
            prompt = build_prompt(case, mode, provider=model["provider"])
            img = case["image"] if mode == "image" else None
            prev_text, errors = None, None
            for attempt in (0, 1):
                key = call_key(model["id"], mode, case["case_id"], attempt)
                rec = None if force else cache.get(key)
                if rec is None:
                    log(f"      call {model['id']} [{mode}] {case['case_id']} try{attempt} ...")
                    r = invoke(model, prompt, img, prev_text, errors, tmp_dir)
                    rec = {"model": model["id"], "mode": mode, "case": case["case_id"], "attempt": attempt,
                           "text": r.get("text"), "latency_s": r.get("latency_s"), "error": r.get("error"),
                           "extra": r.get("extra") or {}, "ts": time.time()}
                    cache.put(key, rec)
                    log(f"        -> {rec['latency_s']:.1f}s err={rec['error']}")
                    if not cold_done and rec.get("error") is None:
                        cache.set_meta(f"first_call|{model['id']}", {"first_call_s": rec.get("latency_s"), "ts": rec.get("ts")})
                        cold_done = True
                else:
                    log(f"      cached {model['id']} [{mode}] {case['case_id']} try{attempt}")
                text = rec.get("text") or ""
                obj = extract_json(text) if text.strip() else None
                if rec.get("error") is None and obj is not None:
                    ok, errs = validate_prediction(obj, case)
                else:
                    ok, errs = False, [rec.get("error") or ("no JSON object found in the response" if text.strip() else "empty response")]
                if ok:
                    break
                prev_text, errors = (text, errs) if text.strip() else (None, None)
                if attempt == 0 and not text.strip():
                    log(f"        first attempt failed ({errs[0][:100]}); retrying once")
                elif attempt == 0:
                    log(f"        schema errors: {errs[:3]}; retrying once with feedback")


def _run_basalt_model(model: dict, cases: list[dict], out_dir: str, cache: Cache, force: bool,
                      log, modes: list[str], poll_s: int = 20):
    tmp_dir = os.path.join(out_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    for round_attempt in (0, 1):
        jobs = []
        meta = {}
        for mode in modes:
            for case in cases:
                key = call_key(model["id"], mode, case["case_id"], round_attempt)
                rec = cache.get(key)
                need = rec is None or (force and round_attempt == 0)
                if not need:
                    continue
                img = case["image"] if mode == "image" else None
                prompt = build_prompt(case, mode, provider="basalt")
                if round_attempt == 0:
                    msgs = build_messages(prompt, img)
                else:
                    rec0 = cache.get(call_key(model["id"], mode, case["case_id"], 0))
                    text0 = (rec0 or {}).get("text") or ""
                    if not text0.strip():
                        msgs = build_messages(prompt, img)
                    else:
                        obj = extract_json(text0)
                        ok, errs = validate_prediction(obj, case) if obj is not None else (False, ["no JSON object found in the response"])
                        if ok:
                            continue
                        msgs = _chat_messages(prompt, img, text0, errs)
                jobs.append({"key": key, "messages": msgs, "max_tokens": model["max_tokens"]})
                meta[key] = (mode, case["case_id"], round_attempt)
        if not jobs:
            continue
        log(f"      basalt remote round {round_attempt}: {model['id']} ({len(jobs)} jobs)")
        recs, cold, merr = _basalt_remote(model["api_model"], jobs, out_dir, log, poll_s=poll_s)
        ts = time.time()
        for r in recs:
            k = r.get("key")
            if k not in meta:
                continue
            mode, cid, att = meta[k]
            cache.put(k, {"model": model["id"], "mode": mode, "case": cid, "attempt": att,
                          "text": r.get("text"), "latency_s": r.get("latency_s"), "error": r.get("error"),
                          "extra": r.get("extra") or {}, "ts": ts})
            log(f"        {mode}/{cid} try{att}: {r.get('latency_s')}s err={r.get('error')}")
        prev_meta = cache.meta(f"cold_load|{model['id']}") or {}
        cold_meta = dict(prev_meta)
        if round_attempt == 0 and (cold is not None or merr):
            cold_meta.update({"cold_load_s": cold, "error": merr,
                              "already_loaded": bool(cold is not None and cold < 15.0), "ts": ts})
        elif round_attempt == 1 and cold is not None and cold >= 15.0:
            cold_meta["second_load_s"] = cold
        cache.set_meta(f"cold_load|{model['id']}", cold_meta)
        if merr and not recs:
            for j in jobs:
                k = j["key"]
                mode, cid, att = meta[k]
                cache.put(k, {"model": model["id"], "mode": mode, "case": cid, "attempt": att,
                              "text": None, "latency_s": None, "error": f"basalt remote: {merr}",
                              "extra": {}, "ts": ts})
            break


# --------------------------------------------------------------------------- scoring
def _model_scene_spec(case: dict, pred: dict):
    """Model output -> SceneSpec (template names/colours; model kind/half/xy; model camera_delta)."""
    from .scene_spec import OBJECT_TEMPLATE, CameraSpec, ObjSpec, SceneSpec, TaskSpec
    from .revise import _cam_from_delta

    nom = CameraSpec(**case["nominal_cam"])
    cam = _cam_from_delta(nom, np.array(pred["camera_delta"], float))
    tpl = OBJECT_TEMPLATE
    objs, skipped = [], []
    for po in pred["objects"]:
        name = po.get("name")
        if name not in tpl:
            skipped.append(name)
            continue
        t = tpl[name]
        kind = po.get("kind") if po.get("kind") in ("cube", "cylinder", "plate") else t["kind"]
        half = float(po["half"]) if _is_num(po.get("half")) and 0 < float(po["half"]) < 0.3 else t["half"]
        objs.append(ObjSpec(name=name, kind=kind, half=half, color=t["color"],
                            xy=[float(po["xy"][0]), float(po["xy"][1])],
                            z_rest=t["z_rest"], movable=t["movable"], h=t.get("h", 0.0)))
    if not objs:
        return None, skipped
    names = [o.name for o in objs]
    tgt = pred.get("target")
    if not (isinstance(tgt, str) and tgt in names and any(o.name == tgt and o.kind != "plate" for o in objs)):
        tgt = next((o.name for o in objs if o.kind != "plate"), objs[0].name)
    goal = pred.get("goal")
    if not (isinstance(goal, str) and goal in names):
        goal = next((o.name for o in objs if o.kind == "plate"), objs[-1].name)
    return SceneSpec(objs, cam, TaskSpec(kind="pick_place", target=tgt, goal_region=goal)), skipped


def score_synthetic(case: dict, pred: dict) -> dict:
    from .scene_spec import CameraSpec, SceneSpec
    from .revise import _cam_from_delta
    from .verify import render_blob_features, residual_px

    true = SceneSpec.from_dict(case["true_scene"])
    nom = CameraSpec(**case["nominal_cam"])
    cam = _cam_from_delta(nom, np.array(pred["camera_delta"], float))
    out = {
        "cam_err_mm": float(np.linalg.norm(np.array(cam.pos) - np.array(true.camera.pos)) * 1000.0),
        "lookat_err_mm": float(np.linalg.norm(np.array(cam.lookat) - np.array(true.camera.lookat)) * 1000.0),
        "target_correct": pred.get("target") == true.task.target,
        "goal_correct": pred.get("goal") == true.task.goal_region,
        "predicted_target": pred.get("target"), "predicted_goal": pred.get("goal"),
        "camera_delta": [float(v) for v in pred["camera_delta"]],
        "camera_pos_pred": [float(v) for v in cam.pos],
    }
    true_names = [o.name for o in true.objects]
    pred_by = {o["name"]: o for o in pred["objects"]}
    out["object_recall"] = sum(1 for n in true_names if n in pred_by) / float(len(true_names))
    per_obj, errs = {}, []
    for n in true_names:
        if n in pred_by:
            e = float(np.hypot(pred_by[n]["xy"][0] - true.obj(n).xy[0],
                               pred_by[n]["xy"][1] - true.obj(n).xy[1]) * 1000.0)
            per_obj[n] = e
            errs.append(e)
    out["per_object_err_mm"] = per_obj
    out["layout_err_mm"] = _mean(errs)
    out["zero_xy"] = bool(pred["objects"]) and all(
        abs(float(o["xy"][0])) < 1e-4 and abs(float(o["xy"][1])) < 1e-4 for o in pred["objects"])
    out["camera_delta_zero"] = all(abs(float(v)) < 1e-6 for v in pred["camera_delta"])
    spec, skipped = _model_scene_spec(case, pred)
    out["unmapped_objects"] = skipped
    if spec is None:
        out.update({"residual_px": None, "residual_centroid_px": None, "residual_size_px": None,
                    "residual_n": 0, "sim_error": "no predicted object maps to the scene template"})
        return out
    try:
        sim_feat, stable = render_blob_features(spec)
        res = residual_px(sim_feat, case["obs_blobs"])
        out.update({"residual_px": res["mean_px"], "residual_centroid_px": res["centroid_px"],
                    "residual_size_px": res["size_px"], "residual_n": res.get("n", 0),
                    "sim_stable": bool(stable), "sim_error": None})
    except Exception as e:  # noqa: BLE001
        out.update({"residual_px": None, "residual_centroid_px": None, "residual_size_px": None,
                    "residual_n": 0, "sim_error": f"{type(e).__name__}: {e}"[:240]})
    return out


def score_real_video(case: dict, pred: dict) -> dict:
    from .revise import _cam_from_delta
    from .scene_spec import CameraSpec, ObjSpec, SceneSpec, TaskSpec

    b = case["bounds"]
    objs = pred["objects"]
    out_of = [o["name"] for o in objs if abs(float(o["xy"][0])) > b["xy"] or abs(float(o["xy"][1])) > b["xy"]]
    overlap = []
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, c = objs[i], objs[j]
            d = float(np.hypot(a["xy"][0] - c["xy"][0], a["xy"][1] - c["xy"][1]))
            if d < float(a["half"]) + float(c["half"]) + 0.01:
                overlap.append([a["name"], c["name"], round(d, 4)])
    out = {
        "object_recall": None, "layout_err_mm": None, "cam_err_mm": None,
        "object_names": [o["name"] for o in objs],
        "kinds": {o["name"]: o["kind"] for o in objs},
        "halves": {o["name"]: float(o["half"]) for o in objs},
        "xy": {o["name"]: [float(o["xy"][0]), float(o["xy"][1])] for o in objs},
        "target_correct": pred.get("target") == case["task"]["target"],
        "goal_correct": pred.get("goal") == case["task"]["goal"],
        "predicted_target": pred.get("target"), "predicted_goal": pred.get("goal"),
        "camera_delta": [float(v) for v in pred["camera_delta"]],
        "in_bounds": len(out_of) == 0, "out_of_bounds": out_of,
        "no_overlap": len(overlap) == 0, "overlap": overlap,
        "plausible_layout": (len(out_of) == 0 and len(overlap) == 0 and len(objs) >= 2),
    }
    # informational: dynamic-palette image residual of the predicted scene (no GT here)
    try:
        from .real_video import register_palette, render_features_dynamic
        from .verify import residual_px

        nom = CameraSpec(**case["nominal_cam"])
        cam = _cam_from_delta(nom, np.array(pred["camera_delta"], float))
        feats = {f["name"]: {"u": f["u"], "v": f["v"], "mean_rgb": f.get("mean_rgb")} for f in case["features"]}
        palette = register_palette(feats)
        obs_feat = {f"obj_{f['name']}": {"u": f["u"], "v": f["v"], "area": f.get("area", 0.0),
                                         "sqrt_area": f.get("sqrt_area", 0.0)}
                    for f in case["features"] if f.get("mean_rgb") is not None}
        sobjs = []
        for po in objs:
            n = po["name"]
            if f"obj_{n}" not in palette:
                continue
            kind = po["kind"]
            half = float(po["half"])
            zr, h = (0.004, 0.004) if kind == "plate" else (half, half if kind == "cylinder" else 0.0)
            sobjs.append(ObjSpec(name=n, kind=kind, half=half, color=f"obj_{n}",
                                 xy=[float(po["xy"][0]), float(po["xy"][1])], z_rest=zr,
                                 movable=(kind != "plate"), h=h))
        if sobjs:
            tgt = pred.get("target") if any(o.name == pred.get("target") and o.kind != "plate" for o in sobjs) else sobjs[0].name
            goal = pred.get("goal") if any(o.name == pred.get("goal") for o in sobjs) else sobjs[-1].name
            spec = SceneSpec(sobjs, cam, TaskSpec(kind="pick_place", target=tgt, goal_region=goal))
            sf, stable = render_features_dynamic(spec, palette)
            res = residual_px(sf, obs_feat)
            out.update({"residual_px": res["mean_px"], "residual_centroid_px": res["centroid_px"],
                        "residual_size_px": res["size_px"], "residual_n": res.get("n", 0),
                        "sim_stable": bool(stable), "sim_error": None})
        else:
            out.update({"residual_px": None, "residual_n": 0, "sim_error": "no predicted object maps to the open-vocab palette"})
    except Exception as e:  # noqa: BLE001
        out.update({"residual_px": None, "residual_n": 0, "sim_error": f"{type(e).__name__}: {e}"[:240]})
    return out


def compute_baselines(case: dict, out_dir: str, force: bool = False):
    """Rule-script baselines on the same observation: ingest (backprojection) and ingest+revise_scene."""
    if case["type"] != "synthetic":
        return None
    path = os.path.join(out_dir, "cases", case["case_id"], "rule_baseline.json")
    if os.path.exists(path) and not force:
        return _read_json(path)
    from .revise import layout_err_mm, revise_scene
    from .scene_spec import SceneSpec
    from .verify import render_blob_features, residual_px

    spec0 = SceneSpec.from_dict(case["ingest_scene"])
    true = SceneSpec.from_dict(case["true_scene"])
    obs_feat = case["obs_blobs"]

    def metrics(spec):
        sf, stable = render_blob_features(spec)
        res = residual_px(sf, obs_feat)
        return {"layout_err_mm": layout_err_mm(spec, true),
                "cam_err_mm": float(np.linalg.norm(np.array(spec.camera.pos) - np.array(true.camera.pos)) * 1000.0),
                "lookat_err_mm": float(np.linalg.norm(np.array(spec.camera.lookat) - np.array(true.camera.lookat)) * 1000.0),
                "residual_px": res["mean_px"], "residual_centroid_px": res["centroid_px"],
                "residual_size_px": res["size_px"], "residual_n": res.get("n", 0), "sim_stable": bool(stable)}

    out = {"case_id": case["case_id"], "rule_initial": metrics(spec0)}
    spec_rev, hist = revise_scene(spec0, obs_feat, iters=4, true_spec=true)
    out["rule_revise"] = metrics(spec_rev)
    out["rule_revise"]["steps"] = len(hist)
    out["rule_revise"]["accepted"] = sum(1 for h in hist if h.get("accepted"))
    _write_json(path, out)
    return out


def evaluate_case(model: dict, mode: str, case: dict, cache: Cache) -> dict:
    k0 = call_key(model["id"], mode, case["case_id"], 0)
    k1 = call_key(model["id"], mode, case["case_id"], 1)
    r0, r1 = cache.get(k0), cache.get(k1)
    rec = {"model": model["id"], "label": model["label"], "provider": model["provider"],
           "mode": mode, "case": case["case_id"], "type": case["type"]}
    if r0 is None:
        rec.update({"status": "not_run", "schema_valid_first_try": False, "schema_valid_after_retry": False,
                    "retried": False, "latency_s": None, "latency_total_s": None})
        return rec
    obj0, text0, errs0 = _eval_text(r0, case)
    first_ok = obj0 is not None and not errs0
    retried = False
    final_obj, final_errs, final_ok = None, list(errs0), False
    if first_ok:
        final_obj, final_ok, final_errs = obj0, True, []
    elif r1 is not None:
        retried = True
        obj1, text1, errs1 = _eval_text(r1, case)
        final_ok = obj1 is not None and not errs1
        final_obj, final_errs = obj1, ([] if final_ok else errs1)
    lat0 = r0.get("latency_s")
    lat1 = r1.get("latency_s") if retried else None
    rec.update({
        "schema_valid_first_try": bool(first_ok),
        "schema_valid_after_retry": bool(final_ok),
        "retried": retried,
        "latency_s": lat0,
        "latency_total_s": (lat0 or 0.0) + ((lat1 or 0.0) if retried else 0.0),
        "first_try_errors": errs0 if not first_ok else [],
        "first_try_text": (text0 or "")[:1800] if not first_ok else "",
        "retry_errors": (None if not retried else ([] if final_ok else final_errs)),
        "retry_text": ((r1 or {}).get("text") or "")[:1800] if (retried and not final_ok) else "",
        "call_error": r0.get("error") or (r1 or {}).get("error"),
        "finish_reason": (r0.get("extra") or {}).get("finish_reason") or (r0.get("extra") or {}).get("status"),
        "usage": (r0.get("extra") or {}).get("usage"),
        "extra": r0.get("extra") or {},
    })
    if final_ok and final_obj is not None:
        sc = score_synthetic(case, final_obj) if case["type"] == "synthetic" else score_real_video(case, final_obj)
        rec.update(sc)
        rec["final_output"] = final_obj
        rec["status"] = "ok" if first_ok else "ok_after_retry"
    else:
        call_failed = bool(r0.get("error") and not (r0.get("text") or "").strip()) and (
            not retried or bool(r1.get("error") and not (r1.get("text") or "").strip()))
        rec["status"] = "call_error" if call_failed else "invalid"
        rec.update({"final_errors": final_errs, "residual_px": None, "layout_err_mm": None,
                    "cam_err_mm": None, "object_recall": None, "target_correct": None, "goal_correct": None})
    return rec


def _rv_summary(rv: dict | None) -> dict | None:
    if not rv:
        return None
    return {"schema_valid": bool(rv.get("schema_valid_after_retry")), "status": rv.get("status"),
            "plausible_layout": rv.get("plausible_layout"), "target_correct": rv.get("target_correct"),
            "goal_correct": rv.get("goal_correct"), "residual_px": rv.get("residual_px"),
            "kinds": rv.get("kinds"), "halves": rv.get("halves"), "xy": rv.get("xy"),
            "camera_delta": rv.get("camera_delta")}


def aggregate_rows(models: list[dict], cases: list[dict], cache: Cache, modes_sel: list[str]) -> list[dict]:
    rows = []
    for model in models:
        if model["provider"] == "unavailable":
            continue
        cold = cache.meta(f"cold_load|{model['id']}")
        first = cache.meta(f"first_call|{model['id']}")
        for mode in model["modes"]:
            if mode not in modes_sel:
                continue
            evs = [evaluate_case(model, mode, case, cache) for case in cases]
            syn = [e for e in evs if e["type"] == "synthetic"]
            rv = [e for e in evs if e["type"] == "real_video"]
            valid = [e for e in syn if e["status"] in ("ok", "ok_after_retry")]
            valid_sc = valid + [e for e in rv if e["status"] in ("ok", "ok_after_retry")]
            all_ok = [e for e in evs if e["status"] in ("ok", "ok_after_retry")]
            n_invalid = sum(1 for e in evs if e["status"] not in ("ok", "ok_after_retry"))
            n_run = sum(1 for e in evs if e["status"] != "not_run")
            n_call_err = sum(1 for e in evs if e["status"] == "call_error")
            if n_run == 0:
                status = "not_run"
            elif n_invalid == 0:
                status = "ok"
            elif len(all_ok) == 0 and n_call_err == n_run:
                status = "failed"
            elif len(all_ok) == 0:
                status = "invalid"
            else:
                status = "partial"
            agg = {
                "model": model["id"], "label": model["label"], "provider": model["provider"], "mode": mode,
                "status": status,
                "n_cases": len(evs), "n_synthetic": len(syn), "n_valid_synthetic": len(valid),
                "schema_valid_first_try": _mean([1.0 if e["schema_valid_first_try"] else 0.0 for e in evs]),
                "schema_valid_after_retry": _mean([1.0 if e["schema_valid_after_retry"] else 0.0 for e in evs]),
                "schema_first_try_count": f"{sum(1 for e in evs if e['schema_valid_first_try'])}/{len(evs)}",
                "schema_after_retry_count": f"{sum(1 for e in evs if e['schema_valid_after_retry'])}/{len(evs)}",
                "object_recall": _mean([e.get("object_recall") for e in valid]),
                "layout_err_mm": _mean([e.get("layout_err_mm") for e in valid]),
                "cam_err_mm": _mean([e.get("cam_err_mm") for e in valid]),
                "lookat_err_mm": _mean([e.get("lookat_err_mm") for e in valid]),
                "residual_px": _mean([e.get("residual_px") for e in valid]),
                "target_acc": _mean([1.0 if e.get("target_correct") else 0.0 for e in valid_sc]),
                "goal_acc": _mean([1.0 if e.get("goal_correct") else 0.0 for e in valid_sc]),
                "latency_s": _mean([e.get("latency_s") for e in evs]),
                "latency_incl_retry_s": _mean([e.get("latency_total_s") for e in evs]),
                "n_retries": sum(1 for e in evs if e.get("retried")),
                "zero_xy_rate": _mean([1.0 if e.get("zero_xy") else 0.0 for e in valid]),
                "zero_cam_delta_rate": _mean([1.0 if e.get("camera_delta_zero") else 0.0 for e in valid]),
                "n_invalid": n_invalid,
                "n_call_error": n_call_err,
                "cold_load_s": (cold or {}).get("cold_load_s"),
                "cold_load_error": (cold or {}).get("error"),
                "first_call_s": (first or {}).get("first_call_s"),
                "rv": _rv_summary(rv[0] if rv else None),
                "cases": evs,
            }
            rows.append(agg)
    return rows


def aggregate_baselines(bl_per_case: list[dict]) -> dict:
    out = {"per_case": bl_per_case}
    for key, label in (("rule_initial", "规则脚本：ingest 反投影（初始重建）"), ("rule_revise", "规则脚本：ingest + revise_scene 最小二乘")):
        if not bl_per_case:
            continue
        out[key] = {
            "model": key, "label": label, "mode": "rule", "status": "ok",
            "schema_valid_first_try": 1.0, "schema_valid_after_retry": 1.0,
            "schema_first_try_count": f"{len(bl_per_case)}/{len(bl_per_case)}",
            "object_recall": 1.0,
            "layout_err_mm": _mean([b[key]["layout_err_mm"] for b in bl_per_case]),
            "cam_err_mm": _mean([b[key]["cam_err_mm"] for b in bl_per_case]),
            "lookat_err_mm": _mean([b[key]["lookat_err_mm"] for b in bl_per_case]),
            "residual_px": _mean([b[key]["residual_px"] for b in bl_per_case]),
            "latency_s": None,
            "per_seed": {b["case_id"]: {k: b[key][k] for k in ("layout_err_mm", "cam_err_mm", "residual_px")} for b in bl_per_case},
        }
    return out


# --------------------------------------------------------------------------- plots
def make_plots(out_dir: str, rows: list[dict], bl_agg: dict, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    order = [r["model"] + "|" + r["mode"] for r in rows]

    # ---- plot 1: error panels (text vs image bars per model)
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    short = {m: m.replace("-instruct", "").replace("gemini-helium-", "gemini-").replace("deepseek-v4.1-", "ds-") for m in models}
    metrics = [("layout_err_mm", "layout error (mm)"), ("cam_err_mm", "camera error (mm)"), ("residual_px", "sim residual (px)")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=140)
    x = np.arange(len(models))
    width = 0.38
    for ax, (mk, title) in zip(axes, metrics):
        for mi, mode in enumerate(["text", "image"]):
            vals, pos = [], []
            for i, m in enumerate(models):
                row = next((r for r in rows if r["model"] == m and r["mode"] == mode), None)
                v = row.get(mk) if row else None
                if v is not None and row.get("status") not in ("failed", "invalid", "not_run"):
                    vals.append(v)
                    pos.append(i + (mi - 0.5) * width)
            if vals:
                ax.bar(pos, vals, width=width, label=mode, color=("#3b7dd8" if mode == "text" else "#d8793b"), alpha=0.9)
        if bl_agg.get("rule_initial"):
            ax.axhline(bl_agg["rule_initial"][mk], color="gray", ls="--", lw=1.2, label="rule: ingest")
        if bl_agg.get("rule_revise"):
            ax.axhline(bl_agg["rule_revise"][mk], color="black", ls="-", lw=1.2, label="rule: ingest+revise")
        ax.set_xticks(x)
        ax.set_xticklabels([short[m] for m in models], rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Scene-modeling benchmark: geometric error per model (text vs image mode)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "bench_errors.png"))
    plt.close(fig)

    # ---- plot 2: latency vs layout error
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=140)
    markers = {"text": "o", "image": "s"}
    colors = {"text": "#3b7dd8", "image": "#d8793b"}
    for r in rows:
        if r.get("latency_s") is None or r.get("layout_err_mm") is None:
            continue
        ax.scatter(r["latency_s"], r["layout_err_mm"], marker=markers.get(r["mode"], "o"),
                   s=50, color=colors.get(r["mode"], "gray"), alpha=0.85, edgecolor="white")
        ax.annotate(f"{short.get(r['model'], r['model'])} [{r['mode'][0]}]", (r["latency_s"], r["layout_err_mm"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    if bl_agg.get("rule_revise"):
        ax.axhline(bl_agg["rule_revise"]["layout_err_mm"], color="black", ls="-", lw=1.1, label="rule: ingest+revise")
        ax.axhline(bl_agg["rule_initial"]["layout_err_mm"], color="gray", ls="--", lw=1.1, label="rule: ingest")
    ax.set_xscale("log")
    ax.set_xlabel("latency per scene (s, log scale)")
    ax.set_ylabel("layout error (mm)")
    ax.set_title("Latency vs layout error (synthetic seeds 0-2 mean)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "bench_latency_vs_error.png"))
    plt.close(fig)
    log(f"      plots -> {plot_dir}")


# --------------------------------------------------------------------------- report
MODE_LABEL = {"text": "Text-Obs", "image": "Image+Text", "rule": "规则脚本"}
STATUS_LABEL = {"ok": "正常", "partial": "部分有效", "invalid": "输出非法", "failed": "调用失败",
                "not_run": "未运行", "ok_after_retry": "重试后有效", "call_error": "调用失败"}


def _fmt(v, nd=1, na="—"):
    if v is None:
        return na
    try:
        v = float(v)
    except Exception:
        return na
    if not math.isfinite(v):
        return na
    return f"{v:.{nd}f}"


def _pct(v, na="—"):
    if v is None:
        return na
    return f"{100.0 * float(v):.0f}%"


def _quote(text: str | None, n: int = 220) -> str:
    s = " ".join((text or "").split())
    s = s.replace("|", "\\|")
    return (s[:n] + ("…" if len(s) > n else "")) if s else "(空)"


def _row_by(rows, model_id, mode):
    return next((r for r in rows if r["model"] == model_id and r["mode"] == mode), None)


def _recommend(rows, bl, registry):
    by_id = {m["id"]: m for m in registry}
    valid = [r for r in rows if r.get("status") in ("ok", "partial") and r.get("schema_valid_after_retry")]
    metric_rows = [r for r in valid if r.get("layout_err_mm") is not None]
    sem_rows = [r for r in valid if r.get("target_acc") is not None]

    def sem_score(r):
        return float(np.mean([r.get("target_acc") or 0.0, r.get("goal_acc") or 0.0,
                              r.get("object_recall") or 0.0, r.get("schema_valid_after_retry") or 0.0]))

    rec = {}
    if sem_rows:
        r = max(sem_rows, key=sem_score)
        rec["semantic"] = {"row": r, "score": sem_score(r)}
    if metric_rows:
        rec["metric"] = {"row": min(metric_rows, key=lambda r: r["layout_err_mm"])}
    local_rows = [r for r in valid if by_id.get(r["model"], {}).get("provider") in ("qwen", "basalt")]
    local_metric = [r for r in local_rows if r.get("layout_err_mm") is not None]
    if local_metric:
        rec["local_metric"] = {"row": min(local_metric, key=lambda r: r["layout_err_mm"])}
    if local_rows:
        rec["local_semantic"] = {"row": max(local_rows, key=sem_score)}
    return rec


def write_report(out_dir: str, rows: list[dict], bl: dict, cases: list[dict], registry: list[dict],
                 cache: Cache, meta: dict, log=print):
    L: list[str] = []
    a = L.append
    bl_rev = bl.get("rule_revise")
    bl_init = bl.get("rule_initial")
    syn_cases = [c for c in cases if c["type"] == "synthetic"]

    a("# 场景建模模型横评（R2S2R model_bench）")
    a("")
    a(f"生成时间：{meta['generated_at']}　|　数据：`model_bench.json`　|　图：`plots/bench_errors.png`、`plots/bench_latency_vs_error.png`")
    a("")
    a("## 1. 实验设置")
    a("")
    a("- **任务**：模型充当 Real2Sim 的“场景建模 / 环境修订”前端，读取观测后输出一个 JSON：")
    a("  `objects`（name / kind / half / xy / z_rest）、`camera_delta`（相对名义相机的 `[dx,dy,dz,dlx,dly]`，米）、`target`、`goal`。")
    a("- **合成场景（有精确 3D 真值，3 个 seed）**：`real_frames.make_true_world(seed)` 生成隐藏真值世界，")
    a("  `render_real_frames` 渲染带噪声/模糊的参考帧，`ingest_reference` 用扰动后的名义标定（`make_nominal_calibration`）提取色块特征。")
    a("  真值 xy 与真值相机只用于打分，不提供给模型。真值物体：red_cube (0.070, 0.050)、blue_cube (-0.090, 0.085)、yellow_cyl (-0.035, -0.095)、green_plate (0.115, -0.065)；")
    a("  真值相机 pos ≈ (0.015, -0.600, 0.540)、lookat = (0, 0, 0.02)；名义标定相对真值偏置约 Δpos = (-14, +4, -22) mm、Δlookat = (+10, -6, 0) mm（每个 seed 另加 ~1 cm 随机扰动）。")
    a("- **真实视频场景（无 3D 真值，仅语义/合理性）**：`real_video_kitchen/openvocab_features.json` 的 bowl / cup 开放词汇特征（robot_arm、table 已排除），")
    a("  名义相机取自 real_video 默认值 (0, -0.55, 0.45) → lookat (0, 0.05, 0.02)，图像 640×360。")
    a("- **两种模式**：")
    a("  - **Text-Obs**：只给特征文本（名字、像素质心 u,v、sqrt_area、已知 kind）+ 名义相机 + 尺寸/位置约束 + 针孔相机方程；")
    a("  - **Image+Text**：同一段文本 + 参考帧（`frame_000.png` / kitchen 帧），仅对支持图像的模型运行。")
    a("- **指标**：`schema 首答` = 首次输出即通过 schema+范围校验的比例；`重试后` = 允许 1 次带错误反馈的重试后通过的比例；")
    a("  `召回率` = 真值物体名出现在输出中的比例；`布局误差` = 同名物体预测 xy 与真值 xy 的欧氏距离（mm，3 seed 均值）；")
    a("  `相机误差` = (名义相机 pos + 模型 delta) 与真值相机 pos 的距离（mm）；`仿真残差` = 用模型输出构建 SceneSpec（模板 kind/half 缺失时沿用默认，应用模型 camera_delta），")
    a("  经 MuJoCo 渲染 + 色块检测后的 `verify.residual_px`（质心 + 0.5×表观尺寸，px）；`热延迟` = 每个场景首次调用的墙钟时间均值（不含本地权重加载）。")
    a("- **规则脚本基线**：同一观测下 `ingest`（反投影）与 `ingest + revise_scene`（相机/布局最小二乘修订），覆盖相同 3 个 seed。")
    a("")
    a("模型与接入方式：")
    a("")
    a("| 模型 | 接入 | 图像 | 备注 |")
    a("|---|---|---|---|")
    for m in registry:
        vision = "是" if "image" in m["modes"] else "否"
        a(f"| {m['label']} | {m['provider']} | {vision} | {m.get('notes', '')} |")
    a("")

    # ---- section 2: main table
    a("## 2. 总表（3 个合成 seed 均值 + 1 个真实视频场景）")
    a("")
    a("| 模型 | 模式 | schema 首答 | schema 重试后 | 召回率 | 布局误差 mm | 相机误差 mm | 仿真残差 px | 热延迟 s | 状态 |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    if bl_init and bl_rev:
        for key in ("rule_initial", "rule_revise"):
            b = bl[key]
            a(f"| {b['label']} | 规则 | {b['schema_first_try_count']} | {b['schema_first_try_count']} | {_pct(b['object_recall'])} | "
              f"{_fmt(b['layout_err_mm'])} | {_fmt(b['cam_err_mm'])} | {_fmt(b['residual_px'], 2)} | — | 基线 |")
    for r in rows:
        st = STATUS_LABEL.get(r["status"], r["status"])
        if r["status"] == "not_run":
            st = "未运行（无结果）"
        a(f"| {r['label']} | {MODE_LABEL.get(r['mode'], r['mode'])} | {r['schema_first_try_count']} | {r['schema_after_retry_count']} | "
          f"{_pct(r['object_recall'])} | {_fmt(r['layout_err_mm'])} | {_fmt(r['cam_err_mm'])} | {_fmt(r['residual_px'], 2)} | "
          f"{_fmt(r['latency_s'], 1)} | {st} |")
    a("")
    unres = [m for m in registry if m["provider"] == "unavailable"]
    if unres:
        a("**无法接入的模型（已记录错误，未计入表中）**：")
        a("")
        for m in unres:
            a(f"- `{m['id']}`（{m.get('notes', '')}）：{m.get('error', '')}")
        a("")
    a(f"说明：`召回率 / 布局 / 相机 / 残差` 只在通过校验的合成场景输出上平均（有效数见第 7 节）；`schema` 两列的分母为 4 个场景（3 合成 + 1 真实视频）。")
    a("")
    zrows = [r for r in rows if r.get("zero_xy_rate") is not None and r.get("n_valid_synthetic")]
    zbad = [r for r in zrows if (r.get("zero_xy_rate") or 0) > 0]
    if zbad:
        a("退化输出提示（schema 合法但无几何信息）：以下组合在有效合成场景中出现“所有物体 xy=[0,0]”："
          + "；".join(f"{r['label']} [{MODE_LABEL.get(r['mode'], r['mode'])}] {int(round(r['zero_xy_rate'] * r['n_valid_synthetic']))}/{r['n_valid_synthetic']}"
                     + (f"（camera_delta 全零 {int(round(r['zero_cam_delta_rate'] * r['n_valid_synthetic']))}/{r['n_valid_synthetic']}）" if r.get("zero_cam_delta_rate") is not None else "")
                     for r in zbad) + "。")
        a("")
    elif zrows:
        a("退化输出提示：没有模型把所有物体 xy 输出为 [0,0]。")
        a("")

    # ---- section 3: baseline detail
    if bl_init and bl_rev:
        a("## 3. 规则脚本基线（逐 seed）")
        a("")
        a("| seed | ingest 布局 mm | ingest 相机 mm | ingest 残差 px | revise 布局 mm | revise 相机 mm | revise 残差 px |")
        a("|---|---|---|---|---|---|---|")
        for b in bl.get("per_case", []):
            i, r = b["rule_initial"], b["rule_revise"]
            a(f"| {b['case_id']} | {_fmt(i['layout_err_mm'])} | {_fmt(i['cam_err_mm'])} | {_fmt(i['residual_px'], 2)} | "
              f"{_fmt(r['layout_err_mm'])} | {_fmt(r['cam_err_mm'])} | {_fmt(r['residual_px'], 2)} |")
        a("")
        a(f"均值：ingest 布局 {_fmt(bl_init['layout_err_mm'])} mm / 相机 {_fmt(bl_init['cam_err_mm'])} mm / 残差 {_fmt(bl_init['residual_px'], 2)} px；"
          f"ingest+revise 布局 {_fmt(bl_rev['layout_err_mm'])} mm / 相机 {_fmt(bl_rev['cam_err_mm'])} mm / 残差 {_fmt(bl_rev['residual_px'], 2)} px。")
        a("")

    # ---- section 4: cold load vs warm latency
    a("## 4. 冷加载与热延迟")
    a("")
    a("| 模型 | 冷加载 s（一次性） | text 热延迟 s | image 热延迟 s | 说明 |")
    a("|---|---|---|---|---|")
    for m in registry:
        if m["provider"] == "unavailable":
            continue
        rt = _row_by(rows, m["id"], "text")
        ri = _row_by(rows, m["id"], "image")
        cold = cache.meta(f"cold_load|{m['id']}")
        first = cache.meta(f"first_call|{m['id']}")
        if cold and cold.get("cold_load_s") is not None:
            cold_s = f"{cold['cold_load_s']:.1f}"
            note = "已预先加载" if cold.get("already_loaded") else "按需从磁盘加载（已从热延迟中剔除）"
            if cold.get("second_load_s"):
                note += f"；第二轮重试前再次加载 {cold['second_load_s']:.0f}s"
        elif m["provider"] == "qwen":
            cold_s, note = "—", "148 上常驻服务（服务端已加载，无每次调用的权重加载）"
        elif m["provider"] == "agy":
            cold_s, note = "—", f"托管模型；每次调用含 WSL/CLI 启动开销（约 7 s，已计入热延迟）"
        else:
            cold_s, note = "—", "托管 API（无本地权重加载）"
        if first and first.get("first_call_s") is not None:
            note += f"；首个请求 {first['first_call_s']:.1f}s"
        a(f"| {m['label']} | {cold_s} | {_fmt(rt['latency_s'] if rt else None, 1)} | {_fmt(ri['latency_s'] if ri else None, 1)} | {note} |")
    a("")
    a("注：`热延迟`为每场景首次调用的均值（含解析失败场景的首次调用；重试耗时见 `model_bench.json` 的 `latency_incl_retry_s` 与 `n_retries`）。")
    a("")

    # ---- section 5: real video
    a("## 5. 真实视频场景（厨房 bowl / cup，无 3D 真值）")
    a("")
    a("| 模型 | 模式 | schema | 物体名 | kind | half (m) | xy (m) | target/goal 正确 | 无重叠/在界内 | 动态残差 px |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        rv = r.get("rv")
        if not rv:
            a(f"| {r['label']} | {MODE_LABEL.get(r['mode'], r['mode'])} | ✗ | — | — | — | — | — | — | — |")
            continue
        schema = "✓" if rv.get("schema_valid") else "✗"
        kinds = ", ".join(f"{k}:{v}" for k, v in (rv.get("kinds") or {}).items())
        halves = ", ".join(f"{k}:{_fmt(v, 3)}" for k, v in (rv.get("halves") or {}).items())
        xys = "; ".join(f"{k}:({_fmt(v[0], 3)},{_fmt(v[1], 3)})" for k, v in (rv.get("xy") or {}).items())
        tg = ("T✓" if rv.get("target_correct") else "T✗") + "/" + ("G✓" if rv.get("goal_correct") else "G✗")
        plaus = "✓" if rv.get("plausible_layout") else "✗"
        a(f"| {r['label']} | {MODE_LABEL.get(r['mode'], r['mode'])} | {schema} | {', '.join((rv.get('kinds') or {}).keys()) or '—'} | {kinds or '—'} | "
          f"{halves or '—'} | {xys or '—'} | {tg} | {plaus} | {_fmt(rv.get('residual_px'), 2)} |")
    a("")
    a("注：真实视频没有 3D 真值，这里只检查 schema 合法性、物体命名、目标/目标区语义、布局是否合理（无重叠且在界内）；`动态残差`是用模型输出构建动态色板场景后的图像残差，仅供参照（原 real_video 规则修订为 1.99 px、初始 5.25 px）。")
    a("")

    # ---- section 6: failures
    a("## 6. 失败案例与原文摘录")
    a("")
    any_fail = False
    for r in rows:
        for e in r["cases"]:
            if e["status"] == "not_run":
                continue
            if e["status"] in ("ok", "ok_after_retry"):
                if e["status"] == "ok_after_retry":
                    any_fail = True
                    a(f"- **{r['label']} [{MODE_LABEL.get(r['mode'], r['mode'])}] {e['case']}** —— 首答被拒后重试成功。")
                    a(f"  - 首答错误：{'; '.join(e.get('first_try_errors') or [])[:300]}")
                    a(f"  - 首答摘录：`{_quote(e.get('first_try_text'), 200)}`")
            else:
                any_fail = True
                a(f"- **{r['label']} [{MODE_LABEL.get(r['mode'], r['mode'])}] {e['case']}** —— 状态：{STATUS_LABEL.get(e['status'], e['status'])}。")
                errs = e.get("final_errors") or e.get("first_try_errors") or ([e.get("call_error")] if e.get("call_error") else [])
                a(f"  - 错误：{'; '.join(str(x) for x in errs)[:400]}")
                txt = e.get("retry_text") or e.get("first_try_text") or ""
                if txt:
                    a(f"  - 输出摘录：`{_quote(txt, 240)}`")
                if e.get("call_error"):
                    a(f"  - 调用错误：{str(e['call_error'])[:300]}")
    if not any_fail:
        a("（无失败案例）")
    a("")

    # ---- section 7: per seed detail
    a("## 7. 逐 seed 明细（合成场景的最终有效输出）")
    a("")
    for mode in ("text", "image"):
        mode_rows = [r for r in rows if r["mode"] == mode]
        if not mode_rows:
            continue
        a(f"### {MODE_LABEL[mode]}")
        a("")
        a("| 模型 | seed | 状态 | 布局 mm | 相机 mm | 残差 px | 目标/目标区 | 零坐标 | 延迟 s |")
        a("|---|---|---|---|---|---|---|---|---|")
        for r in mode_rows:
            for e in r["cases"]:
                if e["type"] != "synthetic":
                    continue
                st = STATUS_LABEL.get(e["status"], e["status"])
                tg = ("T" + ("✓" if e.get("target_correct") else "✗") + "/G" + ("✓" if e.get("goal_correct") else "✗")) if e.get("schema_valid_after_retry") else "—"
                zxy = ("是" if e.get("zero_xy") else "否") if e.get("schema_valid_after_retry") else "—"
                a(f"| {r['label']} | {e['case']} | {st} | {_fmt(e.get('layout_err_mm'))} | {_fmt(e.get('cam_err_mm'))} | "
                  f"{_fmt(e.get('residual_px'), 2)} | {tg} | {zxy} | {_fmt(e.get('latency_s'), 1)} |")
        a("")

    # ---- section 8: recommendations
    rec = _recommend(rows, bl, registry)
    a("## 8. 建议")
    a("")
    a("### (a) 语义场景解析（回答“有什么 / 谁是目标 / 谁是目标区”）")
    a("")
    if rec.get("semantic"):
        r = rec["semantic"]["row"]
        a(f"- 首选：**{r['label']}（{MODE_LABEL.get(r['mode'], r['mode'])}）**。目标识别 {_pct(r.get('target_acc'))}、目标区识别 {_pct(r.get('goal_acc'))}、"
          f"对象召回 {_pct(r.get('object_recall'))}、schema 有效率 {_pct(r.get('schema_valid_after_retry'))}。")
        top = sorted([x for x in rows if x.get("target_acc") is not None],
                     key=lambda x: -(float(np.mean([x.get('target_acc') or 0, x.get('goal_acc') or 0, x.get('object_recall') or 0]))))[:4]
        a("- 语义维度靠前的组合：" + "；".join(
            f"{x['label']} [{MODE_LABEL.get(x['mode'], x['mode'])}] target {_pct(x.get('target_acc'))} / goal {_pct(x.get('goal_acc'))} / recall {_pct(x.get('object_recall'))}"
            for x in top) + "。")
    else:
        a("- 暂无可用的有效结果。")
    a("")
    a("### (b) 度量级场景建模 / JSON 生成（xy + camera_delta）")
    a("")
    if rec.get("metric"):
        r = rec["metric"]["row"]
        a(f"- 首选：**{r['label']}（{MODE_LABEL.get(r['mode'], r['mode'])}）**。布局误差 {_fmt(r.get('layout_err_mm'))} mm、相机误差 {_fmt(r.get('cam_err_mm'))} mm、"
          f"仿真残差 {_fmt(r.get('residual_px'), 2)} px（对照：规则脚本 ingest {_fmt(bl_init['layout_err_mm'] if bl_init else None)} mm / {_fmt(bl_init['residual_px'] if bl_init else None, 2)} px；"
          f"ingest+revise {_fmt(bl_rev['layout_err_mm'] if bl_rev else None)} mm / {_fmt(bl_rev['residual_px'] if bl_rev else None, 2)} px）。")
        ranked = sorted([x for x in rows if x.get("layout_err_mm") is not None], key=lambda x: x["layout_err_mm"])[:5]
        a("- 布局误差排名：" + "；".join(
            f"{i + 1}) {x['label']} [{MODE_LABEL.get(x['mode'], x['mode'])}] {x['layout_err_mm']:.1f} mm（残差 {_fmt(x.get('residual_px'), 2)} px）"
            for i, x in enumerate(ranked)) + "。")
        below_rule = [x for x in rows if x.get("layout_err_mm") is not None and bl_rev and x["layout_err_mm"] <= bl_rev["layout_err_mm"]]
        if below_rule:
            a("- 达到或优于规则脚本 `ingest+revise` 布局误差的模型：" + "、".join(f"{x['label']} [{MODE_LABEL.get(x['mode'], x['mode'])}]" for x in below_rule) + "。")
        else:
            a("- 注：本轮没有模型的布局误差优于规则脚本 `ingest+revise`；纯语言先验的坐标估计明显弱于基于像素约束的最小二乘拟合，度量级几何仍应由反投影/拟合脚本承担，模型负责语义与先验/结构约束。")
    else:
        a("- 暂无可用的有效结果。")
    a("")
    a("### (c) 纯本地部署（不依赖外部 API）")
    a("")
    local_any = rec.get("local_metric") or rec.get("local_semantic")
    if local_any:
        if rec.get("local_metric"):
            r = rec["local_metric"]["row"]
            a(f"- 本地模型中度量最优：**{r['label']}（{MODE_LABEL.get(r['mode'], r['mode'])}）**，布局 {_fmt(r.get('layout_err_mm'))} mm、相机 {_fmt(r.get('cam_err_mm'))} mm、残差 {_fmt(r.get('residual_px'), 2)} px、热延迟 {_fmt(r.get('latency_s'))} s。")
        if rec.get("local_semantic"):
            r = rec["local_semantic"]["row"]
            a(f"- 本地模型中语义最优：**{r['label']}（{MODE_LABEL.get(r['mode'], r['mode'])}）**，target/goal {_pct(r.get('target_acc'))}/{_pct(r.get('goal_acc'))}。")
        basalt_rows = [x for x in rows if x.get("provider") == "basalt" and x.get("mode") == "text"]
        cold_txt = "；".join(f"{x['label']} 冷加载 {_fmt(x.get('cold_load_s'), 0) if x.get('cold_load_s') is not None else '失败/未加载'} s" for x in basalt_rows)
        a(f"- 本地 149 basalt（llama-swap 按需加载，单模型串行）冷加载：{cold_txt or '—'}。qwen3-vl-4b 在 148 上常驻服务、无每次加载成本。")
        a("- 语义层若要低延迟且免加载，可用 148 常驻的 `qwen3-vl-4b`（但其度量建模误差 70–111 mm，不能用于几何建模）；度量建模在本地模型里优先 Muse-Glimmer-1.5（24.7 mm / 5.9 s 热延迟，冷加载 152 s）。")
    else:
        a("- 本轮本地模型（qwen3-vl-4b、149 basalt）没有产生有效结果，请检查第 6 节错误。")
    a("")
    a("### 综合建议")
    a("")
    a("1. **语义层**用上表语义最优的 VLM（或本地 qwen3-vl-4b）做物体/目标/目标区判断与结构化 JSON；")
    a("2. **几何层**保留规则脚本的反投影 + 最小二乘修订（相机/布局），模型输出可作为先验或沙盒候选；")
    a("3. 若必须让模型直接给出 metric 场景，选择上表布局误差最小、schema 最稳的模型，并保留 `validate_prediction` + 1 次带反馈重试 + 沙盒校验。")
    a("")

    # ---- section 9: method / limitations
    a("## 9. 方法说明与局限")
    a("")
    a("- 所有模型使用同一段 prompt；文本模式提供针孔相机方程、反投影公式、质心对应高度约定（与 `ingest._vis_height` / `verify._z_vis` 一致），不给真值坐标。")
    a("- Image+Text 模式仅对声明支持图像的模型运行：qwen3-vl-4b（base64 data URL）、deepseek-v4.1-flash（图像输入已实测可用）、gemini-helium（Antigravity CLI 读取本地图像文件，已用颜色问题验证可见图）、149 basalt（`--vision dynamic`，图像结果以实际返回为准）。")
    a("- 仿真残差使用模型自身输出的 objects（映射到 red_cube / blue_cube / yellow_cyl / green_plate 模板色）与 camera_delta 构建场景；缺失物体不会被补齐，故残差仅对模型实际给出的物体集计算（`residual_n` 记录参与的物体数，见 `model_bench.json`）。")
    a("- `schema` 校验字段：objects 非空列表、name 非空且不重复、kind∈{cube,cylinder,plate}、half∈[0.003,0.2]（真实视频上限 0.15）、xy 两个有限数且在界内、z_rest∈[0,0.2]、camera_delta 为 5 个有限数且 |分量|≤0.15（真实视频 0.20）、target/goal 为已列出的物体名。")
    a("- `deepseek-v4.1-flash` 为推理模型：在 4096 / 16384 token 预算下思考耗尽预算（`finish_reason=length`、`content` 为空，单次 25–104 s），4096 / 16384 / 32768 预算都可能被思考耗尽，故使用 65536 预算（实测 reasoning 约 2.3–5 万 tokens、单次约 100–400 s；seed0 用 32768 预算完成时仅需 170 s）；`reasoning_effort=low` 无效，`thinking={\"type\":\"disabled\"}` 可关闭思考（约 2.5 s，但几何精度较低）。`muse-spark-1.3-contributor` 已被 API 标记为废弃（建议改用 `muse-ember-1.1`）；后者实测在 4096 / 16384 / 32768 `max_output_tokens` 下全部返回 `status=incomplete`（`incomplete_details.reason=max_output_tokens`，输出 token 全被 reasoning 占用、无文本），因此也无法计入结果。")
    a("- 仅 3 个合成 seed + 1 个真实场景，统计量有限；延迟受网络/服务负载影响，仅代表本次测量。结果缓存在 `model_bench_cache.json`，重跑 `--score-only` 不会重新调用 API。")
    a("")

    path = os.path.join(out_dir, "MODEL_BENCH_REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log(f"      report -> {path}")
    return path


# --------------------------------------------------------------------------- main
def _ensure_mujoco_env():
    ok = all(importlib.util.find_spec(m) is not None for m in ("mujoco", "scipy", "matplotlib"))
    if ok:
        return
    if os.path.exists(PY_MUJOCO) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(PY_MUJOCO)):
        print(f"[model_bench] {sys.executable} lacks mujoco/scipy/matplotlib; re-executing with {PY_MUJOCO}", flush=True)
        r = subprocess.run([PY_MUJOCO, "-m", "r2s2r.model_bench"] + sys.argv[1:])
        raise SystemExit(r.returncode)
    raise SystemExit("model_bench needs mujoco + scipy + matplotlib; run with: \"%s\" -m r2s2r.model_bench --out <dir>" % PY_MUJOCO)


def main(argv=None):
    _ensure_mujoco_env()
    ap = argparse.ArgumentParser(description="Benchmark LLM/VLM models as the R2S2R scene-modeling front end.")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: 复现结果/Real2Sim2Real_framework/model_bench)")
    ap.add_argument("--models", default="all", help="comma-separated model ids, or 'all'")
    ap.add_argument("--modes", default="text,image", help="comma-separated modes: text,image")
    ap.add_argument("--force", action="store_true", help="ignore cached API results and re-call")
    ap.add_argument("--score-only", action="store_true", help="do not call any API; score the cache and rewrite outputs")
    ap.add_argument("--poll", type=int, default=20, help="poll interval (s) for the remote basalt runner")
    args = ap.parse_args(argv)

    def log(*x):
        print(*x, flush=True)

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    registry = model_registry()
    if args.models.strip() == "all":
        selected = list(registry)
    else:
        want = [s.strip() for s in args.models.split(",") if s.strip()]
        selected = [m for m in registry if m["id"] in want]
        unknown = [w for w in want if w not in {m["id"] for m in registry}]
        if unknown:
            log(f"[warn] unknown model ids ignored: {unknown}")
    modes_sel = [s.strip() for s in args.modes.split(",") if s.strip() in ("text", "image")]
    if not modes_sel:
        modes_sel = ["text", "image"]

    log("[1/5] preparing cases ...")
    cases = prepare_cases(out_dir)
    for c in cases:
        log(f"      {c['case_id']}: type={c['type']} objects={[f['name'] for f in c['features']]}")

    log("[2/5] rule-script baselines ...")
    bl_per_case = []
    for case in cases:
        if case["type"] != "synthetic":
            continue
        b = compute_baselines(case, out_dir, force=args.force)
        bl_per_case.append(b)
        log(f"      {case['case_id']}: ingest res={b['rule_initial']['residual_px']:.2f}px layout={b['rule_initial']['layout_err_mm']:.1f}mm "
            f"cam={b['rule_initial']['cam_err_mm']:.1f}mm | revise res={b['rule_revise']['residual_px']:.2f}px "
            f"layout={b['rule_revise']['layout_err_mm']:.1f}mm cam={b['rule_revise']['cam_err_mm']:.1f}mm")
    bl_agg = aggregate_baselines(bl_per_case)

    cache = Cache(os.path.join(out_dir, "model_bench_cache.json"))

    log("[3/5] model calls ...")
    if args.score_only:
        log("      --score-only: skipping all calls")
    else:
        for model in selected:
            if model["provider"] == "unavailable":
                log(f"      {model['id']}: unavailable ({model.get('error', '')[:80]})")
                continue
            modes = [m for m in model["modes"] if m in modes_sel]
            if not modes:
                continue
            log(f"      {model['id']} [{'+'.join(modes)}]")
            if model["provider"] == "basalt":
                _run_basalt_model(model, cases, out_dir, cache, args.force, log, modes, poll_s=args.poll)
            else:
                _run_chat_model(model, cases, out_dir, cache, args.force, log, modes)

    log("[4/5] scoring ...")
    rows = aggregate_rows(selected, cases, cache, modes_sel)
    for r in rows:
        log(f"      {r['model']:24s} {r['mode']:5s} status={r['status']:8s} schema={r['schema_valid_first_try']}-{r['schema_valid_after_retry']} "
            f"recall={_fmt(r['object_recall'], 2)} layout={_fmt(r['layout_err_mm'])}mm cam={_fmt(r['cam_err_mm'])}mm "
            f"res={_fmt(r['residual_px'], 2)}px lat={_fmt(r['latency_s'])}s")

    log("[5/5] writing model_bench.json / report / plots ...")
    meta = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.executable,
            "modes": modes_sel,
            "metric_definitions": {
                "schema_valid_first_try": "first response parses and passes schema+range validation",
                "schema_valid_after_retry": "after at most 1 retry with error feedback",
                "object_recall": "fraction of true object names present in the prediction",
                "layout_err_mm": "mean Euclidean xy error vs hidden ground truth (matched by name), mm",
                "cam_err_mm": "|nominal cam pos + camera_delta[:3] - true cam pos|, mm",
                "residual_px": "verify.residual_px(model SceneSpec render vs observed blobs), centroid + 0.5*size",
                "latency_s": "mean wall time of the first call per scene, excluding one-time model weight loading",
            }}
    doc = {
        "meta": meta,
        "cases": [{k: v for k, v in c.items() if k in ("case_id", "type", "seed", "image", "nominal_cam", "features", "task", "bounds")} for c in cases],
        "baselines": bl_agg,
        "rows": rows,
        "unavailable": [{"id": m["id"], "label": m["label"], "notes": m.get("notes", ""), "error": m.get("error", "")}
                        for m in registry if m["provider"] == "unavailable"],
    }
    _write_json(os.path.join(out_dir, "model_bench.json"), doc)
    try:
        make_plots(out_dir, rows, bl_agg, log)
    except Exception as e:  # noqa: BLE001
        log(f"      [warn] plot failed: {e}")
    write_report(out_dir, rows, bl_agg, cases, registry, cache, meta, log)
    log("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
