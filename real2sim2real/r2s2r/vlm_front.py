"""VLM-based agentic front-end: frames -> SceneSpec, with pure-VLM and hybrid modes.

Usage:
  python -m r2s2r.vlm_front --frames <dir> --out <json> \
      [--endpoint http://127.0.0.1:8000/v1 --model qwen3-vl-4b-instruct] \
      [--mode pure|hybrid|both] [--camera <json>] [--truth <json>] [--summary <md>]
  python -m r2s2r.vlm_front --frames <dir> --out <dir_or_json> --self-test

Modes
  pure   : the VLM emits the full scene JSON (objects + xy/geometry + task).
           Validated against the schema; re-asked up to --max-repairs times on
           failure; falls back to agentic.agentic_scene_from_frames (rule path).
  hybrid : the VLM only decides semantics (which objects exist, color/kind,
           role target/goal, rough relative layout). Geometry (xy, half, z_rest)
           comes from perception.detect_color_blobs + CameraSpec.backproject.

Every run returns a diagnostics dict (raw responses per attempt, parse/validate
status, repair attempts, object counts, per-object position delta vs the
color-blob baseline, and — if a ground-truth scene is available — error vs truth).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from . import agentic
from .ingest import ingest_reference
from .perception import detect_color_blobs
from .scene_spec import COLOR_RGB255, CameraSpec, ObjSpec, SceneSpec, TaskSpec

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
KINDS = ("cube", "cylinder", "plate")
COLORS = tuple(COLOR_RGB255.keys())
_KIND_ALIASES = {
    "box": "cube", "block": "cube", "cuboid": "cube", "cube": "cube",
    "cyl": "cylinder", "cylinder": "cylinder", "can": "cylinder",
    "disc": "plate", "disk": "plate", "plate": "plate", "plate/disk": "plate",
}
_KIND_DEFAULTS = {
    "cube": dict(half=0.02, z_rest=0.02, h=0.0),
    "cylinder": dict(half=0.022, z_rest=0.022, h=0.022),
    "plate": dict(half=0.055, z_rest=0.004, h=0.004),
}
_KIND_SUFFIX = {"cube": "cube", "cylinder": "cyl", "plate": "plate"}
_REL_WORDS = ("left", "right", "above", "below")


# --------------------------------------------------------------------------- #
# VLM client (OpenAI-compatible chat/completions)
# --------------------------------------------------------------------------- #
class VLMError(RuntimeError):
    pass


def _image_to_data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".") or "png"
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _opener_for(url: str) -> urllib.request.OpenerDirector:
    """Bypass the system HTTP proxy for private/local endpoints (10.x, 127.x, localhost)."""
    host = urllib.request.urlparse(url).hostname or ""
    private = (
        host in ("localhost", "127.0.0.1", "::1")
        or host.startswith("10.")
        or host.startswith("192.168.")
        or host.startswith("172.16.") or host.startswith("172.17.")
        or host.startswith("172.18.") or host.startswith("172.19.")
        or host.startswith("172.2") or host.startswith("172.30.") or host.startswith("172.31.")
    )
    if private:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


class VLMClient:
    """Minimal OpenAI-compatible chat/completions client with image content."""

    def __init__(self, endpoint="http://127.0.0.1:8000/v1", model="qwen3-vl-4b-instruct",
                 api_key="EMPTY", timeout=90.0, retries=2, temperature=0.0,
                 max_tokens=768, backoff=1.5):
        endpoint = endpoint.rstrip("/")
        if not endpoint.endswith("/v1"):
            endpoint = endpoint + "/v1"
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.backoff = float(backoff)

    def chat(self, messages: list[dict]) -> str:
        """POST /chat/completions; returns the assistant text. Retries on transport/5xx."""
        url = self.endpoint + "/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        opener = _opener_for(url)
        last = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with opener.open(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = msg.get("content")
                if isinstance(content, list):  # some servers return content parts
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                if content is None:
                    raise VLMError(f"empty content in response: {str(data)[:300]}")
                return str(content)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                last = VLMError(f"HTTP {e.code}: {detail}")
                if e.code < 500 and e.code != 429:
                    raise last
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError,
                    json.JSONDecodeError, KeyError, IndexError, VLMError) as e:
                last = e
            if attempt < self.retries:
                time.sleep(self.backoff * (attempt + 1))
        raise VLMError(f"request failed after {self.retries + 1} attempt(s): {last!r}")

    def complete(self, prompt: str, images: list[str] | None = None) -> str:
        """Callable interface used by run_pure / run_hybrid: (prompt, image paths) -> text."""
        content = [{"type": "text", "text": prompt}]
        for p in images or []:
            content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(p)}})
        return self.chat([{"role": "user", "content": content}])


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #
def _cam_text(cam: CameraSpec) -> str:
    return (f"camera pos={cam.pos}, lookat={cam.lookat}, fovy={cam.fovy} deg, "
            f"image {cam.width}x{cam.height} px")


def pure_prompt(cam: CameraSpec, n_images: int) -> str:
    return (
        "You are the perception front-end of a tabletop robot.\n"
        f"You see {n_images} frames of the same tabletop scene from a fixed camera.\n"
        f"{_cam_text(cam)}\n"
        "The table plane is z=0; world x is right, y is away from the camera (up in the image), z is up.\n"
        "Return ONLY one JSON object (no prose, no markdown) with this exact schema:\n"
        '{"objects":[{"name":"red_cube","kind":"cube","color":"red","half":0.02,'
        '"xy":[0.07,0.05],"z_rest":0.02,"movable":true}],'
        '"task":{"target":"red_cube","goal_region":"green_plate"}}\n'
        "Rules:\n"
        "- include every visible colored object exactly once\n"
        "- kind is one of: cube, cylinder, plate\n"
        "- color is one of: red, blue, green, yellow, cyan\n"
        "- half = half side length (cube) or radius (cylinder, plate) in meters; "
        "typical: cube 0.02, cylinder 0.022, plate 0.055\n"
        "- z_rest = resting height of the object centre: cube 0.02, cylinder 0.022, plate 0.004\n"
        "- xy = object centre on the table in meters (x in [-0.3,0.3], y in [-0.3,0.3]); "
        "estimate it from the pixel position using the camera above\n"
        "- movable is false for a flat plate/dish, true for cubes and cylinders\n"
        "- name is \"<color>_<cube|cyl|plate>\" (e.g. red_cube, yellow_cyl, green_plate)\n"
        "- task.target = object to pick up, task.goal_region = flat target area to place it on\n"
    )


def hybrid_prompt(cam: CameraSpec, n_images: int) -> str:
    return (
        "You are the semantic front-end of a tabletop robot.\n"
        f"You see {n_images} frames of the same tabletop scene from a fixed camera.\n"
        f"{_cam_text(cam)}\n"
        "Return ONLY one JSON object (no prose, no markdown) with this schema:\n"
        '{"objects":[{"name":"red_cube","kind":"cube","color":"red","movable":true,"role":"target"}],'
        '"task":{"target":"red_cube","goal_region":"green_plate"},'
        '"relations":[{"a":"red_cube","b":"green_plate","rel":"left"}]}\n'
        "Rules:\n"
        "- one entry per visible colored object; kind in cube|cylinder|plate; "
        "color in red|blue|green|yellow|cyan\n"
        "- movable is false for the flat plate, true for cubes and cylinders\n"
        "- role: \"target\" = object to pick up, \"goal_region\" = flat destination area, else \"other\"\n"
        "- relations: pairwise 2D image-space layout, rel in left|right|above|below "
        "(a is <rel> of b; above = higher in the image / farther from the camera); give 2-4 relations\n"
        "- do NOT output numbers for position or size; geometry is measured separately\n"
    )


# --------------------------------------------------------------------------- #
# JSON extraction / validation
# --------------------------------------------------------------------------- #
def extract_json(text: str) -> dict:
    """Pull the first valid JSON object out of a (possibly fenced / noisy) reply."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty response")
    txt = text.strip()
    if txt.startswith("```"):
        body = txt.strip("`")
        if "\n" in body:
            body = body.split("\n", 1)[1]
        if body.rstrip().endswith("```"):
            body = body.rstrip()[:-3]
        txt = body.strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    best = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, end = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "objects" in obj:
                return obj
            if best is None:
                best = obj
    if best is not None:
        return best
    raise ValueError("no JSON object found in response")


def _normalize_kind(v) -> str | None:
    if not isinstance(v, str):
        return None
    return _KIND_ALIASES.get(v.strip().lower())


def _normalize_color(v) -> str | None:
    if not isinstance(v, str):
        return None
    c = v.strip().lower().replace(" ", "")
    return c if c in COLORS else None


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v))


def validate_scene_payload(data: dict) -> list[str]:
    """Schema validation for pure-VLM scene JSON. Returns a list of errors (empty = valid)."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["top-level JSON must be an object"]
    objs = data.get("objects")
    if not isinstance(objs, list) or not objs:
        return ["'objects' must be a non-empty list"]
    names = []
    for i, o in enumerate(objs):
        tag = f"objects[{i}]"
        if not isinstance(o, dict):
            errs.append(f"{tag} must be an object")
            continue
        name = o.get("name")
        if not isinstance(name, str) or not name.strip():
            errs.append(f"{tag}.name must be a non-empty string")
        else:
            tag = f"objects[{i}]({name})"
            names.append(name.strip())
        if _normalize_kind(o.get("kind")) is None:
            errs.append(f"{tag}.kind must be one of {list(KINDS)}, got {o.get('kind')!r}")
        if _normalize_color(o.get("color")) is None:
            errs.append(f"{tag}.color must be one of {list(COLORS)}, got {o.get('color')!r}")
        half = o.get("half")
        if not _is_num(half) or not (0.0 < float(half) <= 0.25):
            errs.append(f"{tag}.half must be a number in (0, 0.25], got {half!r}")
        zr = o.get("z_rest")
        if not _is_num(zr) or not (0.0 <= float(zr) <= 0.25):
            errs.append(f"{tag}.z_rest must be a number in [0, 0.25], got {zr!r}")
        xy = o.get("xy")
        if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(_is_num(v) for v in xy)):
            errs.append(f"{tag}.xy must be a list of 2 numbers, got {xy!r}")
        elif not (-0.6 <= float(xy[0]) <= 0.6 and -0.6 <= float(xy[1]) <= 0.6):
            errs.append(f"{tag}.xy out of table range [-0.6, 0.6]: {xy!r}")
        if not isinstance(o.get("movable"), bool):
            errs.append(f"{tag}.movable must be a boolean, got {o.get('movable')!r}")
    if len(names) != len(set(names)):
        errs.append(f"object names must be unique, got {names}")
    task = data.get("task")
    if not isinstance(task, dict):
        errs.append("'task' must be an object with target and goal_region")
    else:
        name_set = set(names)
        for key in ("target", "goal_region"):
            v = task.get(key)
            if not isinstance(v, str) or not v.strip():
                errs.append(f"task.{key} must be a non-empty string")
            elif name_set and v.strip() not in name_set:
                errs.append(f"task.{key}={v!r} is not one of the object names {sorted(name_set)}")
        if isinstance(task.get("target"), str) and task.get("target") == task.get("goal_region"):
            errs.append("task.target and task.goal_region must be different objects")
    return errs


def validate_hybrid_payload(data: dict) -> list[str]:
    """Schema validation for hybrid semantic JSON. Returns a list of errors."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["top-level JSON must be an object"]
    objs = data.get("objects")
    if not isinstance(objs, list) or not objs:
        return ["'objects' must be a non-empty list"]
    names, colors = [], set()
    for i, o in enumerate(objs):
        tag = f"objects[{i}]"
        if not isinstance(o, dict):
            errs.append(f"{tag} must be an object")
            continue
        name = o.get("name")
        if not isinstance(name, str) or not name.strip():
            errs.append(f"{tag}.name must be a non-empty string")
        else:
            tag = f"objects[{i}]({name})"
            names.append(name.strip())
        color = _normalize_color(o.get("color"))
        if color is None:
            errs.append(f"{tag}.color must be one of {list(COLORS)}, got {o.get('color')!r}")
        else:
            colors.add(color)
        if _normalize_kind(o.get("kind")) is None:
            errs.append(f"{tag}.kind must be one of {list(KINDS)}, got {o.get('kind')!r}")
    if len(names) != len(set(names)):
        errs.append(f"object names must be unique, got {names}")
    name_set = set(names)
    task = data.get("task")
    if not isinstance(task, dict):
        errs.append("'task' must be an object with target and goal_region")
    else:
        for key in ("target", "goal_region"):
            v = task.get(key)
            if not isinstance(v, str) or not v.strip():
                errs.append(f"task.{key} must be a non-empty string")
            elif name_set and v.strip() not in name_set and _normalize_color(v) not in colors:
                errs.append(f"task.{key}={v!r} must name an object (one of {sorted(name_set)})")
    return errs


def spec_from_payload(data: dict, camera: CameraSpec) -> SceneSpec:
    """Build a SceneSpec from a validated pure-VLM payload."""
    objs = []
    for o in data["objects"]:
        kind = _normalize_kind(o["kind"])
        dflt = _KIND_DEFAULTS[kind]
        objs.append(ObjSpec(
            name=o["name"].strip(),
            kind=kind,
            half=float(o["half"]),
            color=_normalize_color(o["color"]),
            xy=[float(o["xy"][0]), float(o["xy"][1])],
            z_rest=float(o["z_rest"]),
            movable=bool(o["movable"]),
            h=float(o.get("h", dflt["h"])),
        ))
    t = data["task"]
    task = TaskSpec(kind=str(t.get("kind", "pick_place")), target=t["target"].strip(),
                    goal_region=t["goal_region"].strip())
    return SceneSpec(objs, camera, task)


# --------------------------------------------------------------------------- #
# geometry helpers (shared with ingest)
# --------------------------------------------------------------------------- #
def _vis_height(kind: str, z_rest: float, half: float, h: float) -> float:
    if kind == "cube":
        return z_rest + 0.5 * half
    if kind == "cylinder":
        return z_rest + 0.3 * h
    return z_rest


def baseline_from_frames(frames_dir: str, cam: CameraSpec, frame_name: str = "frame_000.png"):
    """Color-blob baseline: (SceneSpec, observation) from ingest_reference."""
    return ingest_reference(frames_dir, cam, frame_name=frame_name)


def _match_by_color(spec: SceneSpec) -> dict:
    out = {}
    for o in spec.objects:
        out.setdefault(o.color, o)
    return out


def _centroid_px(cam: CameraSpec, o: ObjSpec) -> np.ndarray:
    zh = _vis_height(o.kind, o.z_rest, o.half, o.h)
    uv = cam.project([[o.xy[0], o.xy[1], zh]])
    return uv[0]


def compare_specs(pred: SceneSpec, base: SceneSpec, cam: CameraSpec, blobs: dict,
                  truth: SceneSpec | None = None) -> dict:
    """Per-object position deltas vs the color-blob baseline (+ optional truth)."""
    pm, bm = _match_by_color(pred), _match_by_color(base)
    delta_mm, centroid_px = {}, {}
    for color, bo in bm.items():
        uv_obs = (blobs[color]["u"], blobs[color]["v"]) if color in blobs else None
        if color not in pm:
            delta_mm[color] = None
            centroid_px[color] = None
            continue
        po = pm[color]
        delta_mm[color] = float(np.hypot(po.xy[0] - bo.xy[0], po.xy[1] - bo.xy[1]) * 1000.0)
        if uv_obs is not None:
            uv_pred = _centroid_px(cam, po)
            centroid_px[color] = float(np.hypot(uv_pred[0] - uv_obs[0], uv_pred[1] - uv_obs[1]))
        else:
            centroid_px[color] = None

    def _agg(d):
        vals = [v for v in d.values() if v is not None]
        return (float(np.mean(vals)) if vals else None,
                float(np.max(vals)) if vals else None)

    dm_mean, dm_max = _agg(delta_mm)
    cp_mean, cp_max = _agg(centroid_px)
    pred_colors, base_colors = set(pm), set(bm)
    pred_by_name = {o.name: o for o in pred.objects}
    base_by_name = {o.name: o for o in base.objects}
    pt, pg = pred_by_name.get(pred.task.target), pred_by_name.get(pred.task.goal_region)
    bt, bg = base_by_name.get(base.task.target), base_by_name.get(base.task.goal_region)
    target_ok = bool(pt is not None and bt is not None and pt.color == bt.color)
    goal_ok = bool(pg is not None and bg is not None and pg.color == bg.color)
    res = {
        "position_delta_mm": delta_mm,
        "position_delta_mm_mean": dm_mean,
        "position_delta_mm_max": dm_max,
        "centroid_delta_px": centroid_px,
        "centroid_delta_px_mean": cp_mean,
        "centroid_delta_px_max": cp_max,
        "object_recall": (len(pred_colors & base_colors) / len(base_colors)) if base_colors else None,
        "object_precision": (len(pred_colors & base_colors) / len(pred_colors)) if pred_colors else None,
        "missing_colors": sorted(base_colors - pred_colors),
        "extra_colors": sorted(pred_colors - base_colors),
        "task_target_ok": target_ok if (bt is not None and pt is not None) else None,
        "task_goal_ok": goal_ok if (bg is not None and pg is not None) else None,
    }
    res["task_agreement"] = bool(target_ok and goal_ok)

    if truth is not None:
        tm, tr = _match_by_color(truth), {}
        td = {}
        for color, to in tm.items():
            if color in pm:
                td[color] = float(np.hypot(pm[color].xy[0] - to.xy[0], pm[color].xy[1] - to.xy[1]) * 1000.0)
        if td:
            tr = {"layout_error_mm": td,
                  "layout_error_mm_mean": float(np.mean(list(td.values()))),
                  "layout_error_mm_max": float(np.max(list(td.values()))),
                  "colors_matched": sorted(td)}
            truth_by_name = {o.name: o for o in truth.objects}
            tt, tg = truth_by_name.get(truth.task.target), truth_by_name.get(truth.task.goal_region)
            if tt is not None and tg is not None and pt is not None and pg is not None:
                tr["task_ok"] = bool(pt.color == tt.color and pg.color == tg.color)
        res["vs_truth"] = tr
    return res


# --------------------------------------------------------------------------- #
# core runners
# --------------------------------------------------------------------------- #
def _call_llm(llm, prompt, images):
    t0 = time.perf_counter()
    out = llm(prompt, images)
    return out, time.perf_counter() - t0


def _repair_prompt(errors: list[str], mode: str, schema_hint: str) -> str:
    err_txt = "\n".join(f"- {e}" for e in errors[:12])
    return (
        "Your previous output was invalid:\n" + err_txt + "\n"
        f"Fix these problems and output ONLY the corrected JSON object ({schema_hint}), "
        "no prose, no markdown."
    )


_PURE_SCHEMA_HINT = ('{"objects":[{"name":"red_cube","kind":"cube","color":"red","half":0.02,'
                     '"xy":[0.07,0.05],"z_rest":0.02,"movable":true}],'
                     '"task":{"target":"red_cube","goal_region":"green_plate"}}')
_HYBRID_SCHEMA_HINT = ('{"objects":[{"name":"red_cube","kind":"cube","color":"red","movable":true,'
                       '"role":"target"}],"task":{"target":"red_cube","goal_region":"green_plate"},'
                       '"relations":[{"a":"red_cube","b":"green_plate","rel":"left"}]}')


def _history_prompt(messages: list[dict]) -> str:
    """Plain-text transcript of the conversation so far (used for the llm(prompt, images) interface)."""
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        parts.append(f"[{m.get('role')}]\n{c}")
    return "\n\n".join(parts)


def run_pure(frames_dir: str, cam: CameraSpec, llm, images: list[str] | None = None,
             max_repairs: int = 3) -> tuple[SceneSpec, dict]:
    """Pure-VLM mode: VLM writes the whole scene JSON; schema-validated with repair + fallback."""
    keyframes = agentic.detect_keyframes(frames_dir, max_frames=2)
    images = list(images) if images is not None else keyframes
    prompt = pure_prompt(cam, len(images))
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}] +
                 [{"type": "image_url", "image_url": {"url": _image_to_data_url(p)}}
                  for p in images]}]
    diag = {
        "mode": "pure",
        "images": [os.path.basename(p) for p in images],
        "raw_responses": [],
        "attempts": [],
        "parse_ok": False,
        "schema_valid": False,
        "repair_attempts": 0,
        "validator_errors": [],
        "fallback": False,
        "fallback_reason": None,
    }
    t_all = time.perf_counter()
    data = None
    for attempt in range(max_repairs + 1):
        try:
            t0 = time.perf_counter()
            raw = llm(_history_prompt(messages), images if attempt == 0 else [])
            llm_dt = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001 — transport error counts as a failed attempt
            diag["raw_responses"].append("")
            diag["attempts"].append({"attempt": attempt, "raw": "", "parse_ok": False,
                                     "valid": False, "errors": [f"llm error: {e!r}"],
                                     "latency_s": None})
            diag["validator_errors"] = [f"llm error: {e!r}"]
            if attempt < max_repairs:
                diag["repair_attempts"] += 1
                messages.append({"role": "user", "content": _repair_prompt(
                    [f"LLM call failed: {e!r}"], "pure", _PURE_SCHEMA_HINT)})
                continue
            break

        diag["raw_responses"].append(raw)
        entry = {"attempt": attempt, "raw": raw, "parse_ok": False, "valid": False,
                 "errors": [], "latency_s": round(llm_dt, 3)}
        try:
            data = extract_json(raw)
            entry["parse_ok"] = True
        except Exception as e:  # noqa: BLE001
            entry["errors"] = [f"parse error: {e}"]
            data = None
        if data is not None:
            errs = validate_scene_payload(data)
            entry["errors"] = errs
            if not errs:
                entry["valid"] = True
                diag["attempts"].append(entry)
                diag["parse_ok"] = True
                diag["schema_valid"] = True
                diag["validator_errors"] = []
                break
        diag["attempts"].append(entry)
        diag["parse_ok"] = diag["parse_ok"] or entry["parse_ok"]
        diag["validator_errors"] = entry["errors"]
        if attempt < max_repairs:
            diag["repair_attempts"] += 1
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": _repair_prompt(
                entry["errors"], "pure", _PURE_SCHEMA_HINT)})

    diag["llm_wall_s"] = round(time.perf_counter() - t_all, 3)

    if diag["schema_valid"] and data is not None:
        spec = spec_from_payload(data, cam)
        spec.meta = {"source": "vlm_pure"}
        diag["task"] = {"kind": spec.task.kind, "target": spec.task.target,
                        "goal_region": spec.task.goal_region}
        diag["vlm_object_count"] = len(data["objects"])
        diag["object_count"] = len(spec.objects)
    else:
        diag["fallback"] = True
        diag["fallback_reason"] = "no schema-valid JSON after %d repair attempt(s)" % diag["repair_attempts"]
        spec, _obs, _desc = agentic.agentic_scene_from_frames(frames_dir, cam)
        diag["task"] = {"kind": spec.task.kind, "target": spec.task.target,
                        "goal_region": spec.task.goal_region}
        diag["vlm_object_count"] = 0
        diag["object_count"] = len(spec.objects)
    spec.meta["mode"] = "pure"
    diag["spec_source"] = "vlm" if not diag["fallback"] else "rule_fallback"
    return spec, diag


def _resolve_task_name(value: str, name_set: set[str], color_to_name: dict) -> str | None:
    if value in name_set:
        return value
    c = _normalize_color(value)
    if c is not None and c in color_to_name:
        return color_to_name[c]
    # tolerate case / whitespace
    low = {n.lower(): n for n in name_set}
    if value.strip().lower() in low:
        return low[value.strip().lower()]
    return None


def run_hybrid(frames_dir: str, cam: CameraSpec, llm, images: list[str] | None = None,
               max_repairs: int = 3, frame_name: str = "frame_000.png") -> tuple[SceneSpec, dict]:
    """Hybrid mode: VLM semantics + color-blob geometry backprojected with the camera."""
    keyframes = agentic.detect_keyframes(frames_dir, max_frames=2)
    images = list(images) if images is not None else keyframes
    profile = frame_name
    img = np.array(Image.open(os.path.join(frames_dir, profile)).convert("RGB"))
    blobs = detect_color_blobs(img)

    prompt = hybrid_prompt(cam, len(images))
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}] +
                 [{"type": "image_url", "image_url": {"url": _image_to_data_url(p)}}
                  for p in images]}]
    diag = {
        "mode": "hybrid",
        "images": [os.path.basename(p) for p in images],
        "raw_responses": [],
        "attempts": [],
        "parse_ok": False,
        "schema_valid": False,
        "repair_attempts": 0,
        "validator_errors": [],
        "fallback": False,
        "fallback_reason": None,
    }
    t_all = time.perf_counter()
    data = None
    for attempt in range(max_repairs + 1):
        try:
            t0 = time.perf_counter()
            raw = llm(_history_prompt(messages), images if attempt == 0 else [])
            llm_dt = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            diag["raw_responses"].append("")
            diag["attempts"].append({"attempt": attempt, "raw": "", "parse_ok": False,
                                     "valid": False, "errors": [f"llm error: {e!r}"],
                                     "latency_s": None})
            diag["validator_errors"] = [f"llm error: {e!r}"]
            if attempt < max_repairs:
                diag["repair_attempts"] += 1
                messages.append({"role": "user", "content": _repair_prompt(
                    [f"LLM call failed: {e!r}"], "hybrid", _HYBRID_SCHEMA_HINT)})
                continue
            break

        diag["raw_responses"].append(raw)
        entry = {"attempt": attempt, "raw": raw, "parse_ok": False, "valid": False,
                 "errors": [], "latency_s": round(llm_dt, 3)}
        try:
            data = extract_json(raw)
            entry["parse_ok"] = True
        except Exception as e:  # noqa: BLE001
            entry["errors"] = [f"parse error: {e}"]
            data = None
        if data is not None:
            errs = validate_hybrid_payload(data)
            entry["errors"] = errs
            if not errs:
                entry["valid"] = True
                diag["attempts"].append(entry)
                diag["parse_ok"] = True
                diag["schema_valid"] = True
                diag["validator_errors"] = []
                break
        diag["attempts"].append(entry)
        diag["parse_ok"] = diag["parse_ok"] or entry["parse_ok"]
        diag["validator_errors"] = entry["errors"]
        if attempt < max_repairs:
            diag["repair_attempts"] += 1
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": _repair_prompt(
                entry["errors"], "hybrid", _HYBRID_SCHEMA_HINT)})

    diag["llm_wall_s"] = round(time.perf_counter() - t_all, 3)

    if not (diag["schema_valid"] and data is not None):
        diag["fallback"] = True
        diag["fallback_reason"] = "no schema-valid JSON after %d repair attempt(s)" % diag["repair_attempts"]
        spec, _obs, _desc = agentic.agentic_scene_from_frames(frames_dir, cam)
        spec.meta = {"mode": "hybrid", "source": "rule_fallback"}
        diag["task"] = {"kind": spec.task.kind, "target": spec.task.target,
                        "goal_region": spec.task.goal_region}
        diag["vlm_object_count"] = 0
        diag["object_count"] = len(spec.objects)
        diag["spec_source"] = "rule_fallback"
        return spec, diag

    # ---- semantics from the VLM, geometry from perception ----
    vlm_objs = data["objects"]
    used_colors = set()
    objs: list[ObjSpec] = []
    missing_blobs, geom_sources = [], {}
    for o in vlm_objs:
        color = _normalize_color(o["color"])
        kind = _normalize_kind(o["kind"])
        name = o["name"].strip()
        if color in blobs and color not in used_colors:
            b = blobs[color]
            dflt = _KIND_DEFAULTS[kind]
            half = float(dflt["half"])
            z_rest = float(dflt["z_rest"])
            h = float(dflt["h"])
            z_vis = _vis_height(kind, z_rest, half, h)
            xy = cam.backproject((b["u"], b["v"]), z_vis)
            movable = o.get("movable")
            if not isinstance(movable, bool):
                movable = kind != "plate"
            objs.append(ObjSpec(name=name, kind=kind, half=half, color=color,
                                xy=[float(xy[0]), float(xy[1])], z_rest=z_rest,
                                movable=movable, h=h))
            used_colors.add(color)
            geom_sources[name] = "blob_backproject"
        else:
            missing_blobs.append({"name": name, "color": color,
                                  "reason": "no blob of this color" if color not in blobs else "color already used"})

    # blobs the VLM did not claim -> keep the scene complete, flagged in diagnostics
    for color, b in blobs.items():
        if color in used_colors:
            continue
        kind = "plate" if color == "green" else ("cylinder" if color == "yellow" else "cube")
        dflt = _KIND_DEFAULTS[kind]
        z_vis = _vis_height(kind, dflt["z_rest"], dflt["half"], dflt["h"])
        xy = cam.backproject((b["u"], b["v"]), z_vis)
        name = f"{color}_{_KIND_SUFFIX[kind]}"
        objs.append(ObjSpec(name=name, kind=kind, half=dflt["half"], color=color,
                            xy=[float(xy[0]), float(xy[1])], z_rest=dflt["z_rest"],
                            movable=kind != "plate", h=dflt["h"]))
        geom_sources[name] = "blob_backproject_unclaimed"
        diag.setdefault("unclaimed_blobs", []).append(color)

    name_set = {o.name for o in objs}
    color_to_name = {o.color: o.name for o in objs}
    task = data.get("task", {})
    tgt = _resolve_task_name(str(task.get("target", "")), name_set, color_to_name)
    goal = _resolve_task_name(str(task.get("goal_region", "")), name_set, color_to_name)
    if tgt is None or goal is None:
        # semantic failure: fall back to the color-blob rule task (red_cube -> green_plate)
        base_spec, _ = baseline_from_frames(frames_dir, cam, frame_name)
        tgt = tgt or base_spec.task.target
        goal = goal or base_spec.task.goal_region
        diag["task_fallback"] = True
    role_checks = {
        "target": tgt, "goal_region": goal,
        "role_match": (tgt == goal) is False,
    }

    # rough relative layout claimed by the VLM vs the detected blob centroids
    rel_ok, rel_total, rel_detail = 0, 0, []
    for r in data.get("relations", []) or []:
        if not isinstance(r, dict):
            continue
        a = _resolve_task_name(str(r.get("a", "")), name_set, color_to_name)
        b = _resolve_task_name(str(r.get("b", "")), name_set, color_to_name)
        rel = str(r.get("rel", "")).strip().lower()
        if a is None or b is None or rel not in _REL_WORDS:
            continue
        ca = next(o.color for o in objs if o.name == a)
        cb = next(o.color for o in objs if o.name == b)
        if ca not in blobs or cb not in blobs:
            continue
        du = blobs[ca]["u"] - blobs[cb]["u"]
        dv = blobs[ca]["v"] - blobs[cb]["v"]
        axis = du if rel in ("left", "right") else dv
        ok = (axis < 0) if rel in ("left", "above") else (axis > 0)
        rel_total += 1
        rel_ok += int(ok)
        rel_detail.append({"a": a, "b": b, "rel": rel, "du_px": round(float(du), 1),
                           "dv_px": round(float(dv), 1), "ok": bool(ok)})

    spec = SceneSpec(objs, cam, TaskSpec(kind=str(task.get("kind", "pick_place")),
                                         target=tgt, goal_region=goal),
                     meta={"mode": "hybrid", "source": "vlm_semantics+perception_geometry"})
    diag.update({
        "task": {"kind": spec.task.kind, "target": tgt, "goal_region": goal},
        "vlm_task": {"target": task.get("target"), "goal_region": task.get("goal_region")},
        "vlm_object_count": len(vlm_objs),
        "object_count": len(spec.objects),
        "geometry_sources": geom_sources,
        "missing_blobs": missing_blobs,
        "relations_claimed": rel_total,
        "relations_consistent": rel_ok,
        "relation_accuracy": (rel_ok / rel_total) if rel_total else None,
        "relations": rel_detail,
        "spec_source": "vlm_semantics+perception_geometry",
        "task_fallback": diag.get("task_fallback", False),
    })
    return spec, diag


# --------------------------------------------------------------------------- #
# evaluation / orchestration
# --------------------------------------------------------------------------- #
def _load_camera(frames_dir: str, camera_path: str | None) -> CameraSpec:
    if camera_path:
        with open(camera_path, "r", encoding="utf-8") as f:
            return CameraSpec(**json.load(f))
    cand = os.path.join(os.path.dirname(os.path.abspath(frames_dir)), "calibration_nominal.json")
    if os.path.isfile(cand):
        with open(cand, "r", encoding="utf-8") as f:
            return CameraSpec(**json.load(f))
    from .real_frames import make_nominal_calibration, make_true_world
    return make_nominal_calibration(make_true_world().camera)


def _load_truth(frames_dir: str, truth_path: str | None) -> SceneSpec | None:
    path = truth_path or os.path.join(os.path.dirname(os.path.abspath(frames_dir)), "true_world.json")
    if os.path.isfile(path):
        return SceneSpec.load(path)
    return None


def evaluate_mode(spec: SceneSpec, diag: dict, frames_dir: str, cam: CameraSpec,
                  truth: SceneSpec | None, blobs: dict | None = None) -> dict:
    base_spec, obs = baseline_from_frames(frames_dir, cam)
    blobs = obs["blobs"] if blobs is None else blobs
    cmp = compare_specs(spec, base_spec, cam, blobs, truth)
    out = dict(diag)
    out.update(cmp)
    out["scene"] = spec.to_dict()
    out["baseline_scene"] = base_spec.to_dict()
    return out


def run_modes(frames_dir: str, cam: CameraSpec, llm, modes=("pure", "hybrid"),
              truth: SceneSpec | None = None, max_repairs: int = 3,
              images: list[str] | None = None) -> dict:
    """Run the requested modes and return {mode: full result dict}."""
    results = {}
    blobs = None
    for mode in modes:
        if mode == "pure":
            spec, diag = run_pure(frames_dir, cam, llm, images=images, max_repairs=max_repairs)
        elif mode == "hybrid":
            spec, diag = run_hybrid(frames_dir, cam, llm, images=images, max_repairs=max_repairs)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        res = evaluate_mode(spec, diag, frames_dir, cam, truth)
        results[mode] = res
    return results


# --------------------------------------------------------------------------- #
# offline contract test (mock llm callable, no network)
# --------------------------------------------------------------------------- #
def self_test(frames_dir: str, camera_path: str | None = None) -> dict:
    """Offline contract test with a mock llm callable on the real frames."""
    cam = _load_camera(frames_dir, camera_path)
    base_spec, obs = baseline_from_frames(frames_dir, cam)
    truth = _load_truth(frames_dir, None)
    blobs = obs["blobs"]
    img_paths = agentic.detect_keyframes(frames_dir, max_frames=2)
    checks = []

    def check(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})

    # Build a valid pure payload derived from the baseline (with a small known offset)
    def pure_payload(offset=0.0, fence=False, prose=False):
        objs = []
        for o in base_spec.objects:
            objs.append({"name": o.name, "kind": o.kind, "color": o.color, "half": o.half,
                         "xy": [o.xy[0] + offset, o.xy[1] - offset], "z_rest": o.z_rest,
                         "movable": o.movable})
        payload = {"objects": objs,
                   "task": {"target": base_spec.task.target, "goal_region": base_spec.task.goal_region}}
        txt = json.dumps(payload)
        if fence:
            txt = "```json\n" + txt + "\n```"
        if prose:
            txt = "Here is the scene:\n" + txt + "\nHope this helps."
        return txt

    calls = {"n": 0, "prompts": [], "image_lists": []}

    # 1) pure: valid on first try, known 10 mm offset
    def mock_ok(prompt, images):
        calls["n"] += 1
        calls["prompts"].append(prompt)
        calls["image_lists"].append(list(images))
        return pure_payload(offset=0.01)

    spec, diag = run_pure(frames_dir, cam, mock_ok)
    check("pure.valid_first_try", diag["schema_valid"] and diag["parse_ok"] and not diag["fallback"],
          diag["validator_errors"])
    check("pure.no_repair", diag["repair_attempts"] == 0, diag["repair_attempts"])
    check("pure.object_count", diag["object_count"] == len(base_spec.objects),
          (diag["object_count"], len(base_spec.objects)))
    check("pure.images_attached", os.path.isfile(img_paths[0]) and "objects" in calls["prompts"][-1],
          calls["image_lists"][-1])
    res = evaluate_mode(spec, diag, frames_dir, cam, truth)
    dm = res["position_delta_mm"]
    check("pure.delta_10mm", all(abs(v - np.hypot(0.01, 0.01) * 1000) < 0.5 for v in dm.values() if v is not None),
          dm)
    check("pure.task_agreement", res["task_agreement"] is True, res["task_agreement"])

    # 2) pure: fenced + prose JSON still parses
    spec2, diag2 = run_pure(frames_dir, cam, lambda p, im: pure_payload(offset=0.0, fence=True, prose=True))
    check("pure.fenced_prose_parse", diag2["schema_valid"] and diag2["repair_attempts"] == 0, diag2["validator_errors"])

    # 3) pure: one repair then success
    state = {"n": 0}
    def mock_flaky(prompt, images):
        state["n"] += 1
        if state["n"] == 1:
            return "I cannot determine the scene."
        return pure_payload(offset=0.0)
    spec3, diag3 = run_pure(frames_dir, cam, mock_flaky)
    check("pure.repair_then_success", diag3["schema_valid"] and diag3["repair_attempts"] == 1
          and len(diag3["raw_responses"]) == 2 and not diag3["fallback"],
          (diag3["repair_attempts"], len(diag3["raw_responses"])))
    check("pure.repair_feedback_sent", state["n"] == 2, state["n"])

    # 4) pure: schema-invalid (bad color / missing task) repaired 3x -> fallback to rule-based
    bad = json.dumps({"objects": [{"name": "red_cube", "kind": "cube", "color": "purple",
                                   "half": 0.02, "xy": [0.0, 0.0], "z_rest": 0.02, "movable": True}],
                      "task": {"target": "red_cube", "goal_region": "red_cube"}})
    spec4, diag4 = run_pure(frames_dir, cam, lambda p, im: bad, max_repairs=3)
    fallback_spec, _obs, _desc = agentic.agentic_scene_from_frames(frames_dir, cam)
    check("pure.fallback_after_3_repairs", diag4["fallback"] and diag4["repair_attempts"] == 3
          and len(diag4["raw_responses"]) == 4 and not diag4["schema_valid"],
          (diag4["fallback"], diag4["repair_attempts"], len(diag4["raw_responses"])))
    check("pure.fallback_equals_rule_spec",
          [o.to_dict() if hasattr(o, "to_dict") else o.__dict__ for o in spec4.objects]
          == [o.__dict__ for o in fallback_spec.objects],
          [o.name for o in spec4.objects])

    # 5) pure: llm raises -> fallback, no crash
    def boom(p, im):
        raise RuntimeError("endpoint down")
    spec5, diag5 = run_pure(frames_dir, cam, boom, max_repairs=1)
    check("pure.llm_error_fallback", diag5["fallback"] and diag5["object_count"] == len(fallback_spec.objects),
          diag5["fallback_reason"])

    # 6) hybrid: semantics from mock + geometry from blobs
    base_by_color = {o.color: o for o in base_spec.objects}
    hy_rel = []
    if "red" in blobs and "green" in blobs:
        hy_rel.append({"a": "red_cube", "b": "green_plate",
                       "rel": "left" if blobs["red"]["u"] < blobs["green"]["u"] else "right"})
    hy_objs = [{"name": o.name, "kind": o.kind, "color": o.color,
                "movable": o.movable, "role": ("target" if o.name == base_spec.task.target else
                                                ("goal_region" if o.name == base_spec.task.goal_region else "other"))}
               for o in base_spec.objects]
    hy_payload = json.dumps({"objects": hy_objs,
                             "task": {"target": base_spec.task.target, "goal_region": base_spec.task.goal_region},
                             "relations": hy_rel})
    spec6, diag6 = run_hybrid(frames_dir, cam, lambda p, im: hy_payload)
    res6 = evaluate_mode(spec6, diag6, frames_dir, cam, truth)
    check("hybrid.valid", diag6["schema_valid"] and not diag6["fallback"], diag6["validator_errors"])
    check("hybrid.geometry_equals_blob_baseline",
          all(v is not None and v < 1e-6 for v in res6["position_delta_mm"].values()),
          res6["position_delta_mm"])
    check("hybrid.centroid_delta_zero",
          all(v is not None and v < 1e-6 for v in res6["centroid_delta_px"].values()),
          res6["centroid_delta_px"])
    check("hybrid.object_count", len(spec6.objects) == len(base_spec.objects),
          (len(spec6.objects), len(base_spec.objects)))
    check("hybrid.relation_accuracy", diag6["relation_accuracy"] in (None, 1.0),
          diag6.get("relation_accuracy"))

    # 7) hybrid: bad payload repaired then success
    hstate = {"n": 0}
    def mock_hybrid_flaky(p, im):
        hstate["n"] += 1
        if hstate["n"] == 1:
            return "not json"
        return hy_payload
    spec7, diag7 = run_hybrid(frames_dir, cam, mock_hybrid_flaky)
    check("hybrid.repair_then_success", diag7["schema_valid"] and diag7["repair_attempts"] == 1,
          (diag7["repair_attempts"], diag7["schema_valid"]))

    # 8) hybrid: VLM omits one object -> detected blob is kept as unclaimed fallback
    partial = {"objects": hy_objs[:-1], "task": {"target": base_spec.task.target,
                                                 "goal_region": base_spec.task.goal_region},
               "relations": []}
    if len(hy_objs) >= 2:
        kept_name = partial["task"]["goal_region"]
        if kept_name not in [o["name"] for o in partial["objects"]]:
            partial["task"]["goal_region"] = partial["objects"][0]["name"]
            partial["task"]["target"] = partial["objects"][0]["name"]
    spec8, diag8 = run_hybrid(frames_dir, cam, lambda p, im: json.dumps(partial))
    check("hybrid.unclaimed_blob_kept", diag8["object_count"] == len(base_spec.objects)
          and bool(diag8.get("unclaimed_blobs")),
          {"count": diag8["object_count"], "unclaimed": diag8.get("unclaimed_blobs")})

    n_ok = sum(c["ok"] for c in checks)
    return {
        "test": "offline_contract",
        "frames_dir": frames_dir,
        "camera": cam.__dict__,
        "n_checks": len(checks),
        "n_passed": n_ok,
        "all_passed": n_ok == len(checks),
        "checks": checks,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _write_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_summary(results: dict, run_info: dict, path: str, selftest: dict | None = None) -> None:
    lines = ["# VLM front-end (vlm_front.py) — run summary", ""]
    lines.append(f"- time: {run_info.get('timestamp')}")
    lines.append(f"- frames: `{run_info.get('frames_dir')}` ({run_info.get('n_frames')} frames, images sent: {run_info.get('images_sent')})")
    lines.append(f"- endpoint: `{run_info.get('endpoint')}` model `{run_info.get('model')}`")
    lines.append(f"- truth scene: {'yes' if run_info.get('truth_available') else 'no (synthetic frames carry true_world.json)'}")
    lines.append("")
    lines.append("## Agreement / accuracy per mode")
    lines.append("")
    lines.append("| metric | pure-VLM | hybrid |")
    lines.append("|---|---|---|")
    rows = [
        ("schema valid (first/after repairs)", lambda r: f"{_fmt(r.get('schema_valid'))} ({r.get('repair_attempts')} repairs)"),
        ("fallback to rule-based", lambda r: _fmt(r.get("fallback"))),
        ("object count (VLM / final / baseline)", lambda r: f"{r.get('vlm_object_count')} / {r.get('object_count')} / {len(r.get('baseline_scene', {}).get('objects', []))}"),
        ("object recall / precision", lambda r: f"{_fmt(r.get('object_recall'))} / {_fmt(r.get('object_precision'))}"),
        ("task agreement (target+goal)", lambda r: _fmt(r.get("task_agreement"))),
        ("pos delta vs color baseline, mean (mm)", lambda r: _fmt(r.get("position_delta_mm_mean"), 1)),
        ("pos delta vs color baseline, max (mm)", lambda r: _fmt(r.get("position_delta_mm_max"), 1)),
        ("centroid delta vs observed blob, mean (px)", lambda r: _fmt(r.get("centroid_delta_px_mean"), 1)),
        ("centroid delta vs observed blob, max (px)", lambda r: _fmt(r.get("centroid_delta_px_max"), 1)),
        ("vs truth layout error, mean (mm)", lambda r: _fmt((r.get("vs_truth") or {}).get("layout_error_mm_mean"), 1)),
        ("vs truth layout error, max (mm)", lambda r: _fmt((r.get("vs_truth") or {}).get("layout_error_mm_max"), 1)),
        ("vs truth task ok", lambda r: _fmt((r.get("vs_truth") or {}).get("task_ok"))),
        ("VLM relation accuracy", lambda r: _fmt(r.get("relation_accuracy"))),
        ("LLM wall time (s)", lambda r: _fmt(r.get("llm_wall_s"), 2)),
    ]
    for name, fn in rows:
        p = results.get("pure")
        h = results.get("hybrid")
        lines.append(f"| {name} | {fn(p) if p else '—'} | {fn(h) if h else '—'} |")
    lines.append("")
    for mode in ("pure", "hybrid"):
        r = results.get(mode)
        if not r:
            continue
        lines.append(f"## {mode} per-object deltas vs color baseline")
        lines.append("")
        lines.append("| color | position delta (mm) | centroid delta (px) |")
        lines.append("|---|---|---|")
        for c in sorted(r.get("position_delta_mm", {})):
            lines.append(f"| {c} | {_fmt(r['position_delta_mm'][c], 1)} | {_fmt(r.get('centroid_delta_px', {}).get(c), 1)} |")
        lines.append("")
        lines.append(f"- parse ok: {_fmt(r.get('parse_ok'))}; repair attempts: {r.get('repair_attempts')}; "
                     f"validator errors (last): {r.get('validator_errors') or '[]'}")
        lines.append(f"- task: {r.get('task')}")
        if mode == "hybrid":
            lines.append(f"- relations claimed/consistent: {r.get('relations_claimed')}/{r.get('relations_consistent')}")
            if r.get("missing_blobs"):
                lines.append(f"- missing blobs: {r.get('missing_blobs')}")
            if r.get("unclaimed_blobs"):
                lines.append(f"- unclaimed blobs kept: {r.get('unclaimed_blobs')}")
        lines.append("")
    if selftest is not None:
        lines.append("## Offline contract test (mock llm)")
        lines.append("")
        lines.append(f"- {selftest['n_passed']}/{selftest['n_checks']} checks passed (all_passed={selftest['all_passed']})")
        for c in selftest["checks"]:
            if not c["ok"]:
                lines.append(f"  - FAILED: {c['name']} — {c['detail']}")
        lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def aggregate_multiseed(scenes: dict) -> dict:
    """Aggregate per-mode diagnostics over several scenes (seeds)."""
    agg = {}
    for mode in scenes["__modes__"]:
        rs = [scenes[s][mode] for s in scenes["__seeds__"]]
        n = len(rs)

        def m(key, fn=lambda v: v):
            vals = [fn(r[key]) for r in rs if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        agg[mode] = {
            "n_scenes": n,
            "schema_valid_rate": m("schema_valid", lambda v: float(v)),
            "parse_ok_rate": m("parse_ok", lambda v: float(v)),
            "first_try_valid_rate": float(np.mean([bool(r["schema_valid"] and r["repair_attempts"] == 0) for r in rs])),
            "fallback_rate": m("fallback", lambda v: float(v)),
            "repair_attempts_mean": m("repair_attempts"),
            "repair_attempts_max": int(max(r["repair_attempts"] for r in rs)),
            "object_count_match_rate": float(np.mean([
                r["object_count"] == len(r.get("baseline_scene", {}).get("objects", [])) for r in rs])),
            "object_recall_mean": m("object_recall"),
            "object_precision_mean": m("object_precision"),
            "task_agreement_rate": m("task_agreement", lambda v: float(bool(v))),
            "position_delta_mm_mean": m("position_delta_mm_mean"),
            "position_delta_mm_max": m("position_delta_mm_max"),
            "centroid_delta_px_mean": m("centroid_delta_px_mean"),
            "centroid_delta_px_max": m("centroid_delta_px_max"),
            "relation_accuracy_mean": m("relation_accuracy"),
            "vs_truth_layout_error_mm_mean": (
                float(np.mean([r["vs_truth"]["layout_error_mm_mean"] for r in rs if r.get("vs_truth")]))
                if any(r.get("vs_truth") for r in rs) else None),
            "vs_truth_layout_error_mm_max": (
                float(max(r["vs_truth"]["layout_error_mm_max"] for r in rs if r.get("vs_truth")))
                if any(r.get("vs_truth") for r in rs) else None),
            "vs_truth_task_ok_rate": (float(np.mean([float(bool(r["vs_truth"]["task_ok"])) for r in rs
                                                     if r.get("vs_truth") and "task_ok" in r["vs_truth"]]))
                                      if any(r.get("vs_truth") and "task_ok" in r["vs_truth"] for r in rs) else None),
            "llm_wall_s_mean": m("llm_wall_s"),
        }
    return agg


def write_multiseed_summary(agg: dict, per_scene: dict, run_info: dict, path: str,
                            selftest: dict | None = None) -> None:
    lines = ["# VLM front-end (vlm_front.py) — multi-seed run summary", ""]
    lines.append(f"- time: {run_info.get('timestamp')}")
    lines.append(f"- scenes: {run_info.get('n_scenes')} synthetic scenes (make_true_world seeds, 3 frames each, "
                 f"{run_info.get('images_sent')} images per request)")
    lines.append(f"- endpoint: `{run_info.get('endpoint')}` model `{run_info.get('model')}` "
                 f"(repair budget {run_info.get('max_repairs')})")
    lines.append("- baseline: `ingest_reference` color-blob backprojection with the nominal calibration; "
                 "truth: hidden `true_world` used to render the frames")
    lines.append("")
    lines.append("| metric | pure-VLM | hybrid |")
    lines.append("|---|---|---|")
    rows = [
        ("schema valid rate", "schema_valid_rate", 2),
        ("first-try valid rate (0 repairs)", "first_try_valid_rate", 2),
        ("fallback-to-rule rate", "fallback_rate", 2),
        ("repair attempts mean / max", "repair_attempts", None),
        ("object count == baseline rate", "object_count_match_rate", 2),
        ("object recall / precision", "object_recall_precision", None),
        ("task agreement rate", "task_agreement_rate", 2),
        ("pos delta vs color baseline, mean (mm)", "position_delta_mm_mean", 1),
        ("pos delta vs color baseline, worst (mm)", "position_delta_mm_max", 1),
        ("centroid delta vs observed blob, mean (px)", "centroid_delta_px_mean", 1),
        ("centroid delta vs observed blob, worst (px)", "centroid_delta_px_max", 1),
        ("vs truth layout error, mean (mm)", "vs_truth_layout_error_mm_mean", 1),
        ("vs truth layout error, worst (mm)", "vs_truth_layout_error_mm_max", 1),
        ("vs truth task ok rate", "vs_truth_task_ok_rate", 2),
        ("VLM relation accuracy", "relation_accuracy_mean", 2),
        ("LLM wall time, mean (s)", "llm_wall_s_mean", 2),
    ]
    for name, key, nd in rows:
        cells = []
        for mode in ("pure", "hybrid"):
            a = agg.get(mode)
            if not a:
                cells.append("—")
                continue
            if key == "repair_attempts":
                cells.append(f"{a['repair_attempts_mean']:.2f} / {a['repair_attempts_max']}")
            elif key == "object_recall_precision":
                cells.append(f"{_fmt(a['object_recall_mean'])} / {_fmt(a['object_precision_mean'])}")
            else:
                cells.append(_fmt(a.get(key), nd))
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    lines.append("")
    lines.append("## Per-scene numbers")
    lines.append("")
    lines.append("| seed | mode | valid | repairs | objs | pos delta mean (mm) | centroid mean (px) | truth err mean (mm) | task ok | wall (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted(per_scene, key=int):
        for mode in ("pure", "hybrid"):
            r = per_scene[s].get(mode)
            if not r:
                continue
            lines.append(
                f"| {s} | {mode} | {_fmt(r['schema_valid'])} | {r['repair_attempts']} | {r['object_count']} | "
                f"{_fmt(r['position_delta_mm_mean'], 1)} | {_fmt(r['centroid_delta_px_mean'], 1)} | "
                f"{_fmt((r.get('vs_truth') or {}).get('layout_error_mm_mean'), 1)} | "
                f"{_fmt((r.get('vs_truth') or {}).get('task_ok'))} | {_fmt(r['llm_wall_s'], 2)} |")
    lines.append("")
    lines.append("Per-object position deltas vs color baseline (mm), all seeds:")
    lines.append("")
    for s in sorted(per_scene, key=int):
        for mode in ("pure", "hybrid"):
            r = per_scene[s].get(mode)
            if not r:
                continue
            ds = ", ".join(f"{c}={_fmt(v, 1)}" for c, v in sorted(r.get("position_delta_mm", {}).items()))
            lines.append(f"- seed {s} {mode}: {ds}")
    lines.append("")
    if selftest is not None:
        lines.append("## Offline contract test (mock llm)")
        lines.append("")
        lines.append(f"- {selftest['n_passed']}/{selftest['n_checks']} checks passed "
                     f"(all_passed={selftest['all_passed']})")
        lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="VLM agentic front-end (pure-VLM / hybrid) for r2s2r")
    ap.add_argument("--frames", required=True, help="directory with png/jpg frames")
    ap.add_argument("--out", required=True, help="output JSON path (or directory)")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen3-vl-4b-instruct")
    ap.add_argument("--mode", choices=["pure", "hybrid", "both"], default="both")
    ap.add_argument("--camera", default=None, help="CameraSpec JSON (default: sibling calibration_nominal.json or nominal calibration)")
    ap.add_argument("--truth", default=None, help="ground-truth SceneSpec JSON (default: sibling true_world.json)")
    ap.add_argument("--max-repairs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=2)
    ap.add_argument("--summary", default=None, help="markdown summary path")
    ap.add_argument("--seeds", type=int, default=0,
                    help="run on N synthetic scenes (make_true_world seeds 0..N-1) rendered into a temp dir")
    ap.add_argument("--selftest", default=None, help="also embed this selftest JSON in the summary")
    ap.add_argument("--self-test", action="store_true", help="offline contract test with a mock llm (no network)")
    ap.add_argument("--selftest-out", default=None, help="where to write selftest JSON")
    args = ap.parse_args(argv)

    out_is_dir = not args.out.lower().endswith(".json")
    out_json = os.path.join(args.out, "vlm_front_results.json") if out_is_dir else args.out
    out_dir = os.path.dirname(os.path.abspath(out_json))
    summary_path = args.summary or (os.path.join(out_dir, "SUMMARY.md") if out_is_dir else None)

    if args.self_test:
        st = self_test(args.frames, camera_path=args.camera)
        st_path = args.selftest_out or (os.path.join(args.out, "selftest.json") if out_is_dir else args.out)
        _write_json(st, st_path)
        print(f"self-test: {st['n_passed']}/{st['n_checks']} passed -> {st_path}")
        for c in st["checks"]:
            print(("  PASS " if c["ok"] else "  FAIL ") + c["name"] + ("" if c["ok"] else f" :: {c['detail']}"))
        return 0 if st["all_passed"] else 1

    cam = _load_camera(args.frames, args.camera)
    truth = _load_truth(args.frames, args.truth)
    images = agentic.detect_keyframes(args.frames, max_frames=args.max_frames)
    client = VLMClient(endpoint=args.endpoint, model=args.model, timeout=args.timeout, retries=args.retries)
    modes = ["pure", "hybrid"] if args.mode == "both" else [args.mode]
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    if args.seeds:
        import tempfile
        from .real_frames import make_nominal_calibration, make_true_world, render_real_frames, save_calibration
        tmp = tempfile.mkdtemp(prefix="vlm_front_seeds_")
        per_scene = {}
        for seed in range(args.seeds):
            d = os.path.join(tmp, f"seed{seed}")
            world = make_true_world(seed=seed)
            cam_s = make_nominal_calibration(world.camera)
            os.makedirs(os.path.join(d, "real_obs"), exist_ok=True)
            world.save(os.path.join(d, "true_world.json"))
            save_calibration(cam_s, os.path.join(d, "calibration_nominal.json"))
            render_real_frames(world, os.path.join(d, "real_obs"), n_frames=3, seed=1)
            imgs = agentic.detect_keyframes(os.path.join(d, "real_obs"), max_frames=args.max_frames)
            print(f"[seed {seed}] running modes {modes} ...")
            per_scene[str(seed)] = run_modes(
                os.path.join(d, "real_obs"), cam_s, client.complete, modes=tuple(modes),
                truth=world, max_repairs=args.max_repairs, images=imgs)
            for m in modes:
                r = per_scene[str(seed)][m]
                print(f"  [{m}] valid={r['schema_valid']} repairs={r['repair_attempts']} fallback={r['fallback']} "
                      f"delta_mm={_fmt(r['position_delta_mm_mean'], 1)} cen_px={_fmt(r['centroid_delta_px_mean'], 1)} "
                      f"truth_mm={_fmt((r.get('vs_truth') or {}).get('layout_error_mm_mean'), 1)} "
                      f"task_ok={r['task_agreement']} wall={r['llm_wall_s']}s")
        agg = aggregate_multiseed({"__modes__": modes, "__seeds__": [str(s) for s in range(args.seeds)], **per_scene})
        run_info = {
            "timestamp": ts, "frames_dir": "synthetic:make_true_world(seed=0..%d)" % (args.seeds - 1),
            "n_frames": 3, "images_sent": len(images), "n_scenes": args.seeds,
            "endpoint": args.endpoint, "model": args.model, "max_repairs": args.max_repairs,
            "truth_available": True,
        }
        payload = {"run": run_info, "aggregate": agg, "per_scene": per_scene}
        _write_json(payload, out_json)
        if summary_path:
            st = None
            if args.selftest and os.path.isfile(args.selftest):
                with open(args.selftest, "r", encoding="utf-8") as f:
                    st = json.load(f)
            write_multiseed_summary(agg, per_scene, run_info, summary_path, selftest=st)
        for m in modes:
            print(f"[aggregate {m}] {json.dumps(agg[m], ensure_ascii=False)}")
        print(f"wrote {out_json}" + (f" + {summary_path}" if summary_path else ""))
        return 0

    print(f"[vlm_front] frames={args.frames} ({len(images)} images) endpoint={args.endpoint} model={args.model}")
    results = run_modes(args.frames, cam, client.complete, modes=tuple(modes), truth=truth,
                        max_repairs=args.max_repairs, images=images)
    run_info = {
        "timestamp": ts,
        "frames_dir": os.path.abspath(args.frames),
        "n_frames": len([f for f in os.listdir(args.frames) if f.lower().endswith((".png", ".jpg"))]),
        "images_sent": len(images),
        "endpoint": args.endpoint,
        "model": args.model,
        "max_repairs": args.max_repairs,
        "truth_available": truth is not None,
    }
    payload = {"run": run_info, "results": results}
    _write_json(payload, out_json)
    if summary_path:
        write_summary(results, run_info, summary_path)
    for m in modes:
        r = results[m]
        print(f"[{m}] valid={r['schema_valid']} repairs={r['repair_attempts']} fallback={r['fallback']} "
              f"objs={r['object_count']} delta_mm_mean={_fmt(r['position_delta_mm_mean'], 1)} "
              f"cen_px_mean={_fmt(r['centroid_delta_px_mean'], 1)} task_ok={r['task_agreement']} "
              f"truth_mm={_fmt((r.get('vs_truth') or {}).get('layout_error_mm_mean'), 1)} "
              f"wall={r['llm_wall_s']}s")
    print(f"wrote {out_json}" + (f" + {summary_path}" if summary_path else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
