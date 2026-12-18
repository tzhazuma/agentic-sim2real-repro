"""Heterogeneous Multi-Backend System 2 Providers for Async Dual-System P0 v2.

Supports pluggable System 2 backends operating strictly on public RGB images,
camera metadata, and proprioception (zero ground-truth simulator object coords):
  1. qwen3_vl_4b        : Standard JSON grounding via qwen3-vl-4b-instruct (148:8000).
  2. qwen3_vl_4b_uitars : localdive-style UITARSAdapter(coordinate_mode="normalized")
                          0-1000 grounding via qwen3-vl-4b-instruct (148:8000).
  3. hetero_async_dual  : Hybrid heterogeneous dual-system:
                          - Initial semantic anchor (and ambiguity escalation) via
                            qwen3-vl-4b-instruct (UITARSAdapter normalized 0-1000 + scene JSON).
                          - Fast ~0.14s async System 2 replanner via qwen4-basalt
                            (127.0.0.1:18080, --vision off, reasoning_effort="none")
                            driven by a compact Visual-to-Text Descriptor + RCR history.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Optional import of localdive's UITARSAdapter without modifying upstream oss/
_LOCALDIVE_SRC = "/data/tangzh/skydive_lab/oss/localdive/src"
if os.path.isdir(_LOCALDIVE_SRC) and _LOCALDIVE_SRC not in sys.path:
    sys.path.insert(0, _LOCALDIVE_SRC)

try:
    from localdive.grounding.uitars import UITARSAdapter as _UpstreamUITARSAdapter
    from localdive.interfaces import Shot as _LocaldiveShot

    HAS_LOCALDIVE = True
except Exception:
    _UpstreamUITARSAdapter = None
    _LocaldiveShot = None
    HAS_LOCALDIVE = False


DEFAULT_VLM_URL = "http://10.19.138.148:8000/v1"
DEFAULT_VLM_MODEL = "qwen3-vl-4b-instruct"
DEFAULT_BASALT_URL = "http://127.0.0.1:18080/v1"
DEFAULT_BASALT_MODEL = "qwen4-basalt"
OPTIONAL_PROBE_URL = "http://127.0.0.1:18400/v1/models"


def probe_endpoint(url: str, timeout_s: float = 1.5) -> bool:
    """Safely probe an OpenAI-compatible /v1/models endpoint once without failing."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        req = urllib.request.Request(url, method="GET")
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def back_project_uv_norm(
    u_1000: float,
    v_1000: float,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    cam_f: float,
    img_w: int,
    img_h: int,
    z_plane: float = 0.025,
) -> np.ndarray:
    """Project normalized [0, 1000] image coords onto horizontal plane z = z_plane."""
    u = float(np.clip(u_1000, 0.0, 1000.0)) / 1000.0 * img_w
    v = float(np.clip(v_1000, 0.0, 1000.0)) / 1000.0 * img_h
    ray_cam = np.array(
        [(u - img_w / 2.0) / cam_f, -(v - img_h / 2.0) / cam_f, -1.0],
        dtype=np.float64,
    )
    ray_world = cam_mat @ ray_cam
    dz = ray_world[2]
    if abs(dz) < 1e-6:
        return np.array([0.0, 0.0, z_plane], dtype=np.float64)
    t = (z_plane - cam_pos[2]) / dz
    return cam_pos + t * ray_world


def world_to_uv_norm(
    world_pt: np.ndarray,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    cam_f: float,
    img_w: int,
    img_h: int,
) -> Tuple[float, float]:
    """Project 3D world point to normalized [0, 1000] image coordinates."""
    p_cam = cam_mat.T @ (world_pt - cam_pos)
    depth = max(-p_cam[2], 1e-4)
    u = img_w / 2.0 + cam_f * (p_cam[0] / depth)
    v = img_h / 2.0 - cam_f * (p_cam[1] / depth)
    return float(u / img_w * 1000.0), float(v / img_h * 1000.0)


@dataclass
class S2QueryObservation:
    """Camera-agnostic public observation bundle passed to System 2 backends."""

    rgb: np.ndarray
    cam_pos: np.ndarray
    cam_mat: np.ndarray  # MuJoCo cam_xmat reshaped (3, 3): +x right, +y up, -z fwd
    cam_f: float
    img_w: int
    img_h: int
    sim_time_s: float
    wall_time_s: float
    ee_pos: np.ndarray
    grasped: bool
    instruction: str
    requires_switch: bool = False
    switch_activated: bool = False
    target_z_plane: float = 0.025
    bin_z_plane: float = 0.002
    switch_z_plane: float = 0.040
    step_idx: int = 0
    is_anchor: bool = False
    prev_red_uv: Optional[Tuple[float, float]] = None
    prev_green_uv: Optional[Tuple[float, float]] = None
    prev_switch_uv: Optional[Tuple[float, float]] = None
    vel_uv_per_s: Tuple[float, float] = (0.0, 0.0)
    rcr_history: List[str] = field(default_factory=list)


@dataclass
class S2GroundingResult:
    ok: bool
    backend_used: str
    red_uv: Optional[Tuple[float, float]]
    green_uv: Optional[Tuple[float, float]]
    switch_uv: Optional[Tuple[float, float]]
    red_xy: Optional[np.ndarray]
    green_xy: Optional[np.ndarray]
    switch_xy: Optional[np.ndarray]
    captured_sim_time_s: float
    captured_wall_time_s: float
    inference_latency_s: float
    prompt_tokens: int
    completion_tokens: int
    raw_text: str
    generation_id: int = 0
    is_vlm_call: bool = True


class UITARSNormalizedAdapter:
    """localdive-style UITARSAdapter(coordinate_mode='normalized') for 0-1000 grid."""

    def __init__(self) -> None:
        self.coordinate_mode = "normalized"
        self._upstream = (
            _UpstreamUITARSAdapter(coordinate_mode="normalized")
            if HAS_LOCALDIVE and _UpstreamUITARSAdapter is not None
            else None
        )

    def prompt(self, target_description: str) -> str:
        if self._upstream is not None:
            return self._upstream.prompt(target_description)
        return (
            "You are a GUI agent. You are given a task and your action history, with screenshots. "
            "You need to perform the next action to complete the task. \n\n"
            "## Output Format\n\nAction: ...\n\n\n"
            "## Action Space\nclick(point='<point>x1 y1</point>'')\n\n"
            f"## User Instruction\n{target_description}"
        )

    def parse_uv_norm(self, text: str, img_size: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        """Parse UI-TARS action text into normalized [0, 1000] coordinates."""
        w, h = img_size
        if self._upstream is not None and _LocaldiveShot is not None:
            try:
                shot = _LocaldiveShot(
                    image=Image.new("RGB", (w, h)),
                    monitor=0,
                    origin=(0, 0),
                    scale=1.0,
                )
                pt = self._upstream.parse(text, shot, (w, h))
                if pt.found:
                    return float(pt.x * 1000.0 / w), float(pt.y * 1000.0 / h)
            except Exception:
                pass

        # Built-in compatible fallback parser for Action: click(point="x, y") / <point>x y</point>
        source = text.split("Action:")[-1].strip()
        try:
            expr = ast.parse(source, mode="eval")
            if isinstance(expr.body, ast.Call):
                for kw in expr.body.keywords:
                    if kw.arg in {"point", "start_box", "start_point"} and isinstance(kw.value, ast.Constant):
                        vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", str(kw.value.value))]
                        if len(vals) >= 2:
                            u, v = vals[0], vals[1]
                            if len(vals) == 4:
                                u = 0.5 * (vals[0] + vals[2])
                                v = 0.5 * (vals[1] + vals[3])
                            if 0.0 <= u <= 1000.0 and 0.0 <= v <= 1000.0:
                                return u, v
        except Exception:
            pass

        nums = [float(v) for v in re.findall(r"\b(\d+(?:\.\d+)?)\b", source)]
        if len(nums) >= 2 and 0.0 <= nums[0] <= 1000.0 and 0.0 <= nums[1] <= 1000.0:
            return nums[0], nums[1]
        return None


def _extract_color_blobs(rgb: np.ndarray) -> Dict[str, List[Dict[str, Any]]]:
    """Extract normalized [0, 1000] color-blob candidates strictly from public RGB."""
    h, w, _ = rgb.shape
    arr = rgb.astype(np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Connected/clustered masks for tabletop objects (exclude top-left HUD bar y < 24)
    hud_mask = np.ones((h, w), dtype=bool)
    hud_mask[:24, : min(w, 345)] = False

    masks = {
        "red_target": hud_mask & (r > 130) & ((r - np.maximum(g, b)) > 45),
        "green_bin": hud_mask & (g > 110) & ((g - np.maximum(r, b)) > 32),
        "purple_switch": hud_mask & (b > 130) & (r > 85) & ((b - g) > 35),
        "blue_object": hud_mask & (b > 135) & ((b - r) > 40) & ((b - g) > 10),
    }

    out: Dict[str, List[Dict[str, Any]]] = {}
    for label, mask in masks.items():
        ys, xs = np.nonzero(mask)
        if len(xs) < 6:
            out[label] = []
            continue
        # If pixels split widely (e.g. blue EEF vs blue distractor), split by simple 2-cluster median
        u_mean = float(xs.mean()) * 1000.0 / w
        v_mean = float(ys.mean()) * 1000.0 / h
        spread = float(np.hypot(xs.std() * 1000.0 / w, ys.std() * 1000.0 / h))
        if spread > 95.0 and len(xs) >= 24:
            # Split along principal axis (x or y with larger variance)
            vals = xs if xs.std() >= ys.std() else ys
            med = np.median(vals)
            cands = []
            for sub_mask in (vals <= med, vals > med):
                sxs, sys_ = xs[sub_mask], ys[sub_mask]
                if len(sxs) >= 6:
                    cands.append({
                        "uv": [round(float(sxs.mean()) * 1000.0 / w, 1), round(float(sys_.mean()) * 1000.0 / h, 1)],
                        "area_px": int(len(sxs)),
                    })
            out[label] = cands
        else:
            out[label] = [{"uv": [round(u_mean, 1), round(v_mean, 1)], "area_px": int(len(xs))}]
    return out


def build_visual_to_text_descriptor(qobs: S2QueryObservation) -> Tuple[str, bool]:
    """Build compact Visual-to-Text descriptor (0-1000 normalized) for qwen4-basalt.

    Returns:
        (descriptor_text, is_ambiguous)
    """
    blobs = _extract_color_blobs(qobs.rgb)
    eef_uv = world_to_uv_norm(
        qobs.ee_pos, qobs.cam_pos, qobs.cam_mat, qobs.cam_f, qobs.img_w, qobs.img_h
    )
    ambiguous = False
    if not qobs.grasped and len(blobs["red_target"]) == 0:
        ambiguous = True
    if qobs.requires_switch and not qobs.switch_activated and len(blobs["purple_switch"]) == 0:
        ambiguous = True

    rcr_str = "; ".join(qobs.rcr_history[-4:]) if qobs.rcr_history else "init"
    payload = {
        "sim_t": round(float(qobs.sim_time_s), 3),
        "grasped": bool(qobs.grasped),
        "requires_switch": bool(qobs.requires_switch),
        "switch_activated": bool(qobs.switch_activated),
        "eef_uv_1000": [round(eef_uv[0], 1), round(eef_uv[1], 1)],
        "blobs_1000": blobs,
        "prev_anchor_1000": {
            "red_uv": [round(x, 1) for x in qobs.prev_red_uv] if qobs.prev_red_uv else None,
            "green_uv": [round(x, 1) for x in qobs.prev_green_uv] if qobs.prev_green_uv else None,
            "switch_uv": [round(x, 1) for x in qobs.prev_switch_uv] if qobs.prev_switch_uv else None,
        },
        "vel_uv_per_s": [round(qobs.vel_uv_per_s[0], 1), round(qobs.vel_uv_per_s[1], 1)],
        "rcr_tail": rcr_str,
    }
    return json.dumps(payload, separators=(",", ":")), ambiguous


def _encode_png_or_jpeg_b64(rgb: np.ndarray, fmt: str = "JPEG", quality: int = 86) -> str:
    buf = io.BytesIO()
    im = Image.fromarray(rgb)
    if fmt.upper() == "PNG":
        im.save(buf, format="PNG")
    else:
        im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_json_uv_fields(text: str) -> Dict[str, Optional[Tuple[float, float]]]:
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned = re.sub(r"```(?:json)?|```", "", cleaned).strip()
    res: Dict[str, Optional[Tuple[float, float]]] = {
        "red_uv": None,
        "green_uv": None,
        "switch_uv": None,
    }
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            for k in res:
                v = obj.get(k)
                if isinstance(v, list) and len(v) >= 2:
                    x, y = float(v[0]), float(v[1])
                    if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
                        res[k] = (x, y)
                    elif 0.0 < x <= 1.0 and 0.0 < y <= 1.0:
                        res[k] = (x * 1000.0, y * 1000.0)
            return res
        except Exception:
            pass
    for k in res:
        mk = re.search(rf'"{k}"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]', cleaned)
        if mk:
            x, y = float(mk.group(1)), float(mk.group(2))
            if x <= 1.0 and y <= 1.0:
                x, y = x * 1000.0, y * 1000.0
            res[k] = (float(np.clip(x, 0.0, 1000.0)), float(np.clip(y, 0.0, 1000.0)))
    return res


class _HTTPChatClient:
    """Thread-safe OpenAI-compatible HTTP client using urllib (zero proxy overhead)."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 20.0, max_concurrency: int = 4):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self._sem = threading.Semaphore(max(1, max_concurrency))
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 72,
        temperature: float = 0.0,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, float, int, int]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if extra_body:
            payload.update(extra_body)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._sem:
            t0 = time.perf_counter()
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
        text = (obj["choices"][0]["message"].get("content") or "").strip()
        usage = obj.get("usage") or {}
        return text, dt, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


class System2Backend:
    """Base interface for pluggable System 2 grounding/replanning backends."""

    backend_name: str = "base"

    def query(self, qobs: S2QueryObservation, generation_id: int = 0) -> S2GroundingResult:
        raise NotImplementedError

    def _uv_to_result(
        self,
        qobs: S2QueryObservation,
        backend_used: str,
        red_uv: Optional[Tuple[float, float]],
        green_uv: Optional[Tuple[float, float]],
        switch_uv: Optional[Tuple[float, float]],
        dt: float,
        p_tok: int,
        c_tok: int,
        raw_text: str,
        generation_id: int,
        is_vlm_call: bool,
    ) -> S2GroundingResult:
        red_xy = (
            back_project_uv_norm(
                red_uv[0], red_uv[1], qobs.cam_pos, qobs.cam_mat, qobs.cam_f,
                qobs.img_w, qobs.img_h, z_plane=qobs.target_z_plane,
            )[:2]
            if red_uv is not None
            else None
        )
        green_xy = (
            back_project_uv_norm(
                green_uv[0], green_uv[1], qobs.cam_pos, qobs.cam_mat, qobs.cam_f,
                qobs.img_w, qobs.img_h, z_plane=qobs.bin_z_plane,
            )[:2]
            if green_uv is not None
            else None
        )
        switch_xy = (
            back_project_uv_norm(
                switch_uv[0], switch_uv[1], qobs.cam_pos, qobs.cam_mat, qobs.cam_f,
                qobs.img_w, qobs.img_h, z_plane=qobs.switch_z_plane,
            )[:2]
            if switch_uv is not None
            else None
        )
        ok = (red_xy is not None) or (switch_xy is not None) or (green_xy is not None)
        return S2GroundingResult(
            ok=ok,
            backend_used=backend_used,
            red_uv=red_uv,
            green_uv=green_uv,
            switch_uv=switch_uv,
            red_xy=red_xy,
            green_xy=green_xy,
            switch_xy=switch_xy,
            captured_sim_time_s=qobs.sim_time_s,
            captured_wall_time_s=qobs.wall_time_s,
            inference_latency_s=dt,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_text=raw_text,
            generation_id=generation_id,
            is_vlm_call=is_vlm_call,
        )


class Qwen3VLStandardBackend(System2Backend):
    """(a) qwen3-vl-4b-instruct (148:8000) standard structured JSON VLM."""

    backend_name = "qwen3_vl_4b"

    def __init__(self, base_url: str = DEFAULT_VLM_URL, model: str = DEFAULT_VLM_MODEL):
        self.client = _HTTPChatClient(base_url, model, timeout_s=20.0, max_concurrency=4)

    def query(self, qobs: S2QueryObservation, generation_id: int = 0) -> S2GroundingResult:
        b64 = _encode_png_or_jpeg_b64(qobs.rgb, fmt="JPEG", quality=86)
        if qobs.requires_switch:
            prompt = (
                "Overhead robot workspace camera. Locate the center of the RED target object, "
                "the GREEN bin, and the PURPLE switch in normalized [0, 1000] image coordinates "
                "(x: 0=left..1000=right, y: 0=top..1000=bottom). "
                'Reply ONLY with JSON: {"red_uv": [x, y], "green_uv": [x, y], "switch_uv": [x, y]}'
            )
        else:
            prompt = (
                "Overhead robot workspace camera. Locate the center of the RED target object "
                "and the center of the GREEN square/round bin in normalized [0, 1000] image "
                "coordinates (x: 0=left..1000=right, y: 0=top..1000=bottom). "
                'Reply ONLY with JSON: {"red_uv": [x, y], "green_uv": [x, y]}'
            )
        try:
            text, dt, p_tok, c_tok = self.client.chat(
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
                max_tokens=80,
                temperature=0.0,
            )
            uvs = _parse_json_uv_fields(text)
            return self._uv_to_result(
                qobs, self.backend_name, uvs["red_uv"], uvs["green_uv"], uvs["switch_uv"],
                dt, p_tok, c_tok, text, generation_id, is_vlm_call=True,
            )
        except Exception as exc:
            return self._uv_to_result(
                qobs, self.backend_name, None, None, None,
                0.0, 0, 0, f"ERR:{exc}", generation_id, is_vlm_call=True,
            )


class UITARSQwen3VLBackend(System2Backend):
    """(b) qwen3-vl-4b-instruct with localdive-style UITARSAdapter(coordinate_mode='normalized')."""

    backend_name = "qwen3_vl_4b_uitars"

    def __init__(self, base_url: str = DEFAULT_VLM_URL, model: str = DEFAULT_VLM_MODEL):
        self.client = _HTTPChatClient(base_url, model, timeout_s=20.0, max_concurrency=4)
        self.adapter = UITARSNormalizedAdapter()

    def query(self, qobs: S2QueryObservation, generation_id: int = 0) -> S2GroundingResult:
        b64 = _encode_png_or_jpeg_b64(qobs.rgb, fmt="JPEG", quality=86)
        if qobs.requires_switch and not qobs.switch_activated:
            target_desc = "Click the center of the PURPLE switch cube (0-1000 normalized coords)."
            role = "switch"
        elif qobs.grasped:
            target_desc = "Click the center of the GREEN goal bin (0-1000 normalized coords)."
            role = "green"
        else:
            target_desc = "Click the center of the RED target block/sphere (0-1000 normalized coords)."
            role = "red"

        prompt = self.adapter.prompt(target_desc)
        try:
            text, dt, p_tok, c_tok = self.client.chat(
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
                max_tokens=64,
                temperature=0.0,
            )
            uv = self.adapter.parse_uv_norm(text, (qobs.img_w, qobs.img_h))
            # Supplement bin UV on initial step via green blob detector if not queried directly
            blobs = _extract_color_blobs(qobs.rgb)
            green_uv = (
                tuple(blobs["green_bin"][0]["uv"]) if blobs["green_bin"] else qobs.prev_green_uv
            )
            red_uv = uv if role == "red" else qobs.prev_red_uv
            switch_uv = uv if role == "switch" else qobs.prev_switch_uv
            if role == "green" and uv is not None:
                green_uv = uv
            return self._uv_to_result(
                qobs, self.backend_name, red_uv, green_uv, switch_uv,
                dt, p_tok, c_tok, text, generation_id, is_vlm_call=True,
            )
        except Exception as exc:
            return self._uv_to_result(
                qobs, self.backend_name, None, None, None,
                0.0, 0, 0, f"ERR:{exc}", generation_id, is_vlm_call=True,
            )


class HeteroAsyncDualBackend(System2Backend):
    """(c) Hybrid Heterogeneous System 2:
    - Initial semantic anchor (+ high-ambiguity escalation): qwen3-vl-4b-instruct (148:8000)
      using UITARSAdapter(coordinate_mode="normalized") + structured scene JSON.
    - Fast async System 2 replanner (~0.14s): qwen4-basalt (127.0.0.1:18080, --vision off)
      driven by Visual-to-Text Descriptor + RCR residual state.
    """

    backend_name = "hetero_async_dual"

    BASALT_SYSTEM_PROMPT = (
        "You are System-2 fast spatial replanner for a real-time tabletop robot.\n"
        "All coordinates are ALREADY normalized integers/floats in [0, 1000] scale "
        "(0,0=top-left, 1000,1000=bottom-right). NEVER divide by image dimensions.\n"
        "Given detected color blobs, eef_uv_1000, previous semantic anchor, velocity, and RCR history, "
        "select the updated target coordinates.\n"
        'Reply ONLY with valid JSON: {"red_uv":[x,y],"green_uv":[x,y],"switch_uv":null}'
    )

    def __init__(
        self,
        vlm_url: str = DEFAULT_VLM_URL,
        vlm_model: str = DEFAULT_VLM_MODEL,
        basalt_url: str = DEFAULT_BASALT_URL,
        basalt_model: str = DEFAULT_BASALT_MODEL,
    ):
        self.vlm_anchor = Qwen3VLStandardBackend(base_url=vlm_url, model=vlm_model)
        self.uitars = UITARSQwen3VLBackend(base_url=vlm_url, model=vlm_model)
        self.basalt_client = _HTTPChatClient(basalt_url, basalt_model, timeout_s=10.0, max_concurrency=4)
        self._anchored = False

    def reset(self) -> None:
        self._anchored = False

    def query(self, qobs: S2QueryObservation, generation_id: int = 0) -> S2GroundingResult:
        descriptor, ambiguous = build_visual_to_text_descriptor(qobs)

        # Initial semantic anchor via qwen3-vl-4b-instruct (UITARS + JSON scene anchor)
        if qobs.is_anchor or not self._anchored:
            res = self.vlm_anchor.query(qobs, generation_id=generation_id)
            if res.ok:
                self._anchored = True
                res.backend_used = "qwen3_vl_4b_anchor"
                return res
            # Fallback to UITARS normalized prompt if JSON failed
            res_ui = self.uitars.query(qobs, generation_id=generation_id)
            if res_ui.ok:
                self._anchored = True
                res_ui.backend_used = "qwen3_vl_4b_uitars_anchor"
            return res_ui

        # Fast ~0.14s System 2 replanner via qwen4-basalt (Visual-to-Text descriptor)
        try:
            text, dt, p_tok, c_tok = self.basalt_client.chat(
                messages=[
                    {"role": "system", "content": self.BASALT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Instruction: {qobs.instruction}\nState: {descriptor}"},
                ],
                max_tokens=72,
                temperature=0.0,
                extra_body={"reasoning_effort": "none"},
            )
            uvs = _parse_json_uv_fields(text)
            red_uv = uvs["red_uv"] if uvs["red_uv"] is not None else qobs.prev_red_uv
            green_uv = uvs["green_uv"] if uvs["green_uv"] is not None else qobs.prev_green_uv
            switch_uv = uvs["switch_uv"] if uvs["switch_uv"] is not None else qobs.prev_switch_uv
            if red_uv is not None or switch_uv is not None:
                return self._uv_to_result(
                    qobs, "qwen4_basalt_fast", red_uv, green_uv, switch_uv,
                    dt, p_tok, c_tok, text, generation_id, is_vlm_call=False,
                )
        except Exception:
            pass

        # Graceful fallback if descriptor was ambiguous or basalt parse failed: VLM visual re-anchor
        if ambiguous:
            res_fb = self.vlm_anchor.query(qobs, generation_id=generation_id)
            res_fb.backend_used = "qwen3_vl_4b_escalated"
            return res_fb
        return self._uv_to_result(
            qobs, "qwen4_basalt_fast", qobs.prev_red_uv, qobs.prev_green_uv, qobs.prev_switch_uv,
            0.0, 0, 0, "fallback_prev_anchor", generation_id, is_vlm_call=False,
        )


def create_system2_backend(
    backend_name: str,
    vlm_url: str = DEFAULT_VLM_URL,
    vlm_model: str = DEFAULT_VLM_MODEL,
    basalt_url: str = DEFAULT_BASALT_URL,
    basalt_model: str = DEFAULT_BASALT_MODEL,
) -> System2Backend:
    if backend_name in {"qwen3_vl_4b", "full_async_dual"}:
        return Qwen3VLStandardBackend(base_url=vlm_url, model=vlm_model)
    if backend_name in {"qwen3_vl_4b_uitars", "uitars"}:
        return UITARSQwen3VLBackend(base_url=vlm_url, model=vlm_model)
    if backend_name == "hetero_async_dual":
        return HeteroAsyncDualBackend(
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            basalt_url=basalt_url,
            basalt_model=basalt_model,
        )
    raise ValueError(f"Unknown System 2 backend: {backend_name}")
