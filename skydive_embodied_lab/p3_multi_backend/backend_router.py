#!/usr/bin/env python3
"""Pluggable low-latency multi-backend router for Robot-Use Agents (RUAs).

Implements:
1. OpenAI-compatible multi-backend registry & presets:
   - Live lab endpoints: qwen3-vl-4b-instruct (148:8000), qwen4-basalt (149:18080),
     RoMA-27B (149:18100, concurrency=1 guarded).
   - Commercial & local presets: OpenAI, Anthropic/Claude, Google Gemini, DeepSeek,
     vLLM (APC), SGLang (RadixAttention), Ollama.
2. KV-cache / prefix-caching friendly prompt layout (static invariant system prefix
   before dynamic observation/residual tail).
3. Three toggleable inference optimizations:
   (a) Frame-diff novelty gate (MAD + patch-max check; skips redundant inference).
   (b) PyRUA-style Residual Context Compression (RCR) vs unbounded raw image history.
   (c) localdive-inspired Fast-Slow confidence / logprob routing (4B fast default with
       escalation to 35B qwen4-basalt or 27B slow model on low-confidence/parse-fail/stall).
4. Streaming TTFT, P50/P95 latency, token usage, and logprob confidence telemetry.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class BackendConfig:
    """Configuration for one OpenAI-compatible or preset LLM/VLM endpoint."""

    name: str
    base_url: str
    model: str
    api_key_env: str = ""
    api_key: str = ""
    vision_capable: Optional[bool] = None  # None => auto-probe /v1/models
    max_concurrency: int = 8
    timeout_s: float = 60.0
    max_tokens: int = 96
    temperature: float = 0.0
    extra_body: Dict[str, Any] = field(default_factory=dict)
    supports_logprobs: Optional[bool] = None
    stream: bool = True
    notes: str = ""


PROVIDER_PRESETS: Dict[str, BackendConfig] = {
    # --- Live 148/149 lab backends ---
    "qwen3-vl-4b": BackendConfig(
        name="qwen3-vl-4b",
        base_url="http://10.19.138.148:8000/v1",
        model="qwen3-vl-4b-instruct",
        vision_capable=True,
        max_concurrency=4,
        max_tokens=96,
        supports_logprobs=False,
        notes="Live 148 fast vision+text pointer/action model",
    ),
    "qwen4-basalt": BackendConfig(
        name="qwen4-basalt",
        base_url="http://127.0.0.1:18080/v1",
        model="qwen4-basalt",
        vision_capable=False,  # server started without --vision; auto-bridged via state/RCR
        max_concurrency=2,
        max_tokens=128,
        extra_body={"reasoning_effort": "none"},
        supports_logprobs=True,
        notes="Live 149 Qwen4-35B-A3B-NVFP4 (text reasoner / System-2 escalator)",
    ),
    "roma-27b": BackendConfig(
        name="roma-27b",
        base_url="http://127.0.0.1:18100/v1",
        model="h-siyuan/RoMA-27B",
        vision_capable=True,
        max_concurrency=1,  # strict polite concurrency=1 lock
        timeout_s=90.0,
        max_tokens=128,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        supports_logprobs=True,
        notes="Live 149 RoMA-27B (vLLM, strict concurrency=1)",
    ),
    # --- Commercial & OSS engine presets ---
    "openai": BackendConfig(
        name="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        vision_capable=True,
        supports_logprobs=True,
        notes="OpenAI Chat Completions preset",
    ),
    "claude": BackendConfig(
        name="claude",
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4-20250514",
        api_key_env="ANTHROPIC_API_KEY",
        vision_capable=True,
        supports_logprobs=False,
        notes="Anthropic OpenAI-compatible / messages bridge preset",
    ),
    "gemini": BackendConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        api_key_env="GEMINI_API_KEY",
        vision_capable=True,
        supports_logprobs=False,
        notes="Google Gemini OpenAI-compatible endpoint preset",
    ),
    "deepseek": BackendConfig(
        name="deepseek",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        api_key_env="DEEPSEEK_API_KEY",
        vision_capable=False,
        supports_logprobs=True,
        notes="DeepSeek text/reasoning API preset",
    ),
    "vllm": BackendConfig(
        name="vllm",
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        vision_capable=True,
        supports_logprobs=True,
        notes="Local vLLM with Automatic Prefix Caching (APC)",
    ),
    "sglang": BackendConfig(
        name="sglang",
        base_url="http://127.0.0.1:30000/v1",
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        vision_capable=True,
        supports_logprobs=True,
        notes="Local SGLang with RadixAttention KV-tree prefix reuse",
    ),
    "ollama": BackendConfig(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5vl:7b",
        vision_capable=True,
        supports_logprobs=False,
        notes="Local Ollama OpenAI-compatible preset",
    ),
}


def get_preset(name: str, **overrides: Any) -> BackendConfig:
    """Return a copy of a named provider preset with optional field overrides."""
    if name not in PROVIDER_PRESETS:
        raise KeyError(f"Unknown backend preset '{name}'. Available: {sorted(PROVIDER_PRESETS)}")
    base = PROVIDER_PRESETS[name]
    data = {
        "name": base.name,
        "base_url": base.base_url,
        "model": base.model,
        "api_key_env": base.api_key_env,
        "api_key": base.api_key,
        "vision_capable": base.vision_capable,
        "max_concurrency": base.max_concurrency,
        "timeout_s": base.timeout_s,
        "max_tokens": base.max_tokens,
        "temperature": base.temperature,
        "extra_body": dict(base.extra_body),
        "supports_logprobs": base.supports_logprobs,
        "stream": base.stream,
        "notes": base.notes,
    }
    data.update({k: v for k, v in overrides.items() if v is not None})
    return BackendConfig(**data)


@dataclass
class RouterOptions:
    """Toggleable serving, compression, and routing optimizations."""

    enable_frame_diff: bool = False
    frame_diff_mad_thresh: float = 0.008  # normalized [0, 1] mean abs diff
    frame_diff_patch_thresh: float = 0.04  # max 8x8 patch MAD
    frame_diff_max_consecutive_skips: int = 2

    enable_rcr: bool = True
    uncompressed_history_frames: int = 3  # raw historical images kept when enable_rcr=False
    rcr_window: int = 5  # compressed residual lines kept when enable_rcr=True

    enable_fast_slow: bool = False
    conf_threshold: float = 0.65
    escalate_on_parse_fail: bool = True
    escalate_on_miss_streak: int = 1
    escalate_on_complex_stage: bool = False

    prefix_cache_stable: bool = True  # keeps system prompt invariant for RadixAttention/APC


@dataclass
class CallTelemetry:
    backend_used: str
    ttft_s: float
    total_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    confidence: float
    logprob_mean: Optional[float]
    raw_text: str
    parsed_action: Optional[Dict[str, Any]]
    parse_ok: bool
    skipped_by_frame_diff: bool = False
    escalated: bool = False
    escalation_reason: str = ""
    frame_diff_mad: float = 1.0


class FrameDiffGate:
    """Detects near-duplicate frames to skip redundant VLM inference."""

    def __init__(self, mad_thresh: float = 0.008, patch_thresh: float = 0.04, max_skips: int = 2):
        self.mad_thresh = mad_thresh
        self.patch_thresh = patch_thresh
        self.max_skips = max_skips
        self._prev_small: Optional[np.ndarray] = None
        self._prev_stage: Optional[int] = None
        self._consec_skips = 0

    def reset(self) -> None:
        self._prev_small = None
        self._prev_stage = None
        self._consec_skips = 0

    def check(self, img: Image.Image, stage: int, force_refresh: bool = False) -> Tuple[bool, float, float]:
        """Return (should_skip, mad, max_patch_mad)."""
        small = np.asarray(img.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
        if self._prev_small is None or force_refresh or (self._prev_stage is not None and stage != self._prev_stage):
            self._prev_small = small
            self._prev_stage = stage
            self._consec_skips = 0
            return False, 1.0, 1.0
        diff = np.abs(small - self._prev_small)
        mad = float(diff.mean())
        # 8x8 patch grid max diff to catch tiny moving targets that barely shift global MAD
        patches = diff.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3, 4))
        max_patch = float(patches.max())
        if mad < self.mad_thresh and max_patch < self.patch_thresh and self._consec_skips < self.max_skips:
            self._consec_skips += 1
            return True, mad, max_patch
        self._prev_small = small
        self._prev_stage = stage
        self._consec_skips = 0
        return False, mad, max_patch


class ResidualContextBuffer:
    """PyRUA-style Residual Contextual Reasoning (RCR) history compressor.

    Maintains:
    - When enable_rcr=True: only the LATEST screenshot + concise line-level semantic
      residual annotations (# t=... | act=... | outcome=... | vel_est=...)
    - When enable_rcr=False: a multi-turn rolling window of raw historical screenshots
      (emulating naive uncompressed CUA history).
    """

    def __init__(self, enable_rcr: bool = True, rcr_window: int = 5, raw_window: int = 3):
        self.enable_rcr = enable_rcr
        self.rcr_window = rcr_window
        self.raw_window = raw_window
        self.entries: List[Dict[str, Any]] = []
        self.raw_frames: List[Tuple[str, str]] = []  # (b64_png, caption)

    def reset(self) -> None:
        self.entries.clear()
        self.raw_frames.clear()

    def record(
        self,
        sim_t: float,
        stage: int,
        action: Dict[str, Any],
        hit: Optional[bool],
        pred_xy: Optional[Tuple[float, float]] = None,
        img_b64: Optional[str] = None,
    ) -> None:
        vx, vy = 0.0, 0.0
        if pred_xy is not None:
            for prev in reversed(self.entries):
                if prev.get("pred_xy") is not None and sim_t > prev["t"] + 1e-4:
                    dt = sim_t - prev["t"]
                    vx = (pred_xy[0] - prev["pred_xy"][0]) / dt
                    vy = (pred_xy[1] - prev["pred_xy"][1]) / dt
                    break
        self.entries.append(
            {
                "t": round(sim_t, 2),
                "stage": stage,
                "action": action,
                "hit": hit,
                "pred_xy": pred_xy,
                "vel": (round(vx, 1), round(vy, 1)),
            }
        )
        if not self.enable_rcr and img_b64 is not None:
            self.raw_frames.append((img_b64, f"hist t={sim_t:.2f}s stage={stage} act={action}"))
            if len(self.raw_frames) > self.raw_window:
                self.raw_frames = self.raw_frames[-self.raw_window :]

    def recent_misses(self) -> int:
        cnt = 0
        for e in reversed(self.entries):
            if e["hit"] is False:
                cnt += 1
            else:
                break
        return cnt

    def format_rcr_lines(self) -> str:
        if not self.entries:
            return "# residual_state: init (no prior actions)"
        tail = self.entries[-self.rcr_window :]
        lines = []
        for e in tail:
            act = e["action"]
            kind = act.get("kind", "click")
            if kind == "click":
                px, py = e["pred_xy"] if e["pred_xy"] else (act.get("x", 0), act.get("y", 0))
                astr = f"click_norm({px:.0f},{py:.0f})"
            elif kind == "drag":
                px, py = e["pred_xy"] if e["pred_xy"] else (act.get("x1", 0), act.get("y1", 0))
                astr = f"drag_norm({px:.0f},{py:.0f}->goal)"
            elif kind == "key":
                astr = f"key({act.get('key', 'space')})"
            else:
                astr = kind
            res = "HIT" if e["hit"] is True else ("MISS" if e["hit"] is False else "OBS")
            vx, vy = e["vel"]
            lines.append(f"# t={e['t']:.2f}s s={e['stage']} {astr} -> {res} vel_norm=({vx:+.0f},{vy:+.0f})/s")
        return "\n".join(lines)


def encode_image_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def summarize_image_for_text_model(
    img: Image.Image,
    visual_state_hint: Optional[Dict[str, Any]] = None,
    grid_w: int = 16,
    grid_h: int = 12,
) -> str:
    """Compact visual-to-text descriptor for text-only backends (e.g. qwen4-basalt without --vision).

    Extracts dominant color-blob centroids in 0-1000 normalized coordinates plus any
    fast-tier visual detection candidates and kinematic residual metadata.
    """
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    blobs = []
    color_defs = [
        ("red_target", (r > 165) & (g < 100) & (b < 100)),
        ("green_bin", (g > 130) & (r < 95) & (b < 120)),
        ("blue_marker", (b > 155) & (r < 95) & (g < 140)),
        ("amber_key", (r > 180) & (g > 120) & (b < 80)),
    ]
    for label, mask in color_defs:
        ys, xs = np.nonzero(mask)
        if len(xs) >= 12:
            nx = float(xs.mean()) * 1000.0 / w
            ny = float(ys.mean()) * 1000.0 / h
            blobs.append(f"{label}@({nx:.0f},{ny:.0f},px={len(xs)})")
    parts = [f"image_size={w}x{h}", "detected_blobs=[" + (", ".join(blobs) if blobs else "none") + "]"]
    if visual_state_hint:
        parts.append("hint=" + json.dumps(visual_state_hint, separators=(",", ":")))
    return " | ".join(parts)


class OpenAIBackendClient:
    """Thread-safe OpenAI-compatible HTTP client with streaming TTFT and semaphore control."""

    def __init__(self, cfg: BackendConfig):
        self.cfg = cfg
        self._sem = threading.Semaphore(max(1, cfg.max_concurrency))
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._probed = False
        if cfg.vision_capable is None:
            self._probe_capabilities()

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self.cfg.api_key or (os.environ.get(self.cfg.api_key_env, "") if self.cfg.api_key_env else "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _probe_capabilities(self) -> None:
        if self._probed:
            return
        self._probed = True
        try:
            req = urllib.request.Request(
                self.cfg.base_url.rstrip("/") + "/models",
                headers=self._headers(),
                method="GET",
            )
            with self._opener.open(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("data", []):
                if item.get("id") == self.cfg.model:
                    arch = item.get("architecture") or {}
                    mods = arch.get("input_modalities")
                    if isinstance(mods, list):
                        self.cfg.vision_capable = "image" in mods or "vision" in mods
                    break
        except Exception:
            pass
        if self.cfg.vision_capable is None:
            self.cfg.vision_capable = True

    def chat(
        self,
        messages: List[Dict[str, Any]],
        want_logprobs: bool = True,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "messages": messages,
            "stream": self.cfg.stream,
        }
        if self.cfg.stream:
            payload["stream_options"] = {"include_usage": True}
        if want_logprobs and self.cfg.supports_logprobs is not False:
            payload["logprobs"] = True
            payload["top_logprobs"] = 3
        if self.cfg.extra_body:
            payload.update(self.cfg.extra_body)

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        data_bytes = json.dumps(payload).encode("utf-8")

        with self._sem:
            req = urllib.request.Request(url, data=data_bytes, headers=self._headers(), method="POST")
            t0 = time.perf_counter()
            if not self.cfg.stream:
                with self._opener.open(req, timeout=self.cfg.timeout_s) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                total_s = time.perf_counter() - t0
                ch = obj["choices"][0]
                msg = ch["message"]
                text = msg.get("content") or msg.get("reasoning") or ""
                usage = obj.get("usage") or {}
                lp_info = ch.get("logprobs")
                mean_lp, conf = _extract_logprob_confidence(lp_info)
                timings = obj.get("timings") or {}
                ttft_s = float(timings.get("ttft_s", total_s))
                return {
                    "text": text,
                    "ttft_s": ttft_s,
                    "total_s": total_s,
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "total_tokens": int(usage.get("total_tokens", 0)),
                    "logprob_mean": mean_lp,
                    "logprob_conf": conf,
                }

            ttft_s: Optional[float] = None
            text_parts: List[str] = []
            reasoning_parts: List[str] = []
            logprob_vals: List[float] = []
            margins: List[float] = []
            usage: Dict[str, Any] = {}
            timings: Dict[str, Any] = {}

            with self._opener.open(req, timeout=self.cfg.timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data: "):
                        continue
                    body = line[6:]
                    if body == "[DONE]":
                        break
                    chunk = json.loads(body)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("timings"):
                        timings = chunk["timings"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    delta = c0.get("delta") or {}
                    tok_txt = delta.get("content")
                    r_txt = delta.get("reasoning")
                    if tok_txt:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        text_parts.append(tok_txt)
                    elif r_txt:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        reasoning_parts.append(r_txt)
                    lp_chunk = c0.get("logprobs")
                    if lp_chunk and isinstance(lp_chunk.get("content"), list):
                        for item in lp_chunk["content"]:
                            if "logprob" in item and item["logprob"] is not None:
                                logprob_vals.append(float(item["logprob"]))
                            tops = item.get("top_logprobs") or []
                            if len(tops) >= 2:
                                margins.append(float(tops[0]["logprob"]) - float(tops[1]["logprob"]))

            total_s = time.perf_counter() - t0
            if ttft_s is None:
                ttft_s = float(timings.get("ttft_s", total_s))
            elif "ttft_s" in timings and len(text_parts) <= 1:
                ttft_s = float(timings["ttft_s"])

            text = "".join(text_parts).strip() or "".join(reasoning_parts).strip()
            mean_lp = float(np.mean(logprob_vals)) if logprob_vals else None
            if logprob_vals:
                lp_prob = float(math.exp(max(-10.0, mean_lp)))
                if margins:
                    margin_prob = float(1.0 / (1.0 + math.exp(-np.mean(margins))))
                    conf = 0.6 * lp_prob + 0.4 * margin_prob
                else:
                    conf = lp_prob
            else:
                conf = None

            ptok = int(usage.get("prompt_tokens", 0))
            ctok = int(usage.get("completion_tokens", max(1, len(text) // 4)))
            ttok = int(usage.get("total_tokens", ptok + ctok))
            return {
                "text": text,
                "ttft_s": ttft_s,
                "total_s": total_s,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "total_tokens": ttok,
                "logprob_mean": mean_lp,
                "logprob_conf": conf,
            }


def _extract_logprob_confidence(lp_info: Any) -> Tuple[Optional[float], Optional[float]]:
    if not lp_info or not isinstance(lp_info.get("content"), list):
        return None, None
    vals = [float(x["logprob"]) for x in lp_info["content"] if x.get("logprob") is not None]
    if not vals:
        return None, None
    mean_lp = float(np.mean(vals))
    return mean_lp, float(math.exp(max(-10.0, mean_lp)))


def parse_cua_action(text: str, width: int, height: int) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Parse CUA JSON action (0-1000 normalized coords -> pixel coords) plus optional self-confidence."""
    if not text:
        return None, None
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    obj = None
    m = re.search(r"\{[^{}]*\}", cleaned, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None

    self_conf: Optional[float] = None
    if isinstance(obj, dict):
        if "conf" in obj:
            try:
                self_conf = float(np.clip(float(obj["conf"]), 0.0, 1.0))
            except Exception:
                pass
        kind = str(obj.get("kind", "")).lower().strip()
        if not kind:
            if "x1" in obj and "x2" in obj:
                kind = "drag"
            elif "key" in obj:
                kind = "key"
            elif "x" in obj and "y" in obj:
                kind = "click"
        if kind == "key" and "key" in obj:
            return {"kind": "key", "key": str(obj["key"]).lower().strip()}, self_conf
        if kind == "drag" and all(k in obj for k in ("x1", "y1", "x2", "y2")):
            try:
                x1 = _norm_to_px(float(obj["x1"]), width)
                y1 = _norm_to_px(float(obj["y1"]), height)
                x2 = _norm_to_px(float(obj["x2"]), width)
                y2 = _norm_to_px(float(obj["y2"]), height)
                return {"kind": "drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2}, self_conf
            except Exception:
                return None, self_conf
        if kind == "click" and "x" in obj and "y" in obj:
            try:
                x = _norm_to_px(float(obj["x"]), width)
                y = _norm_to_px(float(obj["y"]), height)
                return {"kind": "click", "x": x, "y": y}, self_conf
            except Exception:
                return None, self_conf
        if kind == "noop":
            return {"kind": "noop"}, self_conf

    # Fallback regex pair
    m2 = re.search(r"(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)", cleaned)
    if m2:
        try:
            x = _norm_to_px(float(m2.group(1)), width)
            y = _norm_to_px(float(m2.group(2)), height)
            return {"kind": "click", "x": x, "y": y}, self_conf
        except Exception:
            pass
    return None, self_conf


def _norm_to_px(val: float, dim: int) -> float:
    if val <= 1000.0:
        val = val * dim / 1000.0
    return float(min(max(val, 0.0), dim - 1.0))


class BackendRouter:
    """Multi-backend RUA inference router with Frame-Diff, RCR, and Fast-Slow escalation."""

    STATIC_SYSTEM_PROMPT = (
        "You are a real-time Robot-Use Agent (RUA) controlling a robot via discrete CUA actions.\n"
        "Coordinate system: normalized 0-1000 (x=0 left, y=0 top).\n"
        "Output ONLY compact single-line JSON with NO prose:\n"
        '- click: {"kind":"click","x":500,"y":500,"conf":0.95}\n'
        '- drag:  {"kind":"drag","x1":400,"y1":400,"x2":700,"y2":300,"conf":0.90}\n'
        '- key:   {"kind":"key","key":"space","conf":0.99}'
    )

    def __init__(
        self,
        primary: BackendConfig,
        slow: Optional[BackendConfig] = None,
        options: Optional[RouterOptions] = None,
    ):
        self.primary_cfg = primary
        self.slow_cfg = slow
        self.opts = options or RouterOptions()
        self.primary = OpenAIBackendClient(primary)
        self.slow = OpenAIBackendClient(slow) if slow is not None else None
        self.frame_gate = FrameDiffGate(
            mad_thresh=self.opts.frame_diff_mad_thresh,
            patch_thresh=self.opts.frame_diff_patch_thresh,
            max_skips=self.opts.frame_diff_max_consecutive_skips,
        )
        self.rcr = ResidualContextBuffer(
            enable_rcr=self.opts.enable_rcr,
            rcr_window=self.opts.rcr_window,
            raw_window=self.opts.uncompressed_history_frames,
        )
        self._last_action: Optional[Dict[str, Any]] = None
        self.name = self._build_name()

    def _build_name(self) -> str:
        parts = [self.primary_cfg.name]
        if self.opts.enable_fast_slow and self.slow_cfg:
            parts.append(f"fast_slow->{self.slow_cfg.name}")
        if self.opts.enable_rcr:
            parts.append("rcr")
        else:
            parts.append("raw_hist")
        if self.opts.enable_frame_diff:
            parts.append("fdiff")
        return "+".join(parts)

    def reset_episode(self) -> None:
        self.frame_gate.reset()
        self.rcr.reset()
        self._last_action = None

    def record_outcome(
        self,
        sim_t: float,
        stage: int,
        action: Dict[str, Any],
        hit: Optional[bool],
        img: Optional[Image.Image] = None,
    ) -> None:
        pred_xy = None
        w, h = img.size if img is not None else (480, 480)
        if action.get("kind") == "click":
            pred_xy = (float(action["x"]) * 1000.0 / w, float(action["y"]) * 1000.0 / h)
        elif action.get("kind") == "drag":
            pred_xy = (float(action["x1"]) * 1000.0 / w, float(action["y1"]) * 1000.0 / h)
        b64 = encode_image_b64(img) if (img is not None and not self.opts.enable_rcr) else None
        self.rcr.record(sim_t=sim_t, stage=stage, action=action, hit=hit, pred_xy=pred_xy, img_b64=b64)

    def _build_messages(
        self,
        client: OpenAIBackendClient,
        img: Image.Image,
        instruction: str,
        sim_t: float,
        stage: int,
        img_b64: Optional[str] = None,
        visual_hint: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        sys_text = self.STATIC_SYSTEM_PROMPT
        if not self.opts.prefix_cache_stable:
            # Deliberately break prefix cache when testing ablation
            sys_text = f"[t={sim_t:.3f} step={len(self.rcr.entries)}] " + sys_text

        rcr_block = self.rcr.format_rcr_lines() if self.opts.enable_rcr else ""
        tail_text = f"Task: {instruction}\nState: sim_t={sim_t:.2f}s, stage={stage}"
        if rcr_block:
            tail_text += f"\nResidual history:\n{rcr_block}"

        if client.cfg.vision_capable:
            b64 = img_b64 or encode_image_b64(img)
            content: List[Dict[str, Any]] = []
            if not self.opts.enable_rcr and self.rcr.raw_frames:
                for prev_b64, cap in self.rcr.raw_frames:
                    content.append({"type": "text", "text": cap})
                    content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + prev_b64}})
            content.append({"type": "text", "text": tail_text})
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
            return [{"role": "system", "content": sys_text}, {"role": "user", "content": content}]

        # Text-only bridge (e.g. qwen4-basalt started without --vision)
        scene_desc = summarize_image_for_text_model(img, visual_state_hint=visual_hint)
        full_user = tail_text + f"\nVisual-to-Text Bridge: {scene_desc}"
        return [{"role": "system", "content": sys_text}, {"role": "user", "content": full_user}]

    def _compute_confidence(
        self,
        res: Dict[str, Any],
        parsed: Optional[Dict[str, Any]],
        self_conf: Optional[float],
    ) -> float:
        if parsed is None:
            return 0.0
        if res.get("logprob_conf") is not None:
            base = float(res["logprob_conf"])
            if self_conf is not None:
                return 0.7 * base + 0.3 * self_conf
            return base
        # Fallback when endpoint (like 148:8000) does not emit logprobs
        base = self_conf if self_conf is not None else 0.85
        misses = self.rcr.recent_misses()
        if misses > 0:
            base *= max(0.25, 1.0 - 0.35 * misses)
        return float(np.clip(base, 0.0, 1.0))

    def predict(
        self,
        img: Image.Image,
        instruction: str,
        sim_t: float,
        stage: int,
        complex_stage: bool = False,
        force_refresh: bool = False,
    ) -> CallTelemetry:
        w, h = img.size

        # (a) Frame-diff novelty gate
        if self.opts.enable_frame_diff and self._last_action is not None:
            skip, mad, _ = self.frame_gate.check(img, stage=stage, force_refresh=force_refresh)
            if skip:
                return CallTelemetry(
                    backend_used="frame_diff_cache",
                    ttft_s=0.0,
                    total_s=0.001,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    confidence=0.95,
                    logprob_mean=None,
                    raw_text="[frame_diff_reuse]",
                    parsed_action=dict(self._last_action),
                    parse_ok=True,
                    skipped_by_frame_diff=True,
                    frame_diff_mad=mad,
                )
        else:
            mad = 1.0

        b64 = encode_image_b64(img) if (self.primary.cfg.vision_capable or (self.slow and self.slow.cfg.vision_capable)) else None
        msgs = self._build_messages(self.primary, img, instruction, sim_t, stage, img_b64=b64)
        res = self.primary.chat(msgs)
        parsed, self_conf = parse_cua_action(res["text"], w, h)
        conf = self._compute_confidence(res, parsed, self_conf)

        # (c) localdive-inspired Fast-Slow confidence / miss escalation
        escalate_reason = ""
        if self.opts.enable_fast_slow and self.slow is not None:
            if parsed is None and self.opts.escalate_on_parse_fail:
                escalate_reason = "parse_fail"
            elif self.rcr.recent_misses() >= self.opts.escalate_on_miss_streak:
                escalate_reason = f"miss_streak={self.rcr.recent_misses()}"
            elif conf < self.opts.conf_threshold:
                escalate_reason = f"low_conf={conf:.2f}"
            elif complex_stage and self.opts.escalate_on_complex_stage:
                escalate_reason = "complex_stage"

        if escalate_reason and self.slow is not None:
            hint = {
                "fast_pred": parsed,
                "fast_raw": res["text"][:100],
                "escalation_reason": escalate_reason,
                "fast_latency_s": round(res["total_s"], 3),
            }
            slow_msgs = self._build_messages(
                self.slow,
                img,
                instruction + " (Verify target & compensate for motion lead if moving)",
                sim_t,
                stage,
                img_b64=b64,
                visual_hint=hint,
            )
            slow_res = self.slow.chat(slow_msgs)
            slow_parsed, slow_self_conf = parse_cua_action(slow_res["text"], w, h)
            slow_conf = self._compute_confidence(slow_res, slow_parsed, slow_self_conf)
            final_action = slow_parsed if slow_parsed is not None else parsed
            self._last_action = final_action
            return CallTelemetry(
                backend_used=f"{self.primary_cfg.name}->{self.slow_cfg.name}",
                ttft_s=res["ttft_s"] + slow_res["ttft_s"],
                total_s=res["total_s"] + slow_res["total_s"],
                prompt_tokens=res["prompt_tokens"] + slow_res["prompt_tokens"],
                completion_tokens=res["completion_tokens"] + slow_res["completion_tokens"],
                total_tokens=res["total_tokens"] + slow_res["total_tokens"],
                confidence=slow_conf if slow_parsed is not None else conf,
                logprob_mean=slow_res["logprob_mean"],
                raw_text=slow_res["text"],
                parsed_action=final_action,
                parse_ok=final_action is not None,
                escalated=True,
                escalation_reason=escalate_reason,
                frame_diff_mad=mad,
            )

        self._last_action = parsed
        return CallTelemetry(
            backend_used=self.primary_cfg.name,
            ttft_s=res["ttft_s"],
            total_s=res["total_s"],
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            total_tokens=res["total_tokens"],
            confidence=conf,
            logprob_mean=res["logprob_mean"],
            raw_text=res["text"],
            parsed_action=parsed,
            parse_ok=parsed is not None,
            frame_diff_mad=mad,
        )
