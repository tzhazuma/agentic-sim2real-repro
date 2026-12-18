#!/usr/bin/env python3
"""Pre-Gate Heterogeneous Multi-Backend Router (P3 v2).

Solves P3 v1's synchronous retry-after-miss bottleneck (T_fast + T_slow) by introducing
a sub-5ms PreGateClassifier BEFORE calling any LLM:

  - SKIP (~1 ms): near-duplicate settled static frames (frame-diff novelty gate).
  - FAST PATH (~0.14 s): clean, tracked dynamic frames route DIRECTLY to
    `qwen4-basalt` (127.0.0.1:18080, text-only --vision off) via Visual-to-Text
    features + Residual Context Compression (RCR) + kinematic velocity/lead hint.
    Zero preceding 4B call!
  - SLOW ANCHOR PATH (~0.9-1.2 s): ONLY step-0 semantic grounding, stage switches,
    or high-ambiguity/occlusion/miss-recovery frames route to `qwen3-vl-4b-instruct`
    (148:8000) using a localdive-style `UITARSAdapter` (0-1000 normalized coords).

Also includes `SyncRetryAfterMissRouter` wrapping P3 v1's synchronous cascade for
direct side-by-side comparison.
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

# Import Phase-1 primitives read-only from parent directory
_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from backend_router import (  # noqa: E402
    BackendConfig,
    BackendRouter,
    CallTelemetry,
    FrameDiffGate,
    OpenAIBackendClient,
    ResidualContextBuffer,
    RouterOptions,
    encode_image_b64,
    get_preset,
    parse_cua_action,
)


# ---------------------------------------------------------------------------
# localdive-style UITARSAdapter (0-1000 normalized coordinates)
# ---------------------------------------------------------------------------

class UITARSAdapter:
    """Prompt builder and parser modeled on localdive's UITARSAdapter (0-1000 normalized).

    Accepts UI-TARS action expressions:
      - Action: click(point='<point>x y</point>') or click(point="x y")
      - Action: drag(start_point='<point>x1 y1</point>', end_point='<point>x2 y2</point>')
      - Action: press(key='space')
    as well as NanoSkydive single-line verbs (`click x y`, `drag x1 y1 x2 y2`) and JSON.
    """

    coordinate_mode: str = "normalized"

    @staticmethod
    def build_prompt(instruction: str, allow_drag: bool = True, allow_key: bool = True) -> str:
        actions = ["click(point='<point>x y</point>')"]
        if allow_drag:
            actions.append("drag(start_point='<point>x1 y1</point>', end_point='<point>x2 y2</point>')")
        if allow_key:
            actions.append("press(key='space')")
        action_space = "\n".join(actions)
        return (
            "You are a GUI/Robot grounding agent. Output ONLY one single-line Action and NO prose.\n"
            "Coordinates MUST be 0-1000 normalized (0=left/top, 1000=right/bottom).\n"
            f"## Action Space\n{action_space}\n"
            f"## Instruction\n{instruction}\n"
            "## Output Format\nAction: ..."
        )

    @staticmethod
    def _norm_to_px(val: float, dim: int) -> float:
        # 0-1000 normalized -> pixel coordinate
        px = float(val) * float(dim) / 1000.0
        return float(min(max(px, 0.0), float(dim - 1)))

    @classmethod
    def parse(cls, text: str, width: int, height: int) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        if not text:
            return None, None
        cleaned = text.strip()
        tail = cleaned.split("Action:")[-1].strip() if "Action:" in cleaned else cleaned
        first_line = tail.splitlines()[0].strip() if tail else ""

        # 1. Press / key action: press(key='space') or key("enter")
        m_key = re.search(r"(?:press|key)\s*\(\s*(?:key\s*=\s*)?['\"]([A-Za-z0-9_+-]+)['\"]", first_line, re.I)
        if m_key:
            return {"kind": "key", "key": m_key.group(1).lower()}, 0.92

        # 2. Drag action with start_point / end_point or 4 numbers
        m_drag = re.search(r"drag\s*\((.*)\)", first_line, re.I)
        if m_drag:
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m_drag.group(1))]
            if len(nums) >= 4:
                return {
                    "kind": "drag",
                    "x1": cls._norm_to_px(nums[0], width),
                    "y1": cls._norm_to_px(nums[1], height),
                    "x2": cls._norm_to_px(nums[2], width),
                    "y2": cls._norm_to_px(nums[3], height),
                }, 0.90

        # 3. Click / left_single / point action: click(point='<point>x y</point>')
        m_click = re.search(r"(?:click|left_single|point|hover)\s*\((.*)\)", first_line, re.I)
        if m_click:
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m_click.group(1))]
            if len(nums) == 2:
                return {
                    "kind": "click",
                    "x": cls._norm_to_px(nums[0], width),
                    "y": cls._norm_to_px(nums[1], height),
                }, 0.90
            if len(nums) == 4:
                cx = 0.5 * (nums[0] + nums[2])
                cy = 0.5 * (nums[1] + nums[3])
                return {
                    "kind": "click",
                    "x": cls._norm_to_px(cx, width),
                    "y": cls._norm_to_px(cy, height),
                }, 0.90

        # 4. Plain NanoSkydive verb line: drag X1 Y1 X2 Y2 or click X Y
        m_plain_drag = re.match(r"^drag\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", first_line, re.I)
        if m_plain_drag:
            vals = [float(m_plain_drag.group(i)) for i in range(1, 5)]
            return {
                "kind": "drag",
                "x1": cls._norm_to_px(vals[0], width),
                "y1": cls._norm_to_px(vals[1], height),
                "x2": cls._norm_to_px(vals[2], width),
                "y2": cls._norm_to_px(vals[3], height),
            }, 0.88

        m_plain_click = re.match(r"^(?:click|move|point)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", first_line, re.I)
        if m_plain_click:
            return {
                "kind": "click",
                "x": cls._norm_to_px(float(m_plain_click.group(1)), width),
                "y": cls._norm_to_px(float(m_plain_click.group(2)), height),
            }, 0.88

        # 5. Fallback to JSON / numeric pair parser (always treats <=1000 as normalized)
        return parse_cua_action(cleaned, width, height)


# ---------------------------------------------------------------------------
# Sub-5ms Visual Feature Extractor + PreGateClassifier
# ---------------------------------------------------------------------------

@dataclass
class BlobFeature:
    label: str
    nx: float
    ny: float
    area_frac: float
    min_dist_peer: float = 999.0


@dataclass
class PreGateDecision:
    route: str  # "skip" | "fast" | "slow_anchor"
    reason: str
    pregate_ms: float
    mad: float
    max_patch_mad: float
    ambiguity_score: float
    blobs: List[BlobFeature]
    tracked_target: Optional[str]
    vel_norm_per_s: Tuple[float, float]
    lead_xy_norm: Optional[Tuple[float, float]]
    scene_summary: str


def _downsample_rgb(img: Image.Image, target_side: int = 80) -> np.ndarray:
    """Sub-millisecond NumPy stride downsampling without Pillow allocation overhead."""
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    sh = max(1, h // target_side)
    sw = max(1, w // target_side)
    return arr[::sh, ::sw, :3]


def _extract_blobs_fast(small_arr: np.ndarray) -> List[BlobFeature]:
    """Extract color-clustered visual blobs in 0-1000 normalized coords in ~1 ms."""
    arr = small_arr.astype(np.int16)
    gh, gw = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c
    total_px = gh * gw

    masks: List[Tuple[str, np.ndarray, int]] = [
        ("red_target", (r > 155) & (g < 105) & (b < 105) & (sat > 60), 2),
        ("green_target", (g > 120) & (r < 105) & (b < 120) & (sat > 35), 2),
        ("blue_active", (b > 145) & (r < 105) & (g < 145) & (sat > 50), 2),
        # Pale pastel pads (NanoSkydive: ~94px diam on 512 => ~170px on 80x80)
        ("red_pad", (r > 200) & (g > 125) & (b > 120) & (r - g > 45) & (sat < 130), 35),
        ("green_pad", (g > 180) & (r > 115) & (b > 120) & (g - r > 30) & (sat < 110), 35),
        ("blue_pad", (b > 200) & (r > 125) & (g > 145) & (b - r > 45) & (sat < 120), 35),
    ]

    blobs: List[BlobFeature] = []
    for base_label, mask, min_px in masks:
        if int(mask.sum()) < min_px:
            continue
        labeled, n_comp = ndimage.label(mask)
        for cid in range(1, n_comp + 1):
            ys, xs = np.nonzero(labeled == cid)
            cnt = len(xs)
            if cnt < min_px:
                continue
            ny = (float(ys.mean()) + 0.5) * 1000.0 / gh
            nx = (float(xs.mean()) + 0.5) * 1000.0 / gw
            if ny < 45.0 and nx < 450.0 and cnt < 10:
                continue
            blobs.append(
                BlobFeature(
                    label=base_label,
                    nx=round(nx, 1),
                    ny=round(ny, 1),
                    area_frac=round(cnt / float(total_px), 4),
                )
            )

    # Compute peer distractor proximity for same-color or adjacent objects
    for i, bi in enumerate(blobs):
        dmin = 999.0
        for j, bj in enumerate(blobs):
            if i == j:
                continue
            d = math.hypot(bi.nx - bj.nx, bi.ny - bj.ny)
            if d < dmin:
                dmin = d
        bi.min_dist_peer = round(dmin, 1)
    return blobs


class PreGateClassifier:
    """Sub-5ms Pre-Gate routing classifier using frame-diff, velocity, ambiguity, and stage."""

    def __init__(
        self,
        mad_thresh: float = 0.008,
        patch_thresh: float = 0.04,
        max_skips: int = 2,
        ambiguity_dist_norm: float = 55.0,
        expected_fast_lat_s: float = 0.14,
        route_stage_switches_to_slow: bool = True,
    ):
        self.mad_thresh = mad_thresh
        self.patch_thresh = patch_thresh
        self.max_skips = max_skips
        self._prev_fdiff: Optional[np.ndarray] = None
        self._prev_fdiff_stage: Optional[int] = None
        self._consec_skips = 0
        self.ambiguity_dist_norm = ambiguity_dist_norm
        self.expected_fast_lat_s = expected_fast_lat_s
        self.route_stage_switches_to_slow = route_stage_switches_to_slow

        self._step_idx = 0
        self._prev_stage: Optional[int] = None
        self._prev_positions: Dict[str, Tuple[float, float, float]] = {}  # label -> (sim_t, nx, ny)
        self._velocities: Dict[str, Tuple[float, float]] = {}
        self._active_target_label: Optional[str] = None
        self._fast_miss_streak = 0
        self._last_route: Optional[str] = None

    def reset(self) -> None:
        self._prev_fdiff = None
        self._prev_fdiff_stage = None
        self._consec_skips = 0
        self._step_idx = 0
        self._prev_stage = None
        self._prev_positions.clear()
        self._velocities.clear()
        self._active_target_label = None
        self._fast_miss_streak = 0
        self._last_route = None

    def record_outcome(self, hit: Optional[bool], used_route: str) -> None:
        self._last_route = used_route
        if used_route == "fast":
            if hit is False:
                self._fast_miss_streak += 1
            elif hit is True:
                self._fast_miss_streak = 0
        elif used_route == "slow_anchor":
            # Reset fast miss streak after slow anchor recovery ran
            self._fast_miss_streak = 0

    def _fast_frame_diff(self, small_arr: np.ndarray, stage: int, force_refresh: bool) -> Tuple[bool, float, float]:
        """Sub-0.5ms MAD + 8x8 patch-max check on stride-downsampled frame."""
        # Crop/downsample to 64x64-compatible 56x56 or 64x64 grid
        f = small_arr[::2, ::2].astype(np.float32) * (1.0 / 255.0)
        if self._prev_fdiff is None or force_refresh or (self._prev_fdiff_stage is not None and stage != self._prev_fdiff_stage):
            self._prev_fdiff = f
            self._prev_fdiff_stage = stage
            self._consec_skips = 0
            return False, 1.0, 1.0
        diff = np.abs(f - self._prev_fdiff)
        mad = float(diff.mean())
        h8 = (diff.shape[0] // 8) * 8
        w8 = (diff.shape[1] // 8) * 8
        patches = diff[:h8, :w8].reshape(8, h8 // 8, 8, w8 // 8, 3).mean(axis=(1, 3, 4))
        max_patch = float(patches.max())
        if mad < self.mad_thresh and max_patch < self.patch_thresh and self._consec_skips < self.max_skips:
            self._consec_skips += 1
            return True, mad, max_patch
        self._prev_fdiff = f
        self._prev_fdiff_stage = stage
        self._consec_skips = 0
        return False, mad, max_patch

    def _infer_target_label(self, instruction: str, blobs: List[BlobFeature]) -> Optional[str]:
        inst = instruction.lower()
        # Priority matching for explicit task instructions
        if "press key" in inst:
            return None
        if "red" in inst and ("block" in inst or "object" in inst or "cube" in inst):
            if "blue pad" in inst or "green pad" in inst or "goal" in inst or "bin" in inst:
                pass
        # Pick primary source target mentioned first in instruction
        if "finger" in inst or "blue" in inst and "dock" in inst:
            return "blue_active"
        if "red" in inst and ("click" in inst or "drag" in inst or "grasp" in inst or "stage 0" in inst):
            return "red_target"
        if "green" in inst and ("bin" in inst or "goal" in inst or "circle" in inst or "pad" in inst):
            if "red" not in inst.split("to")[0]:
                return "green_target" if any(b.label == "green_target" for b in blobs) else "green_pad"
        if "red" in inst:
            return "red_target"
        if "green" in inst:
            return "green_target"
        if "blue" in inst:
            return "blue_active"
        return blobs[0].label if blobs else None

    def classify(
        self,
        img: Image.Image,
        instruction: str,
        sim_t: float,
        stage: int,
        time_scale: Optional[float] = None,
        has_last_action: bool = False,
        last_hit: Optional[bool] = None,
        force_slow: bool = False,
    ) -> PreGateDecision:
        t0 = time.perf_counter()

        stage_switched = self._prev_stage is not None and stage != self._prev_stage
        is_step0 = self._step_idx == 0

        small_arr = _downsample_rgb(img, target_side=80)

        # 1. Frame-diff novelty check (never skip step 0, stage switch, or post-miss)
        if has_last_action and not is_step0 and not stage_switched and last_hit is not False:
            should_skip, mad, max_patch = self._fast_frame_diff(small_arr, stage=stage, force_refresh=False)
        else:
            _, mad, max_patch = self._fast_frame_diff(small_arr, stage=stage, force_refresh=True)
            should_skip = False

        # 2. Sub-2ms color-blob extraction & velocity estimation
        blobs = _extract_blobs_fast(small_arr)
        target_label = self._infer_target_label(instruction, blobs)
        self._active_target_label = target_label

        # Update per-label centroid velocity in 0-1000 norm / sim_second
        best_by_label: Dict[str, BlobFeature] = {}
        counts_by_label: Dict[str, int] = {}
        for b in blobs:
            counts_by_label[b.label] = counts_by_label.get(b.label, 0) + 1
            if b.label not in best_by_label or b.area_frac > best_by_label[b.label].area_frac:
                best_by_label[b.label] = b

        for lbl, b in best_by_label.items():
            if lbl in self._prev_positions:
                pt, px, py = self._prev_positions[lbl]
                dt = sim_t - pt
                if 0.01 < dt <= 0.35:
                    vx = (b.nx - px) / dt
                    vy = (b.ny - py) / dt
                    if lbl in self._velocities:
                        ovx, ovy = self._velocities[lbl]
                        vx = 0.75 * vx + 0.25 * ovx
                        vy = 0.75 * vy + 0.25 * ovy
                    self._velocities[lbl] = (round(vx, 1), round(vy, 1))
                elif dt > 0.35:
                    # Chord over >0.35s on curved trajectory aliases; reset stale velocity
                    self._velocities[lbl] = (0.0, 0.0)
            self._prev_positions[lbl] = (sim_t, b.nx, b.ny)

        vel = self._velocities.get(target_label or "", (0.0, 0.0))
        eff_scale = float(time_scale) if time_scale is not None else 0.0
        lead_dt = self.expected_fast_lat_s * eff_scale

        lead_xy: Optional[Tuple[float, float]] = None
        if target_label and target_label in best_by_label:
            tb = best_by_label[target_label]
            lx = float(np.clip(tb.nx + vel[0] * lead_dt, 0.0, 1000.0))
            ly = float(np.clip(tb.ny + vel[1] * lead_dt, 0.0, 1000.0))
            lead_xy = (round(lx, 1), round(ly, 1))

        # 3. Compute ambiguity / occlusion score
        ambiguity = 0.0
        amb_reasons: List[str] = []
        is_key_stage = "press key" in instruction.lower()

        if not is_key_stage:
            if target_label is None or target_label not in best_by_label:
                ambiguity = max(ambiguity, 0.95)
                amb_reasons.append("target_missing_or_occluded")
            else:
                tb = best_by_label[target_label]
                if counts_by_label.get(target_label, 0) > 1:
                    ambiguity = max(ambiguity, 0.85)
                    amb_reasons.append(f"multi_{target_label}")
                if tb.min_dist_peer < self.ambiguity_dist_norm:
                    ambiguity = max(ambiguity, 0.80)
                    amb_reasons.append(f"near_distractor={tb.min_dist_peer:.0f}")

        # 4. Decide route: SKIP vs SLOW ANCHOR vs FAST PATH
        if should_skip and not force_slow:
            route = "skip"
            reason = f"frame_diff_static(mad={mad:.4f},patch={max_patch:.4f})"
        elif force_slow:
            route = "slow_anchor"
            reason = "forced_slow"
        elif is_step0:
            route = "slow_anchor"
            reason = "step0_semantic_grounding"
        elif stage_switched and self.route_stage_switches_to_slow and not is_key_stage:
            route = "slow_anchor"
            reason = f"stage_switch({self._prev_stage}->{stage})"
        elif self._fast_miss_streak >= 3:
            route = "slow_anchor"
            reason = f"fast_miss_recovery(streak={self._fast_miss_streak})"
        elif self._last_route == "slow_anchor" and not stage_switched and not is_key_stage and len(blobs) > 0:
            # Slow 4B anchor did not advance stage (e.g. target drifted during ~1s VLM call or wrong placement);
            # hand off directly to fast 35B tracker+reasoner rather than repeating slow 4B.
            route = "fast"
            reason = "slow_no_progress_handoff_to_fast"
        elif ambiguity >= 0.75:
            route = "slow_anchor"
            reason = ",".join(amb_reasons)
        else:
            route = "fast"
            reason = "clean_tracked_dynamic" if not is_key_stage else "key_stage_fast"

        # Format compact, unambiguous 0-1000 Visual-to-Text descriptor for qwen4-basalt
        blob_strs = []
        for b in blobs:
            v = self._velocities.get(b.label, (0.0, 0.0))
            lx = float(np.clip(b.nx + v[0] * lead_dt, 0.0, 1000.0))
            ly = float(np.clip(b.ny + v[1] * lead_dt, 0.0, 1000.0))
            blob_strs.append(
                f"{b.label}:curr_norm=({b.nx:.0f},{b.ny:.0f}),vel_norm=({v[0]:+.0f},{v[1]:+.0f})/s,"
                f"lead_norm=({lx:.0f},{ly:.0f}),area={b.area_frac:.3f}"
            )
        scene_summary = (
            f"coords=ALREADY_NORMALIZED_0_1000 | time_scale={eff_scale:.2f}x | lead_dt={lead_dt:.3f}s | "
            f"blobs=[{'; '.join(blob_strs) if blob_strs else 'none'}]"
        )

        self._step_idx += 1
        self._prev_stage = stage
        pregate_ms = (time.perf_counter() - t0) * 1000.0

        return PreGateDecision(
            route=route,
            reason=reason,
            pregate_ms=round(pregate_ms, 3),
            mad=round(mad, 5),
            max_patch_mad=round(max_patch, 5),
            ambiguity_score=round(ambiguity, 3),
            blobs=blobs,
            tracked_target=target_label,
            vel_norm_per_s=vel,
            lead_xy_norm=lead_xy,
            scene_summary=scene_summary,
        )


# ---------------------------------------------------------------------------
# Heterogeneous Pre-Gate Router & Telemetry
# ---------------------------------------------------------------------------

@dataclass
class PreGateTelemetry(CallTelemetry):
    route_taken: str = "fast"  # "skip" | "fast" | "slow_anchor"
    route_reason: str = ""
    pregate_ms: float = 0.0
    ambiguity_score: float = 0.0
    vel_norm_per_s: Tuple[float, float] = (0.0, 0.0)


class PreGateRouter:
    """P3 v2 Heterogeneous Router: <5ms Pre-Gate -> Direct Fast (35B) OR Slow Anchor (4B)."""

    FAST_SYSTEM_PROMPT = (
        "You are a real-time Robot-Use Agent (RUA).\n"
        "IMPORTANT: All detected coordinates in Visual-to-Text are ALREADY normalized 0-1000 "
        "(0=left/top, 1000=right/bottom). NEVER rescale by image pixels.\n"
        "For moving targets, output the pre-computed `lead_norm=(x,y)` directly to compensate "
        "for inference latency.\n"
        "Output ONLY compact single-line JSON with NO prose:\n"
        '- click: {"kind":"click","x":500,"y":500,"conf":0.95}\n'
        '- drag:  {"kind":"drag","x1":400,"y1":400,"x2":700,"y2":300,"conf":0.90}\n'
        '- key:   {"kind":"key","key":"space","conf":0.99}'
    )

    def __init__(
        self,
        fast_cfg: Optional[BackendConfig] = None,
        slow_cfg: Optional[BackendConfig] = None,
        pregate: Optional[PreGateClassifier] = None,
        rcr_window: int = 5,
        route_stage_switches_to_slow: bool = True,
    ):
        self.fast_cfg = fast_cfg or get_preset("qwen4-basalt", max_tokens=64)
        self.slow_cfg = slow_cfg or get_preset("qwen3-vl-4b", max_tokens=48)
        self.fast = OpenAIBackendClient(self.fast_cfg)
        self.slow = OpenAIBackendClient(self.slow_cfg)
        self.pregate = pregate or PreGateClassifier(
            route_stage_switches_to_slow=route_stage_switches_to_slow,
        )
        self.rcr = ResidualContextBuffer(enable_rcr=True, rcr_window=rcr_window)
        self._last_action: Optional[Dict[str, Any]] = None
        self._last_hit: Optional[bool] = None
        self._anchor_notes: List[str] = []
        self.name = "pregate_hetero"

    def reset_episode(self) -> None:
        self.pregate.reset()
        self.rcr.reset()
        self._last_action = None
        self._last_hit = None
        self._anchor_notes.clear()

    def record_outcome(
        self,
        sim_t: float,
        stage: int,
        action: Dict[str, Any],
        hit: Optional[bool],
        img: Optional[Image.Image] = None,
        used_route: str = "fast",
    ) -> None:
        w, h = img.size if img is not None else (480, 480)
        pred_xy = None
        if action.get("kind") == "click":
            pred_xy = (float(action["x"]) * 1000.0 / w, float(action["y"]) * 1000.0 / h)
        elif action.get("kind") == "drag":
            pred_xy = (float(action["x1"]) * 1000.0 / w, float(action["y1"]) * 1000.0 / h)
        self.rcr.record(sim_t=sim_t, stage=stage, action=action, hit=hit, pred_xy=pred_xy, img_b64=None)
        self._last_hit = hit
        self.pregate.record_outcome(hit=hit, used_route=used_route)

    def predict(
        self,
        img: Image.Image,
        instruction: str,
        sim_t: float,
        stage: int,
        time_scale: Optional[float] = None,
        allow_drag: bool = True,
        allow_key: bool = True,
        force_slow: bool = False,
    ) -> PreGateTelemetry:
        w, h = img.size
        dec = self.pregate.classify(
            img=img,
            instruction=instruction,
            sim_t=sim_t,
            stage=stage,
            time_scale=time_scale,
            has_last_action=(self._last_action is not None),
            last_hit=self._last_hit,
            force_slow=force_slow,
        )

        # 1. SKIP route (~1ms, 0 tokens)
        if dec.route == "skip" and self._last_action is not None:
            return PreGateTelemetry(
                backend_used="pregate_skip",
                ttft_s=0.0,
                total_s=dec.pregate_ms / 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                confidence=0.95,
                logprob_mean=None,
                raw_text="[pregate_skip]",
                parsed_action=dict(self._last_action),
                parse_ok=True,
                skipped_by_frame_diff=True,
                escalated=False,
                escalation_reason="",
                frame_diff_mad=dec.mad,
                route_taken="skip",
                route_reason=dec.reason,
                pregate_ms=dec.pregate_ms,
                ambiguity_score=dec.ambiguity_score,
                vel_norm_per_s=dec.vel_norm_per_s,
            )

        # 2. FAST PATH (~0.14s): direct to qwen4-basalt with Visual-to-Text + RCR + velocity lead
        if dec.route == "fast":
            rcr_lines = self.rcr.format_rcr_lines()
            anchor_txt = f"\nSlowAnchorContext: {self._anchor_notes[-1]}" if self._anchor_notes else ""
            user_text = (
                f"Task: {instruction}\n"
                f"State: sim_t={sim_t:.2f}s, stage={stage}\n"
                f"VisualToText: {dec.scene_summary}"
                f"{anchor_txt}\n"
                f"RCR:\n{rcr_lines}"
            )
            res = self.fast.chat(
                [
                    {"role": "system", "content": self.FAST_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ]
            )
            parsed, self_conf = parse_cua_action(res["text"], w, h)
            conf = float(res.get("logprob_conf") or self_conf or (0.85 if parsed else 0.0))
            if parsed is not None:
                self._last_action = parsed
                return PreGateTelemetry(
                    backend_used=self.fast_cfg.name,
                    ttft_s=res["ttft_s"],
                    total_s=res["total_s"] + dec.pregate_ms / 1000.0,
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    total_tokens=res["total_tokens"],
                    confidence=conf,
                    logprob_mean=res["logprob_mean"],
                    raw_text=res["text"],
                    parsed_action=parsed,
                    parse_ok=True,
                    skipped_by_frame_diff=False,
                    escalated=False,
                    escalation_reason="",
                    frame_diff_mad=dec.mad,
                    route_taken="fast",
                    route_reason=dec.reason,
                    pregate_ms=dec.pregate_ms,
                    ambiguity_score=dec.ambiguity_score,
                    vel_norm_per_s=dec.vel_norm_per_s,
                )
            # Only on actual parse failure in fast path, fall through to slow anchor
            dec.route = "slow_anchor"
            dec.reason = f"fast_parse_fail({dec.reason})"

        # 3. SLOW ANCHOR PATH (~0.9-1.2s): qwen3-vl-4b with localdive UITARSAdapter (0-1000)
        b64 = encode_image_b64(img)
        rcr_lines = self.rcr.format_rcr_lines()
        prompt = UITARSAdapter.build_prompt(
            instruction=f"{instruction}\nState: sim_t={sim_t:.2f}s stage={stage}\nRecent: {rcr_lines}",
            allow_drag=allow_drag,
            allow_key=allow_key,
        )
        res = self.slow.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    ],
                }
            ]
        )
        parsed, self_conf = UITARSAdapter.parse(res["text"], w, h)
        if parsed is not None:
            self._last_action = parsed
            self._anchor_notes.append(f"s={stage} slow_anchor->{res['text'].strip()[:80]}")
            if len(self._anchor_notes) > 3:
                self._anchor_notes = self._anchor_notes[-3:]

        return PreGateTelemetry(
            backend_used=self.slow_cfg.name,
            ttft_s=res["ttft_s"],
            total_s=res["total_s"] + dec.pregate_ms / 1000.0,
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            total_tokens=res["total_tokens"],
            confidence=float(self_conf or (0.85 if parsed else 0.0)),
            logprob_mean=res["logprob_mean"],
            raw_text=res["text"],
            parsed_action=parsed,
            parse_ok=parsed is not None,
            skipped_by_frame_diff=False,
            escalated=True,
            escalation_reason=dec.reason,
            frame_diff_mad=dec.mad,
            route_taken="slow_anchor",
            route_reason=dec.reason,
            pregate_ms=dec.pregate_ms,
            ambiguity_score=dec.ambiguity_score,
            vel_norm_per_s=dec.vel_norm_per_s,
        )


class SyncRetryAfterMissRouter(BackendRouter):
    """P3 v1 Synchronous Retry-After-Miss baseline (4B first -> synchronous 35B retry)."""

    def __init__(self):
        super().__init__(
            primary=get_preset("qwen3-vl-4b"),
            slow=get_preset("qwen4-basalt"),
            options=RouterOptions(
                enable_rcr=True,
                enable_frame_diff=True,
                enable_fast_slow=True,
                conf_threshold=0.70,
                escalate_on_miss_streak=1,
            ),
        )
        self.name = "sync_retry_after_miss"
