"""VLM System 2 client, back-projection, timestamped ring buffer, and Kalman tracker.

All perception operates strictly on public RGB images and camera metadata
(zero access to ground-truth simulator object coordinates).
"""

from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np
from openai import OpenAI
from PIL import Image

from mjcf_env import PublicObservation


def back_project_uv_to_world(
    u_1000: float,
    v_1000: float,
    obs: PublicObservation,
    z_plane: float = 0.025,
) -> np.ndarray:
    """Project normalized [0, 1000] image coordinates onto horizontal plane z = z_plane."""
    u = float(np.clip(u_1000, 0.0, 1000.0)) / 1000.0 * obs.img_w
    v = float(np.clip(v_1000, 0.0, 1000.0)) / 1000.0 * obs.img_h
    ray_cam = np.array(
        [(u - obs.img_w / 2.0) / obs.cam_f, -(v - obs.img_h / 2.0) / obs.cam_f, -1.0],
        dtype=np.float64,
    )
    ray_world = obs.cam_mat @ ray_cam
    t = (z_plane - obs.cam_pos[2]) / ray_world[2]
    return obs.cam_pos + t * ray_world


def world_to_uv(world_pt: np.ndarray, obs: PublicObservation) -> Tuple[float, float]:
    """Project 3D world point to normalized [0, 1000] image coordinates."""
    p_cam = obs.cam_mat.T @ (world_pt - obs.cam_pos)
    depth = max(-p_cam[2], 1e-4)
    u = obs.img_w / 2.0 + obs.cam_f * (p_cam[0] / depth)
    v = obs.img_h / 2.0 - obs.cam_f * (p_cam[1] / depth)
    return float(u / obs.img_w * 1000.0), float(v / obs.img_h * 1000.0)


@dataclass
class VLMGroundingResult:
    ok: bool
    red_uv: Optional[Tuple[float, float]]
    green_uv: Optional[Tuple[float, float]]
    red_xy: Optional[np.ndarray]
    green_xy: Optional[np.ndarray]
    captured_sim_time_s: float
    captured_wall_time_s: float
    inference_latency_s: float
    prompt_tokens: int
    completion_tokens: int
    raw_text: str
    generation_id: int = 0


class VLMSystem2Client:
    """OpenAI-compatible multimodal VLM grounding client for System 2."""

    PROMPT_TEXT = (
        "Overhead robot workspace camera. Locate the center of the RED block "
        "and the center of the GREEN square bin in normalized [0, 1000] image "
        "coordinates (x: 0=left..1000=right, y: 0=top..1000=bottom). "
        'Reply ONLY with JSON: {"red_uv": [x, y], "green_uv": [x, y]}'
    )

    def __init__(
        self,
        base_url: str = "http://10.19.138.148:8000/v1",
        model: str = "qwen3-vl-4b-instruct",
        api_key: str = "EMPTY",
        timeout_s: float = 15.0,
    ):
        self.base_url = base_url
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)

    @staticmethod
    def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 85) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def _parse_uv_json(text: str) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        cleaned = text.strip()
        if "```" in cleaned:
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
            ruv = obj.get("red_uv")
            guv = obj.get("green_uv")
            red = (float(ruv[0]), float(ruv[1])) if isinstance(ruv, list) and len(ruv) >= 2 else None
            grn = (float(guv[0]), float(guv[1])) if isinstance(guv, list) and len(guv) >= 2 else None
            return red, grn
        except Exception:
            m_red = re.search(r'"red_uv"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]', cleaned)
            m_grn = re.search(r'"green_uv"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]', cleaned)
            red = (float(m_red.group(1)), float(m_red.group(2))) if m_red else None
            grn = (float(m_grn.group(1)), float(m_grn.group(2))) if m_grn else None
            return red, grn

    def query(self, obs: PublicObservation, generation_id: int = 0) -> VLMGroundingResult:
        b64 = self._encode_jpeg_b64(obs.rgb_top)
        return self._query_b64(b64, obs, generation_id=generation_id)

    def query_zoomed(
        self,
        obs: PublicObservation,
        center_uv: Tuple[float, float],
        zoom: float = 2.5,
        generation_id: int = 0,
    ) -> VLMGroundingResult:
        """Pure image-space coarse-to-fine crop around center_uv for higher VLM precision."""
        cx = float(np.clip(center_uv[0], 0.0, 1000.0)) / 1000.0 * obs.img_w
        cy = float(np.clip(center_uv[1], 0.0, 1000.0)) / 1000.0 * obs.img_h
        crop_w = obs.img_w / zoom
        crop_h = obs.img_h / zoom
        x0 = max(0.0, min(obs.img_w - crop_w, cx - crop_w / 2.0))
        y0 = max(0.0, min(obs.img_h - crop_h, cy - crop_h / 2.0))
        x1 = x0 + crop_w
        y1 = y0 + crop_h

        im = Image.fromarray(obs.rgb_top).crop((int(x0), int(y0), int(x1), int(y1)))
        im = im.resize((obs.img_w, obs.img_h), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        t0 = time.perf_counter()
        raw_text = ""
        p_tok, c_tok = 0, 0
        prompt = (
            "Zoomed-in overhead crop. Locate the exact center of the RED block in normalized "
            '[0, 1000] coordinates. Reply ONLY with JSON: {"red_uv": [x, y]}'
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
                max_tokens=48,
                temperature=0.0,
            )
            dt = time.perf_counter() - t0
            raw_text = (resp.choices[0].message.content or "").strip()
            if resp.usage:
                p_tok = int(resp.usage.prompt_tokens or 0)
                c_tok = int(resp.usage.completion_tokens or 0)
            red_uv_crop, _ = self._parse_uv_json(raw_text)
            if red_uv_crop is not None:
                u_full = (x0 + red_uv_crop[0] / 1000.0 * crop_w) / obs.img_w * 1000.0
                v_full = (y0 + red_uv_crop[1] / 1000.0 * crop_h) / obs.img_h * 1000.0
                red_uv = (float(u_full), float(v_full))
                red_xy = back_project_uv_to_world(red_uv[0], red_uv[1], obs, z_plane=0.025)[:2]
            else:
                red_uv = None
                red_xy = None
            return VLMGroundingResult(
                ok=red_xy is not None,
                red_uv=red_uv,
                green_uv=None,
                red_xy=red_xy,
                green_xy=None,
                captured_sim_time_s=obs.captured_sim_time_s,
                captured_wall_time_s=obs.wall_time_s,
                inference_latency_s=dt,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                raw_text=raw_text,
                generation_id=generation_id,
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            return VLMGroundingResult(
                ok=False,
                red_uv=None,
                green_uv=None,
                red_xy=None,
                green_xy=None,
                captured_sim_time_s=obs.captured_sim_time_s,
                captured_wall_time_s=obs.wall_time_s,
                inference_latency_s=dt,
                prompt_tokens=0,
                completion_tokens=0,
                raw_text=f"ERR:{exc}",
                generation_id=generation_id,
            )

    def _query_b64(self, b64: str, obs: PublicObservation, generation_id: int = 0) -> VLMGroundingResult:
        t0 = time.perf_counter()
        raw_text = ""
        p_tok, c_tok = 0, 0
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.PROMPT_TEXT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
                max_tokens=72,
                temperature=0.0,
            )
            dt = time.perf_counter() - t0
            raw_text = (resp.choices[0].message.content or "").strip()
            if resp.usage:
                p_tok = int(resp.usage.prompt_tokens or 0)
                c_tok = int(resp.usage.completion_tokens or 0)
            red_uv, grn_uv = self._parse_uv_json(raw_text)
            red_xy = back_project_uv_to_world(red_uv[0], red_uv[1], obs, z_plane=0.025)[:2] if red_uv else None
            grn_xy = back_project_uv_to_world(grn_uv[0], grn_uv[1], obs, z_plane=0.002)[:2] if grn_uv else None
            ok = red_xy is not None
            return VLMGroundingResult(
                ok=ok,
                red_uv=red_uv,
                green_uv=grn_uv,
                red_xy=red_xy,
                green_xy=grn_xy,
                captured_sim_time_s=obs.captured_sim_time_s,
                captured_wall_time_s=obs.wall_time_s,
                inference_latency_s=dt,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                raw_text=raw_text,
                generation_id=generation_id,
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            return VLMGroundingResult(
                ok=False,
                red_uv=None,
                green_uv=None,
                red_xy=None,
                green_xy=None,
                captured_sim_time_s=obs.captured_sim_time_s,
                captured_wall_time_s=obs.wall_time_s,
                inference_latency_s=dt,
                prompt_tokens=0,
                completion_tokens=0,
                raw_text=f"ERR:{exc}",
                generation_id=generation_id,
            )


@dataclass
class RingStateEntry:
    sim_time_s: float
    wall_time_s: float
    ee_pos: np.ndarray
    gripper_q_sum: float
    target_xy_est: Optional[np.ndarray]


class StateRingBuffer:
    """Timestamped ring buffer enabling lag A + tau alignment across dual clocks."""

    def __init__(self, maxlen: int = 256):
        self._buf: Deque[RingStateEntry] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, entry: RingStateEntry) -> None:
        with self._lock:
            self._buf.append(entry)

    def lookup_nearest(self, captured_sim_time_s: float) -> Optional[RingStateEntry]:
        with self._lock:
            if not self._buf:
                return None
            return min(self._buf, key=lambda e: abs(e.sim_time_s - captured_sim_time_s))


class TargetKalmanFilter:
    """2D constant-velocity Kalman filter with lag extrapolation and innovation output."""

    def __init__(self):
        self.initialized = False
        self.x = np.zeros(4, dtype=np.float64)  # [px, py, vx, vy]
        self.P = np.eye(4, dtype=np.float64) * 0.05
        self.last_time_s: float = 0.0

    def reset_velocity_cov(self) -> None:
        """Inflate velocity uncertainty after a detected trajectory interrupt/jump."""
        self.P[2, 2] = 0.25
        self.P[3, 3] = 0.25
        self.P[0, 0] = 0.02
        self.P[1, 1] = 0.02

    def predict_to(self, t_sim: float) -> np.ndarray:
        """Advance filter state to t_sim using damped constant-velocity dynamics."""
        if not self.initialized:
            return np.zeros(2, dtype=np.float64)
        dt = max(0.0, float(t_sim - self.last_time_s))
        if dt > 0.0:
            F = np.array([
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.995, 0.0],
                [0.0, 0.0, 0.0, 0.995],
            ], dtype=np.float64)
            Q = np.diag([1e-5, 1e-5, 0.08 * dt, 0.08 * dt])
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            self.last_time_s = t_sim
        return self.x[:2].copy()

    def update(self, meas_xy: np.ndarray, meas_sim_time_s: float, r_std: float = 0.008) -> float:
        """Update filter at meas_sim_time_s and return innovation norm (meters)."""
        z = np.asarray(meas_xy, dtype=np.float64)
        if not self.initialized:
            self.x[:2] = z
            self.x[2:] = 0.0
            self.P = np.diag([0.01, 0.01, 0.15, 0.15])
            self.last_time_s = meas_sim_time_s
            self.initialized = True
            return 0.0

        # If measurement is slightly behind last_time_s (delayed VLM), compute lag-aware state
        if meas_sim_time_s >= self.last_time_s:
            self.predict_to(meas_sim_time_s)
            H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
            R = np.eye(2, dtype=np.float64) * (r_std * r_std)
            y_innov = z - H @ self.x
            innov_norm = float(np.linalg.norm(y_innov))
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y_innov
            self.P = (np.eye(4) - K @ H) @ self.P
            # Clamp unreasonable velocity spikes
            self.x[2:] = np.clip(self.x[2:], -0.35, 0.35)
            return innov_norm

        # Delayed VLM observation: compare against back-projected prediction and nudge vel/pos
        dt_lag = float(self.last_time_s - meas_sim_time_s)
        pred_at_cap = self.x[:2] - self.x[2:] * dt_lag
        innov_norm = float(np.linalg.norm(z - pred_at_cap))
        # Blend corrected position forward using current velocity estimate
        corrected_now = z + self.x[2:] * dt_lag
        alpha = 0.45 if dt_lag < 1.0 else 0.25
        self.x[:2] = (1.0 - alpha) * self.x[:2] + alpha * corrected_now
        if dt_lag > 0.05:
            vel_implied = (self.x[:2] - z) / dt_lag
            self.x[2:] = np.clip(0.75 * self.x[2:] + 0.25 * vel_implied, -0.35, 0.35)
        return innov_norm

    def extrapolate(self, delta_t_s: float) -> np.ndarray:
        """Predict target XY delta_t_s seconds into the future (capped for safety)."""
        if not self.initialized:
            return np.zeros(2, dtype=np.float64)
        dt = float(np.clip(delta_t_s, 0.0, 0.85))
        pred = self.x[:2] + self.x[2:] * dt
        return np.array([np.clip(pred[0], -0.20, 0.28), np.clip(pred[1], -0.10, 0.27)], dtype=np.float64)


class LocalROITracker:
    """20 Hz System 1 local visual centroid tracker anchored inside VLM's ROI."""

    def __init__(self, roi_radius_px: int = 38):
        self.roi_radius_px = roi_radius_px

    def track_in_roi(
        self,
        obs: PublicObservation,
        anchor_world_xy: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Track red target pixels ONLY inside a small ROI around anchor_world_xy."""
        u_1000, v_1000 = world_to_uv(
            np.array([anchor_world_xy[0], anchor_world_xy[1], 0.025]), obs
        )
        cx = int(round(u_1000 / 1000.0 * obs.img_w))
        cy = int(round(v_1000 / 1000.0 * obs.img_h))
        r = self.roi_radius_px
        x0, x1 = max(0, cx - r), min(obs.img_w, cx + r + 1)
        y0, y1 = max(0, cy - r), min(obs.img_h, cy + r + 1)
        if x1 <= x0 or y1 <= y0:
            return None

        patch = obs.rgb_top[y0:y1, x0:x1].astype(np.int16)
        red_score = patch[:, :, 0] - np.maximum(patch[:, :, 1], patch[:, :, 2])
        mask = (patch[:, :, 0] > 135) & (red_score > 55)
        n_pix = int(np.sum(mask))
        if n_pix < 8:
            # Target either occluded by gripper palm or jumped outside tight ROI
            return None

        ys, xs = np.nonzero(mask)
        u_px = x0 + float(np.mean(xs))
        v_px = y0 + float(np.mean(ys))
        u_norm = u_px / obs.img_w * 1000.0
        v_norm = v_px / obs.img_h * 1000.0
        world = back_project_uv_to_world(u_norm, v_norm, obs, z_plane=0.025)
        return world[:2].copy()
