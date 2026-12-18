#!/usr/bin/env python3
"""Live VLM Evaluation v2 (Offline vs Online-Real-Time 1.0x) on Calibrated TimeBench v2.

Evaluates live qwen3-vl-4b-instruct (http://10.19.138.148:8000/v1) on all tasks
accepted by Stage-2 TemporalGuard v2 (3 episodes/task/mode), comparing:
  - Offline (simulator paused while VLM thinks)
  - Online-Real-Time 1.0x (simulator advances continuously during measured VLM RTT)
Plus reference Scripted Oracle (0.0s) and Blind-Sweep Adversary baselines.

Outputs `vlm_eval_results.json`, `sample_frames/<tid>_step0.png`, and unified `results_p1_v2.json`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from sim_engine_v2 import (
    RENDER_H,
    RENDER_W,
    DynamicTabletopEnv,
    run_blind_adversary_episode,
    run_oracle_episode,
)

DEFAULT_VLM_URL = "http://10.19.138.148:8000/v1"
DEFAULT_VLM_MODEL = "qwen3-vl-4b-instruct"


class LiveVLMAgent:
    def __init__(self, base_url: str = DEFAULT_VLM_URL, model: str = DEFAULT_VLM_MODEL, timeout: float = 45.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.latencies: List[float] = []
        self.parse_failures = 0
        self.total_calls = 0

    def act(
        self,
        rgb_img: Image.Image,
        obs: Dict[str, Any],
        instruction: str,
        requires_switch: bool = False,
        category: str = "",
    ) -> Tuple[Dict[str, Any], float]:
        buf = io.BytesIO()
        rgb_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        extra_notes = []
        if requires_switch:
            extra_notes.append(
                f"Switch activated: {obs['env_state'].get('switch_activated', False)} "
                "(if False, first click_move/grasp the purple switch)."
            )
        if "gate" in category or "obstacle" in category:
            extra_notes.append(
                "Avoid colliding with the yellow/orange moving gate or obstacle pillar; output \"wait\" if it blocks your path."
            )
        extra_str = (" " + " ".join(extra_notes)) if extra_notes else ""

        prompt = (
            f"You control a blue 3D robot gripper over a tabletop ({RENDER_W}x{RENDER_H} camera view).\n"
            f"Task: {instruction}\n"
            f"State: sim_t={obs['sim_t']:.2f}s/{obs['max_sim_time_s']:.1f}s, "
            f"grasped={obs['grasped']}, actions_left={obs['max_actions'] - obs['actions_taken']}.{extra_str}\n"
            "Rules:\n"
            "- Coordinates (x, y) MUST be normalized 0-1000 (0,0 = top-left, 1000,1000 = bottom-right).\n"
            "- Choose action from: \"grasp\" (move to x,y and grab red target or purple switch), "
            "\"release\" (move to x,y and drop onto green goal bin), \"click_move\" (move above x,y), or \"wait\".\n"
            "- If grasped is False, output \"grasp\" at the red target's (x, y). If grasped is True, output \"release\" at the green goal bin's (x, y).\n"
            "Return ONLY valid JSON: {\"action\": \"grasp\"|\"release\"|\"click_move\"|\"wait\", \"x\": int, \"y\": int}"
        )

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 96,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        self.total_calls += 1
        t0 = time.perf_counter()
        text = ""
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            text = obj["choices"][0]["message"]["content"]
        except Exception as e:
            dt = time.perf_counter() - t0
            self.latencies.append(dt)
            self.parse_failures += 1
            return {"action": "wait", "x": 500, "y": 500, "coord_mode": "norm1000", "raw": f"err:{e}"}, dt

        dt = time.perf_counter() - t0
        self.latencies.append(dt)

        parsed = self._parse_action(text)
        if parsed is None:
            self.parse_failures += 1
            return {"action": "wait", "x": 500, "y": 500, "coord_mode": "norm1000", "raw": text}, dt
        parsed["coord_mode"] = "norm1000"
        parsed["raw"] = text
        return parsed, dt

    @staticmethod
    def _parse_action(text: str) -> Optional[Dict[str, Any]]:
        m = re.search(r"\{[^{}]*\}", text, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                act = str(d.get("action", "grasp")).lower().strip()
                if act not in {"click_move", "grasp", "release", "wait"}:
                    act = "grasp"
                x = float(d.get("x", 500))
                y = float(d.get("y", 500))
                return {"action": act, "x": max(0.0, min(1000.0, x)), "y": max(0.0, min(1000.0, y))}
            except Exception:
                pass
        m_xy = re.search(r"(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)", text)
        if m_xy:
            x, y = float(m_xy.group(1)), float(m_xy.group(2))
            return {"action": "grasp", "x": max(0.0, min(1000.0, x)), "y": max(0.0, min(1000.0, y))}
        return None


def evaluate_live_vlm(
    out_dir: Path,
    vlm_url: str = DEFAULT_VLM_URL,
    vlm_model: str = DEFAULT_VLM_MODEL,
    episodes_per_task: int = 3,
    save_frames: bool = True,
) -> Dict[str, Any]:
    cal_path = out_dir / "calibration_results.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    accepted_ids: List[str] = cal["accepted_task_ids"]

    frames_dir = out_dir / "sample_frames"
    if save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    agent = LiveVLMAgent(base_url=vlm_url, model=vlm_model)
    task_results: List[Dict[str, Any]] = []

    print(
        f"[VLM Eval v2] Evaluating {vlm_model} on {len(accepted_ids)} calibrated tasks "
        f"({episodes_per_task} eps/mode)...",
        flush=True,
    )

    for tid in accepted_ids:
        spec = json.loads((out_dir / "tasks" / tid / "spec.json").read_text(encoding="utf-8"))
        instr = spec["metadata"].get("instruction", tid)
        cat = spec["metadata"].get("category", "")
        req_sw = bool(spec["metadata"].get("requires_switch", False))

        oracle_eps = [run_oracle_episode(spec, seed=s, latency_s=0.0, realtime=False) for s in range(episodes_per_task)]
        blind_eps = [run_blind_adversary_episode(spec, seed=s, latency_s=0.0) for s in range(episodes_per_task)]

        mode_metrics: Dict[str, Any] = {}
        for mode_name, is_realtime in (("offline", False), ("online_rt_1x", True)):
            ep_records = []
            for s in range(episodes_per_task):
                env = DynamicTabletopEnv(spec, seed=s, render_rgb=True)
                try:
                    obs = env.get_obs()
                    step_latencies = []
                    step_idx = 0
                    while not env.done:
                        img = env.render_rgb()
                        if save_frames and s == 0 and step_idx == 0 and mode_name == "offline":
                            img.save(frames_dir / f"{tid}_step0.png")
                        act, dt_infer = agent.act(img, obs, instr, requires_switch=req_sw, category=cat)
                        step_latencies.append(dt_infer)
                        obs = env.execute_cua_action(
                            act,
                            thinking_latency_s=dt_infer,
                            realtime=is_realtime,
                            time_scale=1.0,
                        )
                        step_idx += 1
                    m = env.finalize_metrics(time_scale=1.0)
                    m["mean_infer_s"] = float(np.mean(step_latencies)) if step_latencies else 0.0
                    ep_records.append(m)
                finally:
                    env.close()

            mode_metrics[mode_name] = {
                "sr": round(float(np.mean([1.0 if r["success"] else 0.0 for r in ep_records])), 4),
                "score": round(float(np.mean([r["score"] for r in ep_records])), 2),
                "at_score": round(float(np.mean([r["at_score"] for r in ep_records])), 4),
                "at_score_100": round(float(np.mean([r["at_score_100"] for r in ep_records])), 2),
                "mean_infer_s": round(float(np.mean([r["mean_infer_s"] for r in ep_records])), 3),
                "episodes": ep_records,
            }

        row = {
            "task_id": tid,
            "category": cat,
            "oracle_offline": {
                "sr": round(float(np.mean([1.0 if r["success"] else 0.0 for r in oracle_eps])), 4),
                "score": round(float(np.mean([r["score"] for r in oracle_eps])), 2),
                "at_score": round(float(np.mean([r["at_score"] for r in oracle_eps])), 4),
                "at_score_100": round(float(np.mean([r["at_score_100"] for r in oracle_eps])), 2),
            },
            "blind_adversary": {
                "sr": round(float(np.mean([1.0 if r["success"] else 0.0 for r in blind_eps])), 4),
                "score": round(float(np.mean([r["score"] for r in blind_eps])), 2),
                "at_score": round(float(np.mean([r["at_score"] for r in blind_eps])), 4),
                "at_score_100": round(float(np.mean([r["at_score_100"] for r in blind_eps])), 2),
            },
            "vlm_offline": mode_metrics["offline"],
            "vlm_online_rt_1x": mode_metrics["online_rt_1x"],
        }
        task_results.append(row)
        print(
            f"  {tid:30s} | Oracle SR={row['oracle_offline']['sr']:.2f} AT={row['oracle_offline']['at_score']:.3f} | "
            f"VLM Offline SR={row['vlm_offline']['sr']:.2f} Score={row['vlm_offline']['score']:.1f} AT={row['vlm_offline']['at_score']:.3f} | "
            f"VLM Online1x SR={row['vlm_online_rt_1x']['sr']:.2f} Score={row['vlm_online_rt_1x']['score']:.1f} AT={row['vlm_online_rt_1x']['at_score']:.3f}",
            flush=True,
        )

    def _agg(key: str) -> Dict[str, float]:
        if not task_results:
            return {"sr": 0.0, "score": 0.0, "at_score": 0.0, "at_score_100": 0.0}
        return {
            "sr": round(float(np.mean([r[key]["sr"] for r in task_results])), 4),
            "score": round(float(np.mean([r[key]["score"] for r in task_results])), 2),
            "at_score": round(float(np.mean([r[key]["at_score"] for r in task_results])), 4),
            "at_score_100": round(float(np.mean([r[key]["at_score_100"] for r in task_results])), 2),
        }

    lats = np.array(agent.latencies, dtype=float) if agent.latencies else np.array([0.0])
    vlm_summary = {
        "vlm_model": vlm_model,
        "vlm_url": vlm_url,
        "episodes_per_task_per_mode": episodes_per_task,
        "n_tasks": len(task_results),
        "total_vlm_calls": agent.total_calls,
        "parse_failures": agent.parse_failures,
        "parse_failure_rate": round(agent.parse_failures / max(1, agent.total_calls), 4),
        "latency_stats_s": {
            "mean": round(float(lats.mean()), 3),
            "p50": round(float(np.percentile(lats, 50)), 3),
            "p95": round(float(np.percentile(lats, 95)), 3),
        },
        "overall": {
            "oracle_offline": _agg("oracle_offline"),
            "blind_adversary": _agg("blind_adversary"),
            "vlm_offline": _agg("vlm_offline"),
            "vlm_online_rt_1x": _agg("vlm_online_rt_1x"),
        },
        "per_task": task_results,
    }
    (out_dir / "vlm_eval_results.json").write_text(json.dumps(vlm_summary, indent=2), encoding="utf-8")

    synth_path = out_dir / "synthesis_report.json"
    synth = json.loads(synth_path.read_text(encoding="utf-8")) if synth_path.exists() else {}
    unified = {
        "pipeline": "p1_agentic_timebench_v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage1_synthesis": synth,
        "stage2_temporal_guard": cal,
        "stage3_live_vlm_eval": vlm_summary,
    }
    (out_dir / "results_p1_v2.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print(
        f"\n[VLM Eval v2 Summary] Offline: SR={vlm_summary['overall']['vlm_offline']['sr']:.1%}, "
        f"Score={vlm_summary['overall']['vlm_offline']['score']:.1f}, AT={vlm_summary['overall']['vlm_offline']['at_score']:.3f} ({vlm_summary['overall']['vlm_offline']['at_score_100']:.1f}) | "
        f"Online 1.0x: SR={vlm_summary['overall']['vlm_online_rt_1x']['sr']:.1%}, "
        f"Score={vlm_summary['overall']['vlm_online_rt_1x']['score']:.1f}, AT={vlm_summary['overall']['vlm_online_rt_1x']['at_score']:.3f} ({vlm_summary['overall']['vlm_online_rt_1x']['at_score_100']:.1f})",
        flush=True,
    )
    return unified


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/data/tangzh/skydive_lab/p1_agentic_timebench/v2")
    ap.add_argument("--vlm-url", default=DEFAULT_VLM_URL)
    ap.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    ap.add_argument("--episodes", type=int, default=3)
    args = ap.parse_args()
    evaluate_live_vlm(
        Path(args.out_dir),
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
        episodes_per_task=args.episodes,
    )


if __name__ == "__main__":
    main()
