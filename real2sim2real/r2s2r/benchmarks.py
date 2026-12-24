"""Unified external-benchmark adapters evaluated under latency-aware time protocols.

RUABench-style time protocols
-----------------------------
  offline       world is frozen while the policy "thinks" (classic sim eval)
  rt_<rate>     during think latency the world keeps running at ``rate`` x real time;
                the policy's action is computed from the pre-delay (stale) observation.

Metrics (per episode, matching RUABench's anytime definition in the binary-progress case):
  SR       = 1 if the task is solved within the sim-time budget T_budget
  AT-Score = success * max(0, 1 - t_success / T_budget)   in [0, 1]

A benchmark is anything implementing ``BenchmarkAdapter``: reset / step / render /
is_success / sim_time / set_sim_running / simulate_think / close.  The adapter owns
the clock semantics, so the same policy + protocol driver can be pointed at LIBERO-PRO
(over HTTP, see ``real2sim2real/server/bench_libero_sim_server.py``) or at any other
simulator backend.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

CONTROL_DT = 0.05

PROTOCOLS = {
    "offline": 0.0,
    "rt_0.125": 0.125,
    "rt_0.25": 0.25,
    "rt_1.0": 1.0,
}


def protocol_rate(protocol: str) -> float:
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; known: {sorted(PROTOCOLS)}")
    return PROTOCOLS[protocol]


def at_score(success: bool, t_success: float, t_budget: float) -> float:
    """Anytime score used by the latency-aware R2S2R protocol."""
    if not success:
        return 0.0
    return float(max(0.0, 1.0 - t_success / t_budget))


class BenchmarkAdapter(ABC):
    """Simulator-agnostic episode interface with an explicit temporal contract."""

    name: str = "benchmark"

    @abstractmethod
    def reset(self, seed: int = 0) -> dict:
        """Reset the episode; returns the initial observation dict."""

    @abstractmethod
    def step(self, action: Any) -> dict:
        """Advance the simulator by one control step with ``action``."""

    @abstractmethod
    def render(self) -> np.ndarray:
        """Return the latest RGB frame as ``uint8`` HxWx3."""

    @abstractmethod
    def is_success(self) -> bool:
        """Terminal task-success verdict for the current state."""

    @abstractmethod
    def sim_time(self) -> float:
        """Elapsed simulated time in seconds."""

    @abstractmethod
    def set_sim_running(self, running: bool) -> None:
        """Enable/disable world advance during think time (rt vs offline)."""

    @abstractmethod
    def simulate_think(self, seconds: float) -> None:
        """Let the world run while the policy thinks (no-op when not running)."""

    @abstractmethod
    def close(self) -> None:
        """Release simulator resources."""


@dataclass
class ProtocolConfig:
    protocol: str = "offline"
    think_seconds: float = 0.0
    t_budget: float = 20.0
    chunk_steps: int = 4

    @property
    def rate(self) -> float:
        return protocol_rate(self.protocol)


class LiberoProAdapter(BenchmarkAdapter):
    """HTTP client to the LIBERO / LIBERO-PRO sim server.

    The server runs inside LIBERO-PRO's venv (robosuite 1.4.1 + mujoco 3.2.7, EGL).
    Time protocol semantics live here: in ``offline`` the world is frozen while the
    policy thinks; in ``rt_<rate>`` ``simulate_think(t)`` advances the simulator by
    ``t * rate`` seconds while holding the last controller target (zero delta).
    """

    name = "libero_pro"

    def __init__(self, host: str = "127.0.0.1", port: int = 18090, timeout: float = 120.0):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._sim_running = False
        self._rate = 1.0
        self._last: dict = {}
        self._rgb: np.ndarray | None = None
        self.meta: dict = {}

    # --- transport ---------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def _decode_rgb(self, b64: str | None) -> np.ndarray | None:
        if not b64:
            return None
        from PIL import Image  # local import: only needed when pixels are returned

        raw = base64.b64decode(b64)
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)

    # --- benchmark clock semantics ----------------------------------------
    def set_sim_running(self, running: bool) -> None:
        self._sim_running = bool(running)

    def set_rate(self, rate: float) -> None:
        self._rate = float(rate)

    def simulate_think(self, seconds: float) -> None:
        if not self._sim_running or seconds <= 0.0:
            return
        self._last = self._post(
            "/think",
            {"seconds": float(seconds), "rate": self._rate, "render": False},
        )

    # --- BenchmarkAdapter --------------------------------------------------
    def reset(self, seed: int = 0, task: str | None = None, render: bool = True) -> dict:
        payload: dict = {"seed": int(seed), "render": render}
        if task is not None:
            payload["task"] = task
        self._last = self._post("/reset", payload)
        self.meta = {
            "instruction": self._last.get("instruction", ""),
            "objects": dict(self._last.get("objects", {})),
            "obj_of_interest": list(self._last.get("obj_of_interest", [])),
            "goal_objects": list(self._last.get("goal_objects", [])),
        }
        rgb = self._decode_rgb(self._last.get("rgb"))
        if rgb is not None:
            self._rgb = rgb
        return self.observation()

    def step(self, action: Any) -> dict:
        self._last = self._post("/step", {"action": [float(a) for a in action], "render": False})
        return self.observation()

    def render(self) -> np.ndarray:
        if self._rgb is None:
            self._last = dict(self._last, **self._post("/render", {}))
            self._rgb = self._decode_rgb(self._last.get("rgb"))
        return self._rgb

    def is_success(self) -> bool:
        return bool(self._last.get("success", False))

    def sim_time(self) -> float:
        return float(self._last.get("sim_time", 0.0))

    def close(self) -> None:
        try:
            self._post("/close", {})
        except Exception:
            pass

    # --- observation -------------------------------------------------------
    def observation(self) -> dict:
        return {
            "eef_pos": np.asarray(self._last.get("eef_pos", [0, 0, 0]), dtype=float),
            "eef_quat": np.asarray(self._last.get("eef_quat", [0, 0, 0, 0]), dtype=float),
            "gripper": float(self._last.get("gripper", 1.0)),
            "objects": {k: np.asarray(v, dtype=float) for k, v in self._last.get("objects", {}).items()},
            "sim_time": self.sim_time(),
            "success": self.is_success(),
            "instruction": self.meta.get("instruction", ""),
        }


# ---------------------------------------------------------------------------
# Reference policies for LIBERO-PRO (ORACLE-STATE scripted OSC pick-and-place)
# ---------------------------------------------------------------------------
@dataclass
class ScriptedPickPlacePolicy:
    """Deterministic scripted pick-and-place using object positions from the reset metadata.

    Emits absolute-position waypoints as OSC_POSE delta actions (robosuite convention:
    action[:3] in [-1, 1] maps to 0.05 m world-frame translation; robosuite gripper
    convention action[6]=+1 closes, -1 opens).  Vision is not used; this is the "easy baseline" that is known to work on
    LIBERO object tasks, used here only to exercise the latency protocols.
    """

    obj_name: str | None = None
    dest_name: str | None = None
    grasp_z_offset: float = 0.012
    grasp_z_min: float = 0.012
    place_z_offset: float = 0.10
    phase: int = 0
    phase_steps: int = 0

    MAX_STEP = 0.05
    GRIP_OPEN = -1.0   # robosuite convention: +1 closes, -1 opens
    GRIP_CLOSE = 1.0

    def reset(self, meta: dict) -> None:
        names = list(meta.get("obj_of_interest", []))
        goals = list(meta.get("goal_objects", []))
        self.obj_name = goals[0] if goals else next(
            (n for n in names if "basket" not in n and "plate" not in n), names[0] if names else None
        )
        self.dest_name = next(
            (n for n in names if "basket" in n or "plate" in n),
            "basket_1" if any("basket" in k for k in meta.get("objects", {})) else None,
        )
        self.phase = 0
        self.phase_steps = 0

    def _lookup(self, objects: dict, name: str | None) -> np.ndarray | None:
        if not name:
            return None
        for k, v in objects.items():
            if k == name or k.startswith(name):
                return np.asarray(v, dtype=float)
        return None

    @staticmethod
    def _move(eef: np.ndarray, target: np.ndarray, gain: float = 1.0, max_step: float = 0.05) -> np.ndarray:
        delta = np.clip((target - eef) / max_step * gain, -1.0, 1.0)
        return delta

    def act(self, obs: dict) -> np.ndarray:
        eef = np.asarray(obs["eef_pos"], dtype=float)
        objects = obs.get("objects", {})
        obj = self._lookup(objects, self.obj_name)
        dest = self._lookup(objects, self.dest_name)
        if obj is None or dest is None:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.GRIP_OPEN])

        self.phase_steps += 1
        action = np.zeros(7, dtype=float)
        action[6] = self.GRIP_OPEN

        if self.phase == 0:  # above object
            tgt = np.array([obj[0], obj[1], obj[2] + 0.12])
            action[:3] = self._move(eef, tgt, gain=0.5)
            if np.linalg.norm(tgt - eef) < 0.02 or self.phase_steps > 100:
                self._next()
        elif self.phase == 1:  # descend onto object
            tgt = np.array([obj[0], obj[1], max(obj[2] + self.grasp_z_offset, self.grasp_z_min)])
            action[:3] = self._move(eef, tgt, gain=0.45)
            if np.linalg.norm(tgt - eef) < 0.012 or self.phase_steps > 40:
                self._next()
        elif self.phase == 2:  # close gripper
            action[:3] = np.clip((np.array([obj[0], obj[1], max(obj[2] + self.grasp_z_offset, self.grasp_z_min)]) - eef) / 0.05, -1, 1) * 0.2
            action[6] = self.GRIP_CLOSE
            if self.phase_steps > 14:
                self._next()
        elif self.phase == 3:  # lift
            tgt = np.array([obj[0], obj[1], obj[2] + 0.20])
            action[:3] = self._move(eef, tgt, gain=0.6)
            action[6] = self.GRIP_CLOSE
            if np.linalg.norm(tgt - eef) < 0.025 or self.phase_steps > 40:
                self._next()
        elif self.phase == 4:  # above basket
            tgt = np.array([dest[0], dest[1], dest[2] + 0.30])
            action[:3] = self._move(eef, tgt, gain=0.5)
            action[6] = self.GRIP_CLOSE
            if np.linalg.norm(tgt - eef) < 0.03 or self.phase_steps > 140:
                self._next()
        elif self.phase == 5:  # lower into basket
            tgt = np.array([dest[0], dest[1], dest[2] + self.place_z_offset])
            action[:3] = self._move(eef, tgt, gain=0.45)
            action[6] = self.GRIP_CLOSE
            if np.linalg.norm(tgt - eef) < 0.015 or self.phase_steps > 40:
                self._next()
        elif self.phase == 6:  # open gripper
            action[:3] = 0.0
            action[6] = self.GRIP_OPEN
            if self.phase_steps > 14:
                self._next()
        else:  # retreat and hold
            tgt = np.array([dest[0], dest[1], dest[2] + 0.32])
            action[:3] = self._move(eef, tgt, gain=0.6)
            action[6] = self.GRIP_OPEN
        return action

    def _next(self) -> None:
        self.phase += 1
        self.phase_steps = 0


@dataclass
class PolicyConfig:
    name: str = "scripted_oracle_pick_place"
    chunk_steps: int = 4


# ---------------------------------------------------------------------------
# Protocol evaluation driver
# ---------------------------------------------------------------------------
def run_episode(
    adapter: BenchmarkAdapter,
    policy: ScriptedPickPlacePolicy,
    cfg: ProtocolConfig,
    task: str | None,
    seed: int,
    render_initial: bool = False,
) -> dict:
    """One episode under a latency protocol.

    Decision cycle: observe -> policy plans a chunk of ``chunk_steps`` actions from the
    current observation -> world runs for ``think_seconds * rate`` (rt protocols only) ->
    stale chunk executes.
    """
    adapter.set_rate(cfg.rate)
    adapter.set_sim_running(cfg.rate > 0.0)
    obs = adapter.reset(seed=seed, task=task, render=render_initial)
    if hasattr(policy, "reset"):
        policy.reset(adapter.meta)
    t_success = None
    steps = 0
    decisions = 0
    while adapter.sim_time() < cfg.t_budget:
        if adapter.is_success():
            t_success = adapter.sim_time()
            break
        chunk = []
        for _ in range(cfg.chunk_steps):
            chunk.append(np.asarray(policy.act(obs), dtype=float))
        decisions += 1
        adapter.simulate_think(cfg.think_seconds)
        if adapter.sim_time() >= cfg.t_budget or adapter.is_success():
            continue
        for action in chunk:
            obs = adapter.step(action)
            steps += 1
            if adapter.is_success():
                t_success = adapter.sim_time()
                break
            if adapter.sim_time() >= cfg.t_budget:
                break
    if t_success is None and adapter.is_success():
        t_success = adapter.sim_time()
    success = t_success is not None
    return {
        "task": task,
        "seed": seed,
        "protocol": cfg.protocol,
        "think_seconds": cfg.think_seconds,
        "success": bool(success),
        "sim_time_success": float(t_success) if success else None,
        "sim_time_end": float(adapter.sim_time()),
        "steps": steps,
        "decisions": decisions,
        "t_budget": cfg.t_budget,
        "at_score": at_score(success, t_success if success else cfg.t_budget, cfg.t_budget),
    }


def evaluate(
    adapter: BenchmarkAdapter,
    policy: ScriptedPickPlacePolicy,
    tasks: list[str | None],
    protocols: list[str],
    think_times: list[float],
    n_episodes: int = 4,
    seed_base: int = 0,
    t_budget: float = 20.0,
    chunk_steps: int = 4,
    on_initial_frame: Callable[[dict, np.ndarray], None] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Sweep protocols x think latencies x tasks and return per-condition rows."""
    rows: list[dict] = []
    for task in tasks:
        for protocol in protocols:
            for think_seconds in think_times:
                if protocol == "offline" and think_seconds != think_times[0]:
                    continue  # offline freezes the world; think latency is irrelevant
                cfg = ProtocolConfig(protocol=protocol, think_seconds=think_seconds,
                                     t_budget=t_budget, chunk_steps=chunk_steps)
                episodes = []
                for k in range(n_episodes):
                    seed = seed_base + k
                    want_frame = (k == 0 and on_initial_frame is not None and protocol == protocols[0])
                    ep = run_episode(adapter, policy, cfg, task, seed, render_initial=want_frame)
                    if want_frame and on_initial_frame is not None:
                        on_initial_frame({"task": task, "seed": seed, "protocol": protocol}, adapter.render())
                    episodes.append(ep)
                n = len(episodes)
                sr = float(np.mean([e["success"] for e in episodes]))
                at = float(np.mean([e["at_score"] for e in episodes]))
                times = [e["sim_time_success"] for e in episodes if e["success"]]
                row = {
                    "task": task,
                    "protocol": protocol,
                    "rate": cfg.rate,
                    "think_seconds": think_seconds,
                    "n": n,
                    "sr": sr,
                    "at_score": at,
                    "mean_success_sim_time": float(np.mean(times)) if times else None,
                    "episodes": episodes,
                }
                rows.append(row)
                log(
                    f"[{task}] {protocol:8s} think={think_seconds:4.2f}s  SR={sr:.3f} "
                    f"AT={at:.3f} t*={row['mean_success_sim_time']}"
                )
    return rows


def summarize(rows: list[dict]) -> dict:
    """Aggregate rows across tasks per (protocol, think_seconds)."""
    agg: dict[tuple, dict] = {}
    for r in rows:
        key = (r["protocol"], r["think_seconds"])
        d = agg.setdefault(key, {"protocol": r["protocol"], "think_seconds": r["think_seconds"],
                                 "n": 0, "successes": 0, "at_sum": 0.0})
        d["n"] += r["n"]
        d["successes"] += int(round(r["sr"] * r["n"]))
        d["at_sum"] += r["at_score"] * r["n"]
    out = []
    for d in agg.values():
        out.append({**d, "sr": d["successes"] / d["n"], "at_score": d["at_sum"] / d["n"]})
    return {"conditions": sorted(out, key=lambda x: (x["protocol"] != "offline", x["think_seconds"]))}


if __name__ == "__main__":  # tiny smoke: print protocol table
    for name, rate in PROTOCOLS.items():
        print(f"{name:8s} rate={rate}")
