"""Minimal hold-pose PolicySpec for RUABench smoke tests (no external VLA service).

Usage (offline, single episode):
    python -m ruabench eval --spec zero_policy --task C-TR-01 --scene warehouse \
        --seed 42 --mode offline --output /data/tangzh/ruabench/runs/ct01_hold

or without the eval wrapper:
    python -m ruabench run --task C-TR-01 \
        --policy-factory zero_policy:build_hold_policy --output /data/tangzh/ruabench/runs/ct01_hold
"""

import numpy as np

from ruabench.runner.evaluation.policy_spec import PolicySpec
from ruabench.runner.vla_adapter import VLAAdapter


class _HoldPoseModel:
    """Repeat the measured joint pose (and current gripper width) for a few control steps."""

    def __init__(self, chunk: int = 4):
        self.chunk = chunk

    def predict(self, observation):
        rows = {}
        for arm_id, robot in observation["robots"].items():
            state = robot["state"]
            positions = [float(v) for v in robot["positions"]]
            hands = tuple(state.get("hand_joint_names", ()))
            if hands:
                row = positions + [float(v) for v in state["hand_joint_pos"]]
            else:
                row = positions + [float(state["finger_gap"])]
            rows[arm_id] = np.tile(np.asarray(row, dtype=float), (self.chunk, 1))
        return rows


def build_hold_policy(env_index):
    return VLAAdapter(_HoldPoseModel(), action_kind="joint_abs", max_chunk_actions=256)


SPEC = PolicySpec(
    kind="vla",
    name="hold-pose",
    entries={"default": "zero_policy:build_hold_policy"},
)
