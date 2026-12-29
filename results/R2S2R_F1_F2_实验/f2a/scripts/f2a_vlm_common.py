# -*- coding: utf-8 -*-
"""Shared prompt/encoding/decoding for route 2 (Qwen2.5-VL delta-EEF action VLM)."""
import re
import numpy as np

H = 4
BIN = 15.0
MODEL_PATH = "/home/fourdvlab/tzh_f2a/qwen25vl3b"

HEAD = ("Task: use the left robot arm to pick up the yellow block and place it into the white basket.\n")
STATE_FMT = ("state: tcp=({:.3f},{:.3f},{:.3f}) pref=({:.3f},{:.3f},{:.3f}) grip={:.2f} block_rel=({:.3f},{:.3f},{:.3f}) "
             "basket_rel=({:.3f},{:.3f}) block_z={:.3f} grip_cmd={:.2f} close_steps={:d}\n")
TAIL = ("Predict the next 4 actions as 'dx dy dz g; dx dy dz g; dx dy dz g; dx dy dz g' "
        "where dx dy dz are integers in [-15,15] (scaled delta end-effector xyz) and g is 1=open or 0=close:")


def build_prompt(o, pref=None, close_steps=0):
    o = np.asarray(o, dtype=np.float64)
    if pref is None:
        pref = o[12:15]
    pref = np.asarray(pref, dtype=np.float64)
    s = STATE_FMT.format(o[12], o[13], o[14], pref[0], pref[1], pref[2], o[15], o[16], o[17], o[18], o[19], o[20],
                         o[23], o[25], int(min(max(round(float(close_steps)), 0), 64)))
    return HEAD + s + TAIL


def fmt_action(a):
    q = [int(round(float(np.clip(v, -1.0, 1.0)) * BIN)) for v in a[:3]]
    g = 1 if float(a[3]) >= 0.0 else 0
    return "%d %d %d %d" % (q[0], q[1], q[2], g)


def build_target(acts):
    return "; ".join(fmt_action(a) for a in acts)


def parse_chunk(text):
    nums = re.findall(r"-?\d+", text)
    acts = []
    ok = len(nums) >= 4 * H
    for i in range(H):
        if 4 * i + 3 < len(nums):
            dx = int(np.clip(int(nums[4 * i]), -15, 15))
            dy = int(np.clip(int(nums[4 * i + 1]), -15, 15))
            dz = int(np.clip(int(nums[4 * i + 2]), -15, 15))
            g = 1 if int(nums[4 * i + 3]) >= 1 else 0
            a = np.array([dx / BIN, dy / BIN, dz / BIN, 1.0 if g == 1 else -1.0, 0.0, 0.0], dtype=np.float32)
        else:
            a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        acts.append(a)
    return acts, ok
