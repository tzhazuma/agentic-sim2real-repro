# -*- coding: utf-8 -*-
"""Reconstruct controller reference p_ref per step from recorded obs/act (exact replay of LocalPiperEnv.step clipping)."""
import os, sys, json
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
from f2a_common import WORK
POS_LOW = np.array([-0.42, -0.22, 0.035]); POS_HIGH = np.array([0.26, 0.22, 0.30]); STEP_POS = 0.015
d = np.load(os.path.join(WORK, "train_data.npz"))
obs, act, img, lens = d["obs"], d["act"], d["img"], d["lens"]
pref = np.zeros((len(obs), 3), dtype=np.float32)
off = 0
for L in lens:
    L = int(L)
    p = obs[off, 12:15].copy().astype(np.float64)
    for t in range(L):
        pref[off + t] = p
        a = np.clip(act[off + t, :3].astype(np.float64), -1.0, 1.0)
        p = np.clip(p + a * STEP_POS, POS_LOW, POS_HIGH)
    off += L
np.savez_compressed(os.path.join(WORK, "train_data.npz"), obs=obs, act=act, img=img, lens=lens, pref=pref)
print("pref added", pref.shape, "sample", pref[:3], obs[:3, 12:15])
