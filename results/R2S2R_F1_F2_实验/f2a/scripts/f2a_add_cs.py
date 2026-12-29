# -*- coding: utf-8 -*-
"""Add observable close_steps feature (consecutive prior steps with grip command < 0.5, i.e. closing) to train_data.npz."""
import os, sys
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
from f2a_common import WORK
d = np.load(os.path.join(WORK, "train_data.npz"))
act = d["act"]; lens = d["lens"]
cs = np.zeros(len(act), dtype=np.float32)
off = 0
for L in lens:
    L = int(L)
    c = 0.0
    for t in range(L):
        cs[off + t] = c
        c = c + 1.0 if act[off + t, 3] < 0.0 else 0.0
    off += L
kw = {k: d[k] for k in d.files if k not in ("cs",)}
np.savez_compressed(os.path.join(WORK, "train_data.npz"), cs=cs, **kw)
print("cs added", cs.shape, "max", float(cs.max()), "hist", np.bincount(np.minimum(cs.astype(int), 25)))
