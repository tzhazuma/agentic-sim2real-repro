# -*- coding: utf-8 -*-
"""Smoke test: strict-vision runner on 149 Linux (EGL / osmesa), bc.pt rollout check."""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
XML = os.environ.get("VJ_XML", os.path.normpath(os.path.join(HERE, "..", "assets", "07_scene.xml")))

def main():
    import numpy as np
    from vision_policy_runner import VisionPolicyRunner
    from nets import load_actor, actor_to_numpy, numpy_actor_det
    t0 = time.time()
    vp = VisionPolicyRunner(XML)
    print("runner init", round(time.time() - t0, 2), "s; k_depth", vp.perc.k_depth, flush=True)
    param = [-0.20, 0.02, 10.0, 0.06, 0.0]
    o = vp.reset(param)
    print("obs0", np.round(o, 4).tolist(), flush=True)
    w, _, _ = load_actor(os.path.join(HERE, "..", "ckpts", "bc.pt"))
    wn = actor_to_numpy(w)
    t1 = time.time()
    done = False; info = {"success": False}
    for t in range(150):
        a = numpy_actor_det(wn, o[None])[0]
        o, r, done, info = vp.step(a)
        if t < 12 or done:
            print(t, "a", np.round(a, 2).tolist(), "o12-27", np.round(o[12:], 3).tolist(), "done", done, info, flush=True)
        if done:
            break
    print("rollout steps", t + 1, "success", info["success"], "wall", round(time.time() - t1, 2), "s -> %.1f ms/step" % (1000 * (time.time() - t1) / (t + 1)), flush=True)

if __name__ == "__main__":
    main()
