# -*- coding: utf-8 -*-
import sys, time, numpy as np
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\scripts")
from vision_policy_runner import VisionPolicyRunner
from local_policy_env import sample_params
from nets import load_actor, actor_to_numpy, numpy_actor_det

xml_w = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"
actor, _, _ = load_actor(r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\ckpt\bc.pt")
w = actor_to_numpy(actor)
runner = VisionPolicyRunner(xml_w)
cal = runner.perc.calibrate_depth(xml_w)
print("depth scale cal:", cal, flush=True)

for name, bias, glare, noise in [
    ("gt_obs", None, False, 0),
    ("pure_vision_clean", (0.0, 0.0), False, 0),
    ("pure_vision_bias2cm", (0.02, -0.015), False, 0),
    ("pure_vision_bias3.5cm_glare", (0.03, 0.02), True, 8.0),
]:
    ok = 0; t0 = time.time()
    rng = np.random.default_rng(123)
    for i in range(12):
        params = sample_params(rng, "train")
        runner.global_bias = np.zeros(2) if bias is None else np.array(bias)
        runner.topcam_glare = glare; runner.topcam_noise = noise
        runner.env.perception_mode = "gt" if bias is None else "custom"
        o = runner.reset(params)
        done = False
        for t in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, r, done, info = runner.step(a)
            if done: break
        ok += int(info["success"])
    dt = time.time() - t0
    print(f"{name}: {ok}/12 success, wall {dt:.1f}s", flush=True)
