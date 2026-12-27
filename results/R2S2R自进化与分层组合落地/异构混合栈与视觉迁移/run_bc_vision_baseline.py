# -*- coding: utf-8 -*-
import json, sys, time, numpy as np
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\scripts")
from vision_policy_runner import VisionPolicyRunner
from local_policy_env import sample_params
from nets import load_actor, actor_to_numpy, numpy_actor_det

xml_w = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"
ckpt = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\ckpt\bc.pt"
out_path = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\tzh03\piper_hier_bridge\bc_vision_baseline.json"
n_ep = int(sys.argv[3]) if len(sys.argv) > 3 else 30

actor, _, _ = load_actor(ckpt)
w = actor_to_numpy(actor)
runner = VisionPolicyRunner(xml_w)

conds = [
    ("gt_train", None, False, 0.0, "train"),
    ("vision_clean_train", (0.0, 0.0), False, 0.0, "train"),
    ("vision_bias2cm_train", (0.02, -0.015), False, 0.0, "train"),
    ("vision_bias2cm_glare_train", (0.02, -0.015), True, 8.0, "train"),
    ("vision_bias3.5cm_glare_train", (0.03, 0.02), True, 8.0, "train"),
    ("vision_bias2cm_glare_stress", (0.02, -0.015), True, 8.0, "stress"),
]
res = {"ckpt": ckpt, "n_ep": n_ep, "cond_results": {}}
t0 = time.time()
for name, bias, glare, noise, dist in conds:
    ok = 0; trials = []
    rng = np.random.default_rng(4242)  # identical seeds across conditions for paired comparison
    for i in range(n_ep):
        params = sample_params(rng, dist)
        runner.global_bias = np.zeros(2) if bias is None else np.array(bias)
        runner.topcam_glare = glare; runner.topcam_noise = noise
        runner.env.perception_mode = "gt" if bias is None else "custom"
        o = runner.reset(params)
        done = False
        for t in range(150):
            a = numpy_actor_det(w, o[None])[0]
            o, r, done, info = runner.step(a)
            if done:
                break
        ok += int(info["success"])
        trials.append(bool(info["success"]))
    res["cond_results"][name] = {"success_rate": ok/n_ep, "n_ok": ok, "n": n_ep, "trials": trials}
    print(f"{name}: {ok}/{n_ep} ({ok/n_ep*100:.1f}%), elapsed {time.time()-t0:.0f}s", flush=True)
json.dump(res, open(out_path, "w"), indent=2)
print("SAVED", out_path, flush=True)
