import os
import sys
import time
from pathlib import Path

root = Path("/data/tangzh/roma_libero_pro/3rdparty/libero_pro/src/libero/libero")
bddl_root = root / "bddl_files"
init_root = root / "init_files"
cell = sys.argv[1] if len(sys.argv) > 1 else "libero_spatial_swap"
bddl = sorted((bddl_root / cell).glob("*.bddl"))[0]
init = sorted((init_root / cell).glob("*.pruned_init"))[0]
print("MUJOCO_GL=", os.environ.get("MUJOCO_GL"), "bddl=", bddl, "init=", init, flush=True)
t0 = time.time()
import numpy as np
import torch
from robosuite.controllers import controller_factory, load_controller_config
from libero.libero.envs import OffScreenRenderEnv
print("imports ok", round(time.time() - t0, 2), flush=True)
t0 = time.time()
env = OffScreenRenderEnv(
    bddl_file_name=str(bddl),
    camera_heights=128,
    camera_widths=128,
    use_camera_obs=False,
    ignore_done=True,
    horizon=10**7,
)
print("env created", round(time.time() - t0, 2), flush=True)
env.seed(1)
e = env.env
states = torch.load(str(init), weights_only=False)
print("init states type", type(states), "len", len(states), "item shape", np.asarray(states[0]).shape, flush=True)
obs = env.reset()
e.sim.set_state_from_flattened(np.asarray(states[1]))
e.sim.forward()
t0 = time.time()
img = env.env.sim.render(camera_name="agentview", height=128, width=128)
print("render ok", round(time.time() - t0, 3), "shape", img.shape, "mean", float(img.mean()), "std", float(img.std()), flush=True)
img2 = env.env.sim.render(camera_name="robot0_eye_in_hand", height=128, width=128)
print("wrist render ok", img2.shape, "mean", float(img2.mean()), "std", float(img2.std()), flush=True)
env.close()
print("closed ok", flush=True)
