import sys
import libero
import robosuite
import mujoco
import torch
import numpy as np
import roma
from libero.libero import get_libero_path

print("python", sys.version.split()[0])
print("libero", libero.__file__)
print("robosuite", robosuite.__version__, robosuite.__file__)
print("mujoco", mujoco.__version__)
print("torch", torch.__version__, "numpy", np.__version__)
print("roma", roma.__file__)
print("bddl path", get_libero_path("bddl_files"))
print("init path", get_libero_path("init_states"))
try:
    from libero.libero.envs import OffScreenRenderEnv
    print("OffScreenRenderEnv ok", OffScreenRenderEnv)
except Exception as e:
    print("OffScreenRenderEnv fail", repr(e))
