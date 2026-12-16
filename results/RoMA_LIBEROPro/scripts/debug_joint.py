import mujoco
import numpy as np
import robosuite
from robosuite.utils import binding_utils
print("mujoco", mujoco.__version__)
print([(n, int(getattr(mujoco.mjtJoint, n))) for n in dir(mujoco.mjtJoint) if n.startswith("mjJNT")])
j = np.int32(3)
print(type(j), j == mujoco.mjtJoint.mjJNT_HINGE, j in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE))
print("eq3", mujoco.mjtJoint.mjJNT_HINGE == 3)
import inspect
src = inspect.getsource(binding_utils.MujocoModel.get_joint_qpos_addr)
print(src)
