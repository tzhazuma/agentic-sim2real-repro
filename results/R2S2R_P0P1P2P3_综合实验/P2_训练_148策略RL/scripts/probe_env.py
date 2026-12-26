# test imports and raw speed
import time
import numpy as np
import mujoco
import torch

print("mujoco", mujoco.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("numpy", np.__version__)
import gymnasium
print("gymnasium", gymnasium.__version__)
try:
    import matplotlib
    print("matplotlib", matplotlib.__version__)
except Exception as e:
    print("no matplotlib", e)

XML = "/tmp/r2s2r_t1_148/assets/07_scene.xml"
m = mujoco.MjModel.from_xml_path(XML)
print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "dt", m.opt.timestep)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
for nm in ["yellow_block", "orange_block", "white_basket", "white_basket_bottom", "white_basket_wx1", "white_basket_wy1", "yellow_block_g"]:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
    print("body", nm, bid, d.xpos[bid] if bid >= 0 else None)
    if gid >= 0:
        print("  geom", gid, "size", m.geom_size[gid], "pos", m.geom_pos[gid], "bodyid", m.geom_bodyid[gid])
for nm in ["yellow_block", "white_basket"]:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
    print("joint", nm, jid, m.jnt_type[jid] if jid >= 0 else None, m.jnt_qposadr[jid] if jid >= 0 else None)
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "L_tcp")
print("L_tcp xpos at init", d.site_xpos[sid], "xmat", d.site_xmat[sid].reshape(3, 3))
ql = []
for i in range(1, 9):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_joint{i}")
    ql.append(round(float(d.qpos[m.jnt_qposadr[jid]]), 4))
print("qpos L joints", ql)

# speed test: 1000 mj_step
t0 = time.time()
for _ in range(1000):
    mujoco.mj_step(m, d)
t1 = time.time()
print("1000 mj_step (with contacts?) %.3f s -> %.3f ms/step" % (t1 - t0, (t1 - t0)))

# speed test mj_forward+jac
di = mujoco.MjData(m)
t0 = time.time()
for _ in range(1000):
    mujoco.mj_forward(m, di)
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, di, jacp, None, sid)
t1 = time.time()
print("1000 fwd+jac %.3f s -> %.3f ms" % (t1 - t0, (t1 - t0)))
