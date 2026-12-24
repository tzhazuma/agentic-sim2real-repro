# -*- coding: utf-8 -*-
"""Clean dynamic MuJoCo twin (real calibrated camera & layout) + scripted pick-place + latency protocols.

Policy observes object 3D positions in the digital twin at the START of its think (stale during think
in real-time protocols). Real-time protocols advance physics by think*rate while policy thinks.
"""
import json, os, math
import numpy as np
from PIL import Image
import mujoco

BASE = r"C:\Users\tzh03\lab_modeling_work"
OUT = r"C:\Users\tzh03\Downloads\复现结果\实验室场景建模\mujoco_twin"
os.makedirs(OUT, exist_ok=True)

cam_pnp = json.load(open(os.path.join(BASE, "cam_pnp.json"), encoding="utf-8"))
obj_pts_mm = json.load(open(os.path.join(BASE, "board_obj_points_mm.json"), encoding="utf-8"))
D = np.diag([1.0, -1.0, -1.0])
board_mm_to_mj = lambda P: (D @ np.asarray(P, float).reshape(3)) / 1000.0

d = cam_pnp["p110"]
K = np.array([[d["f_px"],0,d["cx"]],[0,d["f_px"],d["cy"]],[0,0,1.0]])
R = np.array(d["R_board_to_cam"]); t = np.array(d["t_board_to_cam_mm"])
C_mj = board_mm_to_mj(-R.T @ t)
ex_mj = D @ R[0, :]; ey_up_mj = D @ (-R[1, :]); ez_fwd_mj = D @ R[2, :]
ex_mj /= np.linalg.norm(ex_mj); ey_up_mj /= np.linalg.norm(ey_up_mj)
fovy = math.degrees(2 * math.atan(d["H"] / (2.0 * d["f_px"])))

def ray_to_plane(px_uv, z_mj):
    u, v = px_uv
    dc0 = (u - d["cx"]) / d["f_px"]; dc1 = (v - d["cy"]) / d["f_px"]
    dw = dc0 * ex_mj + dc1 * (-ey_up_mj) + 1.0 * ez_fwd_mj
    dw /= np.linalg.norm(dw)
    s = (z_mj - C_mj[2]) / dw[2]
    return C_mj + s * dw

# Key positions from calibrated rays (board local metric frame in MuJoCo world)
brick_px = (878, 679)
tray_px = (215, 795)
cup_px = (1146, 355)
red_px = (1291, 595)
bin_px = (545, 312)
puck_px = (620, 712)

brick_xy = ray_to_plane(brick_px, 0.012)[:2]
tray_xy = ray_to_plane(tray_px, 0.01)[:2]
cup_xyz = ray_to_plane(cup_px, 0.042)
red_xyz = ray_to_plane(red_px, 0.025)
puck_xy = ray_to_plane(puck_px, 0.01)[:2]
bin_xy = ray_to_plane(bin_px, 0.04)[:2]

# Clean dynamic MJCF: body origins AT center of mass / base center consistent with freejoint
# brick: body origin = center of base box (half-height 0.009), studs above at z local 0.018..0.025 -> rest height above table = 0.009
brick_rest_z = 0.009

markers_xml = []
for mid, pts in obj_pts_mm.items():
    c_mm = np.mean(np.array(pts), axis=0)
    c_mj = board_mm_to_mj([c_mm[0], c_mm[1], -1.2])
    markers_xml.append(
        f'<geom name="mk_{mid}" type="box" pos="{c_mj[0]:.5f} {c_mj[1]:.5f} 0.0008" size="0.0082 0.0082 0.0002" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>'
    )

# hollow blue bin visual near bin_xy (static, collision disabled so it never traps our target brick)
bx, by = bin_xy
bin_geoms = (
    f'<body name="blue_bin_vis" pos="{bx:.4f} {by:.4f} 0">'
    f'<geom type="box" pos="0 0 0.004" size="0.09 0.065 0.004" rgba="0.12 0.35 0.88 1" contype="0" conaffinity="0"/>'
    f'<geom type="box" pos="0.085 0 0.04" size="0.005 0.065 0.04" rgba="0.08 0.28 0.8 1" contype="0" conaffinity="0"/>'
    f'<geom type="box" pos="-0.085 0 0.04" size="0.005 0.065 0.04" rgba="0.08 0.28 0.8 1" contype="0" conaffinity="0"/>'
    f'<geom type="box" pos="0 0.06 0.04" size="0.09 0.005 0.04" rgba="0.08 0.28 0.8 1" contype="0" conaffinity="0"/>'
    f'<geom type="box" pos="0 -0.06 0.04" size="0.09 0.005 0.04" rgba="0.08 0.28 0.8 1" contype="0" conaffinity="0"/>'
    f'</body>'
)

stud_svg = "".join(
    f'<geom type="cylinder" pos="{u*0.032:.4f} 0 {0.007+0.0075:.4f}" size="0.008 0.0075" rgba="0.06 0.4 0.96 1" mass="0.005"/>'
    for u in (-1.5, -0.5, 0.5, 1.5)
)

xml = f"""<mujoco model="piper_twin_dynamic">
  <option timestep="0.002"/>
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <worldbody>
    <light pos="-0.2 -0.2 1.2" dir="0.1 0.1 -1" diffuse="0.8 0.8 0.8" ambient="0.35 0.35 0.35"/>
    <geom name="table" type="plane" size="1.5 1.5 0.01" rgba="0.20 0.56 0.49 1" friction="1 0.005 0.0001"/>
    <geom name="board_bg" type="box" pos="0.0875 -0.0625 0.0002" size="0.10 0.075 0.0002" rgba="0.92 0.92 0.9 1" contype="0" conaffinity="0"/>
    {''.join(markers_xml)}
    {bin_geoms}
    <body name="blue_brick" pos="{brick_xy[0]:.5f} {brick_xy[1]:.5f} {brick_rest_z:.5f}">
      <freejoint name="brick_j"/>
      <geom name="brick_base" type="box" size="0.064 0.016 0.009" rgba="0.05 0.38 0.95 1" mass="0.05" friction="1 0.005 0.0001"/>
      {stud_svg}
    </body>
    <body name="yellow_puck" pos="{puck_xy[0]:.5f} {puck_xy[1]:.5f} 0.01">
      <freejoint name="puck_j"/>
      <geom type="cylinder" size="0.021 0.01" rgba="0.92 0.95 0.12 1" mass="0.03"/>
    </body>
    <body name="cup" pos="{cup_xyz[0]:.5f} {cup_xyz[1]:.5f} 0.042">
      <geom type="cylinder" size="0.037 0.042" rgba="0.74 0.86 0.96 1" contype="0" conaffinity="0"/>
    </body>
    <body name="red_bracket" pos="{red_xyz[0]:.5f} {red_xyz[1]:.5f} 0.02">
      <geom type="box" size="0.03 0.02 0.02" rgba="0.9 0.15 0.12 1" contype="0" conaffinity="0"/>
    </body>
    <body name="goal_tray" mocap="true" pos="{tray_xy[0]:.5f} {tray_xy[1]:.5f} 0.004">
      <geom type="cylinder" size="0.04 0.004" rgba="0.98 0.98 0.96 1" contype="0" conaffinity="0"/>
    </body>
    <body name="eef" mocap="true" pos="{brick_xy[0]-0.08:.5f} {brick_xy[1]-0.06:.5f} 0.16">
      <geom type="sphere" size="0.006" rgba="0.2 0.2 0.25 1" contype="0" conaffinity="0"/>
    </body>
    <camera name="view_cam" pos="{C_mj[0]:.6f} {C_mj[1]:.6f} {C_mj[2]:.6f}" xyaxes="{' '.join(f'{v:.6f}' for v in np.concatenate([ex_mj, ey_up_mj]))}" fovy="{fovy:.4f}"/>
  </worldbody>
  <equality><weld name="grasp" body1="eef" body2="blue_brick" active="false"/></equality>
</mujoco>"""

open(os.path.join(OUT, "dynamic_twin_scene.xml"), "w", encoding="utf-8").write(xml)
model = mujoco.MjModel.from_xml_string(xml)
model.eq_solref[0] = [0.004, 1.0]
model.eq_solimp[0, :3] = [0.98, 0.99, 0.001]
data = mujoco.MjData(model)
renderer = None

eef_mid = int(model.body_mocapid[model.body("eef").id])
tray_mid = int(model.body_mocapid[model.body("goal_tray").id])
j_adr = int(model.joint("brick_j").qposadr[0])
brick_qpos0 = data.qpos[j_adr:j_adr+7].copy()
tray_qpos0 = data.mocap_pos[tray_mid].copy()
eef_qpos0 = data.mocap_pos[eef_mid].copy()

def reset_env(seed, jitter=0.004):
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(model, data)
    q = brick_qpos0.copy()
    q[0] += rng.normal(0, jitter); q[1] += rng.normal(0, jitter)
    data.qpos[j_adr:j_adr+7] = q
    data.mocap_pos[tray_mid] = tray_qpos0
    data.mocap_pos[eef_mid] = eef_qpos0
    data.eq_active[0] = 0
    mujoco.mj_forward(model, data)

state = {"grasping": False, "offset": np.zeros(3)}

def set_grasp(on):
    if on and not state["grasping"]:
        b = data.body("blue_brick").xpos.copy()
        state["offset"] = b - data.mocap_pos[eef_mid]
    state["grasping"] = bool(on)

def run_episode(protocol, t_think, seed, T_budget=25.0, amp=0.05, period=6.0):
    reset_env(seed)
    rate = {"offline": 0.0, "rt_0.25": 0.25, "rt_1.0": 1.0}[protocol]
    dt = 0.05
    t_sim = 0.0
    phase = "to_brick"
    released = False
    last_obs_goal = tray_qpos0[:2].copy()
    last_obs_brick = data.body("blue_brick").xpos[:2].copy()

    def advance(dt_):
        nonlocal t_sim
        n = max(1, int(round(dt_ / dt)))
        for _ in range(n):
            t_sim += dt
            data.mocap_pos[tray_mid][0] = tray_qpos0[0] + amp * math.sin(2 * math.pi * t_sim / period)
            if state["grasping"]:
                target_pos = data.mocap_pos[eef_mid] + state["offset"]
                data.qpos[j_adr:j_adr+3] = target_pos
                data.qpos[j_adr+3:j_adr+7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[j_adr:j_adr+6] = 0.0
            mujoco.mj_step(model, data)

    for step in range(2000):
        if t_sim >= T_budget:
            break
        # perceive at START of think
        obs_b = data.body("blue_brick").xpos[:2].copy()
        obs_t = data.mocap_pos[tray_mid][:2].copy()

        # think latency advances world in realtime protocols
        if rate > 0 and t_think > 0:
            advance(t_think * rate)

        ee = data.mocap_pos[eef_mid].copy()
        bx, by = obs_b
        # goal estimate: use freshly perceived tray (stale by think*rate in realtime)
        gx, gy = obs_t

        if phase == "to_brick":
            wp = np.array([bx, by, 0.12])
            if np.hypot(ee[0]-bx, ee[1]-by) < 0.004 and abs(ee[2]-0.12) < 0.01:
                phase = "descend"
        elif phase == "descend":
            wp = np.array([bx, by, 0.022])
            if ee[2] <= 0.025:
                set_grasp(True)
                advance(0.1)  # grip settle
                phase = "lift"
        elif phase == "lift":
            wp = np.array([bx, by, 0.14])
            bz = data.body("blue_brick").xpos[2]
            if bz >= 0.09 and ee[2] >= 0.13:
                phase = "to_goal"
        elif phase == "to_goal":
            # track tray using fresh observations in offline, stale per-think in rt (re-perceive each cycle above)
            wp = np.array([gx, gy, 0.14])
            if math.hypot(ee[0]-gx, ee[1]-gy) < 0.006:
                phase = "lower"
        elif phase == "lower":
            release_z_ee = max(0.025, 0.005 + 0.009 - float(state["offset"][2]))
            wp = np.array([gx, gy, release_z_ee])
            if ee[2] <= release_z_ee + 0.005:
                set_grasp(False)
                released = True
                advance(0.4)
                phase = "retreat"
        elif phase == "retreat":
            wp = np.array([gx, gy, 0.22])
            if ee[2] >= 0.21:
                phase = "done"
        else:
            wp = ee

        delta = wp - ee
        dist = np.linalg.norm(delta)
        step_len = 0.45 * dt
        if dist > 1e-6:
            delta = delta / dist * min(dist, step_len)
        data.mocap_pos[eef_mid] = ee + delta
        advance(dt)

        if phase == "done":
            b = data.body("blue_brick").xpos
            tray_now = data.mocap_pos[tray_mid][:2]
            fd = float(np.hypot(b[0]-tray_now[0], b[1]-tray_now[1]))
            success = bool(fd < 0.035 and 0.005 < b[2] < 0.04)
            return {"protocol": protocol, "t_think": t_think, "seed": seed, "success": success,
                    "time": round(t_sim, 2), "at_score": round(max(0.0, 1.0 - t_sim/T_budget) if success else 0.0, 3),
                    "final_dist_mm": round(fd*1000, 1), "released": released, "final_img": data, "renderer_ref": None}

    b = data.body("blue_brick").xpos
    tray_now = data.mocap_pos[tray_mid][:2]
    fd = float(np.hypot(b[0]-tray_now[0], b[1]-tray_now[1]))
    return {"protocol": protocol, "t_think": t_think, "seed": seed, "success": False,
            "time": round(t_sim, 2), "at_score": 0.0, "final_dist_mm": round(fd*1000, 1),
            "released": released, "final_img": data, "renderer_ref": None}

# render initial view at 1920x1080 with dedicated hi-res renderer for report visuals
hi_rend = mujoco.Renderer(model, 1080, 1920)
reset_env(0)
hi_rend.update_scene(data, camera=model.camera("view_cam").id)
Image.fromarray(hi_rend.render()).save(os.path.join(OUT, "dyn_twin_initial.png"))

rows = []
for protocol in ("offline", "rt_0.25", "rt_1.0"):
    for th in (0.05, 0.3, 0.9):
        eps = [run_episode(protocol, th, seed=s) for s in range(5)]
        sr = float(np.mean([e["success"] for e in eps]))
        at = float(np.mean([e["at_score"] for e in eps]))
        mt = float(np.mean([e["time"] for e in eps]))
        md = float(np.mean([e["final_dist_mm"] for e in eps]))
        print(f"[{protocol:8s} think={th:.2f}s] SR={sr:.2f} AT={at:.3f} mean_t={mt:.2f}s mean_dist={md:.1f}mm", flush=True)
        rows.append({"protocol": protocol, "t_think": th, "n": len(eps), "sr": sr, "at": at, "mean_t": mt, "mean_dist_mm": md,
                     "episodes": [{k: v for k, v in e.items() if k not in ("final_img", "renderer_ref")} for e in eps]})
        if (protocol, th) in [("offline", 0.05), ("rt_1.0", 0.9)]:
            hi_rend.update_scene(eps[0]["final_img"], camera=model.camera("view_cam").id)
            Image.fromarray(hi_rend.render()).save(os.path.join(OUT, f"dyn_after_{protocol}_{th:.2f}.png"))

json.dump(rows, open(os.path.join(OUT, "twin_latency_results.json"), "w"), indent=2)
print("all done")
