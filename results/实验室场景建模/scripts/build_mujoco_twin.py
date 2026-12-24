# -*- coding: utf-8 -*-
"""MuJoCo digital twin of the user's tabletop from calibrated camera + verified object geometry."""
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

def board_mm_to_mj(P_mm):
    return (D @ np.asarray(P_mm, float).reshape(3)) / 1000.0

def cam_config(name):
    d = cam_pnp[name]
    K = np.array([[d["f_px"],0,d["cx"]],[0,d["f_px"],d["cy"]],[0,0,1.0]])
    R = np.array(d["R_board_to_cam"])
    t = np.array(d["t_board_to_cam_mm"])
    C_b = -R.T @ t
    C_mj = board_mm_to_mj(C_b)
    ex_mj = D @ R[0, :]
    ey_up_mj = D @ (-R[1, :])
    ez_fwd_mj = D @ R[2, :]
    ex_mj /= np.linalg.norm(ex_mj); ey_up_mj /= np.linalg.norm(ey_up_mj)
    fovy = math.degrees(2 * math.atan(d["H"] / (2.0 * d["f_px"])))

    def project(P_mj):
        rel = np.asarray(P_mj) - C_mj
        x = rel @ ex_mj; yup = rel @ ey_up_mj; z = rel @ ez_fwd_mj
        return np.array([d["cx"] + d["f_px"] * x / z, d["cy"] - d["f_px"] * yup / z])

    test_pb = np.array([50.0, 30.0, 0.0])
    pc = R @ test_pb + t
    u_cv, v_cv = (K @ pc)[:2] / pc[2]
    u_mj, v_mj = project(board_mm_to_mj(test_pb))
    assert math.hypot(u_cv - u_mj, v_cv - v_mj) < 1e-6

    def ray_to_plane(px_uv, z_mj):
        u, v = px_uv
        dc0 = (u - d["cx"]) / d["f_px"]
        dc1 = (v - d["cy"]) / d["f_px"]  # downward in image
        dw = dc0 * ex_mj + dc1 * (-ey_up_mj) + 1.0 * ez_fwd_mj
        dw /= np.linalg.norm(dw)
        s = (z_mj - C_mj[2]) / dw[2]
        return C_mj + s * dw

    return {"pos": C_mj, "xyaxes": np.concatenate([ex_mj, ey_up_mj]), "fovy": fovy,
            "ray_to_plane": ray_to_plane, "project": project}

cam110 = cam_config("p110")
cam092 = cam_config("p092")
print("camera self-check passed")

scene_objs = [
    dict(id="blue_bin", kind="bin", px=(545, 312), h=0.04, dims=(0.20, 0.15, 0.08), rgba=(0.10, 0.32, 0.85), axis=((475,230),(615,395))),
    dict(id="blue_cloth", kind="box", px=(590, 355), h=0.055, dims=(0.15, 0.13, 0.035), rgba=(0.16, 0.42, 0.90), axis=((450,220),(740,490))),
    dict(id="yellow_bag", kind="box", px=(785, 80), h=0.015, dims=(0.22, 0.15, 0.03), rgba=(0.95, 0.88, 0.10), axis=((500,80),(1080,80))),
    dict(id="white_tray", kind="box", px=(215, 795), h=0.012, dims=(0.10, 0.09, 0.024), rgba=(0.95, 0.95, 0.93), axis=((60,780),(370,810))),
    dict(id="yellow_puck", kind="cyl", px=(620, 712), h=0.010, dims=(0.021, 0.021, 0.010), rgba=(0.92, 0.95, 0.12), axis=None),
    dict(id="blue_brick", kind="brick", px=(878, 679), h=0.012, dims=(0.128, 0.032, 0.018), rgba=(0.05, 0.38, 0.95), axis=((905,485),(848,862))),
    dict(id="tool_bar", kind="box", px=(960, 320), h=0.006, dims=(0.15, 0.026, 0.012), rgba=(0.84, 0.93, 0.93), axis=((1005,155),(915,480))),
    dict(id="black_screw", kind="screw", px=(1000, 692), h=0.004, dims=(0.045, 0.003, 0.003), rgba=(0.12, 0.12, 0.13), axis=((995,630),(1012,758))),
    dict(id="cup", kind="cup", px=(1146, 355), h=0.042, dims=(0.037, 0.037, 0.042), rgba=(0.74, 0.86, 0.96), axis=None),
    dict(id="red_bracket", kind="lbracket", px=(1291, 595), h=0.025, dims=(0.06, 0.04, 0.05), rgba=(0.90, 0.15, 0.12), axis=None),
    dict(id="hair_tie", kind="cyl_flat", px=(1228, 216), h=0.010, dims=(0.04, 0.04, 0.009), rgba=(0.92, 0.35, 0.22), axis=None),
    dict(id="black_stand", kind="lbracket", px=(1352, 296), h=0.025, dims=(0.07, 0.05, 0.05), rgba=(0.12, 0.13, 0.15), axis=None),
]

for o in scene_objs:
    o["pos"] = cam110["ray_to_plane"](o["px"], o["h"])
    if o["axis"]:
        p1 = cam110["ray_to_plane"](o["axis"][0], o["h"])
        p2 = cam110["ray_to_plane"](o["axis"][1], o["h"])
        d = p2[:2] - p1[:2]
        o["yaw_deg"] = math.degrees(math.atan2(d[1], d[0]))
    else:
        o["yaw_deg"] = 0.0

def rgba_s(rgba):
    return " ".join(f"{v:.3f}" for v in rgba) + " 1.0"

# Board geometry: outer white paper slab (slightly larger than 175x125mm board) at low z, dark markers above it
markers_xml = []
for mid, pts in obj_pts_mm.items():
    c_mm = np.mean(np.array(pts), axis=0)
    c_mj = board_mm_to_mj([c_mm[0], c_mm[1], -1.2])  # 1.2 mm above table -> above white board top (0.6mm)
    markers_xml.append(
        f'    <geom name="mk_{mid}" type="box" pos="{c_mj[0]:.5f} {c_mj[1]:.5f} {c_mj[2]:.5f}" size="0.0082 0.0082 0.0002" rgba="0.10 0.10 0.10 1" contype="0" conaffinity="0"/>'
    )

objs_xml = []
for o in scene_objs:
    x, y, z = o["pos"]
    L, W, H = o["dims"]
    yaw = o["yaw_deg"]
    c = rgba_s(o["rgba"])
    n = o["id"]
    if o["kind"] == "bin":
        t = 0.008; hw = H / 2
        objs_xml.append(
            f'    <body name="{n}" pos="{x:.5f} {y:.5f} 0" euler="0 0 {math.radians(yaw):.4f}">'
            f'<geom type="box" pos="0 0 {t/2:.4f}" size="{L/2:.4f} {W/2:.4f} {t/2:.4f}" rgba="{c}"/>'
            f'<geom type="box" pos="{L/2-t/2:.4f} 0 {hw:.4f}" size="{t/2:.4f} {W/2:.4f} {hw:.4f}" rgba="{c}"/>'
            f'<geom type="box" pos="{-L/2+t/2:.4f} 0 {hw:.4f}" size="{t/2:.4f} {W/2:.4f} {hw:.4f}" rgba="{c}"/>'
            f'<geom type="box" pos="0 {W/2-t/2:.4f} {hw:.4f}" size="{L/2:.4f} {t/2:.4f} {hw:.4f}" rgba="{c}"/>'
            f'<geom type="box" pos="0 {-W/2+t/2:.4f} {hw:.4f}" size="{L/2:.4f} {t/2:.4f} {hw:.4f}" rgba="{c}"/>'
            f"</body>"
        )
    elif o["kind"] == "brick":
        stud_x = (-1.5, -0.5, 0.5, 1.5)
        stud_r = 0.0082; stud_h = 0.0070; base_h = o["dims"][2]
        sx = " ".join(
            f'<geom type="cylinder" pos="{u*0.032:.4f} 0 {base_h + stud_h:.4f}" size="{stud_r:.4f} {stud_h:.4f}" rgba="{c}"/>'
            for u in stud_x
        )
        objs_xml.append(
            f'    <body name="{n}" pos="{x:.5f} {y:.5f} 0" euler="0 0 {math.radians(yaw):.4f}">'
            f'<geom type="box" pos="0 0 {base_h/2:.4f}" size="{L/2:.4f} {W/2:.4f} {base_h/2:.4f}" rgba="{c}"/>{sx}</body>'
        )
    elif o["kind"] in ("cyl", "cup", "cyl_flat"):
        objs_xml.append(
            f'    <body name="{n}" pos="{x:.5f} {y:.5f} {z:.5f}">'
            f'<geom type="cylinder" size="{W:.4f} {H:.4f}" rgba="{c}"/></body>'
        )
    elif o["kind"] == "screw":
        objs_xml.append(
            f'    <body name="{n}" pos="{x:.5f} {y:.5f} 0.003" euler="0 0 {math.radians(yaw):.4f}">'
            f'<geom type="cylinder" pos="0 0 0" euler="0 1.5708 0" size="0.003 0.022" rgba="{c}"/>'
            f'<geom type="cylinder" pos="-0.022 0 0" euler="0 1.5708 0" size="0.005 0.003" rgba="{c}"/></body>'
        )
    elif o["kind"] == "lbracket":
        objs_xml.append(
            f'    <body name="{n}" pos="{x:.5f} {y:.5f} 0">'
            f'<geom type="box" pos="0 0 0.004" size="{L/2:.4f} {W/2:.4f} 0.004" rgba="{c}"/>'
            f'<geom type="box" pos="{-L/2+0.008:.4f} 0 {H/2:.4f}" size="0.008 {W/2:.4f} {H/2:.4f}" rgba="{c}"/></body>'
        )
    else:
        objs_xml.append(
            f'    <body name="{n}" pos="{x:.5f} {y:.5f} {z:.5f}" euler="0 0 {math.radians(yaw):.4f}">'
            f'<geom type="box" size="{L/2:.4f} {W/2:.4f} {H/2:.4f}" rgba="{c}"/></body>'
        )

cams_xml = []
for cname, camcfg in [("cam110", cam110), ("cam092", cam092)]:
    xy = camcfg["xyaxes"]; pos = camcfg["pos"]
    cams_xml.append(
        f'    <camera name="{cname}" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" xyaxes="{" ".join(f"{v:.6f}" for v in xy)}" fovy="{camcfg["fovy"]:.4f}"/>'
    )

xml = f"""<mujoco model="lab_piper_tabletop_twin">
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <option timestep="0.002"/>
  <worldbody>
    <light pos="-0.2 -0.2 1.2" dir="0.1 0.1 -1" diffuse="0.8 0.8 0.8" ambient="0.35 0.35 0.35"/>
    <light pos="0.4 0.3 0.9" dir="-0.2 -0.1 -1" diffuse="0.35 0.35 0.35"/>
    <geom name="table" type="plane" size="1.5 1.5 0.01" rgba="0.20 0.56 0.49 1"/>
    <geom name="board_bg" type="box" pos="0.0875 -0.0625 0.0002" size="0.105 0.080 0.0002" rgba="0.95 0.95 0.94 1" contype="0" conaffinity="0"/>
{chr(10).join(markers_xml)}
{chr(10).join(objs_xml)}
{chr(10).join(cams_xml)}
  </worldbody>
</mujoco>"""

open(os.path.join(OUT, "scene_twin.xml"), "w", encoding="utf-8").write(xml)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, 1080, 1920)

# Save scene metadata
meta = {"objects": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in o.items() if k != "axis"} for o in scene_objs]}
json.dump(meta, open(os.path.join(OUT, "scene_positions.json"), "w"), indent=2, ensure_ascii=False)

for view_name, cname, real_path, camcfg in [
    ("p110", "cam110", r"C:\Users\tzh03\lab_modeling_work\det_input\p110.jpg", cam110),
    ("p092", "cam092", r"C:\Users\tzh03\lab_modeling_work\det_input\p092.jpg", cam092),
]:
    cid = model.camera(cname).id
    renderer.update_scene(data, camera=cid)
    sim_img = renderer.render()
    Image.fromarray(sim_img).save(os.path.join(OUT, f"render_{view_name}.png"))

    # check MuJoCo's actual camera matrix projection via marker positions in render (dark square detection on white board)
    # Build comparison figure: left real, middle sim, right blend (50/50)
    real_im = Image.open(real_path).convert("RGB").resize((1920, 1080))
    sim_pil = Image.fromarray(sim_img)
    blend = Image.blend(real_im, sim_pil, 0.5)
    real_im.resize((960, 540)).save(os.path.join(OUT, f"_tmp_r_{view_name}.jpg"))
    # compose 3 panels at 960x540 each
    comp = Image.new("RGB", (960*3, 540))
    comp.paste(real_im.resize((960, 540)), (0, 0))
    comp.paste(sim_pil.resize((960, 540)), (960, 0))
    comp.paste(blend.resize((960, 540)), (1920, 0))
    comp.save(os.path.join(OUT, f"compare_{view_name}.png"))

    # numeric check: for each scene object compute projected 3D body center vs real image pixel via camcfg
    # and compute centroid error between simulated marker dark-square detection and real markers if possible
print("rendered views saved to", OUT)
