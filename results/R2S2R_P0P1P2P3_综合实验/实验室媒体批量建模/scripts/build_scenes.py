# -*- coding: utf-8 -*-
"""Build MuJoCo scene XMLs, render comparison previews, and write scene_manifest.json
from the clustered annotations (representatives of each cluster).
"""
import os, sys, re, json, math, copy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, r"C:\Users\tzh03\piper_extract_local")

import mujoco
import scene_lib as sl
from cluster_scenes import cat_of, norm_color, effective_scene_type

FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"
PHOTO_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
FRAME_DIR = os.path.join(OUT_DIR, "frames")
SCENE_DIR = os.path.join(OUT_DIR, "scenes")
PREV_DIR = os.path.join(OUT_DIR, "previews")
RENDER_DIR = os.path.join(PREV_DIR, "renders")
os.makedirs(SCENE_DIR, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)

COLOR_MAP = {
    "blue": "0.08 0.36 0.75 1", "lightblue": "0.55 0.82 0.92 1", "red": "0.86 0.13 0.10 1",
    "green": "0.15 0.62 0.25 1", "yellow": "0.95 0.80 0.10 1", "orange": "0.96 0.48 0.14 1",
    "white": "0.92 0.92 0.92 1", "grey": "0.55 0.55 0.57 1", "gray": "0.55 0.55 0.57 1",
    "black": "0.08 0.08 0.09 1", "brown": "0.56 0.38 0.20 1", "tan": "0.80 0.62 0.32 1",
    "pink": "0.90 0.55 0.65 1", "purple": "0.55 0.30 0.70 1", "cyan": "0.20 0.65 0.70 1",
}

Q_HOME = {"L": np.deg2rad(np.array([-10.0, 85.0, -65.0, 0.0, 40.0, 0.0])),
          "R": np.deg2rad(np.array([10.0, 85.0, -65.0, 0.0, 40.0, 0.0]))}
# default arm mounts for tabletop scenes (back-left / back-right corners, facing the workspace)
ARM_LAYOUT_TABLETOP = [
    {"prefix": "L_", "base_name": "baseL", "bx": -0.60, "by": 0.30, "yaw": -22.0, "side": "L", "wrist_cam": False},
    {"prefix": "R_", "base_name": "baseR", "bx": 0.66, "by": 0.30, "yaw": 202.0, "side": "R", "wrist_cam": True},
]
WORKSPACE = {"half_x": 0.36, "half_y": 0.26}   # VLM layout workspace 0.72 m x 0.52 m inside 0.9 x 0.7 table mat
MAT_SIZE = (0.45, 0.35, 0.02)                  # half sizes x,y; top surface at z=0


def c_rgba(color):
    c = norm_color(color)
    return COLOR_MAP.get(c, "0.62 0.62 0.62 1")


def sanitize(name):
    s = re.sub(r"[^a-zA-Z0-9_]", "_", str(name))
    if not s or s[0].isdigit():
        s = "o_" + s
    return s


# ----------------------------------------------------------------------------- geometry helpers
def geoms_hollow_box(hx, hy, h, wall=0.004, bottom=0.004):
    g = [f'<geom type="box" size="{hx:.4f} {hy:.4f} {bottom/2:.4f}" pos="0 0 {bottom/2:.4f}" rgba="{{C}}"/>']
    g.append(f'<geom type="box" size="{wall/2:.4f} {hy:.4f} {h/2:.4f}" pos="{-(hx-wall/2):.4f} 0 {h/2:.4f}" rgba="{{C}}"/>')
    g.append(f'<geom type="box" size="{wall/2:.4f} {hy:.4f} {h/2:.4f}" pos="{(hx-wall/2):.4f} 0 {h/2:.4f}" rgba="{{C}}"/>')
    g.append(f'<geom type="box" size="{max(hx-wall, 0.004):.4f} {wall/2:.4f} {h/2:.4f}" pos="0 {-(hy-wall/2):.4f} {h/2:.4f}" rgba="{{C}}"/>')
    g.append(f'<geom type="box" size="{max(hx-wall, 0.004):.4f} {wall/2:.4f} {h/2:.4f}" pos="0 {(hy-wall/2):.4f} {h/2:.4f}" rgba="{{C}}"/>')
    return "".join(g)


def geoms_round_container(radius, h, nseg=16, wall=0.004, bottom=0.004, has_bottom=True):
    g = []
    if has_bottom:
        g.append(f'<geom type="cylinder" size="{max(radius-wall,0.004):.4f} {bottom/2:.4f}" pos="0 0 {bottom/2:.4f}" rgba="{{C}}"/>')
    rc = radius - wall / 2
    seg_half = math.pi * radius / nseg * 1.08
    for k in range(nseg):
        ang = 2 * math.pi * k / nseg
        px, py = rc * math.cos(ang), rc * math.sin(ang)
        yaw = ang + math.pi / 2
        qw, qz = math.cos(yaw / 2), math.sin(yaw / 2)
        g.append(f'<geom type="box" size="{seg_half:.4f} {wall/2:.4f} {h/2:.4f}" pos="{px:.4f} {py:.4f} {h/2:.4f}" quat="{qw:.5f} 0 0 {qz:.5f}" rgba="{{C}}"/>')
    return "".join(g)


def geoms_ring(radius, h, thickness=0.012, nseg=16):
    g = []
    rc = radius - thickness / 2
    seg_half = math.pi * radius / nseg * 1.1
    for k in range(nseg):
        ang = 2 * math.pi * k / nseg
        px, py = rc * math.cos(ang), rc * math.sin(ang)
        yaw = ang + math.pi / 2
        qw, qz = math.cos(yaw / 2), math.sin(yaw / 2)
        g.append(f'<geom type="box" size="{seg_half:.4f} {thickness/2:.4f} {h/2:.4f}" pos="{px:.4f} {py:.4f} {h/2:.4f}" quat="{qw:.5f} 0 0 {qz:.5f}" rgba="{{C}}"/>')
    return "".join(g)


def geoms_u_bracket(sx, sy, h, color):
    hx, hy = sx / 2, sy / 2
    wall = min(0.008, 0.22 * min(sx, sy))
    base_t = max(0.006, 0.22 * h)
    # U-shaped saddle: base plate + two side walls (along x) + back wall (at +y)
    g = [f'<geom type="box" size="{hx:.4f} {hy:.4f} {base_t/2:.4f}" pos="0 0 {base_t/2:.4f}" rgba="{{C}}"/>',
         f'<geom type="box" size="{wall/2:.4f} {hy:.4f} {(h-base_t)/2:.4f}" pos="{-(hx-wall/2):.4f} 0 {base_t+(h-base_t)/2:.4f}" rgba="{{C}}"/>',
         f'<geom type="box" size="{wall/2:.4f} {hy:.4f} {(h-base_t)/2:.4f}" pos="{(hx-wall/2):.4f} 0 {base_t+(h-base_t)/2:.4f}" rgba="{{C}}"/>',
         f'<geom type="box" size="{hx:.4f} {wall/2:.4f} {(h-base_t)/2:.4f}" pos="0 {(hy-wall/2):.4f} {base_t+(h-base_t)/2:.4f}" rgba="{{C}}"/>']
    return "".join(g)


def geoms_ellipsoid(sx, sy, sz):
    return f'<geom type="ellipsoid" size="{sx/2:.4f} {sy/2:.4f} {sz/2:.4f}" rgba="{{C}}"/>'


def geoms_cylinder(radius, h):
    return f'<geom type="cylinder" size="{radius:.4f} {h/2:.4f}" rgba="{{C}}"/>'


def geoms_screw(length, r):
    return f'<geom type="cylinder" size="{r:.4f} {length/2:.4f}" quat="0.707107 0 0.707107 0" rgba="{{C}}"/>'


def geoms_cloth(sx, sy, sz):
    return f'<geom type="box" size="{sx/2:.4f} {sy/2:.4f} {max(sz,0.004)/2:.4f}" pos="0 0 {max(sz,0.004)/2:.4f}" rgba="{{C}}"/>'


def geom_kind_of(o):
    idl = (str(o.get("id", "")) + " " + str(o.get("shape_zh", ""))).lower()
    cat = cat_of(o)
    color = norm_color(o.get("color_en"))
    # priority order
    if any(k in idl for k in ["screw", "bolt", "螺栓", "螺丝"]):
        return "screw"
    if any(k in idl for k in ["cup", "杯"]):
        return "cup"
    if any(k in idl for k in ["bracket", "mount", "stand", "支架", "夹", "座"]):
        return "u_bracket"
    if any(k in idl for k in ["cloth", "布", "毛巾"]):
        return "cloth"
    if any(k in idl for k in ["bag", "袋", "包装"]):
        return "bag"
    if any(k in idl for k in ["ring", "band", "mesh", "环", "圈", "网"]):
        return "ring_mesh"
    if any(k in idl for k in ["basket", "篮", "bowl", "碗"]):
        return "round_container"
    if cat == "container":
        return "hollow_box"
    if cat == "disc":
        return "cylinder"
    if cat == "ball":
        return "ellipsoid"
    if cat == "block":
        return "box"
    if cat == "bar_tool":
        return "box"
    if color == "yellow" and any(k in idl for k in ["clay", "bread", "pastry", "toy", "blob", "object", "held", "print", "3d"]):
        return "ellipsoid"
    if cat == "other" and any(k in idl for k in ["ball", "blob", "clay", "toy", "bread", "pastry"]):
        return "ellipsoid"
    if cat == "other":
        return "ellipsoid" if color == "yellow" else "box"
    return "box"


def fit_size(kind, size_cm):
    try:
        sc = [float(v) for v in size_cm][:3]
    except Exception:
        sc = []
    while len(sc) < 3:
        sc += [5.0, 5.0, 3.0][len(sc):]
    L, W, H = [max(0.4, v) / 100.0 for v in sc]
    clip = lambda x, a, b: float(min(max(x, a), b))
    if kind == "cup":
        r = clip((L + W) / 4.0, 0.024, 0.058)
        return 2 * r, 2 * r, clip(H, 0.05, 0.15)
    if kind == "round_container":
        d = clip(min(L, W), 0.07, 0.26)
        return d, d, clip(H, 0.025, 0.12)
    if kind == "hollow_box":
        return clip(L, 0.07, 0.32), clip(W, 0.05, 0.22), clip(H, 0.03, 0.14)
    if kind == "ring_mesh":
        d = clip(max(L, W), 0.04, 0.12)
        return d, d, clip(H, 0.012, 0.05)
    if kind == "screw":
        return clip(max(L, W), 0.06, 0.14), 0.008, 0.008
    if kind == "u_bracket":
        return clip(L, 0.03, 0.11), clip(W, 0.025, 0.08), clip(H, 0.02, 0.08)
    if kind == "cloth":
        return clip(L, 0.06, 0.28), clip(W, 0.05, 0.22), 0.012
    if kind == "bag":
        return clip(L, 0.07, 0.30), clip(W, 0.06, 0.22), clip(H, 0.012, 0.05)
    if kind == "ellipsoid":
        return clip(L, 0.04, 0.14), clip(W, 0.03, 0.10), clip(H, 0.025, 0.09)
    if kind == "cylinder":
        r = clip(max(L, W) / 2.0, 0.02, 0.07)
        return 2 * r, 2 * r, clip(H, 0.008, 0.04)
    # box
    return clip(L, 0.03, 0.14), clip(W, 0.02, 0.09), clip(H, 0.015, 0.07)


def object_body_xml(rec):
    name = rec["name"]
    kind = rec["kind"]
    sx, sy, sz = rec["sx"], rec["sy"], rec["sz"]
    color = c_rgba(rec["color"])
    x, y, zb = rec["x"], rec["y"], rec["z_bottom"]
    if kind in ("hollow_box", "round_container", "cup", "ring_mesh", "u_bracket", "cloth", "bag"):
        # local origin at bottom center, body placed at z_bottom
        if kind == "hollow_box":
            g = geoms_hollow_box(sx / 2, sy / 2, sz)
        elif kind in ("round_container", "cup"):
            g = geoms_round_container(max(sx, sy) / 2.0, sz, nseg=16)
        elif kind == "ring_mesh":
            g = geoms_ring(max(sx, sy) / 2.0, sz, thickness=max(0.008, min(0.016, sz * 0.7)))
        elif kind == "u_bracket":
            g = geoms_u_bracket(sx, sy, sz, color)
        else:  # cloth / bag
            g = geoms_cloth(sx, sy, sz)
        g = g.replace("{C}", color)
        return (f'<body name="{name}" pos="{x:.4f} {y:.4f} {zb:.4f}"><freejoint/>{g}</body>')
    if kind == "ellipsoid":
        g = geoms_ellipsoid(sx, sy, sz).replace("{C}", color)
    elif kind == "cylinder":
        g = geoms_cylinder(max(sx, sy) / 2.0, sz).replace("{C}", color)
    elif kind == "screw":
        g = geoms_screw(sx, max(0.0035, sy / 2.0)).replace("{C}", color)
    else:  # box
        g = f'<geom type="box" size="{sx/2:.4f} {sy/2:.4f} {sz/2:.4f}" rgba="{color}"/>'
    return f'<body name="{name}" pos="{x:.4f} {y:.4f} {zb + sz/2:.4f}"><freejoint/>{g}</body>'


# ----------------------------------------------------------------------------- robot arm helpers
def assets_for_prefixes(prefixes):
    inner = []
    for pref in prefixes:
        blk = re.sub(r'name="([^"]+)"', lambda m: f'name="{pref}{m.group(1)}"', sl.ASSET_BLOCK)
        blk = blk.replace('file="../meshes/', 'file="')
        inner.append(blk[blk.index(">") + 1:blk.rindex("</asset>")].strip())
    return "<asset>\n" + "\n".join(inner) + "\n</asset>"


def arm_addons(body, prefix, wrist_cam):
    if not wrist_cam:
        return body
    m = re.search(rf'<body name="{re.escape(prefix)}link6"[^>]*>', body)
    if not m:
        return body
    ins = (
        f'<geom name="{prefix}wrist_cam_mount" type="box" size="0.034 0.030 0.018" pos="0 0.0 0.045" rgba="0.85 0.10 0.10 1" contype="0" conaffinity="0"/>'
        f'<geom name="{prefix}wrist_cam_body" type="box" size="0.022 0.036 0.013" pos="0 -0.012 0.072" rgba="0.93 0.93 0.93 1" contype="0" conaffinity="0"/>'
        f'<geom name="{prefix}wrist_cam_lens" type="box" size="0.010 0.008 0.010" pos="0 -0.050 0.072" rgba="0.05 0.05 0.05 1" contype="0" conaffinity="0"/>'
    )
    return body[:m.end()] + ins + body[m.end():]


def arms_xml(arm_specs):
    bodies, acts, prefixes = [], [], []
    for a in arm_specs:
        pref = a["prefix"]
        prefixes.append(pref)
        body, act, _ = sl.arm_xml(pref, a["base_name"], a["bx"], a["by"], a["yaw"],
                                  collidable=a.get("collidable", True), add_pads=True)
        # set base height
        body = re.sub(rf'(<body name="{re.escape(a["base_name"])}" pos=")[^"]+(")',
                      lambda m: m.group(1) + f'{a["bx"]} {a["by"]} {a.get("base_z", 0.0)}' + m.group(2), body, count=1)
        body = arm_addons(body, pref, a.get("wrist_cam", False))
        bodies.append(body)
        acts.append(act)
    return bodies, acts, prefixes


def look_at_xyaxes(pos, target, up=(0, 0, 1)):
    pos = np.array(pos, dtype=float)
    target = np.array(target, dtype=float)
    z = pos - target
    z /= (np.linalg.norm(z) + 1e-12)
    x = np.cross(np.array(up, dtype=float), z)
    if np.linalg.norm(x) < 1e-8:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return f"{x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {y[0]:.6f} {y[1]:.6f} {y[2]:.6f}"


def xml_header(scene_id, offw, offh):
    return f'''<mujoco model="{scene_id}">
  <compiler angle="radian" meshdir="../meshes" inertiafromgeom="true"/>
  <visual><global offwidth="{offw}" offheight="{offh}"/><headlight active="1" ambient="0.30 0.30 0.30" diffuse="0.30 0.30 0.30" specular="0.0 0.0 0.0"/></visual>
  <option timestep="0.002" gravity="0 0 -9.81"><flag contact="enable"/></option>
'''


# ----------------------------------------------------------------------------- tabletop scene XML
def build_tabletop_xml(scene_id, obj_xml_list, arm_specs, cameras, offw=1920, offh=1080):
    bodies, acts, prefixes = arms_xml(arm_specs)
    assets = assets_for_prefixes(prefixes)
    # table: white frame slab + green mat + legs, floor at z=-0.74
    table = f'''
    <light pos="0.15 -0.25 1.7" dir="0 0 -1" diffuse="0.68 0.68 0.66" specular="0.05 0.05 0.05" castshadow="false"/>
    <light pos="-0.4 -0.8 1.2" dir="0.25 0.45 -1" diffuse="0.28 0.28 0.28" specular="0.0 0.0 0.0" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" pos="0 0 -0.74" rgba="0.82 0.82 0.80 1" contype="0" conaffinity="0"/>
    <geom name="table_frame" type="box" size="{MAT_SIZE[0]+0.03:.3f} {MAT_SIZE[1]+0.03:.3f} 0.020" pos="0 0 -0.022" rgba="0.88 0.88 0.87 1" friction="0.8 0.05 0.01"/>
    <geom name="table_mat" type="box" size="{MAT_SIZE[0]:.3f} {MAT_SIZE[1]:.3f} 0.004" pos="0 0 -0.004" rgba="0.114 0.392 0.376 1" friction="1.1 0.05 0.01"/>
    <geom name="table_leg1" type="box" size="0.022 0.022 0.36" pos="{MAT_SIZE[0]-0.02:.3f} {MAT_SIZE[1]-0.02:.3f} -0.40" rgba="0.80 0.80 0.80 1" contype="0" conaffinity="0"/>
    <geom name="table_leg2" type="box" size="0.022 0.022 0.36" pos="{-(MAT_SIZE[0]-0.02):.3f} {MAT_SIZE[1]-0.02:.3f} -0.40" rgba="0.80 0.80 0.80 1" contype="0" conaffinity="0"/>
    <geom name="table_leg3" type="box" size="0.022 0.022 0.36" pos="{MAT_SIZE[0]-0.02:.3f} {-(MAT_SIZE[1]-0.02):.3f} -0.40" rgba="0.80 0.80 0.80 1" contype="0" conaffinity="0"/>
    <geom name="table_leg4" type="box" size="0.022 0.022 0.36" pos="{-(MAT_SIZE[0]-0.02):.3f} {-(MAT_SIZE[1]-0.02):.3f} -0.40" rgba="0.80 0.80 0.80 1" contype="0" conaffinity="0"/>
    <geom name="back_wall" type="box" size="1.6 0.02 0.85" pos="0 0.40 0.35" rgba="0.86 0.86 0.84 1" contype="0" conaffinity="0"/>
    <geom name="back_strip" type="box" size="{MAT_SIZE[0]+0.03:.3f} 0.012 0.03" pos="0 {MAT_SIZE[1]+0.02:.3f} 0.02" rgba="0.90 0.90 0.89 1" contype="0" conaffinity="0"/>
'''
    # mounting pedestals under arm bases
    ped = []
    for a in arm_specs:
        bz = a.get("base_z", 0.0)
        if bz > -0.5:
            ped.append(f'<geom name="ped_{a["base_name"]}" type="box" size="0.075 0.075 {abs(bz-(-0.74))/2:.4f}" pos="{a["bx"]} {a["by"]} {(-0.74+bz)/2:.4f}" rgba="0.84 0.84 0.84 1" contype="0" conaffinity="0"/>')
    cams_xml = []
    for c in cameras:
        if "xyaxes" in c:
            cams_xml.append(f'<camera name="{c["name"]}" pos="{c["pos"][0]:.4f} {c["pos"][1]:.4f} {c["pos"][2]:.4f}" xyaxes="{c["xyaxes"]}" fovy="{c["fovy"]}"/>')
        elif "target" in c:
            cams_xml.append(f'<camera name="{c["name"]}" pos="{c["pos"][0]:.4f} {c["pos"][1]:.4f} {c["pos"][2]:.4f}" xyaxes="{look_at_xyaxes(c["pos"], c["target"])}" fovy="{c["fovy"]}"/>')
        else:
            cams_xml.append(f'<camera name="{c["name"]}" pos="{c["pos"][0]:.4f} {c["pos"][1]:.4f} {c["pos"][2]:.4f}" quat="1 0 0 0" fovy="{c["fovy"]}"/>')
    xml = xml_header(scene_id, offw, offh) + f'''  {assets}
  <actuator>{''.join(acts)}</actuator>
  <worldbody>
    {table}
    {''.join(ped)}
    {''.join(bodies)}
    {''.join(obj_xml_list)}
    {''.join(cams_xml)}
  </worldbody>
</mujoco>
'''
    return xml


# ----------------------------------------------------------------------------- lab panorama XML
def build_panorama_xml(scene_id, obj_records, offw=1920, offh=1080):
    """Custom lab workstation: green mat table (left) + wooden desk (right), 4 PiPER arms, monitor, keyboard, pole camera."""
    arm_specs = [
        {"prefix": "A1_", "base_name": "baseA1", "bx": -0.98, "by": 0.22, "yaw": 0.0, "base_z": 0.76, "side": "L", "wrist_cam": False},
        {"prefix": "A2_", "base_name": "baseA2", "bx": -0.06, "by": 0.06, "yaw": 180.0, "base_z": 0.76, "side": "R", "wrist_cam": True},
        {"prefix": "A3_", "base_name": "baseA3", "bx": 0.14, "by": -0.18, "yaw": 15.0, "base_z": 0.76, "side": "L", "wrist_cam": True},
        {"prefix": "A4_", "base_name": "baseA4", "bx": 0.72, "by": 0.18, "yaw": 195.0, "base_z": 0.76, "side": "R", "wrist_cam": False},
    ]
    bodies, acts, prefixes = arms_xml(arm_specs)
    assets = assets_for_prefixes(prefixes)
    # table legs
    def legs(cx, cy, hx, hy, col, ztop=0.76):
        out = []
        for i, (dx, dy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]):
            out.append(f'<geom name="leg_{sanitize(cx)}_{i}" type="box" size="0.022 0.022 {ztop/2:.4f}" pos="{cx+dx*(hx-0.05):.3f} {cy+dy*(hy-0.05):.3f} {ztop/2:.4f}" rgba="{col}" contype="0" conaffinity="0"/>')
        return "".join(out)
    env = f'''
    <light pos="0.2 -0.6 2.4" dir="0 0 -1" diffuse="0.68 0.68 0.66" specular="0.05 0.05 0.05" castshadow="false"/>
    <light pos="-0.8 -1.0 1.6" dir="0.3 0.4 -1" diffuse="0.28 0.28 0.28" specular="0.0 0.0 0.0" castshadow="false"/>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0" rgba="0.82 0.82 0.80 1" contype="0" conaffinity="0"/>
    <!-- left: white table with green ESD mat -->
    <geom name="green_table_top" type="box" size="0.63 0.38 0.022" pos="-0.50 0 0.738" rgba="0.90 0.90 0.89 1"/>
    <geom name="green_table_mat" type="box" size="0.61 0.355 0.004" pos="-0.50 0 0.764" rgba="0.114 0.392 0.376 1" friction="1.1 0.05 0.01"/>
    {legs(-0.50, 0, 0.63, 0.38, '0.85 0.85 0.84 1')}
    <!-- right: wooden desk -->
    <geom name="wood_desk_top" type="box" size="0.56 0.35 0.022" pos="0.45 0 0.738" rgba="0.70 0.54 0.36 1"/>
    {legs(0.45, 0, 0.56, 0.35, '0.35 0.35 0.37 1')}
    <!-- monitor on wood desk -->
    <geom name="monitor_stand" type="box" size="0.09 0.06 0.012" pos="0.56 0.24 0.772" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
    <geom name="monitor_neck" type="box" size="0.016 0.012 0.09" pos="0.56 0.27 0.86" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
    <geom name="monitor_frame" type="box" size="0.25 0.014 0.15" pos="0.56 0.28 1.08" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>
    <geom name="monitor_screen" type="box" size="0.235 0.004 0.135" pos="0.56 0.265 1.08" rgba="0.22 0.40 0.68 1" contype="0" conaffinity="0"/>
    <!-- keyboard & paper -->
    <geom name="keyboard" type="box" size="0.21 0.075 0.008" pos="0.46 -0.12 0.768" rgba="0.16 0.16 0.17 1" contype="0" conaffinity="0"/>
    <geom name="paper" type="box" size="0.10 0.07 0.001" pos="0.30 0.05 0.761" rgba="0.95 0.95 0.94 1" contype="0" conaffinity="0"/>
    <!-- vertical pole with top camera -->
    <geom name="pole" type="cylinder" size="0.012 0.62" pos="-0.06 0.30 1.38" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
    <geom name="pole_cam" type="box" size="0.035 0.03 0.03" pos="-0.06 0.28 2.02" rgba="0.94 0.94 0.94 1" contype="0" conaffinity="0"/>
    <geom name="clear_tray" type="box" size="0.12 0.09 0.012" pos="0.24 0.10 0.772" rgba="0.92 0.93 0.94 1" contype="0" conaffinity="0"/>
    <geom name="grey_cloth" type="box" size="0.10 0.08 0.018" pos="-0.30 0.22 0.782" rgba="0.52 0.52 0.54 1" contype="0" conaffinity="0"/>
'''
    obj_xml = [object_body_xml(rec) for rec in obj_records]
    cams = [
        {"name": "topcam", "pos": (0.0, 0.05, 3.3), "quat": None, "fovy": 40},
        {"name": "persp", "pos": (-0.85, -1.85, 1.42), "target": (0.0, 0.05, 0.78), "fovy": 50},
        {"name": "panoramacam", "pos": (-1.50, -2.10, 1.58), "target": (0.02, 0.05, 0.78), "fovy": 56},
    ]
    cams_xml = []
    for c in cams:
        if "target" in c:
            cams_xml.append(f'<camera name="{c["name"]}" pos="{c["pos"][0]:.4f} {c["pos"][1]:.4f} {c["pos"][2]:.4f}" xyaxes="{look_at_xyaxes(c["pos"], c["target"])}" fovy="{c["fovy"]}"/>')
        else:
            cams_xml.append(f'<camera name="{c["name"]}" pos="{c["pos"][0]:.4f} {c["pos"][1]:.4f} {c["pos"][2]:.4f}" quat="1 0 0 0" fovy="{c["fovy"]}"/>')
    return xml_header(scene_id, offw, offh) + f'''  {assets}
  <actuator>{''.join(acts)}</actuator>
  <worldbody>
    {env}
    {''.join(bodies)}
    {''.join(obj_xml)}
    {''.join(cams_xml)}
  </worldbody>
</mujoco>
'''


# ----------------------------------------------------------------------------- layout computation
def pixel_xy_to_world(u, v, W, H, z_plane, cz=1.05, fovy_deg=31.0):
    fy = (H / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    dx_c = (u - W / 2.0) / fy
    dy_c = (H / 2.0 - v) / fy
    dz = -1.0
    t = (z_plane - cz) / dz
    return dx_c * t, dy_c * t


def layout_objects_for_frame(ann, mapping_mode):
    """Return (object_records_without_xml, layout_info)."""
    rec = ann["recognition"]
    objects = rec.get("objects") or []
    W, H = ann.get("image_size") or [3840, 2160]
    placed = []
    seen_names = set()
    for oi, o in enumerate(objects):
        kind = geom_kind_of(o)
        sx, sy, sz = fit_size(kind, o.get("size_est_cm"))
        held = bool(o.get("held")) or o.get("role") == "held_object"
        base_name = sanitize(o.get("id") or f"obj{oi}")
        name = base_name
        k = 2
        while name in seen_names:
            name = f"{base_name}_{k}"
            k += 1
        seen_names.add(name)
        color = norm_color(o.get("color_en"))
        item = {
            "name": name, "src_id": o.get("id"), "role": o.get("role"), "held": held,
            "color": color, "shape_zh": o.get("shape_zh"), "kind": kind,
            "sx": round(sx, 4), "sy": round(sy, 4), "sz": round(sz, 4),
            "bbox_1000": o.get("bbox_1000"), "size_est_cm_gemini": o.get("size_est_cm"),
            "raw_pos_xy_cm": o.get("pos_xy_cm"), "raw_pos_confidence": o.get("pos_confidence"),
            "pos_source": None, "clamped": False, "nudged": False,
        }
        placed.append(item)

    layout = {"workspace_m": None, "scale_applied": 1.0, "nudged_pairs": 0, "fallback_bbox_count": 0}

    if mapping_mode == "pixel_backprojection_topdown":
        layout["workspace_m"] = {"camera_cz": 1.05, "fovy_deg": 31.0, "note": "global px -> table plane via top-down pinhole model"}
        for it in placed:
            bb = it["bbox_1000"]
            if not bb or len(bb) != 4:
                bb = [450 + 40 * (len(placed) % 3), 400, 550, 600]
            u = (float(bb[0]) + float(bb[2])) / 2.0 / 1000.0 * W
            v = (float(bb[1]) + float(bb[3])) / 2.0 / 1000.0 * H
            z_top = it["sz"] if not it["held"] else max(it["sz"], 0.05)
            x, y = pixel_xy_to_world(u, v, W, H, z_top)
            cx = float(np.clip(x, -0.49, 0.49))
            cy = float(np.clip(y, -0.27, 0.27))
            it["clamped"] = (abs(cx - x) > 1e-6) or (abs(cy - y) > 1e-6)
            it["x"], it["y"] = round(cx, 4), round(cy, 4)
            it["z_bottom"] = 0.0
            it["pos_source"] = "pixel_backprojection_topdown"
        layout["note"] = "objects mapped by binary top-down pinhole back-projection (same as model_new_media.py); camera height 1.05m, fovy 31deg"
        return placed, layout

    # -------- VLM spatial layout approximation --------
    layout["workspace_m"] = {"width": round(2 * WORKSPACE["half_x"], 3), "depth": round(2 * WORKSPACE["half_y"], 3),
                             "half_x": WORKSPACE["half_x"], "half_y": WORKSPACE["half_y"],
                             "note": "object positions estimated by Gemini as pos_xy_cm relative to mat center, uniformly rescaled to fit 0.72 x 0.52 m inner workspace; missing pos falls back to bbox-center mapping"}
    X, Y = WORKSPACE["half_x"], WORKSPACE["half_y"]
    # collect raw cm positions
    rawx, rawy = {}, {}
    for i, it in enumerate(placed):
        if it["held"]:
            continue
        p = it["raw_pos_xy_cm"]
        conf = str(it["raw_pos_confidence"] or "low").lower()
        if isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) and conf != "none":
            rawx[i] = float(p[0]); rawy[i] = float(p[1])
    if rawx:
        mx = max(abs(v) for v in rawx.values()) or 1.0
        my = max(abs(v) for v in rawy.values()) or 1.0
        scale = min(1.0, X / (mx / 100.0) if mx > 0 else 1.0, Y / (my / 100.0) if my > 0 else 1.0)
        layout["scale_applied"] = round(scale, 3)
    else:
        scale = 1.0
    held_slot = 0
    for i, it in enumerate(placed):
        if it["held"]:
            # floating foreground pose ("hand-held showcase" representation)
            hx = 0.0 + 0.14 * held_slot
            hy = -0.215
            it["x"], it["y"] = round(hx, 4), round(hy, 4)
            it["z_bottom"] = 0.10
            it["pos_source"] = "held_floating_foreground"
            held_slot += 1
            continue
        if i in rawx:
            x = rawx[i] / 100.0 * scale
            y = rawy[i] / 100.0 * scale
            src = f"vlm_pos_xy_cm({it['raw_pos_confidence']})"
            clamped = False
            if abs(x) > X or abs(y) > Y:
                clamped = True
            x = float(np.clip(x, -X, X)); y = float(np.clip(y, -Y, Y))
            it["clamped"] = clamped
        else:
            # bbox-center fallback (screen center -> workspace center; note: oblique views are approximate)
            bb = it["bbox_1000"] or [500, 500, 500, 500]
            cu = (float(bb[0]) + float(bb[2])) / 2000.0
            cv = (float(bb[1]) + float(bb[3])) / 2000.0
            x = (cu - 0.5) * 2 * X * 0.85
            y = (0.5 - cv) * 2 * Y * 0.85
            src = "bbox_center_fallback"
            layout["fallback_bbox_count"] += 1
        it["x"], it["y"] = float(x), float(y)
        it["z_bottom"] = 0.0
        it["pos_source"] = src

    # collision relaxation in XY among grounded objects (keep layout as close as possible)
    ground = [it for it in placed if not it["held"]]
    for it in ground:
        it["_r"] = 0.5 * math.hypot(it["sx"], it["sy"])
    for _pass in range(4):
        moved = False
        for a in range(len(ground)):
            for b in range(a + 1, len(ground)):
                ia, ib = ground[a], ground[b]
                dx, dy = ib["x"] - ia["x"], ib["y"] - ia["y"]
                d = math.hypot(dx, dy)
                min_d = 0.58 * (ia["_r"] + ib["_r"])
                if d < min_d:
                    if d < 1e-5:
                        dx, dy, d = 1.0, 0.0, 1.0
                    push = (min_d - d) / 2.0 + 0.002
                    ux, uy = dx / d, dy / d
                    ia["x"] = float(np.clip(ia["x"] - ux * push, -X, X))
                    ia["y"] = float(np.clip(ia["y"] - uy * push, -Y, Y))
                    ib["x"] = float(np.clip(ib["x"] + ux * push, -X, X))
                    ib["y"] = float(np.clip(ib["y"] + uy * push, -Y, Y))
                    ia["nudged"] = ib["nudged"] = True
                    layout["nudged_pairs"] += 1
                    moved = True
        if not moved:
            break
    for it in placed:
        it.pop("_r", None)
        it["x"] = round(it["x"], 4)
        it["y"] = round(it["y"], 4)
    return placed, layout


def layout_objects_in_region(ann, cx, cy, half_x, half_y):
    """Place objects of a panorama frame on the green mat region centered (cx, cy) at z=0.765."""
    rec = ann["recognition"]
    objects = rec.get("objects") or []
    placed, _ = layout_objects_for_frame(ann, "vlm_spatial_layout_approx")
    out = []
    for it in placed:
        if it["held"]:
            # show held object as resting on mat center-front
            it["x"] = round(cx + 0.02, 4); it["y"] = round(cy - half_y * 0.55, 4); it["z_bottom"] = 0.765
            it["pos_source"] = "held_placed_on_mat"
            it["held"] = False
            out.append(it)
            continue
        # map [-X,X]x[-Y,Y] workspace into region
        x = cx + it["x"] / WORKSPACE["half_x"] * half_x
        y = cy + it["y"] / WORKSPACE["half_y"] * half_y
        it["x"], it["y"] = round(x, 4), round(y, 4)
        it["z_bottom"] = 0.765
        it["pos_source"] = it["pos_source"] + "->pano_region"
        out.append(it)
    return out


# ----------------------------------------------------------------------------- rendering
def prepare_and_render(xml_path, cam_specs, arm_specs, width, height):
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for a in arm_specs:
        pref = a.get("prefix", "L_")
        side = a.get("side", "L")
        for j in range(1, 7):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pref}joint{j}")
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pref}act{j}")
            if jid >= 0:
                d.qpos[m.jnt_qposadr[jid]] = Q_HOME[side][j - 1]
            if aid >= 0:
                d.ctrl[aid] = Q_HOME[side][j - 1]
        for j in (7, 8):
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pref}act{j}")
            if aid >= 0:
                d.ctrl[aid] = (0.035 if j == 7 else -0.035)
    mujoco.mj_forward(m, d)
    out = {}
    for cam, (w, h) in cam_specs.items():
        r = mujoco.Renderer(m, width=w, height=h)
        r.update_scene(d, camera=cam)
        im = r.render()
        r.close()
        out[cam] = im
    return out


def label_panel(im, label, panel_w, panel_h):
    im = Image.fromarray(im).convert("RGB") if isinstance(im, np.ndarray) else im.convert("RGB")
    im = im.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    bar = Image.new("RGB", (panel_w, 30), (20, 20, 20))
    dr = ImageDraw.Draw(bar)
    f = ImageFont.truetype(FONT_PATH, 18)
    dr.text((8, 5), label, font=f, fill=(255, 235, 130))
    canvas = Image.new("RGB", (panel_w, panel_h + 30))
    canvas.paste(im, (0, 30))
    canvas.paste(bar, (0, 0))
    return canvas


def make_compare(scene_id, title, src_img, panels, out_path):
    """panels: list of (image, label). Source image is first panel."""
    PW, PH = 640, 360
    panels_all = [(src_img, "原图（实拍）")] + panels
    W = PW * len(panels_all)
    H = PH + 30 + 46
    canvas = Image.new("RGB", (W, H), (16, 16, 16))
    dr = ImageDraw.Draw(canvas)
    ft = ImageFont.truetype(FONT_PATH, 22)
    dr.text((10, 10), title, font=ft, fill=(255, 255, 255))
    x = 0
    for im, lab in panels_all:
        p = label_panel(im, lab, PW, PH)
        canvas.paste(p, (x, 46))
        x += PW
    canvas.save(out_path, quality=90)
    return out_path


# ----------------------------------------------------------------------------- main per-scene
def main():
    clusters = json.load(open(os.path.join(OUT_DIR, "clusters_summary.json"), encoding="utf-8"))
    anns = json.load(open(os.path.join(OUT_DIR, "all_annotations.json"), encoding="utf-8"))
    ann_by_key = {a["key"]: a for a in anns}

    scene_manifest = []
    all_ok = True
    only = set(sys.argv[1:])

    for cl in clusters["clusters"]:
        cid = cl["cluster_id"]
        if only and cid not in only:
            continue
        dom_scene = cl["dominant_scene_type"]
        for ri, rep in enumerate(cl["representatives"]):
            key = rep["key"]
            ann = ann_by_key[key]
            rec = ann["recognition"]
            scene_id = f"{cid}_{key}"
            xml_path = os.path.join(SCENE_DIR, f"{scene_id}.xml")
            src_path = os.path.join(PHOTO_DIR if ann["media_type"] == "photo" else FRAME_DIR, ann["input_file"])
            src_img = Image.open(src_path).convert("RGB")
            view = rec.get("view_angle") or {}
            vtype = str(view.get("type", "")).lower()
            try:
                pitch = float(view.get("pitch_deg") or 45.0)
            except Exception:
                pitch = 45.0
            scene_type = effective_scene_type(rec)

            # decide mapping mode
            if dom_scene == "lab_panorama":
                mapping_mode = "custom_lab_panorama_layout_vlm_approx"
            elif dom_scene == "arm_closeup":
                mapping_mode = "custom_arm_closeup_layout_approx"
            elif dom_scene == "tabletop_layout" and vtype == "top_down" and pitch >= 70:
                mapping_mode = "pixel_backprojection_topdown"
            else:
                mapping_mode = "vlm_spatial_layout_approx"

            entry = {
                "scene_id": scene_id, "cluster_id": cid, "rep_rank": ri + 1,
                "source_key": key, "source_file": ann["input_file"], "media_type": ann["media_type"],
                "image_size": ann.get("image_size"), "scene_summary_zh": rec.get("scene_summary_zh"),
                "vlm_scene_type": rec.get("scene_type"), "effective_scene_type": scene_type,
                "view_angle": view, "mapping_mode": mapping_mode,
                "xml": f"scenes/{scene_id}.xml", "compare_image": f"previews/compare_{scene_id}.jpg",
            }

            if mapping_mode == "custom_lab_panorama_layout_vlm_approx":
                placed = layout_objects_in_region(ann, cx=-0.50, cy=0.0, half_x=0.24, half_y=0.14)
                for it in placed:
                    it["layout_region"] = "green_mat_left_table"
                xml = build_panorama_xml(scene_id, placed)
                arm_specs = [
                    {"prefix": "A1_", "side": "L"}, {"prefix": "A2_", "side": "R"},
                    {"prefix": "A3_", "side": "L"}, {"prefix": "A4_", "side": "R"},
                ]
                cams_meta = {"topcam": (1280, 720), "persp": (1440, 810), "panoramacam": (1440, 810)}
                entry.update({
                    "mapping_mode_note": "实验室工位全景为定制三维布局：左侧绿垫桌(白桌腿)+右侧木桌+4台 PiPER 机械臂(2+2)+显示器+键盘+立杆相机；物体位置由 VLM pos_xy_cm 归一化映射至左侧绿垫桌面 0.48x0.28m 区域",
                    "layout": {"green_table_center": [-0.5, 0.0, 0.76], "wood_desk_center": [0.45, 0.0, 0.76],
                               "arms": "4 PiPER (green table A1/A2, wood desk A3/A4)", "objects_region_m": [0.48, 0.28]},
                    "objects": placed,
                })
            elif mapping_mode == "custom_arm_closeup_layout_approx":
                placed, layout = layout_objects_for_frame(ann, "vlm_spatial_layout_approx")
                # keep only the main yellow item near gripper; custom single-arm scene
                arm_specs_xml = [
                    {"prefix": "L_", "base_name": "baseL", "bx": -0.42, "by": 0.06, "yaw": 0.0, "base_z": 0.0, "side": "L", "wrist_cam": True},
                ]
                cams = [
                    {"name": "topcam", "pos": (0.0, 0.0, 0.954), "fovy": 36},
                    {"name": "persp", "pos": (-0.55, -0.95, 0.72), "target": (-0.12, 0.02, 0.06), "fovy": 45},
                    {"name": "viewcam", "pos": (-0.08, -0.60, 0.46), "target": (-0.06, 0.02, 0.10), "fovy": 50},
                ]
                cams_meta = {"topcam": (1440, 810), "persp": (1440, 810), "viewcam": (1440, 810)}
                # place objects: yellow round item near gripper area
                for i, it in enumerate(placed):
                    if it["held"]:
                        it["z_bottom"] = 0.0; it["held"] = False
                    it["x"] = round(float(np.clip(it["x"] * 0.7 + 0.10, -0.30, 0.32)), 4)
                    it["y"] = round(float(np.clip(it["y"] * 0.6 - 0.02, -0.20, 0.18)), 4)
                    it["z_bottom"] = 0.0
                xml = build_tabletop_xml(scene_id, [object_body_xml(it) for it in placed], arm_specs_xml, cams)
                arm_specs = [{"prefix": "L_", "side": "L"}]
                entry.update({"mapping_mode_note": "单臂特写场景：绿垫桌面 + 1 台 PiPER 机械臂（腕部加红色相机支架代理）+ 桌面物体近似布局；机械臂处于 Q_HOME 展示姿态",
                              "layout": layout, "objects": placed})
            else:
                placed, layout = layout_objects_for_frame(ann, mapping_mode)
                arm_specs = copy.deepcopy(ARM_LAYOUT_TABLETOP)
                if mapping_mode == "pixel_backprojection_topdown":
                    cams = [
                        {"name": "topcam", "pos": (0.0, 0.0, 1.05), "fovy": 31},
                        {"name": "persp", "pos": (0.0, -1.05, 0.72), "target": (0.0, 0.0, 0.02), "fovy": 45},
                    ]
                    cams_meta = {"topcam": (1920, 1080), "persp": (1440, 810)}
                    entry["mapping_mode_note"] = "接近正俯拍(pitch>=70°)：沿用 model_new_media.py 的像素反投影 (cz=1.05m, fovy=31°) 将 bbox 中心投到桌面平面；topcam 相机即按原图正俯视参数重建"
                else:
                    # estimated oblique / handheld view camera
                    p = float(np.clip(pitch, 25.0, 80.0))
                    if dom_scene == "handheld_closeup" or scene_type == "handheld_closeup":
                        r = 0.95
                        target = (0.0, -0.05, 0.06)
                    else:
                        r = 1.05
                        target = (0.0, 0.0, 0.03)
                    pos = (0.0, -r * math.cos(math.radians(p)), target[2] + r * math.sin(math.radians(p)))
                    cams = [
                        {"name": "topcam", "pos": (0.0, 0.0, 0.954), "fovy": 36},
                        {"name": "persp", "pos": (0.0, -1.05, 0.72), "target": (0.0, 0.0, 0.02), "fovy": 45},
                        {"name": "viewcam", "pos": pos, "target": target, "fovy": 46},
                    ]
                    cams_meta = {"topcam": (1440, 810), "persp": (1440, 810), "viewcam": (1440, 810)}
                    entry["viewcam"] = {"pitch_deg_used": p, "distance_m": r, "yaw_deg_assumed": 0.0, "target": list(target),
                                        "pos": [round(v, 4) for v in pos], "note": "按 VLM 估计的俯仰角绕桌子正面(假设 yaw=0)摆放的近似斜视相机；原图真实偏航角未估计"}
                    entry["mapping_mode_note"] = "斜视/手持/近似俯拍：采用 VLM 空间布局近似 (pos_xy_cm 归一化到 0.72x0.52m 子工作区，缺失时用 bbox 中心映射)，物体尺寸用 VLM size_est_cm 并按类别截断"
                xml = build_tabletop_xml(scene_id, [object_body_xml(it) for it in placed], arm_specs, cams)
                entry.update({"layout": layout, "objects": placed})

            open(xml_path, "w", encoding="utf-8").write(xml)
            # validate load
            try:
                m_test = mujoco.MjModel.from_xml_path(xml_path)
                entry["xml_load_ok"] = True
                entry["nbody"] = int(m_test.nbody)
                entry["ngeom"] = int(m_test.ngeom)
            except Exception as e:
                entry["xml_load_ok"] = False
                entry["xml_load_error"] = repr(e)
                all_ok = False
                scene_manifest.append(entry)
                print("XML LOAD FAILED", scene_id, e, flush=True)
                continue

            # render
            out_imgs = prepare_and_render(xml_path, cams_meta, arm_specs, 1440, 810)
            for cam, im in out_imgs.items():
                Image.fromarray(im).save(os.path.join(RENDER_DIR, f"{scene_id}_{cam}.jpg"), quality=90)

            # build comparison
            if mapping_mode == "custom_lab_panorama_layout_vlm_approx":
                panels = [(out_imgs["panoramacam"], "重建：panoramacam（近似全景视角）"),
                          (out_imgs["persp"], "重建：persp（三维全景斜视）")]
                title = f"{scene_id} ｜ 簇 {cid}（实验室工位全景）｜ {mapping_mode} ｜ 源: {ann['input_file']}"
            elif mapping_mode == "pixel_backprojection_topdown":
                panels = [(out_imgs["topcam"], "重建：topcam 正俯视（像素反投影，同原图取景）"),
                          (out_imgs["persp"], "重建：persp（三维斜视）")]
                title = f"{scene_id} ｜ 簇 {cid}（绿垫桌面布局）｜ {mapping_mode} ｜ 源: {ann['input_file']}"
            elif mapping_mode == "custom_arm_closeup_layout_approx":
                panels = [(out_imgs["viewcam"], "重建：viewcam（近似特写视角）"),
                          (out_imgs["persp"], "重建：persp（三维视角）")]
                title = f"{scene_id} ｜ 簇 {cid}（机械臂特写）｜ {mapping_mode} ｜ 源: {ann['input_file']}"
            else:
                panels = [(out_imgs["viewcam"], f"重建：viewcam（估计俯仰≈{entry['viewcam']['pitch_deg_used']:.0f}°, yaw=0）"),
                          (out_imgs["topcam"], "重建：topcam（桌面布局俯视）")]
                title = f"{scene_id} ｜ 簇 {cid}（{scene_type}）｜ {mapping_mode} ｜ 源: {ann['input_file']}"
            comp_path = os.path.join(PREV_DIR, f"compare_{scene_id}.jpg")
            make_compare(scene_id, title, src_img, panels, comp_path)

            # simple render occupancy stats
            top = out_imgs.get("topcam", out_imgs.get("panoramacam"))
            entry["render_stats"] = {"render_mean_rgb": [round(float(v), 1) for v in top.reshape(-1, 3).mean(axis=0)],
                                     "render_std_rgb": [round(float(v), 1) for v in top.reshape(-1, 3).std(axis=0)]}
            scene_manifest.append(entry)
            print(f"[OK] {scene_id}  mode={mapping_mode}  objs={len(entry.get('objects', []))}  -> {comp_path}", flush=True)

    if not only:
        json.dump(scene_manifest, open(os.path.join(OUT_DIR, "scene_manifest.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    else:
        json.dump(scene_manifest, open(os.path.join(HERE, "_scene_manifest_test.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print("TOTAL scenes:", len(scene_manifest), "all xml ok:", all_ok, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
