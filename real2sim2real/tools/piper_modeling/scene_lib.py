# -*- coding: utf-8 -*-
import json, os, re, math, shutil
import numpy as np
import mujoco

BASE_LOCAL = r"C:\Users\tzh03\piper_extract_local"
DUAL_BASE_XML = os.path.join(BASE_LOCAL, "desc", "mujoco_model", "calib_dual.xml")

# Default camera & base layout for exported scenes (approximate scale, user-confirmable).
# Camera at (0, 0, cz) pointing straight down, cam_yaw=0. Scale on table z=0 chosen ~1.3 mm/px.
DEFAULT_VIEW = {
    "cz": 1.05,
    "fovy_deg": 31.0,
    "cam_yaw": 0.0,
    "bxL": -0.50, "byL": 0.0, "yawL": 0.0,
    "bxR": 0.60, "byR": 0.0, "yawR": 180.0,
}

def load_arm_parts():
    src = open(os.path.join(BASE_LOCAL, "desc", "mujoco_model", "piper_description.xml"), encoding="utf-8").read()
    # extract link1 body balanced
    s = src.index('<body name="link1"')
    depth = 0; i = s
    while True:
        if src.startswith("<body", i):
            e = src.index(">", i)
            if src[e-1] != "/":
                depth += 1
            i = e+1
        elif src.startswith("</body>", i):
            depth -= 1; i += len("</body>")
            if depth == 0:
                body1 = src[s:i]; break
        else:
            i += 1
    asset_block = src[src.index("<asset>"):src.index("</asset>")+len("</asset>")]
    return asset_block, body1

ASSET_BLOCK, BODY1 = load_arm_parts()

def arm_xml(prefix, base_name, bx, by, yaw_deg, collidable=True, add_pads=True):
    b = re.sub(r'name="([^"]+)"', lambda m: f'name="{prefix}{m.group(1)}"', BODY1)
    b = re.sub(r'mesh="([^"]+)"', lambda m: f'mesh="{prefix}{m.group(1)}"', b)
    # nicer dark charcoal color matching real black PiPER, link4 grey tube
    b = b.replace('rgba="0.792157 0.819608 0.933333 1"', 'rgba="0.20 0.20 0.21 1"')
    b = b.replace('rgba="0.898039 0.917647 0.929412 1"', 'rgba="0.28 0.28 0.29 1"')
    # tune joint damping & position actuator friendliness
    b = b.replace('damping="300"', 'damping="12"').replace('damping="100"', 'damping="14"')
    b = b.replace('damping="20"', 'damping="10"').replace('damping="5"', 'damping="4"')
    b = b.replace('damping="2"', 'damping="2"').replace('damping="0.1"', 'damping="0.5"')
    b = b.replace('damping="100"', 'damping="14"')
    # link4 slightly lighter grey for forearm tube (body link4 first geom)
    b = b.replace('<body name="%slink4"' % prefix, '<body name="%slink4" rgba_unused="0"' % prefix)  # keep simple
    b = b.replace(' rgba_unused="0"', '')
    # add TCP site on link6 at z=0.115 (grasp pad center ~2cm above fingertip)
    b = b.replace(f'<joint name="{prefix}joint6"', f'<site name="{prefix}tcp" pos="0 0 0.112" size="0.005" rgba="1 0 0 0.5"/>\n<joint name="{prefix}joint6"', 1)
    if add_pads:
        # attach friction pad inside finger 7 and 8 (inner face at local z=0, extends y=-0.055..0, pad thickness 4mm outside)
        pad7 = f'<geom name="{prefix}pad7" type="box" pos="0 -0.030 -0.002" size="0.011 0.025 0.002" friction="2.5 0.05 0.001" rgba="0.12 0.12 0.12 1" contype="{1 if collidable else 0}" conaffinity="{1 if collidable else 0}"/>'
        pad8 = f'<geom name="{prefix}pad8" type="box" pos="0 -0.030 -0.002" size="0.011 0.025 0.002" friction="2.5 0.05 0.001" rgba="0.12 0.12 0.12 1" contype="{1 if collidable else 0}" conaffinity="{1 if collidable else 0}"/>'
        # insert right after joint7 / joint8 tag lines
        def insert_after_joint(tagname, body_xml, extra):
            idx = body_xml.index(f'<joint name="{prefix}{tagname}"')
            e = body_xml.index("/>", idx) + 2
            return body_xml[:e] + extra + body_xml[e:]
        b = insert_after_joint("joint7", b, pad7)
        b = insert_after_joint("joint8", b, pad8)
    quat = [math.cos(math.radians(yaw_deg)/2), 0, 0, math.sin(math.radians(yaw_deg)/2)]
    qs = " ".join(f"{x:.6f}" for x in quat)
    contype = "1" if collidable else "0"
    # robot mesh links: collide with objects/table (contype 1, conaffinity 1) but never with each other
    b = b.replace('<geom type="mesh"', f'<geom type="mesh" contype="{contype}" conaffinity="1"' if contype != "1" else '<geom type="mesh" contype="2" conaffinity="1"')
    geom_base = f'<geom type="mesh" rgba="0.2 0.2 0.2 1" mesh="{prefix}base_link" contype="2" conaffinity="1"/>'
    body_str = f'<body name="{base_name}" pos="{bx} {by} 0" quat="{qs}">{geom_base}{b}</body>'
    # actuator definitions
    kp_list = [120, 180, 140, 40, 25, 15, 200, 200]
    cr_list = [(-2.6,2.6),(0,3.14),(-2.96,0),(-1.7,1.7),(-1.22,1.22),(-2.09,2.09),(0,0.04),(-0.04,0)]
    act_lines = []
    for j, (kp, (lo, hi)) in zip(range(1,9), zip(kp_list, cr_list)):
        act_lines.append(f'<position name="{prefix}act{j}" joint="{prefix}joint{j}" kp="{kp}" ctrlrange="{lo} {hi}" forcerange="{-50 if j<7 else -30} {50 if j<7 else 30}"/>')
    return body_str, "\n".join(act_lines), ASSET_BLOCK

def assets_with_prefixes():
    aL, _, ab1 = arm_xml("L_", "baseL", 0, 0, 0)
    _, _, _ = arm_xml("R_", "baseR", 0, 0, 0)
    aR = re.sub(r'name="([^"]+)"', lambda m: f'name="R_{m.group(1)}"', ASSET_BLOCK)
    aL_pref = re.sub(r'name="([^"]+)"', lambda m: f'name="L_{m.group(1)}"', ASSET_BLOCK)
    # asset_block inner mesh tags: file stays same; add meshdir="meshes"
    inner = aL_pref[len("<asset>"):-len("</asset>")] + "\n" + aR[len("<asset>"):-len("</asset>")]
    return f'<asset>\n{inner}\n</asset>'

def camera_px_to_world_xy(u, vp, z_plane, view=None):
    vw = view or DEFAULT_VIEW
    cz = vw["cz"]
    fovy = math.radians(vw["fovy_deg"])
    fy = 240.0 / math.tan(fovy/2.0)
    th = math.radians(vw["cam_yaw"])
    dx_c = (u - 320.0) / fy
    dy_c = (240.0 - vp) / fy
    dz_c = -1.0
    dx = math.cos(th)*dx_c - math.sin(th)*dy_c
    dy = math.sin(th)*dx_c + math.cos(th)*dy_c
    t = (z_plane - cz) / dz_c
    return dx*t, dy*t

def world_xy_to_px(x, y, z, view=None):
    vw = view or DEFAULT_VIEW
    cz = vw["cz"]
    fy = 240.0 / math.tan(math.radians(vw["fovy_deg"])/2.0)
    th = math.radians(vw["cam_yaw"])
    dx_c = math.cos(th)*x + math.sin(th)*y
    dy_c = -math.sin(th)*x + math.cos(th)*y
    u = 320.0 + fy*dx_c/(cz - z)
    vv = 240.0 - fy*dy_c/(cz - z)
    return u, vv

def footprint_from_bbox_px(bbox, z_top, view=None):
    x1, y1, x2, y2 = bbox
    pts = [camera_px_to_world_xy(x, y, z_top, view) for x, y in [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    cx = sum(p[0] for p in pts)/4.0
    cy = sum(p[1] for p in pts)/4.0
    return cx, cy, (max(xs)-min(xs)), (max(ys)-min(ys))

def hollow_box_xml(name, cx, cy, sx, sy, h, rgba, wt=0.005, bt=0.005, mass=0.15, free=True, friction="1.2 0.05 0.01"):
    # local body origin at bottom center (z=0 at table)
    parts = [f'<geom name="{name}_bottom" type="box" size="{sx/2:.4f} {sy/2:.4f} {bt/2:.4f}" pos="0 0 {bt/2:.4f}" rgba="{rgba}"/>']
    # four walls (inner dims approx sx-2wt, sy-2wt)
    parts.append(f'<geom name="{name}_wx1" type="box" size="{wt/2:.4f} {sy/2:.4f} {h/2:.4f}" pos="{-(sx/2-wt/2):.4f} 0 {h/2:.4f}" rgba="{rgba}" friction="{friction}"/>')
    parts.append(f'<geom name="{name}_wx2" type="box" size="{wt/2:.4f} {sy/2:.4f} {h/2:.4f}" pos="{(sx/2-wt/2):.4f} 0 {h/2:.4f}" rgba="{rgba}" friction="{friction}"/>')
    parts.append(f'<geom name="{name}_wy1" type="box" size="{max(sx/2-wt, 0.005):.4f} {wt/2:.4f} {h/2:.4f}" pos="0 {-(sy/2-wt/2):.4f} {h/2:.4f}" rgba="{rgba}" friction="{friction}"/>')
    parts.append(f'<geom name="{name}_wy2" type="box" size="{max(sx/2-wt, 0.005):.4f} {wt/2:.4f} {h/2:.4f}" pos="0 {(sy/2-wt/2):.4f} {h/2:.4f}" rgba="{rgba}" friction="{friction}"/>')
    inertial = f'<inertial pos="0 0 {h/2:.4f}" mass="{mass}" diaginertia="{mass*(sy*sy+h*h)/12:.6f} {mass*(sx*sx+h*h)/12:.6f} {mass*(sx*sx+sy*sy)/12:.6f}"/>' if free else ""
    fj = "<freejoint/>" if free else ""
    return f'<body name="{name}" pos="{cx:.4f} {cy:.4f} 0">{fj}{inertial}{"".join(parts)}</body>'

def round_basket_xml(name, cx, cy, radius, h, rgba, nseg=16, mass=0.22, free=True):
    parts = [f'<geom name="{name}_bot" type="cylinder" size="{radius-0.003:.4f} 0.003" pos="0 0 0.003" rgba="{rgba}" friction="1.2 0.05 0.01"/>']
    wt = 0.004
    rc = radius - wt/2
    seg_half = math.pi*radius/nseg*1.06
    for k in range(nseg):
        ang = 2*math.pi*k/nseg
        px = rc*math.cos(ang); py = rc*math.sin(ang)
        # box oriented tangentially: local x along tangent -> yaw = ang + pi/2
        yaw = ang + math.pi/2
        qw, qz = math.cos(yaw/2), math.sin(yaw/2)
        parts.append(f'<geom name="{name}_w{k}" type="box" size="{seg_half:.4f} {wt/2:.4f} {h/2:.4f}" pos="{px:.4f} {py:.4f} {h/2:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}" rgba="{rgba}" friction="1.2 0.05 0.01"/>')
    inertial = f'<inertial pos="0 0 {h/2:.4f}" mass="{mass}" diaginertia="{mass*(3*radius*radius+h*h)/12:.6f} {mass*(3*radius*radius+h*h)/12:.6f} {mass*radius*radius/2:.6f}"/>' if free else ""
    fj = "<freejoint/>" if free else ""
    return f'<body name="{name}" pos="{cx:.4f} {cy:.4f} 0">{fj}{inertial}{"".join(parts)}</body>'

def free_box_xml(name, cx, cy, z_bottom, sx, sy, sz, rgba, mass=0.08, yaw_deg=0.0, friction="1.5 0.05 0.01"):
    q = [math.cos(math.radians(yaw_deg)/2), 0, 0, math.sin(math.radians(yaw_deg)/2)]
    qs = " ".join(f"{v:.6f}" for v in q)
    ii = mass/12.0*(sy*sy+sz*sz), mass/12.0*(sx*sx+sz*sz), mass/12.0*(sx*sx+sy*sy)
    return f'<body name="{name}" pos="{cx:.4f} {cy:.4f} {z_bottom+sz/2:.4f}" quat="{qs}"><freejoint/><inertial pos="0 0 0" mass="{mass}" diaginertia="{ii[0]:.7f} {ii[1]:.7f} {ii[2]:.7f}"/><geom name="{name}_g" type="box" size="{sx/2:.4f} {sy/2:.4f} {sz/2:.4f}" rgba="{rgba}" friction="{friction}"/></body>'

def build_scene_xml(key, objects_xml, view=None, include_robots=True, robot_collidable=True):
    v = view or DEFAULT_VIEW
    # wall strip at top of image (v ~ 52) -> world y_wall on z=0 plane
    _, y_wall = camera_px_to_world_xy(320, 52, 0.0, v)
    wall = f'<geom name="back_strip" type="box" size="2 1.0 0.01" pos="0 {y_wall+1.0:.4f} -0.005" rgba="0.86 0.85 0.86 1" contype="0" conaffinity="0"/>'
    mat = f'<geom name="table_mat" type="plane" size="3 3 0.1" pos="0 0 0" rgba="0.114 0.392 0.376 1" friction="1.1 0.05 0.01"/>'
    bodies, acts = "", []
    if include_robots:
        bL, aL, _ = arm_xml("L_", "baseL", v["bxL"], v["byL"], v["yawL"], collidable=robot_collidable)
        bR, aR, _ = arm_xml("R_", "baseR", v["bxR"], v["byR"], v["yawR"], collidable=robot_collidable)
        bodies += bL + "\n" + bR
        acts = [aL, aR]
    cam = f'<camera name="topcam" pos="0 0 {v["cz"]}" quat="1 0 0 0" fovy="{v["fovy_deg"]}"/>'
    cam3 = f'<camera name="persp" pos="0.0 -0.95 0.85" xyaxes="1 0 0 0 0.65 0.76" fovy="42"/>'
    light = '<light pos="0.1 -0.15 1.8" dir="0 0 -1" diffuse="0.65 0.65 0.65" ambient="0.30 0.30 0.30" specular="0.02 0.02 0.02"/>'
    xml = f'''<mujoco model="piper_scene_{key}">
  <compiler angle="radian" meshdir="meshes" />
  <visual><global offwidth="640" offheight="480"/><headlight active="0" ambient="0.1 0.1 0.1" diffuse="0.2 0.2 0.2" specular="0.0 0.0 0.0"/></visual>
  <option timestep="0.002" gravity="0 0 -9.81"><flag contact="enable"/></option>
  {assets_with_prefixes()}
  {''.join(acts) and '<actuator>' + ''.join(acts) + '</actuator>'}
  <worldbody>
    {light}
    {mat}
    {wall}
    {bodies}
    {objects_xml}
    {cam}
    {cam3}
  </worldbody>
</mujoco>'''
    return xml
