# -*- coding: utf-8 -*-
"""Derived MuJoCo scene for P5 physical 3D occlusion / clutter / friction-mass benchmark.

Builds a derived XML from the P1C wristcam scene (the original file is never modified):
  - keeps the absolute meshdir of the original scene
  - adds one static 3D occluder body (`p5_occluder`) whose box size / pose are driven
    per-trial through model arrays (a tall standing pillar between the block and the
    topcam optical axis; a real 3D body that blocks light, casts shadows and collides)
  - adds 5 movable clutter bodies (`p5_clutter_0..4`) with freejoints; collision is
    disabled by default and enabled per-trial for the active clutter pieces
  - adds a weak overhead, shadowless fill light so the wrist camera keeps seeing the
    block when the main light is shadowed by the 3D occluder
"""
import math
import os
import numpy as np

XML_SRC = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"
OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\P5_物理3D遮挡与扰动评测"
XML_DERIVED = os.path.join(OUT_DIR, "scenes", "p5_physics_scene.xml")

N_CLUTTER = 5
CLUTTER_COLORS = [
    (0.15, 0.35, 0.85, 1.0),   # blue
    (0.15, 0.60, 0.25, 1.0),   # green
    (0.38, 0.39, 0.42, 1.0),   # dark gray (below basket-bright threshold)
    (0.45, 0.20, 0.65, 1.0),   # purple
    (0.20, 0.55, 0.75, 1.0),   # cyan
]

# weak overhead fill: shadowless so the wrist camera still sees the block when the main
# light is shadowed by the 3D occluder; the overhead direction does not brighten vertical
# block side faces, so the topcam bright-top-face detector stays unbiased (~0.5 mm).
FILL_LIGHT = ('    <light name="p5_fill" pos="0.0 0.0 1.60" dir="0 0 -1" '
              'diffuse="0.22 0.22 0.22" ambient="0.08 0.08 0.08" specular="0.0 0.0 0.0" '
              'castshadow="false"/>\n')

OCCLUDER_TMPL = (
    '    <body name="p5_occluder" pos="3.0 3.0 0.0" quat="1 0 0 0">\n'
    '      <geom name="p5_occluder_g" type="box" pos="0 0 0.10" size="0.025 0.04 0.10" '
    'rgba="0.30 0.32 0.38 1" friction="1.0 0.05 0.01" contype="0" conaffinity="0"/>\n'
    '    </body>\n'
)

CLUTTER_TMPL = (
    '    <body name="p5_clutter_{i}" pos="{px} 2.0 {z}" quat="1 0 0 0">\n'
    '      <freejoint name="p5_clutter_{i}_j"/>\n'
    '      <inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>\n'
    '      <geom name="p5_clutter_{i}_g" type="box" size="{hs} {hs} {hs}" '
    'rgba="{r} {g} {b} 1" friction="1.0 0.05 0.01" contype="0" conaffinity="0"/>\n'
    '    </body>\n'
)


def build_derived_xml(src=XML_SRC, dst=XML_DERIVED):
    txt = open(src, "r", encoding="utf-8").read()
    add = FILL_LIGHT + OCCLUDER_TMPL
    for i in range(N_CLUTTER):
        col = CLUTTER_COLORS[i]
        hs = 0.017
        mass = 1000.0 * (2 * hs) ** 3
        inertia = mass * (2 * hs) ** 2 / 6.0
        add += CLUTTER_TMPL.format(i=i, z=hs, mass=round(mass, 5), inertia=round(inertia, 8),
                                   hs=hs, r=col[0], g=col[1], b=col[2], px=2.0 + 0.2 * i)
    marker = "    <camera name=\"topcam\""
    assert marker in txt, "topcam marker not found"
    out = txt.replace(marker, add + marker, 1)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(out)
    return dst


# ---------------------------------------------------------------- occlusion geometry
# topcam is at (0, 0, 1.05) looking straight down.  The yellow block's top face is at
# z = 0.0514, half extents (0.0233, 0.0280).  Because the topcam is nearly overhead
# (~12 deg off vertical at the block), a standing occluder only enters the block's
# topcam image if it is tall enough relative to its clearance from the block.  The
# helper below solves the box height / gap that yields a target hidden fraction of the
# block's top-face image along the radial (block -> topcam axis) direction.

BLOCK_TOP_Z = 0.0514
BLOCK_HX = 0.0233
BLOCK_HY = 0.0280
TOPCAM_Z = 1.05
MIN_GAP = 0.045   # >=4.5 cm: open gripper/wrist (radius ~5.5 cm) clears the pillar at block xy
OCC_DEPTH = 0.05
OCC_WIDTH_T = 0.08   # world-y extent before yaw (box local y = tangential)


def block_effective_half_extent(bx, by):
    r = math.hypot(bx, by)
    ux, uy = -bx / r, -by / r
    return abs(ux) * BLOCK_HX + abs(uy) * BLOCK_HY


def occluder_coverage(bx, by, H, gap):
    r = math.hypot(bx, by)
    he = block_effective_half_extent(bx, by)
    r_lo = (r - he) / (TOPCAM_Z - BLOCK_TOP_Z)
    r_hi = (r + he) / (TOPCAM_Z - BLOCK_TOP_Z)
    r_p_out = (r - he - gap) / (TOPCAM_Z - H)
    return float(np.clip((r_p_out - r_lo) / (r_hi - r_lo), 0.0, 1.0))


def occluder_pose(bx, by, H, gap, depth=OCC_DEPTH):
    """World (x, y, yaw) of the occluder body; its local +x = radial toward the block."""
    r = math.hypot(bx, by)
    he = block_effective_half_extent(bx, by)
    cx_r = r - he - gap - depth / 2.0
    ox, oy = cx_r * (bx / r), cx_r * (by / r)
    return np.array([ox, oy]), math.atan2(by, bx)


def solve_occluder_height(bx, by, f_target, gap=MIN_GAP, depth=OCC_DEPTH):
    """Height H (and achieved coverage at gap=MIN_GAP) needed for target coverage."""
    r = math.hypot(bx, by)
    he = block_effective_half_extent(bx, by)
    r_lo = (r - he) / (TOPCAM_Z - BLOCK_TOP_Z)
    r_hi = (r + he) / (TOPCAM_Z - BLOCK_TOP_Z)
    r_img_out = r_lo + f_target * (r_hi - r_lo)
    H = TOPCAM_Z - (r - he - gap) / r_img_out
    return H, occluder_coverage(bx, by, H, gap)


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


if __name__ == "__main__":
    p = build_derived_xml()
    print("wrote", p)
