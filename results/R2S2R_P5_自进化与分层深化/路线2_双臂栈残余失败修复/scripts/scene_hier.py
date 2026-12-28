# -*- coding: utf-8 -*-
"""Derived multi-object scene builder for the hierarchical stack experiment.

Clones the original 07_put_block_inside_basket.xml (read-only), keeps the
white_basket, strips the two stock blocks, inserts the task's objects
(yellow_block, blue_box, orange_block) at their randomised positions and adds
an eye-in-hand wrist camera + weak LED fill on both link6 bodies (same recipe
as P1C).  The original XML file is never modified.
"""
import os
import re

ORIG_XML = (r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
            r"\07_put_block_inside_basket.xml")
MESH_DIR = (r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\meshes")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scenes")

WRIST_FOVY = 90.0
WRIST_ZLOCAL = 0.110
LED_DIFFUSE = 0.0015
LED_CUTOFF = 85.0

OBJ_HALF_M = {
    "yellow_block": (0.0233, 0.0280, 0.0257),
    "orange_block": (0.0298, 0.0286, 0.0275),
    "blue_box": (0.0300, 0.0300, 0.0250),
}
OBJ_RGBA = {
    "yellow_block": "0.92 0.72 0.10 1",
    "orange_block": "0.92 0.38 0.08 1",
    "blue_box": "0.20 0.45 0.90 1",
}
OBJ_TOP_Z = {k: 2.0 * v[2] for k, v in OBJ_HALF_M.items()}
OBJ_RGBA_F = {
    "yellow_block": (0.92, 0.72, 0.10),
    "orange_block": (0.92, 0.38, 0.08),
    "blue_box": (0.20, 0.45, 0.90),
}

BASKET_SIZE_M = (0.3304, 0.3897, 0.10)
BASKET_POS_CM_FIXED = (7.08, 1.04)

_base_text = None


def obj_body_xml(name, x_cm, y_cm):
    hx, hy, hz = OBJ_HALF_M[name]
    mass = 0.06
    ixx = mass / 12.0 * ((2 * hy) ** 2 + (2 * hz) ** 2)
    iyy = mass / 12.0 * ((2 * hx) ** 2 + (2 * hz) ** 2)
    izz = mass / 12.0 * ((2 * hx) ** 2 + (2 * hy) ** 2)
    return ('<body name="%s" pos="%.4f %.4f %.4f" quat="1 0 0 0"><freejoint/>'
            '<inertial pos="0 0 0" mass="%.3f" diaginertia="%.8f %.8f %.8f"/>'
            '<geom name="%s_g" type="box" size="%.4f %.4f %.4f" rgba="%s" friction="1.5 0.05 0.01"/></body>'
            % (name, x_cm / 100.0, y_cm / 100.0, hz, mass, ixx, iyy, izz,
               name, hx, hy, hz, OBJ_RGBA[name]))


def build_scene_xml(objects_cm, out_path):
    """Build a derived XML with white_basket + the given objects (cm)."""
    global _base_text
    if _base_text is None:
        _base_text = open(ORIG_XML, encoding="utf-8").read()
    txt = _base_text
    md = MESH_DIR.replace("\\", "/")
    txt = re.sub(r'<compiler([^>]*?)meshdir="[^"]*"',
                 lambda m: '<compiler%smeshdir="%s"' % (m.group(1), md), txt, count=1)
    txt = txt.replace('file="../meshes/', 'file="')
    m = re.search(r'<body name="white_basket".*?</body>', txt, flags=re.S)
    assert m, "white_basket body not found"
    white_basket_xml = m.group(0)
    for nm in ("white_basket", "yellow_block", "orange_block"):
        txt, n = re.subn(r'\s*<body name="%s"[^>]*>.*?</body>' % nm, "", txt, count=1, flags=re.S)
        assert n == 1, nm
    # wrist cameras + LED fill (same recipe as P1C scene_p1c.py)
    for side in ("L", "R"):
        tag = '<body name="%s_link6"' % side
        i = txt.index(tag)
        e = txt.index(">", i) + 1
        cam = ('<camera name="%s_wristcam" pos="0 0 %.4f" quat="0 1 0 0" fovy="%.1f"/>'
               '<light name="%s_wristled" pos="0 0 %.4f" dir="0 0 1" cutoff="%.1f" exponent="1" '
               'diffuse="%.4f %.4f %.4f" ambient="0 0 0" specular="0 0 0" castshadow="false" attenuation="0 0 1"/>'
               % (side, WRIST_ZLOCAL, WRIST_FOVY, side, WRIST_ZLOCAL, LED_CUTOFF,
                  LED_DIFFUSE, LED_DIFFUSE, LED_DIFFUSE))
        txt = txt[:e] + cam + txt[e:]
    parts = [white_basket_xml]
    for name, xy in objects_cm.items():
        parts.append(obj_body_xml(name, xy[0], xy[1]))
    inject = "\n    " + "\n    ".join(parts) + "\n    "
    txt, n = re.subn(r'(\s*<camera name="topcam")', lambda m: inject + m.group(1), txt, count=1)
    assert n == 1
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = out_path + ".tmp%d" % os.getpid()
        open(tmp, "w", encoding="utf-8").write(txt)
        os.replace(tmp, out_path)
    return out_path


if __name__ == "__main__":
    p = os.path.join(OUT_DIR, "multi_obj_scene_example.xml")
    build_scene_xml({"yellow_block": [-25.0, -12.0], "blue_box": [-28.0, 13.0],
                     "orange_block": [35.0, 1.5]}, p)
    print("wrote", p)
