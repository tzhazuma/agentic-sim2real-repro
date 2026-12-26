# -*- coding: utf-8 -*-
"""Scene copy builder for P1C (original XML stays untouched).

Why a derived scene copy:
  The original 07 scene only has a fixed overhead camera `topcam` (1.05 m) whose
  view of the blocks is blocked by the arms when they hover above them, and the
  IK controller cannot reach z=0.20 above the two blocks (joint limits), so an
  eye-in-hand camera + small downward LED fill is added on each wrist (link6)
  for the hover re-observation stage.  The overhead camera, table, lights,
  objects and physics are left exactly as in the original file.
"""
import os

ORIG_XML = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\07_put_block_inside_basket.xml"
MESH_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认\meshes"
DERIVED_DIR = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes"
DERIVED_XML = os.path.join(DERIVED_DIR, "07_p1c_wristcam.xml")

WRIST_FOVY = 90.0
WRIST_ZLOCAL = 0.110          # in link6 frame; 11 cm from wrist origin toward TCP (site at 0.112)
# Small LED fill co-located with the wrist camera, spot pointing along the
# gripper axis (link6 +z = world down at hover) with inverse-square falloff so
# it is ~100x weaker at the parked pose (~0.9 m) than at hover (~0.085 m).
# Only lights the close-up view; topcam at the parked pose is unchanged.
LED_DIFFUSE = 0.0015
LED_CUTOFF = 85.0


def build_derived_xml(force=False):
    os.makedirs(DERIVED_DIR, exist_ok=True)
    if os.path.exists(DERIVED_XML) and not force:
        return DERIVED_XML
    txt = open(ORIG_XML, encoding="utf-8").read()
    txt = txt.replace('meshdir="meshes"', 'meshdir="%s"' % MESH_DIR.replace("\\", "/"))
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
    open(DERIVED_XML, "w", encoding="utf-8").write(txt)
    return DERIVED_XML


if __name__ == "__main__":
    print(build_derived_xml(force=True))
