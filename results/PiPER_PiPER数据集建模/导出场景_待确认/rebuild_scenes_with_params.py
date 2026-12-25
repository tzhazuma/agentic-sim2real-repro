# -*- coding: utf-8 -*-
"""
在不改动物体几何形状（空心容器、T恤、独立把手盒盖、圆篮壁段等）的前提下，
按新的像素比例尺（相机高度 cz 或 fovy）或新的双臂基座位置平移/调整现有场景，方便确认后快速微调。

用法（在本目录下运行，需安装 mujoco、numpy）：
  python rebuild_scenes_with_params.py --cz 1.2        # 假设相机实际离桌面1.2m，按比例整体缩放物体XY到桌面的距离并重定位
  python rebuild_scenes_with_params.py --bxL -0.48 --bxR 0.48
"""
import argparse, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cz", type=float, default=None, help="顶视相机高度(m)，默认1.05；物体到画面中心的XY距离按 cz_new/cz_old 等比缩放")
    ap.add_argument("--fovy", type=float, default=None, help="顶视相机fovy(度)，默认31.0")
    ap.add_argument("--bxL", type=float, default=None)
    ap.add_argument("--byL", type=float, default=None)
    ap.add_argument("--bxR", type=float, default=None)
    ap.add_argument("--byR", type=float, default=None)
    args = ap.parse_args()

    default_cz, default_fovy = 1.05, 31.0
    cz_old, fovy_old = default_cz, default_fovy
    cz_new = args.cz if args.cz is not None else cz_old
    fovy_new = args.fovy if args.fovy is not None else fovy_old
    # linear mapping scale on z=0 plane is proportional to cz * tan(fovy/2)
    scale_factor = (cz_new * math.tan(math.radians(fovy_new)/2)) / (cz_old * math.tan(math.radians(fovy_old)/2))

    xml_files = sorted(f for f in os.listdir(HERE) if f.endswith(".xml") and f[:2].isdigit())
    for fn in xml_files:
        p = os.path.join(HERE, fn)
        txt = open(p, encoding="utf-8").read()
        # update camera topcam pos/fovy
        txt = re.sub(r'<camera name="topcam" pos="0 0 [0-9.]+" quat="1 0 0 0" fovy="[0-9.]+"/>',
                     f'<camera name="topcam" pos="0 0 {cz_new:.4f}" quat="1 0 0 0" fovy="{fovy_new:.4f}"/>', txt)
        # update object bodies pos (skip baseL/baseR and robot links which are nested)
        def repl_body(m):
            name, x, y, z = m.group(1), float(m.group(2)), float(m.group(3)), m.group(4)
            if name in ("baseL", "baseR") or name.startswith(("L_", "R_")):
                nx, ny = x, y
            else:
                nx, ny = x*scale_factor, y*scale_factor
            return f'<body name="{name}" pos="{nx:.4f} {ny:.4f} {z}"'
        txt = re.sub(r'<body name="([^"]+)" pos="([-0-9.e]+) ([-0-9.e]+) ([-0-9.e]+)"', repl_body, txt)
        # base poses
        txt = re.sub(r'(<body name="baseL" pos=")([-0-9.]+) ([-0-9.]+) (0)"',
                     lambda m: '%s%.4f %.4f %s"' % (m.group(1), args.bxL if args.bxL is not None else float(m.group(2)), args.byL if args.byL is not None else float(m.group(3)), m.group(4)), txt)
        txt = re.sub(r'(<body name="baseR" pos=")([-0-9.]+) ([-0-9.]+) (0)"',
                     lambda m: '%s%.4f %.4f %s"' % (m.group(1), args.bxR if args.bxR is not None else float(m.group(2)), args.byR if args.byR is not None else float(m.group(3)), m.group(4)), txt)
        open(p, "w", encoding="utf-8").write(txt)
        # verify loadable with mujoco
        import mujoco
        mujoco.MjModel.from_xml_path(p)
    print(f"Updated and verified {len(xml_files)} XML scenes with scale_factor={scale_factor:.4f}. 重新渲染预览请运行 render_clean_object_views 或用 viewer 打开。")

if __name__ == "__main__":
    main()
