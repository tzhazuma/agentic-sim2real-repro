# -*- coding: utf-8 -*-
"""Generate Linux-path ports of the strict-vision env from the local Windows sources."""
import os

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = {
    "local_policy_env.py": r"C:\Users\tzh03\piper_hier_bridge\local_policy_env.py",
    "vision_policy_runner.py": r"C:\Users\tzh03\piper_hier_bridge\vision_policy_runner.py",
}

s = open(SRC["local_policy_env.py"], encoding="utf-8").read()
old = 'BASE_LOCAL = r"C:\\Users\\tzh03\\piper_extract_local"'
assert old in s
s = s.replace(old, 'BASE_LOCAL = os.path.dirname(os.path.abspath(__file__))')
open(os.path.join(BASE, "local_policy_env.py"), "w", encoding="utf-8").write(s)

s = open(SRC["vision_policy_runner.py"], encoding="utf-8").read()
old = ('sys.path.insert(0, r"C:\\Users\\tzh03\\piper_hier_bridge")\n'
       'sys.path.insert(0, r"C:\\Users\\tzh03\\Downloads\\复现结果\\P1C_图像感知在环\\scripts")')
assert old in s, "path block not found"
s = s.replace(old, 'HERE = os.path.dirname(os.path.abspath(__file__))\nif HERE not in sys.path: sys.path.insert(0, HERE)')
open(os.path.join(BASE, "vision_policy_runner.py"), "w", encoding="utf-8").write(s)
print("ok")
