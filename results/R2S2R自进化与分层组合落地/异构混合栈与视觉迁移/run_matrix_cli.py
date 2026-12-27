# -*- coding: utf-8 -*-
import sys, json
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from run_vision_evo_matrix import run_matrix

if __name__ == "__main__":
    manifest = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    max_hard = int(sys.argv[4]) if len(sys.argv) > 4 else 150
    max_ood = int(sys.argv[5]) if len(sys.argv) > 5 else 80
    run_matrix([tuple(x) for x in manifest], out, max_hard=max_hard, max_ood=max_ood, workers=workers)
