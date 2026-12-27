# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from eval_many_vision import run_jobs

if __name__ == "__main__":
    import json
    specs = json.load(open(sys.argv[1], encoding="utf-8"))
    out_path = sys.argv[2]
    workers = int(sys.argv[3])
    run_jobs(specs, out_path, workers=workers)
