import sys, json
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from eval_vision_sets import eval_ckpt

if __name__ == "__main__":
    ckpt = sys.argv[1]
    out = sys.argv[2]
    max_n = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) > 0 else None
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    s = eval_ckpt(ckpt, conds=[("vision_clean", (0.0, 0.0), False, 0.0)], max_per_set=max_n, workers=workers, out_path=out)
    json.dump({"ckpt": ckpt, "strict_vision": True, "results": s}, open(out, "w"), indent=2)
    print("SAVED", out, flush=True)
