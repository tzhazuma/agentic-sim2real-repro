import glob
import json
import os

for path in sorted(glob.glob("/data/tangzh/roma_libero_pro/logs/sim/*.jsonl"), key=os.path.getmtime):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        continue
    reset = rows[0]
    steps = [r for r in rows if r.get("event") == "step"]
    last = steps[-1] if steps else {}
    info = last.get("info", {})
    print(
        os.path.basename(path)[:8],
        reset.get("spec", "").split("/")[0],
        "reset_s=", reset.get("reset_s"),
        "steps=", len(steps),
        "turn=", info.get("turn"),
        "valid=", info.get("valid"),
        "success=", info.get("success"),
        "done=", last.get("done"),
        "outcome=", last.get("outcome"),
        "sim_steps=", info.get("steps_used"),
        "err=", info.get("error"),
    )
for p in ["/data/tangzh/roma_libero_pro/runs/libero_pro_6cells/episodes.jsonl"]:
    if os.path.exists(p):
        print("episodes.jsonl lines:", sum(1 for l in open(p) if l.strip()))
