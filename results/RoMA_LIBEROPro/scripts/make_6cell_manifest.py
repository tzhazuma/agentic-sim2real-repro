import json
import sys
from pathlib import Path

repo = Path("/data/tangzh/roma_libero_pro/repo")
sys.path.insert(0, str(repo))
from roma.sim.libero_pro.protocol import LIBERO_PRO_CELLS, collect_libero_pro_tasks, resolve_bddl_root

bddl_root = resolve_bddl_root("/data/tangzh/roma_libero_pro/3rdparty/libero_pro/src/libero/libero/bddl_files")
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
records = []
for cell in LIBERO_PRO_CELLS:
    recs = collect_libero_pro_tasks(bddl_root, cells=[cell], seeds=[1], max_turns=40, relative_specs=True)
    records.append(recs[0])
with out.open("w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
for r in records:
    print(r["cell"], r["spec"], "seed", r["seed"])
print("wrote", len(records), "tasks to", out)
