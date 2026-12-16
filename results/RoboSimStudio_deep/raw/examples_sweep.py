"""Run curated official RoboSimStudio examples headlessly with per-example timeout and record real outcomes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

REPO = "/dev/shm/tangzh_rss/robosimstudio"
PY = os.path.join(REPO, ".venv/bin/python")
RUNNER = "/dev/shm/tangzh_rss/deep_out/run_example.py"

EXAMPLES = [
    "examples/00_getting_started/00_hello_world.py",
    "examples/00_getting_started/01_core_concepts.py",
    "examples/01_cloth/00_towel.py",
    "examples/02_soft/00_sponge.py",
    "examples/03_materials/00_rope.py",
    "examples/03_materials/05_paper.py",
    "examples/03_materials/10_cutting.py",
    "examples/03_materials/11_granular.py",
    "examples/03_materials/12_liquid.py",
    "examples/03_materials/13_dough.py",
    "examples/03_materials/14_water.py",
    "examples/04_extending/00_add_a_robot.py",
    "examples/04_extending/02_suction.py",
    "examples/06_tasks/02_episodes.py",
    "examples/07_policies/03_many_worlds.py",
    "examples/08_demos/wipe_the_bar/wipe_the_bar.py",
]


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 90
    out = f"/dev/shm/tangzh_rss/deep_out/examples_{device}.json"
    env = dict(os.environ)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = REPO
        env.pop("ROBOSIMSTUDIO_DEVICE", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["PYTHONPATH"] = "/dev/shm/tangzh_rss/warp_cu12/site:" + REPO
        env["ROBOSIMSTUDIO_DEVICE"] = "cuda:0"
    rows = []
    for ex in EXAMPLES:
        rec = {"example": ex, "device": device, "timeout_s": timeout}
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                [PY, RUNNER, os.path.join(REPO, ex)],
                cwd=REPO, env=env, text=True, capture_output=True, timeout=timeout,
            )
            rec["rc"] = p.returncode
            rec["elapsed_s"] = time.perf_counter() - t0
            rec["stdout_tail"] = p.stdout[-1200:]
            rec["stderr_tail"] = p.stderr[-2000:]
            rec["ok"] = p.returncode == 0
        except subprocess.TimeoutExpired as exc:
            rec["rc"] = "timeout"
            rec["elapsed_s"] = time.perf_counter() - t0
            out_s = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            rec["stdout_tail"] = out_s[-1200:]
            rec["stderr_tail"] = err_s[-2000:]
            rec["ok"] = False
        rows.append(rec)
        print(json.dumps({k: rec[k] for k in ("example", "device", "ok", "rc", "elapsed_s")}, ensure_ascii=False), flush=True)
        with open(out, "w") as f:
            json.dump({"device": device, "rows": rows}, f, indent=2)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
