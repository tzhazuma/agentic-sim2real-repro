"""Run RUABench v2 episodes on GPU1, max N parallel, GPU free-memory gate."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = "/data/tangzh/f1d_ruabench_v2"
RUN_SCRIPT = os.path.join(ROOT, "run_episode_v2.sh")
LOG_DIR = os.path.join(ROOT, "logs")
GPU = os.environ.get("F1D_BATCH_GPU", "1")


def gpu_free_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def launch(job):
    tag = job["tag"]
    env = os.environ.copy()
    env.update(
        {
            "F1D_CHUNK": str(job.get("chunk", 4)),
            "F1D_OCR_DUMP_ALL": str(job.get("dump_all", 0)),
        }
    )
    if job.get("stats", True):
        env["F1D_POLICY_STATS"] = os.path.join(LOG_DIR, f"tagstats_{tag}.json")
    if job.get("annot_dir"):
        env["F1D_OCR_ANNOT_DIR"] = job["annot_dir"]
    if job.get("dump_dir"):
        env["F1D_OCR_DUMP_DIR"] = job["dump_dir"]
    if job.get("debug_calls"):
        env["F1D_OCR_DEBUG_CALLS"] = job["debug_calls"]
    cmd = [
        "bash",
        RUN_SCRIPT,
        tag,
        job["task"],
        job["policy"],
        job["difficulty"],
        str(job["seed"]),
        str(job["steps"]),
    ]
    extra = job.get("extra") or []
    cmd.extend(extra)
    out_path = os.path.join(LOG_DIR, f"batch_{tag}.out")
    out_f = open(out_path, "w")
    p = subprocess.Popen(cmd, env=env, stdout=out_f, stderr=subprocess.STDOUT, cwd=ROOT)
    return {"tag": tag, "proc": p, "out_f": out_f, "started": time.time(), "out_path": out_path}


def main():
    spec_path = sys.argv[1]
    with open(spec_path) as f:
        spec = json.load(f)
    jobs = spec["jobs"]
    max_par = int(spec.get("max_parallel", 2))
    stagger = float(spec.get("stagger_s", 20))
    timeout_s = float(spec.get("job_timeout_s", 1800))
    min_free = int(spec.get("min_free_mib", 8192))
    os.makedirs(LOG_DIR, exist_ok=True)
    status_path = spec.get("status_path", os.path.join(LOG_DIR, "batch_status.json"))
    status = {"started": datetime.now().isoformat(), "jobs": []}
    pending = list(jobs)
    running = []
    last_launch = 0.0
    while pending or running:
        now = time.time()
        if pending and len(running) < max_par and (now - last_launch) >= stagger:
            free = gpu_free_mib()
            if free is not None and free >= min_free:
                job = pending.pop(0)
                running.append(launch(job))
                last_launch = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] LAUNCH {job['tag']} (gpu{GPU}_free={free} MiB)", flush=True)
            else:
                print(f"[{time.strftime('%H:%M:%S')}] WAIT gpu{GPU}_free={free} < {min_free}", flush=True)
        still = []
        for item in running:
            rc = item["proc"].poll()
            elapsed = time.time() - item["started"]
            if rc is not None or elapsed > timeout_s:
                if rc is None:
                    item["proc"].kill()
                    rc = "timeout"
                item["out_f"].close()
                status["jobs"].append({"tag": item["tag"], "rc": rc, "elapsed_s": round(elapsed, 1)})
                with open(status_path, "w") as f:
                    json.dump(status, f, indent=1)
                print(f"[{time.strftime('%H:%M:%S')}] DONE {item['tag']} rc={rc} elapsed={elapsed:.0f}s", flush=True)
            else:
                still.append(item)
        running = still
        if running or pending:
            time.sleep(5)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
