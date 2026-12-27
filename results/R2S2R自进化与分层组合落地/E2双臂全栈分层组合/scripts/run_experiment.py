# -*- coding: utf-8 -*-
"""Run the 4 configuration x 2 condition x 50 task MuJoCo experiment.

Configs:
  B1_vlm_open     : LoRA VLM DSL + rule engine + open-loop execution
  Oracle_open     : ground-truth DSL + open-loop execution
  B2_oracle_closed: ground-truth DSL + wrist visual servo + grasp/place check + retry
  H_full          : LoRA VLM DSL + rule engine + wrist visual servo + retry
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

_AGENT = None


def _init():
    global _AGENT
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from hierarchical_agent import HierarchicalAgent
    _AGENT = HierarchicalAgent()


def _run(job):
    task, cfg_name, cond, raw_dsl, seed = job
    agent = _AGENT
    use_closed = cfg_name in ("B2_oracle_closed", "H_full")
    r = agent.run_instruction(task["instruction"], task, use_closed_loop=use_closed,
                              planner=None, condition=cond, episode_seed=seed,
                              teacher_dsl=task["teacher_dsl"], raw_dsl=raw_dsl)
    r["config"] = cfg_name
    r["id"] = task["id"]
    r["category"] = task["category"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tasks", type=int, default=0)
    ap.add_argument("--configs", default="B1_vlm_open,Oracle_open,B2_oracle_closed,H_full")
    ap.add_argument("--conds", default="clean,disturbed")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "raw_results.json"))
    args = ap.parse_args()
    tasks = json.load(open(os.path.join(ROOT, "testset.json"), encoding="utf-8"))
    if args.tasks:
        tasks = tasks[:args.tasks]
    vlm = json.load(open(os.path.join(ROOT, "dsl_outputs", "vlm_outputs_148.json"), encoding="utf-8"))
    lora_raw = {r["id"]: r["raw"] for r in vlm["lora"]["results"]}
    base_raw = {r["id"]: r["raw"] for r in vlm["base"]["results"]}
    # pre-build all per-task derived scene XMLs (avoids concurrent writes)
    import scene_hier as S
    os.makedirs(ROOT, exist_ok=True)
    for t in tasks:
        S.build_scene_xml(t["objects"], os.path.join(ROOT, "scenes", "tasks", "scene_%s.xml" % t["id"]))
    jobs = []
    for ti, t in enumerate(tasks):
        for cond in args.conds.split(","):
            for cfg in args.configs.split(","):
                if cfg == "B1_vlm_open":
                    raw = lora_raw[t["id"]]
                elif cfg == "Base_open":
                    raw = base_raw[t["id"]]
                else:
                    raw = t["teacher_dsl"]
                jobs.append((t, cfg, cond, raw, ti))
    print("jobs:", len(jobs), flush=True)
    t0 = time.time()
    out = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            out.append(r)
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print("[%d/%d] %.1fs last=%s %s %-16s %s succ=%s retries=%s" % (
                    done, len(jobs), time.time() - t0, r["config"], r["condition"], r["category"],
                    r["id"], r["success"], r.get("retries")), flush=True)
    out.sort(key=lambda r: (r["config"], r["condition"], r["id"]))
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out, "wall", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
