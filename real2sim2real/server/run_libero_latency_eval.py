#!/usr/bin/env python
"""Run latency-protocol evaluation on a LIBERO / LIBERO-PRO sim server.

Writes:
  <outdir>/episodes.json            raw per-episode records for every condition
  <outdir>/summary.json             aggregated SR / AT-Score per (protocol, think)
  <outdir>/initial_<task>.png       initial-frame render per task (if PIL available)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # .../agentic-sim2real-repro
sys.path.insert(0, str(REPO))

from real2sim2real.r2s2r.benchmarks import (  # noqa: E402
    LiberoProAdapter,
    ScriptedPickPlacePolicy,
    evaluate,
    summarize,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--outdir", default="/data/tangzh/r2s2r_bench/results")
    ap.add_argument("--tasks", default="libero_object_swap/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl,"
                                      "libero_object_task/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl")
    ap.add_argument("--protocols", default="offline,rt_1.0")
    ap.add_argument("--think", default="0.1,1.0")
    ap.add_argument("--n-episodes", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--chunk-steps", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    think_times = [float(x) for x in args.think.split(",") if x.strip()]

    adapter = LiberoProAdapter(host=args.host, port=args.port)

    saved_frames = {}

    def on_initial_frame(meta, rgb):
        task = meta["task"]
        key = Path(task).parent.name + "_" + Path(task).stem
        saved_frames[key] = rgb
        try:
            from PIL import Image

            Image.fromarray(rgb).save(outdir / f"initial_{key}.png")
        except Exception as exc:  # pragma: no cover
            print("frame save failed:", exc)

    policy = ScriptedPickPlacePolicy()
    rows = evaluate(
        adapter,
        policy,
        tasks=tasks,
        protocols=protocols,
        think_times=think_times,
        n_episodes=args.n_episodes,
        seed_base=args.seed_base,
        t_budget=args.budget,
        chunk_steps=args.chunk_steps,
        on_initial_frame=on_initial_frame,
    )
    adapter.close()

    server = {
        "host": args.host,
        "port": args.port,
        "policy": "scripted_oracle_pick_place (OSC_POSE delta, ground-truth object positions)",
        "chunk_steps": args.chunk_steps,
        "t_budget_sim_s": args.budget,
        "n_episodes_per_condition": args.n_episodes,
        "seed_base": args.seed_base,
        "protocols": protocols,
        "think_seconds": think_times,
        "at_score_formula": "success * max(0, 1 - t_success / T_budget)",
    }
    payload = {"config": server, "rows": rows, "summary": summarize(rows)["conditions"]}
    name = f"episodes{args.tag}.json"
    (outdir / name).write_text(json.dumps(payload, indent=2))
    (outdir / f"summary{args.tag}.json").write_text(json.dumps({"config": server, "conditions": payload["summary"]}, indent=2))
    print("\n=== SUMMARY ===")
    for c in payload["summary"]:
        print(f"{c['protocol']:8s} think={c['think_seconds']:4.2f}s  n={c['n']} SR={c['sr']:.3f} AT={c['at_score']:.3f}")
    print("saved ->", outdir / name)


if __name__ == "__main__":
    main()
