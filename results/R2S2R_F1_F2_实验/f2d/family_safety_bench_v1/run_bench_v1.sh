#!/bin/bash
# One-click reproduction wrapper for family_safety_bench_v1 (F2-D).
# Usage: bash run_bench_v1.sh [extra args passed to run_bench_v1.py]
set -e
BENCH=/data/tangzh/f2d_bench/family_safety_bench_v1
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=/data/tangzh/r2s2r_evo_e1/pylibs:/data/tangzh/p6_t2_router/scripts:${BENCH}
PY=/home/tangzh/qwen4-5090/sglang-env/bin/python
cd "$BENCH"
"$PY" run_bench_v1.py --manifest "$BENCH/manifest_v1.json" \
    --out "$BENCH/bench_v1_baseline_report.json" --workers 10 "$@"
