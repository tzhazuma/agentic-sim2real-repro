#!/usr/bin/env bash
# Reproduce the v2 lightweight RoMA / RoboExpand mechanism benchmark
# (multi-scale counterexample verifier + scaling N up to 800).
# Usage:
#   bash run.sh [OUT_DIR] [--epochs N] [--orig_metrics PATH]
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
OUT_DIR="${1:-results}"
if [ "$#" -ge 1 ]; then shift; fi
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then export CUDA_VISIBLE_DEVICES=0; fi
mkdir -p "$OUT_DIR/logs"
echo "[run.sh] python=$PYTHON out_dir=$OUT_DIR args=$*"
"$PYTHON" experiments.py --out_dir "$OUT_DIR" "$@" 2>&1 | tee "$OUT_DIR/logs/run.log"
"$PYTHON" make_report.py --metrics "$OUT_DIR/metrics.json" --out_dir "$OUT_DIR" ${ORIG_METRICS:+--orig_metrics "$ORIG_METRICS"}
