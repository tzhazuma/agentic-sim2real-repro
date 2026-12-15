#!/usr/bin/env bash
# One-command reproduction for repro_mini_v3 (SimEX-style revision + R2W2R-style
# world quality/diversity scaling + skill library) on CPU or GPU.
#
# Usage:
#   PYTHON="/c/Program Files/Python314/python.exe" OUT_DIR="../../复现结果/Mini_SimEX_R2W2R" bash run.sh
#   PYTHON=python OUT_DIR=./results bash run.sh --device cuda --epochs 220 --hidden 128
# Any extra args are forwarded to experiments_v3.py (--device, --epochs, --hidden,
# --n_base, --n_rev, --rounds, --ns, --per_skill, --seeds, --skip_b).
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-results}"
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/plots"
echo "[run.sh] python=$PYTHON out_dir=$OUT_DIR args=$*"
"$PYTHON" experiments_v3.py --out_dir "$OUT_DIR" "$@" 2>&1 | tee -a "$OUT_DIR/logs/console.log"
"$PYTHON" make_report.py --metrics "$OUT_DIR/metrics.json" --out_dir "$OUT_DIR"
