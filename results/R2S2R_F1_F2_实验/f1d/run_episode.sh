#!/bin/bash
# args: TAG TASK POLICY DIFF SEED STEPS [extra args...]
TAG=$1
TASK=$2
POLICY=$3
DIFF=$4
SEED=$5
STEPS=$6
shift 6
export TMPDIR=/data/tangzh/tmp
export HF_HOME=/data/tangzh/hf
export XDG_CACHE_HOME=/data/tangzh/cache
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export TERM=xterm-256color
export RUABENCH_USD_ASSETS=/data/tangzh/ruabench_assets/asset
export PYTHONPATH=/data/tangzh/ruabench_src:/data/tangzh/f1d_ruabench
export CUDA_VISIBLE_DEVICES=3
export RUABENCH_CPU_THREADS=8
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PXR_WORK_THREAD_LIMIT=8
export PYTHONUNBUFFERED=1
PY=/data/tangzh/ruabench/venv-isaac/bin/python
ROOT=/data/tangzh/f1d_ruabench
OUT=$ROOT/runs/$TAG
rm -rf "$OUT"
mkdir -p "$ROOT/runs" "$ROOT/logs"
cd /data/tangzh/ruabench_src
T0=$(date +%s)
$PY -m ruabench run --task "$TASK" --policy-factory "$POLICY" --difficulty "$DIFF" --scene warehouse --seed "$SEED" --steps "$STEPS" --evaluation-method-kind vla --evaluation-method "$POLICY" --output "$OUT" "$@" > "$ROOT/logs/$TAG.log" 2>&1
RC=$?
T1=$(date +%s)
echo "TAG=$TAG RC=$RC WALL=$((T1-T0))" >> "$ROOT/logs/$TAG.log"
echo "TAG=$TAG RC=$RC WALL=$((T1-T0))"
