#!/bin/bash
set -e
cd /data/tangzh/f_p01_stackv2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/data/tangzh/r2s2r_evo_e1/pylibs:/data/tangzh/p6_t2_router/scripts
PY=/home/tangzh/qwen4-5090/sglang-env/bin/python
echo "=== anchors start $(date) ==="
$PY p01_stackv2.py --stage anchors --workers 10
echo "=== evolution start $(date) ==="
$PY p01_stackv2.py --stage evolution --workers 10
echo "=== ablation start $(date) ==="
$PY p01_stackv2.py --stage ablation --workers 10
echo "=== fault start $(date) ==="
$PY p01_stackv2.py --stage fault --workers 5
echo "=== ALL DONE $(date) ==="
