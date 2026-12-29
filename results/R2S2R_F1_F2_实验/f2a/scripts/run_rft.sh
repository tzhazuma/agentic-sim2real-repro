#!/bin/bash
export PYTHONPATH=/home/fourdvlab/tzh_f2a/pylibs:/home/fourdvlab/tzh_f2a/mujoco_pkgs:/home/fourdvlab/tzh_f2a/scripts:/home/fourdvlab/tzh_f2a/work/f2a
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VJ_XML=/home/fourdvlab/tzh_f2a/assets/07_scene.xml
PY=/home/fourdvlab/projects/FastWAM/.venv/bin/python
cd /home/fourdvlab/tzh_f2a/work/f2a
mkdir -p logs
FILTER="grep --line-buffered -v -E EGL|OpenGL|GLContext|Exception.ignored|warnings.warn|UserWarning"
echo "=== run_rft start $(date) ==="
$PY -u f2a_make_rft.py 2>&1 | grep --line-buffered -v -E 'EGL|OpenGL|GLContext|Exception ignored|warnings.warn|UserWarning'
$PY -u f2a_train_vlm.py --mode rft --data rft_mix.npz --adapter_in vlm_sft --adapter_out vlm_rft --epochs 1 --lr 5e-5 --batch 8 --accum 1 --max_samples 1400 2>&1 | grep --line-buffered -v -E 'EGL|OpenGL|GLContext|Exception ignored|warnings.warn|UserWarning'
echo "=== run_rft done $(date) ==="
