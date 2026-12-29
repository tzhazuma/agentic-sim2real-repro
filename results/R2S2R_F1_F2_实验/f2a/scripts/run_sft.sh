#!/bin/bash
export PYTHONPATH=/home/fourdvlab/tzh_f2a/pylibs:/home/fourdvlab/tzh_f2a/mujoco_pkgs:/home/fourdvlab/tzh_f2a/scripts:/home/fourdvlab/tzh_f2a/work/f2a
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VJ_XML=/home/fourdvlab/tzh_f2a/assets/07_scene.xml
PY=/home/fourdvlab/projects/FastWAM/.venv/bin/python
cd /home/fourdvlab/tzh_f2a/work/f2a
mkdir -p logs
echo "=== sft start $(date) ==="
$PY -u f2a_train_vlm.py --mode sft --data train_data.npz --adapter_out vlm_sft --epochs 2 --lr 1e-4 --batch 8 --accum 2 --max_samples 2300 2>&1 | grep --line-buffered -v -E 'EGL|OpenGL|GLContext|Exception ignored|warnings.warn|UserWarning'
echo "=== sft done $(date) ==="
