#!/bin/bash
export PYTHONPATH=/home/fourdvlab/tzh_f2a/pylibs:/home/fourdvlab/tzh_f2a/mujoco_pkgs:/home/fourdvlab/tzh_f2a/scripts:/home/fourdvlab/tzh_f2a/work/f2a
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VJ_XML=/home/fourdvlab/tzh_f2a/assets/07_scene.xml
PY=/home/fourdvlab/projects/FastWAM/.venv/bin/python
cd /home/fourdvlab/tzh_f2a/work/f2a
mkdir -p logs
echo "=== calib start $(date) ==="
$PY -u f2a_calib.py 2>&1 | grep -v -E 'EGL|OpenGL|GLContext|Exception ignored'
echo "=== collect start $(date) ==="
$PY -u f2a_collect.py 2>&1 | grep -v -E 'EGL|OpenGL|GLContext|Exception ignored'
echo "=== stage1 done $(date) ==="
