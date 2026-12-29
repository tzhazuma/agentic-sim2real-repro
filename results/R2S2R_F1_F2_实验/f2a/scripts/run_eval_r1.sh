#!/bin/bash
export PYTHONPATH=/home/fourdvlab/tzh_f2a/pylibs:/home/fourdvlab/tzh_f2a/mujoco_pkgs:/home/fourdvlab/tzh_f2a/scripts:/home/fourdvlab/tzh_f2a/work/f2a
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VJ_XML=/home/fourdvlab/tzh_f2a/assets/07_scene.xml
PY=/home/fourdvlab/projects/FastWAM/.venv/bin/python
cd /home/fourdvlab/tzh_f2a/work/f2a
mkdir -p logs
FILTER="grep --line-buffered -v -E EGL|OpenGL|GLContext|Exception.ignored|warnings.warn|UserWarning"
echo "=== run_eval_r1 start $(date) ==="
$PY -u f2a_eval.py --route route1 --out eval_route1.json 2>&1 | grep --line-buffered -v -E 'EGL|OpenGL|GLContext|Exception ignored'
$PY -u f2a_eval.py --route route1_pi0 --out eval_route1_pi0.json 2>&1 | grep --line-buffered -v -E 'EGL|OpenGL|GLContext|Exception ignored'
echo "=== run_eval_r1 done $(date) ==="
