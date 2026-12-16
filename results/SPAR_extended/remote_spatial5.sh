#!/bin/bash
cd /dev/shm/tangzh_spar
export LIBERO_CONFIG_PATH=/dev/shm/tangzh_spar/libero_cfg
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device
export PYTHONPATH=/dev/shm/tangzh_spar/spar

LOG=/dev/shm/tangzh_spar/logs/eval_spatial5.log
echo "### ALL START $(date +%F' '%T)" >> "$LOG"
for T in 0 1 2 3 4 5 6 7 8 9; do
  echo "### START libero_spatial task ${T} $(date +%T)" >> "$LOG"
  libero_venv/bin/python spar/examples/eval/eval_libero.py \
    --backend http --base-url http://127.0.0.1:18080/v1 --served-name spar-9b \
    --mode fast --suites libero_spatial --task-ids "${T}" --trials-per-task 5 \
    --max-turns 35 --temperature 0.0 --no-uuid-image-cache \
    --libero-repo /dev/shm/tangzh_spar/LIBERO \
    --out "/dev/shm/tangzh_spar/eval_outputs/spatial5_t${T}.json" >> "$LOG" 2>&1
  echo "### END libero_spatial task ${T} rc=$? $(date +%T)" >> "$LOG"
done
echo "### ALL DONE $(date +%F' '%T)" >> "$LOG"
