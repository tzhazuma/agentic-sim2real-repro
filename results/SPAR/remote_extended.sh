#!/bin/bash
cd /dev/shm/tangzh_spar
export LIBERO_CONFIG_PATH=/dev/shm/tangzh_spar/libero_cfg
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device
export PYTHONPATH=/dev/shm/tangzh_spar/spar

run_task() {
  local SUITE=$1
  local T=$2
  echo "### START ${SUITE} task ${T} $(date +%T)"
  libero_venv/bin/python spar/examples/eval/eval_libero.py \
    --backend http --base-url http://127.0.0.1:18080/v1 --served-name spar-9b \
    --mode fast --suites "${SUITE}" --task-ids "${T}" --trials-per-task 3 \
    --max-turns 35 --temperature 0.0 --no-uuid-image-cache \
    --libero-repo /dev/shm/tangzh_spar/LIBERO \
    --out "/dev/shm/tangzh_spar/eval_outputs/${SUITE}_t${T}_3tr.json"
  echo "### END ${SUITE} task ${T} rc=$? $(date +%T)"
}

if [ "$1" = "spatial" ]; then
  run_task libero_spatial 1
  run_task libero_spatial 2
  run_task libero_spatial 3
elif [ "$1" = "other" ]; then
  run_task libero_object 0
  run_task libero_object 1
  run_task libero_goal 0
  run_task libero_goal 1
fi
echo "### ALL DONE $(date +%T)"
