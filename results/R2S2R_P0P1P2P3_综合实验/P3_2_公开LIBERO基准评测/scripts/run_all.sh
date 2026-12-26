#!/bin/bash
set -x
cd /data/tangzh/r2s2r_libero_eval || exit 1
mkdir -p results logs frames
PY_PRO=/data/tangzh/roma_libero_pro/sim_env/bin/python
PY_LP=/data/tangzh/liberoplus_venv/bin/python
CFG_PRO=/data/tangzh/roma_libero_pro/3rdparty/libero_pro/etc/libero
CFG_LP=/data/tangzh/r2s2r_libero_eval/liberoplus_cfg
TASK=libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl

run_pro() {
  timeout 400 env MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 LIBERO_CONFIG_PATH="$CFG_PRO" \
    "$PY_PRO" -u eval_libero_p3.py --benchmark libero_pro --task "$TASK" "$@" < /dev/null
}

run_lp() {
  timeout 400 env MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 \
    PYTHONPATH=/data/tangzh/liberoplus_dl/stubs:/data/tangzh/LIBERO-plus-main \
    LIBERO_CONFIG_PATH="$CFG_LP" \
    "$PY_LP" -u eval_libero_p3.py --benchmark liberoplus --task "$TASK" "$@" < /dev/null
}

(
  run_pro --policy scripted --n-episodes 10 --seed-base 0 \
    --out results/libero_pro_scripted.json --frames-dir frames > logs/libero_pro_scripted.log 2>&1
  echo "DONE pro_scripted rc=$?" >> logs/run_all.log
  run_pro --policy random --n-episodes 10 --seed-base 0 --max-steps 400 \
    --out results/libero_pro_random.json > logs/libero_pro_random.log 2>&1
  echo "DONE pro_random rc=$?" >> logs/run_all.log
) &
(
  run_lp --policy scripted --n-episodes 10 --seed-base 0 \
    --out results/liberoplus_scripted.json --frames-dir frames > logs/liberoplus_scripted.log 2>&1
  echo "DONE lp_scripted rc=$?" >> logs/run_all.log
  run_lp --policy random --n-episodes 10 --seed-base 0 --max-steps 400 \
    --out results/liberoplus_random.json > logs/liberoplus_random.log 2>&1
  echo "DONE lp_random rc=$?" >> logs/run_all.log
  run_lp --policy scripted --n-episodes 10 --seed-base 0 \
    --task "${TASK%.bddl}_add_1.bddl" \
    --out results/liberoplus_add1_scripted.json > logs/liberoplus_add1_scripted.log 2>&1
  echo "DONE lp_add1_scripted rc=$?" >> logs/run_all.log
) &
wait
echo "ALL_DONE" >> logs/run_all.log
