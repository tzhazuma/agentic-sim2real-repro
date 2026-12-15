#!/usr/bin/env bash
set -euo pipefail

# Run RoboSimStudio headless smoke on GPU using the CUDA 12-compatible Warp wheel.
# Setup (server 148):
#   warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl
#   from https://github.com/NVIDIA/warp/releases/download/v1.18.0/
#   unpacked to /dev/shm/tangzh_rss/warp_cu12/site (PYTHONPATH shadows the PyPI CUDA 13.4 wheel)

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export PYTHONPATH="/dev/shm/tangzh_rss/warp_cu12/site:/dev/shm/tangzh_rss/robosimstudio"
export RSS_OUT="${RSS_OUT:-/dev/shm/tangzh_rss/smoke_out_gpu}"

exec /dev/shm/tangzh_rss/robosimstudio/.venv/bin/python /dev/shm/tangzh_rss/smoke_rss.py
