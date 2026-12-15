#!/bin/bash
set -e
pkill -f "hf download" || true
sleep 1
D=/dev/shm/tangzh_roma/models/RoMA-27B
mkdir -p "$D"
/home/tangzh/venv314/bin/python /dev/shm/tangzh_roma/aria2_build.py
cd "$D"
nohup aria2c -i /dev/shm/tangzh_roma/aria2.txt -x 16 -s 16 -k 1M -j 4 --auto-file-renaming=false --allow-overwrite=true --summary-interval=15 -l /dev/shm/tangzh_roma/dl.log > /dev/null 2>&1 < /dev/null &
echo "aria2 pid $!"
