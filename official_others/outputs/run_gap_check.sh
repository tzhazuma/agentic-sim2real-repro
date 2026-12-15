#!/usr/bin/env bash
set -u
cd /dev/shm/tangzh_other_official/gap
export PYTHONPATH="$PWD/gap-core/src:$PWD"
export GAP_SKILLS_PATH=/dev/shm/tangzh_other_official/open-robot-skills
PY=/dev/shm/tangzh_other_official/gap/.venv_min/bin/python

cat > /tmp/gap_cli.py <<'EOF'
import sys
from gap.cli import main
main()
EOF

run() {
  echo "=== $* ==="
  timeout 60 "$PY" /tmp/gap_cli.py "$@" 2>&1 | head -80
  echo "[rc=${PIPESTATUS[0]}]"
}

run check
run skills check
run run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video --trace-dir /tmp/gap_trace_test
