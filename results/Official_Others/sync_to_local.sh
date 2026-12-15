#!/usr/bin/env bash
set -e
SRC='tangzh@10.19.138.148'
DST='/mnt/c/Users/tzh03/Downloads/repro/agentic-sim2real-repro/official_others'
OUT='/mnt/c/Users/tzh03/Downloads/复现结果/Official_Others'
mkdir -p "$DST/gap" "$DST/roboexpand" "$DST/r2w2r" "$DST/outputs"
sshpass -p 4dvlab123 ssh -o StrictHostKeyChecking=no "$SRC" 'cd /dev/shm/tangzh_other_official && tar -czf - gap/README.md gap/pyproject.toml gap/examples/libero_quickstart roboexpand/README.md roboexpand/LICENSE r2w2r/README.md r2w2r/env.sh r2w2r/end_to_end/README.md r2w2r/end_to_end/docs/reconstruction.md r2w2r/policy_development/README.md r2w2r/real2sim/docs/INSTALLATION.md r2w2r/end_to_end/pyproject.toml r2w2r/real2sim/pyproject.toml r2w2r/policy_development/pyproject.toml' | tar -xzf - -C "$DST"
sshpass -p 4dvlab123 ssh -o StrictHostKeyChecking=no "$SRC" 'cd /dev/shm/tangzh_other_official && { echo ROBODEXPAND; git -C roboexpand log --oneline --stat; echo; echo GAP; git -C gap log --oneline -5; echo; echo R2W2R; git -C r2w2r log --oneline -5; echo; echo GAP_SUBMODULES; git -C gap submodule status; }' > "$DST/outputs/git_info.txt"
cp "$OUT/run_gap_min.sh" "$OUT/run_gap_check.sh" "$OUT/gap_min_output2.txt" "$OUT/gap_check_output.txt" "$DST/outputs/"
find "$DST" -type f | sort
