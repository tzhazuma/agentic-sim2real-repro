#!/bin/bash
# Open-vocabulary perception driver (runs on the host that has the open-robot-skills bundles).
# usage: openvocab_run.sh <tools_root> <image> <prompts.json> <out.json> [mask_dir]
set -e
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
TOOLS=$1; IMAGE=$2; PROMPTS=$3; OUT=$4; MASKDIR=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp /tmp/dino_XXXXXX.json)
"$TOOLS/grounding-dino/.venv/bin/python" "$HERE/openvocab_detect.py" \
    --bundle "$TOOLS/grounding-dino" --image "$IMAGE" --prompts "$PROMPTS" --out "$TMP"
"$TOOLS/sam3/.venv/bin/python" "$HERE/openvocab_segment.py" \
    --bundle "$TOOLS/sam3" --image "$IMAGE" --boxes "$TMP" --out "$OUT" --mask-dir "$MASKDIR"
rm -f "$TMP"
echo "openvocab done -> $OUT"
