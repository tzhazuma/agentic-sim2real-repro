#!/bin/bash
# Open-vocab candidate perception: DINO top-K + SAM3 on unique candidates.
# usage: openvocab_run_cand.sh <tools_root> <image> <prompts.json> <out.json>
set -e
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
TOOLS=$1; IMAGE=$2; PROMPTS=$3; OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp /tmp/dinocand_XXXXXX.json)
"$TOOLS/grounding-dino/.venv/bin/python" "$HERE/openvocab_detect_cand.py" \
    --bundle "$TOOLS/grounding-dino" --image "$IMAGE" --prompts "$PROMPTS" --out "$TMP"
"$TOOLS/sam3/.venv/bin/python" "$HERE/openvocab_segment_cand.py" \
    --bundle "$TOOLS/sam3" --image "$IMAGE" --cands "$TMP" --out "$OUT"
rm -f "$TMP"
echo "openvocab cand done -> $OUT"
