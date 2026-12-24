#!/bin/bash
BIN="/home/linuxbrew/.linuxbrew/Caskroom/antigravity-cli/1.6.3,6436761342181376/antigravity"
MODEL="$1"; PB64="$2"; IMG="$3"
printf '%s' "$PB64" | base64 -d > /tmp/r2s2r_bench_prompt.txt
rm -f /tmp/r2s2r_bench_img.png
if [ -n "$IMG" ]; then cp "$(wslpath -u "$IMG")" /tmp/r2s2r_bench_img.png; fi
cd /tmp && AGY_CLI_DISABLE_AUTO_UPDATE=true timeout 200 "$BIN" --model "$MODEL" --print-timeout=150s --output-format=json --disable-slash-commands --dangerously-skip-permissions --add-dir /tmp --print="$(cat /tmp/r2s2r_bench_prompt.txt)"
