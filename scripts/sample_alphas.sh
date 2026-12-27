#!/usr/bin/env bash
# Usage: bash scripts/sample_alphas.sh <adapter_path> <prompt_file> <output_dir>
# Env: ALPHAS (default "0.8 0.5 0.25"), N = prompts per alpha (default 8)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ADAPTER=$1; PROMPTS=$2; OUT=$3
for A in ${ALPHAS:-0.8 0.5 0.25}; do
  python sample_sg_lora.py --adapter_path "$ADAPTER" --anno_path "$PROMPTS" \
    --num_samples "${N:-8}" --alpha "$A" --output_dir "$OUT/alpha$A"
done
