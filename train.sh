#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
: "${TRAIN_SHARDS:?Set TRAIN_SHARDS to your quoted .tar brace/glob pattern (see SETUP.md)}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
PYTHON_BIN="${PYTHON_BIN:-python}"
"${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
  train_wds.py --config "${CONFIG:-configs/train_lora.json}" \
  --train_shards_path_or_url "${TRAIN_SHARDS}" \
  --batch_size "${BATCH_SIZE}" --gradient_accumulation_steps "${GRAD_ACCUM}" "$@"
