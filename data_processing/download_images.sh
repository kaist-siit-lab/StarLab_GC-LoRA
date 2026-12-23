#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
INPUT_PARQUET="${1:-data/30m_subset_score_5plus.parquet}"
OUTPUT_FOLDER="${2:-data/laion_30m_wds}"
[[ -f "${INPUT_PARQUET}" ]] || { echo "Missing ${INPUT_PARQUET}" >&2; exit 1; }
echo "img2dataset: processes=${PROCESSES:-16} threads=${THREADS:-64}"
img2dataset --url_list "${INPUT_PARQUET}" --input_format parquet \
  --url_col url --caption_col caption --output_format webdataset \
  --output_folder "${OUTPUT_FOLDER}" --processes_count "${PROCESSES:-16}" \
  --thread_count "${THREADS:-64}" --image_size 512 --resize_mode keep_ratio
echo "Set TRAIN_SHARDS='${OUTPUT_FOLDER}/*.tar' before bash train.sh"
