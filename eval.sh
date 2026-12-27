#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: [VAR=value ...] bash eval.sh"
  echo "Env vars: CHECKPOINT ADAPTER_TYPE EVAL_DIR TRACK(all|coco|pickapic) CFG ALPHAS SAMPLE_BATCH METRIC_BATCH COCO_REF REQUIRED_STEP"
  exit 0
fi
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT="${CHECKPOINT:-workdir/sd15-sg-lora-r128-beta-alpha-p0.2-75k/checkpoint-75000}"
ADAPTER_TYPE="${ADAPTER_TYPE:-ema_lora}"
EVAL_DIR="${EVAL_DIR:-results/sd15-sg-lora-75k-${ADAPTER_TYPE}}"
TRACK="${TRACK:-all}"  # all | coco | pickapic
CFG="${CFG:-7.5}"
ALPHAS="${ALPHAS:-0.8 0.5 0.25}"
SAMPLE_BATCH="${SAMPLE_BATCH:-8}"
METRIC_BATCH="${METRIC_BATCH:-16}"
COCO_REF="${COCO_REF:-coco/val2014}"
REQUIRED_STEP="${REQUIRED_STEP:-75000}"
case "${TRACK}" in all|coco|pickapic) ;; *) echo "Invalid TRACK: ${TRACK}" >&2; exit 1 ;; esac
"${PYTHON_BIN}" - "${CHECKPOINT}" "${ADAPTER_TYPE}" "${REQUIRED_STEP}" <<'PY'
import json, sys
from pathlib import Path
checkpoint = Path(sys.argv[1])
state = json.loads((checkpoint / 'training_state.json').read_text())
if state['global_step'] != int(sys.argv[3]):
    raise SystemExit(f'eval.sh requires global_step == {sys.argv[3]}')
adapter = checkpoint / sys.argv[2]
for name in ['adapter_model.safetensors', 'adapter_config.json', 'sg_config.json']:
    if not (adapter / name).is_file(): raise SystemExit(f'Missing {adapter / name}')
PY
if [[ "${TRACK}" == all || "${TRACK}" == coco ]]; then
  [[ -d "${COCO_REF}" ]] || { echo "Prepare COCO first: bash scripts/prepare_eval.sh" >&2; exit 1; }
  [[ -f assets/sac+logos+ava1-l14-linearMSE.pth ]] || { echo "Missing aesthetic weights; run scripts/prepare_eval.sh" >&2; exit 1; }
fi
read -r -a ALPHA_VALUES <<< "${ALPHAS}"
for ALPHA in "${ALPHA_VALUES[@]}"; do
  TAG="cfg${CFG}-alpha${ALPHA}"
  if [[ "${TRACK}" == all || "${TRACK}" == coco ]]; then
    COCO_OUT="${EVAL_DIR}/${TAG}/coco"
    "${PYTHON_BIN}" sample_sg_lora.py --adapter_path "${CHECKPOINT}/${ADAPTER_TYPE}" \
      --anno_path coco/captions_coco14_test.pkl --output_dir "${COCO_OUT}" \
      --guidance_scale "${CFG}" --alpha "${ALPHA}" --num_samples 30000 \
      --batch_size "${SAMPLE_BATCH}" --resume_samples
    "${PYTHON_BIN}" eval_metrics.py --image_dir "${COCO_OUT}/samples" \
      --anno_path coco/captions_coco14_test.pkl --num_samples 30000 \
      --ref_dir "${COCO_REF}" --metrics fid clip aesthetic --batch_size "${METRIC_BATCH}" \
      --output "${COCO_OUT}/metrics.json"
  fi
  if [[ "${TRACK}" == all || "${TRACK}" == pickapic ]]; then
    PICK_OUT="${EVAL_DIR}/${TAG}/pickapic"
    "${PYTHON_BIN}" sample_sg_lora.py --adapter_path "${CHECKPOINT}/${ADAPTER_TYPE}" \
      --anno_path pickapic_test_unique_prompts.txt --output_dir "${PICK_OUT}" \
      --guidance_scale "${CFG}" --alpha "${ALPHA}" --num_samples 499 \
      --batch_size "${SAMPLE_BATCH}" --resume_samples
    "${PYTHON_BIN}" eval_metrics.py --image_dir "${PICK_OUT}/samples" \
      --anno_path pickapic_test_unique_prompts.txt --num_samples 499 \
      --metrics pick reward hps --batch_size "${METRIC_BATCH}" \
      --output "${PICK_OUT}/metrics.json"
  fi
done
"${PYTHON_BIN}" scripts/summarize_results.py "${EVAL_DIR}"
