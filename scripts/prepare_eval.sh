#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p coco assets
curl --fail --location --retry 3 --continue-at - \
  'https://huggingface.co/tianweiy/DMD2/resolve/main/data/coco/val2014.zip' \
  --output coco/val2014.zip
unzip -n coco/val2014.zip -d coco
curl --fail --location --retry 3 \
  'https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/main/sac+logos+ava1-l14-linearMSE.pth' \
  --output assets/sac+logos+ava1-l14-linearMSE.pth
echo 'COCO captions and PickAPic prompts/baseline images are already bundled.'
echo 'PickScore, CLIP, HPSv2 and ImageReward weights download on first evaluation.'
