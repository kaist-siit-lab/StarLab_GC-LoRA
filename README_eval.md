# Evaluation — beta + alpha SG LoRA

[English](README_eval_en.md)

두 평가 트랙(COCO-30k, PickAPic)을 사용합니다. 기본 checkpoint는 **실제 75,000 updates**를 끝낸
`checkpoint-75000/ema_lora`입니다. `eval.sh`는 `training_state.json`의 step도 확인합니다.

```bash
bash scripts/prepare_eval.sh
bash eval.sh
```

| 트랙 | 데이터 | 평가 지표 |
|---|---|---|
| COCO | 포함된 COCO caption 중 첫 30,000개 | FID, CLIP cosine score, Aesthetic |
| PickAPic | 포함된 prompt 전체 **499개** | PickScore, HPSv2 v2.1, ImageReward |
| GFT 비교 (선택) | PickAPic 생성 이미지와 GFT 이미지 499쌍 (미포함) | HPSv2 win rate |

원본 문서의 “PickAPic-500”은 실제로 499 prompts / 499 reference PNGs입니다.
이 코드는 499장만 생성하며 모든 이미지 쌍의 존재를 확인합니다.

## 설정

- cfg=7.5 → **beta=1/7.5**.
- alpha ∈ {0.8, 0.5, 0.25}. `--alpha`에는 alpha 자체를 전달합니다.
- DPM-Solver++ multistep, solver order 2, 50 denoising steps, seed=10.
- 각 sample index에 `seed + index`로 noise를 생성합니다.
- 기본 생성 dtype은 float32입니다. 수치 안정성을 우선한 설정입니다.
- VAE/text encoder/tokenizer는 저장된 학습 설정의 SD1.5에서 로딩합니다.
- LoRA와 cond_proj를 함께 로딩하고 merge한 뒤 custom denoise loop를 실행합니다.

학습·추론 모두 `sg_utils.dual_condition`을 사용합니다.
`concat(emb(cfg-1), emb(1/alpha-1))`를 매 denoising step의 `timestep_cond`에 전달합니다.
일반 pipeline의 단일 guidance embedding으로 대체하지 않습니다. UNet forward는 step당 한 번입니다.
추론에서는 aux patch를 별도로 만들지 않습니다. alpha가 학습 중 내재화한 SG 효과를 조절합니다.

```bash
# 체크포인트/어댑터 선택
CHECKPOINT=workdir/your-run/checkpoint-75000 ADAPTER_TYPE=unet_lora bash eval.sh
REQUIRED_STEP=50000 CHECKPOINT=workdir/your-run/checkpoint-50000 bash eval.sh

# 실행량 조절
TRACK=pickapic ALPHAS='0.5' SAMPLE_BATCH=4 METRIC_BATCH=8 bash eval.sh

# 특정 어댑터에서 직접 샘플 생성 (중간 checkpoint도 가능)
python sample_sg_lora.py \
  --adapter_path workdir/your-run/checkpoint-50000/ema_lora \
  --anno_path pickapic_test_unique_prompts.txt --num_samples 499 \
  --guidance_scale 7.5 --alpha 0.5 --output_dir results/custom

# 프롬프트 하나만 생성
python sample_sg_lora.py --adapter_path workdir/your-run/checkpoint-75000/ema_lora \
  --prompt "a photo of a cat" --alpha 0.5 --output_dir results/one
```

## 필요한 평가 데이터/모델

`scripts/prepare_eval.sh`는 COCO val2014와 aesthetic predictor 가중치를 받습니다.
CLIP/OpenCLIP, PickScore, HPSv2, ImageReward, Inception 가중치는 첫 지표 계산 때 다운로드됩니다.
따라서 첫 평가 때 인터넷 연결이 필요하며, offline 환경에서는 미리 캐시를 준비해야 합니다.

GFT reference PNG 499장(`eval_refs/sd-diffusion-gft-7.5/samples/`)은 용량 문제로 포함하지 않았고,
`eval.sh`의 기본 지표에서도 `winrate`를 제외했습니다. 다른 지표는 이 이미지 없이 사용할 수 있습니다.
GFT 대비 win rate가 필요하면 GFT 모델로 `pickapic_test_unique_prompts.txt`의 499개 prompt를
CFG 7.5로 생성해 `000000.png` 형식과 `prompts.json`으로 해당 폴더에 넣고 `--metrics`에 `winrate`를 추가하세요.
인덱스 0의 prompt는 PickAPic 파일의 첫 비어 있지 않은 줄과 대응합니다.
외부 모델/데이터의 이용 조건은 각 원본 배포처를 따릅니다.

## 지표 정의와 출력

- FID: 수정된 CleanFID를 사용합니다. 실제/생성 이미지를 center crop 후
  Lanczos로 256×256 resize한 뒤 `clean` Inception 특징을 비교합니다.
- CLIP: 기존 설정의 OpenCLIP `ViT-g-14`, `laion2b_s12b_b42k`, 256 crop/resize,
  `A photo depicts ` prefix를 유지합니다. 값은 100을 곱하지 않은 평균 cosine similarity입니다.
- Aesthetic: OpenAI CLIP ViT-L/14 특징을 정규화한 뒤 원본과 같은 MLP predictor를 적용합니다.
- PickScore: `yuvalkirstain/PickScore_v1`의 normalized similarity × exp(logit_scale)의 평균과 중앙값입니다.
- HPSv2: v2.1 score의 평균입니다.
- ImageReward: `ImageReward-v1.0` score의 평균입니다.
- HPS win rate: `(ours_wins + 0.5 * ties) / 499 * 100`입니다. 누락된 pair를 조용히 제외하지 않습니다.

기존 코드의 TensorFlow 기반 precision/recall과 patch-FID는 이 7개 지표에 포함하지 않습니다.
라이브러리 버전과 생성 seed 정책이 정리되어 있으므로 과거 실행과 비트 단위 동일 결과를 주장하지 않습니다.

결과는 `results/.../cfg7.5-alpha0.5/{coco,pickapic}/metrics.json`에 저장합니다.
전체 실행 후 `summary.csv`와 같은 내용의 Markdown 표 `summary.md`를 작성합니다. 빠진 지표는 0으로 채우지 않습니다.
이미지는 `samples/000000.png` 형식이며, 생성 조건과 prompt 목록은 `generation.json`에 저장합니다.
`--resume_samples`는 모델 가중치 해시와 생성 설정이 같을 때만 누락된 이미지를 이어서 생성합니다.

기본 전체 평가는 alpha 3개 × (COCO 30,000 + PickAPic 499) = **91,497장 생성**입니다.
실행 시간과 디스크 사용량을 고려해 `TRACK`과 `ALPHAS`를 선택하세요.
