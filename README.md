# GC-LoRA: SD1.5 beta + alpha Guidance LoRA

[English](README_en.md)

SD1.5 UNet에 **LoRA(rank 128)**와 **학습 가능한 dual-guidance projection**을 붙여
GFT(beta)와 self-guidance(alpha)를 함께 학습하는 코드입니다.

- 기본 초기 모델: `sd-legacy/stable-diffusion-v1-5`. VAE/text encoder와 UNet 원본 파라미터는 고정합니다.
- 조건: `concat(emb(1/beta - 1), emb(1/alpha - 1))`, 총 1024차원.
- 학습: beta를 `[0.0001, 1)`, alpha를 `[0.25, 1)`에서 각각 샘플링합니다.
- aux input: **2×2 latent patch를 확률 0.2로 replace**합니다. 선택된 위치를 예측 x0로 완전히 교체합니다.
- 종료: **성공한 optimizer update 75,000회**, 마지막 `checkpoint-75000`을 실제 저장합니다.
- 평가: cfg=7.5, alpha=0.8/0.5/0.25, COCO-30k + PickAPic-499, 총 7개 지표.

## 시작 순서

```bash
cd StarLab_GC-LoRA
bash scripts/setup_env.sh
source .venv/bin/activate
python scripts/download_base.py

# 데이터가 없다면 먼저 SETUP.md의 데이터 준비 절차를 수행합니다.
export TRAIN_SHARDS='/absolute/path/laion_wds/*.tar'
bash train.sh

bash scripts/prepare_eval.sh
bash eval.sh
```

설치·데이터·학습·재개는 [SETUP.md](SETUP.md), 평가는 [README_eval.md](README_eval.md)를 읽으세요.
코드 검사 범위는 [docs/VALIDATION.md](docs/VALIDATION.md)에 기록되어 있습니다.
학습 목적 함수의 수식 설명은 [docs/METHOD.md](docs/METHOD.md)에 있습니다.

## alpha별 샘플 생성

같은 프롬프트를 alpha 0.8/0.5/0.25로 생성합니다. `ALPHAS`와 `N`(alpha당 프롬프트 수)으로 바꿀 수 있습니다.

```bash
bash scripts/sample_alphas.sh workdir/your-run/checkpoint-75000/ema_lora pickapic_test_unique_prompts.txt results/alphas
```


## 구성

| 경로 | 역할 |
|---|---|
| `requirements*.txt`, `scripts/setup_env.sh` | Python/CUDA/Python 패키지 설치 |
| `data_processing/` | LAION 필터링 → parquet → WebDataset tar |
| `configs/train_lora.json`, `train.sh` | 75k 학습 기본값과 torchrun 실행 |
| `train_wds.py` | beta+alpha LoRA 학습, EMA, 체크포인트/재개 |
| `sg_utils.py` | 공통 조건 임베딩, patch replace, UNet 구성 |
| `sample_sg_lora.py` | 저장된 LoRA로 dual-guidance 이미지 생성 |
| `eval.sh`, `eval_metrics.py` | 두 평가 트랙과 지표 저장 |
| `coco_eval/cleanfid/` | 수정된 CleanFID 기반 FID 코드 |
| `eval_refs/` | (미포함) GFT 비교 이미지 499장 — 용량 문제로 제외, README_eval.md 참조 |
| `tests/`, `scripts/validate_bundle.py` | 작은 CPU 로직 테스트와 정적 패키지 검사 |
| `docs/PROVENANCE.md` | 코드 출처와 원본 대비 변경 사항 |

학습 데이터, SD1.5/GFT 모델 가중치, 학습 완료 LoRA, COCO 실제 이미지,
평가 모델 가중치는 레포에 포함하지 않습니다. 설치/다운로드 스크립트와 평가 프롬프트는 포함합니다.

## 사사

본 연구는 2024년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구임

(RS-2024-00439020, 지속가능한 실시간 멀티모달 인터렉티브 생성 AI 개발, SW컴퓨팅산업원천기술개발사업 (SW스타랩))
