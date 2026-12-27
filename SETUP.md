# SETUP — SD1.5 beta + alpha LoRA, 75,000 updates

`환경 → 데이터 → 학습 → 평가` 순서로 구성한 LoRA 학습 코드입니다.
모든 명령은 레포 최상위 폴더(`StarLab_GC-LoRA/`)에서 실행합니다.

## 0. 환경

Linux, NVIDIA GPU와 드라이버, **Python 3.10**, `git`, `curl`, `unzip`, Python venv가 필요합니다.
Ubuntu에서 필요한 OS 도구가 없다면 `python3.10-venv git curl unzip`을 먼저 설치하세요.

```bash
# 선택: conda로 Python 3.10을 준비하는 경우
conda create -n sd15-python310 python=3.10 -y
conda activate sd15-python310

# 새로운 .venv에 설치합니다. 기존 사용자 site-packages와 섞지 않습니다.
PYTHON_BIN=python3.10 bash scripts/setup_env.sh
source .venv/bin/activate
export PYTHONNOUSERSITE=1
```

설치 스크립트는 PyTorch 2.6.0 / torchvision 0.21.0의 CUDA 12.4 wheel을 먼저 설치한 뒤,
`requirements.txt`, `requirements-data.txt`, `requirements-eval.txt`를 함께 설치합니다.
CUDA wheel 변경은 `CUDA_WHEEL=cu118` 또는 `cu126`으로 지정할 수 있습니다.
드라이버와 wheel 조합은 [PyTorch 공식 설치 안내](https://docs.pytorch.org/get-started/previous-versions/)를 따르세요.
시스템 CUDA toolkit 설치와 PyTorch wheel의 CUDA 버전은 구분해야 합니다.

핵심 버전은 diffusers 0.32.2, transformers 4.45.2, PEFT 0.14.0,
Accelerate 1.10.1, WebDataset 0.2.111입니다.
transformers 5.x 조합은 사용하지 않습니다.
ImageReward 1.5의 `timm==0.6.13` 요구를 만족하도록 OpenCLIP 2.16.2를 사용합니다.
TensorFlow와 PyTorch Lightning은 이 코드의 7개 평가 지표에 필요하지 않습니다.
Linux/Python 3.10 대상으로 전체 의존성을 해결한 `requirements-lock.txt`도 포함합니다.
설치 스크립트는 이를 constraints로 적용합니다. 의존성 resolver 검사를 통과했습니다.
`setup_env.sh` 마지막 단계는 `pip check`와 import/CUDA 확인입니다. 모델을 내려받거나 학습하지 않습니다.
학습은 기본적으로 W&B를 사용하지 않습니다. 필요할 때만 `--report_to wandb`를 전달하고
본인의 `WANDB_PROJECT`, `WANDB_ENTITY`, 인증을 설정하세요.
W&B 패키지는 기본 설치에 포함하지 않습니다. 사용할 때만 `pip install -r requirements-optional.txt`로 설치하세요.

### 기본 모델 준비

```bash
python scripts/download_base.py
```

기본 SD1.5의 tokenizer, scheduler, text encoder, VAE, UNet을 Hugging Face 캐시에 받습니다.
학습 스크립트는 offline mode를 강제로 켜지 않습니다. 다운로드가 끝난 뒤에만 필요에 따라
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`을 설정하세요.
재현성을 높이려면 출력된 snapshot commit을 `configs/train_lora.json`의 `revision`에 기록하세요.
접근에 인증이 필요한 환경에서는 본인의 `HF_TOKEN`을 환경변수로 전달합니다.

## Stage 1. LAION Aesthetics 5+ 데이터

`laion/laion2B-en-aesthetic`를 streaming으로 읽고 aesthetic score >= 5.0을 필터링합니다.
해당 데이터셋에 접근 가능한 Hugging Face 계정/토큰이 필요합니다.

```bash
export HF_TOKEN='본인의_토큰'
python data_processing/prepare_metadata.py \
  --target_count 30000000 --min_score 5.0 \
  --output data/30m_subset_score_5plus.parquet
bash data_processing/download_images.sh \
  data/30m_subset_score_5plus.parquet data/laion_30m_wds
```

필터링 결과는 parquet에 배치 단위로 기록하므로 3천만 행을 메모리에 모으지 않습니다.
`url`, `caption`, `aesthetic_score` 컬럼을 기록합니다. `.partial.parquet`는 완료된 결과가 아닙니다.
중단된 메타데이터 준비는 새 출력 경로로 다시 실행하세요. 이 단계는 stream 위치 재개를 구현하지 않습니다.

다운로드는 img2dataset을 이용합니다. 각 샘플은 이미지(`.jpg/.png/.jpeg`)와
`caption`을 가진 `.json`을 포함해야 합니다. 오래된 URL의 실패 때문에 메타데이터 행 수와
실제 다운로드 이미지 수는 다릅니다. 학습 길이는 이미지 개수 추정치에 의존하지 않습니다.

```bash
export TRAIN_SHARDS='/absolute/path/laion_30m_wds/*.tar'

# 두 데이터셋을 함께 쓰는 예
export TRAIN_SHARDS='/absolute/path/laion_18m_wds/{00000..01799}.tar::/absolute/path/laion_12m_extension/{00000..01152}.tar'
```

패턴 전체에 따옴표를 사용하세요. 로컬 경로는 glob/brace를 확장하고 누락된 shard를 확인합니다.
이미 WebDataset이 준비되어 있으면 다운로드 단계를 건너뛰고 `TRAIN_SHARDS`만 설정하면 됩니다.
샤드 수와 관계없이 각 GPU/worker가 모든 shard에서 독립적으로 복원추출합니다.
중복 샘플이 발생할 수 있으며 이것이 이 코드의 의도된 streaming 학습 방식입니다.

## Stage 2. LoRA 학습

```bash
# 기본: GPU 1개, microbatch 4, accumulation 8 → effective batch 32
bash train.sh

# GPU 8개: effective batch 4 × 8 × 8 = 256
NPROC_PER_NODE=8 bash train.sh

# 24GB GPU 등 메모리가 부족할 때: microbatch 1, accumulation 32 → effective batch 32 유지
BATCH_SIZE=1 GRAD_ACCUM=32 bash train.sh

# bf16 학습 (Ampere 이상 GPU, 예: A100, RTX 30/40 시리즈)
CONFIG=configs/train_lora_bf16.json bash train.sh
```

메모리 요구량은 GPU/소프트웨어에 따라 달라집니다. 위 배치는 실제 GPU 실행으로 검증한 수치가 아닙니다.
이 코드는 단일 노드의 단일 GPU 또는 DDP를 대상으로 합니다. DeepSpeed/FSDP 실행 구성은 포함하지 않습니다.

| 설정 | 기본값 | 의미 |
|---|---|---|
| `max_train_steps` | **75000** | gradient accumulation 이후 성공한 optimizer update 수 |
| `checkpointing_steps` | 5000 | 5k마다 저장, 마지막 75k도 저장 |
| `lora_rank` / `lora_alpha` | 128 / 128 | LoRA 용량/스케일. SG의 alpha와 다른 설정 |
| `learning_rate` | 1e-5 | constant scheduler, warmup 1000 updates |
| `embedding_dim` | 512 | beta 512 + alpha 512 = cond_proj 입력 1024 |
| `min_beta` | 0.0001 | beta ~ Uniform[0.0001, 1), 1/beta의 0 나눗셈 방지 |
| `min_alpha` | 0.25 | alpha ~ Uniform[0.25, 1) |
| `replace_ratio` | **0.2** | aux latent patch의 교체 확률 |
| `patch_size` | 2 | latent 공간의 2×2 patch |
| `ema_decay` | 0.9999 | LoRA와 cond_proj에 대한 EMA |
| `mixed_precision` | fp16 | UNet 학습 파라미터는 FP32, AMP 사용 |

기본값은 `configs/train_lora.json` 한 곳에 모았습니다. CLI로 덮어쓸 수 있지만,
요청된 실행에서는 75k, alpha/beta 조건, replace_ratio=0.2를 유지하세요.
`--mixup_ratio`는 `--replace_ratio`의 호환 별칭입니다. 이름과 무관하게 실제 동작은 replace입니다.

### beta, alpha, aux input의 정확한 의미

```text
c = concat(emb(1/beta - 1), emb(1/alpha - 1))
e_uncond = UNet(x_t, t, empty_prompt, timestep_cond=None)       # stop-gradient
x0_pred = (x_t - sqrt(1-a_bar_t) * e_uncond) / sqrt(a_bar_t)
mask = Bernoulli(0.2), image별 2×2 latent patch 단위
x_aux = where(mask, clamp(x0_pred), x_clean)
x_aux_t = add_noise(x_aux, SAME noise, SAME timestep)
e_aux = UNet(x_aux_t, t, prompt, concat(emb(1/beta-1), emb(0))) # stop-gradient
e_cond = UNet(x_t, t, prompt, c)                              # gradient
e_mix = beta * (alpha * e_cond + (1-alpha) * e_aux) + (1-beta) * e_uncond
loss = MSE(e_mix, noise)
```

`a_bar_t`는 diffusion scheduler의 누적 alpha이고, SG의 alpha와 다른 값입니다.
`clamp(x0_pred)` 범위는 원본과 같은 ±1/VAE scaling factor입니다.
`where`는 선택한 위치를 예측 x0로 **완전히 교체**합니다. latent를 0.8/0.2로 가중 평균하지 않습니다.
0.2는 **기대 교체 비율**이며 모든 이미지에서 정확히 20%를 강제하지 않습니다.
같은 spatial mask가 모든 latent channel에 적용됩니다.

UNet 원본 가중치, VAE, text encoder는 고정합니다. LoRA는 attention의 q/k/v/out 및 FFN의
linear projection에 적용합니다. 새 `time_embedding.cond_proj`는 `modules_to_save`로 학습·저장합니다.
기본 SD1.5 초기화에서는 이 projection을 0으로 초기화합니다.

### 저장과 재개

```text
workdir/sd15-sg-lora-r128-beta-alpha-p0.2-75k/checkpoint-75000/
  unet_lora/     adapter_model.safetensors, adapter_config.json, config.json, sg_config.json
  ema_lora/      같은 형식의 EMA 어댑터
  training_config.json
  training_state.json    # 실제 global_step=75000
  ...                   # optimizer, scheduler, scaler, EMA, rank별 RNG 상태
```

저장은 `.incomplete` 폴더에서 끝난 뒤 최종 이름으로 바뀝니다. 완료된 체크포인트를 덮어쓰지 않습니다.
70k 체크포인트의 이름을 75k로 바꾸는 동작은 없습니다.

```bash
bash train.sh --resume_from_checkpoint \
  workdir/sd15-sg-lora-r128-beta-alpha-p0.2-75k/checkpoint-50000
```

원래 설정과 GPU 수로 재개하세요. model/optimizer/scheduler/scaler/EMA/RNG/step을 복구합니다.
WebDataset의 worker별 stream 위치는 복구하지 않으므로 **중단 전과 완전히 같은 데이터 순서의 재개는 아닙니다.**
재개해도 종료 목표는 총 75,000 updates입니다.

### 선택: 기존 GFT UNet에서 시작

기본은 stock SD1.5 초기화입니다. GFT 초기화를 원할 때만 다음을 바꿉니다.

```bash
bash train.sh --unet_source /absolute/path/SD1.5-GF-finetune \
  --output_dir workdir/gft-init-sg-lora-75k
```

`unet_source`는 `config.json`과 Diffusers 표준 이름의 UNet 가중치가 바로 들어 있는 폴더입니다.
전체 pipeline 폴더라면 `--unet_subfolder unet`도 지정하세요.
기존 cond_proj가 512차원이면 beta 부분을 복사하고 alpha 부분 512차원은 0으로 확장합니다.
추론에서도 동일한 원본 GFT 가중치가 필요합니다. `sg_config.json`에 초기 모델 경로가 함께 저장됩니다.
이미 학습한 LoRA에 다른 base UNet을 적용하면 같은 모델이 아닙니다.

## Stage 3. 평가

```bash
bash scripts/prepare_eval.sh
bash eval.sh

# COCO 생성 없이 선호도 지표만 평가
TRACK=pickapic bash eval.sh
```

자세한 지표·샘플 개수·alpha 설정은 [README_eval.md](README_eval.md)를 참조하세요.
