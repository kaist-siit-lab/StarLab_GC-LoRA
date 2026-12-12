# 구현 출처와 변경 사항

이 코드는 연구실 내부의 SD1.5 LoRA 학습 구현과 SD1.5 full fine-tuning 학습·평가 파이프라인을 기반으로 정리했습니다.

- LoRA 학습: PEFT LoRA 구성, beta+alpha SG 목적 함수, unconditional prediction 기반 aux latent, patch replace 방식.
- 데이터·평가: LAION → WebDataset 단계, COCO/PickAPic 평가 트랙, COCO captions, PickAPic prompts, 수정된 CleanFID 구현.

## 유지한 모델 의미

- GFT beta와 SG alpha의 reciprocal guidance embedding을 concat합니다.
- unconditional prediction으로 예측 x0를 얻고 clean latent의 선택된 patch를 교체합니다.
- aux branch는 원본과 같은 noise와 timestep을 사용합니다.
- cond/aux/uncond 예측을 beta·alpha로 결합해 noise MSE를 최소화합니다.
- aux/uncond 예측은 stop-gradient이고 cond branch만 역전파합니다.
- LoRA와 학습 가능한 cond_proj를 함께 저장합니다.

## 배포를 위해 정리한 부분

- 기본 초기 모델은 stock SD1.5입니다. GFT UNet 초기화도 옵션으로 지원합니다.
- LoRA rank/scale은 128/128, alpha 하한은 0.25, patch replace 확률은 0.2로 통일했습니다.
- beta 하한을 0.0001로 두어 reciprocal의 무한대를 방지했습니다.
- attention q/k/v/out, FFN input/output linear에 LoRA를 적용합니다.
  원본의 `ff.net.2.proj` 대신 실제 Diffusers output linear 이름인 `ff.net.2`를 사용합니다.
- WebDataset epoch 길이 추정 대신 resampled stream과 성공한 optimizer update 수로 종료합니다.
- gradient accumulation마다 새로운 microbatch를 읽습니다. 같은 batch를 반복하는 원본 구조를 정리했습니다.
- 75k checkpoint를 실제 저장하며 70k 폴더를 75k로 복사하지 않습니다.
- EMA는 학습 가능한 파라미터만 대상으로 constant decay 0.9999를 적용합니다.
  원본 Diffusers EMAModel의 초기 decay 스케줄과 완전히 같은 구현은 아닙니다.
- Accelerate로 DDP/AMP/checkpoint 상태 관리를 통합했습니다. 기본적으로 W&B를 끕니다.
- LoRA 재구성과 sampling은 training과 동일한 UNet/embedding 함수를 공유합니다.
- 평가에서 30k 이미지를 한꺼번에 큰 numpy array로 만들지 않고 파일 단위로 처리합니다.
- 실패한 평가를 넘어가지 않도록 shell script에 `set -euo pipefail`을 사용합니다.
- GPU 수, 데이터/출력 경로를 환경변수·CLI로 지정합니다. 개인 서버 경로/계정을 기본값에 넣지 않았습니다.
- 데이터 준비는 parquet에 배치별로 기록하도록 바꿨습니다.
- CleanFID 내부 import를 `coco_eval.cleanfid`로 통일했습니다. 별도 PYTHONPATH 설정이 필요하지 않습니다.

## 의존성과 참고 출처

설치 절차는 기존 full fine-tuning 파이프라인을 기반으로 하되 LoRA와 평가 패키지의 호환성을 맞췄습니다.
아래는 설치/API 확인에 사용한 원본 배포처입니다.

- [PyTorch CUDA wheel 설치표](https://docs.pytorch.org/get-started/previous-versions/)
- [Diffusers 0.32.2](https://pypi.org/project/diffusers/0.32.2/)
- [Transformers 4.45.2](https://pypi.org/project/transformers/4.45.2/)
- [PEFT 0.14.0](https://pypi.org/project/peft/0.14.0/)
- [WebDataset 0.2.111](https://pypi.org/project/webdataset/0.2.111/)
- [ImageReward 1.5](https://pypi.org/project/image-reward/1.5/)
- [OpenCLIP 2.16.2](https://pypi.org/project/open-clip-torch/2.16.2/)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [CleanFID](https://github.com/GaParmar/clean-fid): 수정된 변형을 사용하며 upstream MIT license를 `licenses/clean-fid-LICENSE.txt`에 보존합니다.
- [pytorch-fid](https://github.com/mseitzer/pytorch-fid): 포함된 CleanFID의 `inception_pytorch.py` 출처입니다.
- [DMD2 COCO captions/data](https://huggingface.co/tianweiy/DMD2/tree/main/data/coco)
- [Improved aesthetic predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor)

전체 프로젝트에 새 라이선스를 부여한 것은 아닙니다. 포함된 외부 코드/모델/데이터는 원본 이용 조건을 따릅니다.
