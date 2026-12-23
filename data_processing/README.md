# LAION Aesthetics 5+ → WebDataset

전체 환경과 명령은 상위 [SETUP.md](../SETUP.md)의 Stage 1을 따릅니다.

1. `prepare_metadata.py`: LAION을 streaming으로 읽어 score >= 5와 유효한 URL/caption을
   필터링하고 parquet를 점진적으로 기록합니다. 토큰은 `HF_TOKEN` 환경변수만 사용합니다.
2. `download_images.sh`: img2dataset으로 실제 이미지를 받아 WebDataset tar를 만듭니다.
3. 상위 `train.sh`: `TRAIN_SHARDS`의 tar들을 읽습니다. JSONL 더미 인자는 필요하지 않습니다.

명령은 패키지 루트에서 실행합니다.

```bash
python data_processing/prepare_metadata.py --target_count 30000000
bash data_processing/download_images.sh
export TRAIN_SHARDS='/absolute/path/data/laion_30m_wds/*.tar'
bash train.sh
```

이미지 다운로드 병렬도는 환경변수로 조절합니다. 기본값은 `PROCESSES=16`, `THREADS=64`입니다.

```bash
PROCESSES=8 THREADS=32 bash data_processing/download_images.sh
```

샘플은 `<key>.jpg`(또는 png/jpeg)와 `<key>.json`으로 구성합니다.
JSON에는 비어 있지 않은 `caption` 문자열이 필요합니다. image와 JSON의 key가 같아야 합니다.
이미지 모드는 학습 시 RGB로 변환합니다.
학습은 재표본화하는 무한 stream이며 실제 optimizer update 수로 종료합니다.
원본의 `est_num_samples` 상수나 `with_epoch` 길이를 수정할 필요가 없습니다.
