# 코드 검증 범위

이 문서는 코드의 정적 검사와 단위 테스트 범위를 기록합니다.
학습·이미지 생성·평가 결과는 포함하지 않습니다.

## 수행한 검사

- 배포 Python 파일의 compile 검사와 셸 파일의 `bash -n` 검사.
- 학습/샘플러/평가/메타데이터 CLI의 `--help` 검사. 모델·데이터 다운로드 없이 실행됩니다.
- 기본 설정: optimizer updates=75000, LoRA rank=128,
  beta/alpha embedding 각 512차원, min_alpha=0.25, patch_size=2, replace_ratio=0.2.
- PickAPic prompt 499개와 baseline PNG 499장, baseline `prompts.json`의 인덱스별 일치 확인.
- 다음 작은 CPU 단위 테스트 **5개 통과**:
  1. replace 확률 0과 1의 동작 및 mask shape.
  2. 확률 0.2의 관측 비율, 2×2 patch 단위 일관성, 값이 섞이지 않는 교체 동작.
  3. beta/alpha embedding의 독립성과 1024차원 concat.
  4. 알려진 noise로부터 x0 복원 수식.
  5. trainable-only EMA 저장/복원과 live weight 보존.
- PyPI 메타데이터로 직접 고정한 32개 패키지 버전의 의존성 조건을 비교했습니다.
- `uv pip compile`로 Linux/Python 3.10의 전체 의존성 해결 성공, 결과를 `requirements-lock.txt`로 저장했습니다.
- COCO 이미지 및 aesthetic predictor 다운로드 URL의 HTTP HEAD 응답을 확인했습니다.

CPU 수식 테스트는 Python 3.10 / PyTorch 2.4.0 환경을 사용했습니다.
배포용 Python/PyTorch 환경 자체를 설치한 검증은 아닙니다.

## 실행 전 사용자 환경에서 확인할 항목

- `scripts/setup_env.sh`의 실제 설치, `pip check`, import/CUDA 확인.
- 해당 장비에서 batch/precision에 맞는 GPU 메모리.
- LAION 접근 권한, 다운로드된 이미지/JSON의 실제 데이터 품질.
- 실제 SD1.5 LoRA의 forward/backward, 분산 실행, adapter 저장/재로딩과 checkpoint 재개.
- 장기 학습의 수치 안정성, 학습 품질, 75k 실행 완료와 평가 점수.

## 검사 다시 실행

```bash
python scripts/validate_bundle.py --verify_manifest
python -m unittest discover -s tests -v
```

`MANIFEST.sha256`은 패키지 내용의 SHA-256 목록입니다.
ZIP 생성기는 압축 후 CRC 무결성을 확인하고 ZIP 옆에 `.zip.sha256`을 작성합니다.
파일을 수정하면 manifest 검사는 의도적으로 실패하므로 새 배포 시 `scripts/build_zip.py`를 다시 실행하세요.
