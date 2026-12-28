# Bottle Cap Anomaly Detection | 음료수 병뚜껑 결함 탐지

음료수 병뚜껑의 **완전 열림**과 **일부 열림**을 이상으로 탐지하는 연구용 명령줄 프로그램입니다. 출력은 정상(good), 이상(anomaly), 판정 불가(unavailable)입니다.

별도의 모델 재학습 없이 사전학습된 OWLv2의 두 번째 뚜껑 후보 점수를 활용합니다.

| 모드 | 정상 참조 | 이상 점수 | 이상 판정 기준 |
|---|---|---|---|
| E3 기본 | 불필요 | 두 번째 후보 신뢰도 s₂ | s₂ ≥ 0.125 |
| E4 보정 | 같은 제품의 정상 사진 1~4장 | s₂ − 정상 참조 평균 μ | s₂ − μ ≥ 0.035 |

최종 평가에서 E3는 결함을 더 많이 찾았고 E4는 정상 오탐이 더 적었습니다. 두 방법 모두 두 결함 유형의 재현율 90% 이상 및 정상 오탐률 10% 이하라는 목표를 동시에 충족하지 못했습니다. 정상 병에서 두 번째 후보의 점수가 높은 제품은 E4가 결함을 놓칠 수 있으므로 E3 결과도 함께 확인하세요. 두 모드의 판정 조건은 고정되어 있습니다.

> 2026-12-26 자체 촬영 삼다수 1종의 새 가상환경 설치·고정 모델 다운로드·GPU/CPU 등록 및 검사까지 완료했습니다. 에비앙은 기존 연구 환경에서 추가 검증했습니다.

## 1. 설치

기존 연구 서버에서 검증한 환경: Windows, Python 3.10.22, PyTorch 2.14.1+cu126, CUDA 12.6, Transformers 5.20.2, NVIDIA RTX 4080 SUPER. 아래 requirements에는 당시 확인한 주요 패키지 버전을 기록했습니다. 새 환경 검증에서는 pip 26.3.1을 사용했으며 다운로드 시간 초과를 해결하기 위해 사전 휠 다운로드 후 오프라인 설치, SciPy 1.15.3 고정(기존 연구 환경과 동일)을 사용했습니다. 일반 설치가 실패하면 [설치 문제 해결](docs/installation.md)을 참고하세요. 같은 Windows 서버의 새 venv에서 설치와 GPU·CPU CLI 실행을 확인했습니다. 다른 운영체제 및 CPU 전용 PyTorch 설치는 별도로 검증하지 않았습니다.

Windows Anaconda Prompt 또는 CMD에서 저장소 최상위 폴더로 이동하세요. Python 3.10 환경을 선택하고 다음 명령을 한 줄씩 실행합니다.

```cmd
python --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install --timeout 180 --retries 10 -r requirements.txt
set "REV=cfd3195ba4ea9592eec887ded089f4c08eff231d"
```

- 가중치는 포함하지 않습니다. `--download`를 지정한 최초 실행에서 고정 revision을 다운로드합니다. 인터넷 연결과 충분한 디스크 공간이 필요합니다.
- 이미 다운로드된 경우 `--download` 없이 캐시를 이용합니다. 모델 파일을 임의로 교체하거나 revision을 변경하지 않습니다.
- GPU는 호환 NVIDIA 드라이버와 CUDA 지원 PyTorch가 필요합니다. 설치에 실패하면 오류 로그를 남기고 환경을 확인하세요.
- 경로는 압축을 푼 실제 위치에 맞추고 공백이 포함된 경로는 큰따옴표로 감싸세요.

## 2. 사진 준비

같은 제품의 뚜껑이 완전히 닫힌 사진을 서로 다르게 1~4장(권장 4장) 찍어 등록합니다. 등록에 사용하지 않은 별도의 검사 사진을 준비합니다. 병 한 개를 화면 중앙에 두고 뚜껑과 병목이 잘 보이도록 촬영하세요. 연구 데이터셋의 원본과 검출 그림은 제공하지 않습니다. 자체 촬영 예시만 examples/에 포함합니다.

```text
private_photos/
  normal/       # 등록용 정상 사진 1~4장
  inspection/   # 검사할 별도 사진
```

지원 확장자: JPG/JPEG, PNG, BMP, WEBP, TIF/TIFF. 검사 사진과 등록 사진을 겹치지 않게 준비하세요. 원본 사진을 입력하며, 직접 crop하거나 224×224로 줄일 필요가 없습니다.

## 3. GPU 등록 및 검사

```cmd
python -u -m src.program register --product DEMO001 --revision "%REV%" --device cuda --download --images "private_photos/normal" --runs "runs/gpu_register"
```

콘솔의 `RUN:`에 나온 실제 폴더에서 `product.json`을 확인합니다. 아래 첫 줄에서 실제 RUN 경로로 바꿉니다. 예시 사진을 사용하려면 normal과 inspection 경로를 각각 examples/DEMO001/normal, examples/DEMO001/inspection으로 변경합니다. 등록 결과가 거부되었거나 product.json이 없으면 E4를 실행할 수 없습니다.

```cmd
set "REG=실제_RUN_폴더의_전체경로\product.json"
python -u -m src.program inspect --product DEMO001 --revision "%REV%" --device cuda --mode E3 --images "private_photos/inspection" --runs "runs/gpu_E3"
python -u -m src.program inspect --product DEMO001 --revision "%REV%" --device cuda --mode E4 --registration "%REG%" --images "private_photos/inspection" --runs "runs/gpu_E4"
```

## 4. CPU 등록 및 검사

동일한 사진을 사용하고 CPU에서 정상 등록을 별도로 수행합니다. CPU에서는 GPU 결과와 수치가 동일하다고 가정하지 않습니다. 같은 모델 캐시 상태에서 등록과 검사를 수행하세요(캐시 파일 구성이 바뀌면 다시 등록). CPU 전용 설치가 아니라 동일 CUDA 지원 패키지에서 CPU로 실행한 검증입니다.

```cmd
python -u -m src.program register --product DEMO001 --revision "%REV%" --device cpu --download --images "private_photos/normal" --runs "runs/cpu_register"
set "REGCPU=실제_CPU_RUN_폴더의_전체경로\product.json"
python -u -m src.program inspect --product DEMO001 --revision "%REV%" --device cpu --mode E3 --images "private_photos/inspection" --runs "runs/cpu_E3"
python -u -m src.program inspect --product DEMO001 --revision "%REV%" --device cpu --mode E4 --registration "%REGCPU%" --images "private_photos/inspection" --runs "runs/cpu_E4"
```

### 정상 등록 없이 E3만 실행하기 (CPU 예시)

가상환경을 활성화하고 저장소 최상위 폴더에서 아래 명령을 실행합니다. 정상 참조 사진이나 등록 JSON은 필요하지 않습니다.

```cmd
set "REV=cfd3195ba4ea9592eec887ded089f4c08eff231d"
python -m src.program inspect --product DEMO001 --revision "%REV%" --device cpu --download --mode E3 --images "examples/DEMO001/inspection" --runs "runs/demo_E3"
```

2026-12-28 Windows CMD에서 위 명령의 정상 종료와 predictions.csv 3행, 검출 그림 3장 생성을 확인했습니다. 기존 삼다수 CPU E3 실행의 점수 및 판정 3건과 정확히 일치했으며 모델 설정 및 모델 캐시 파일의 SHA-256도 일치했습니다.

| 실제 상태 | 사진 | CPU E3 점수 | 실제 판정 |
|---|---|---:|---|
| 정상 | normal_01.webp | 0.128569 | anomaly (정상 오탐) |
| 일부 열림 | half_01.webp | 0.163809 | anomaly (정답) |
| 완전 열림 | open_01.webp | 0.131490 | anomaly (정답) |

세 검사 사진이 모두 이상(anomaly)으로 판정되는 것이 기존 실행 결과와 일치합니다. 정상 사진 1장은 오분류(정상 오탐)입니다. 판정 기준은 0.125이며, 여기서는 새로운 성능 지표를 계산하지 않습니다. 콘솔의 RUN 경로에서 결과를 확인할 수 있습니다.

## 5. 실행 결과

- 정상 등록: `registration.csv`(사진별 상태·점수·시간), `registration_result.json`(유효 참조 수), 성공 시 `product.json`(제품 ID·μ·모델 정보), 참조 검출 상자 이미지.
- 검사: `predictions.csv`(원본 파일명·후보 점수·보정 점수·임계값·판정·시간), `inspection_*.jpg`(상위 두 뚜껑 후보), 모델 설정·실행 환경.
- 후보가 2개 미만이거나 읽기 오류가 발생하면 프로그램은 판정 불가로 처리합니다. 참조로 부적합한 사진은 평균에서 제외합니다. 유효 참조가 0장이라면 등록을 거부합니다.
- 상자 유무 자체가 결함을 뜻하지 않습니다. 그림의 1, 2는 후보 순위이며 점수는 검출 신뢰도입니다.
- 직접 촬영 예시: [examples/README.md](examples/README.md). 두 제품의 원본과 검출 상자 그림, 실제 상태, 점수, 판정을 확인할 수 있습니다.

## 6. 성능과 한계

정해 둔 판정 임계값으로 최종 확인 30종(시험 149장)을 평가했습니다. E3는 한 번, E4는 정상 참조 선택을 바꾼 Seed 42~46의 5회 평균입니다.

| 평가 지표 | 개발 E3 | 개발 E4 | 최종 E3 | 최종 E4 |
|---|---:|---:|---:|---:|
| 완전 열림 재현율 | 91.07% | 91.43% | 91.30% | 80.00% |
| 일부 열림 재현율 | 90.57% | 90.19% | 90.00% | 75.00% |
| 전체 결함 재현율 | 90.83% | 90.83% | 90.70% | 77.67% |
| 정상 오탐률 | 25.20% | 11.36% | 24.53% | 13.58% |
| 정밀도 | 61.11% | 77.73% | 60.00% | 69.88% |
| AUROC | 0.9034 | 0.9318 | 0.8640 | 0.8746 |
| AP | 0.7722 | 0.8609 | 0.6253 | 0.7820 |

- 개발용 67종(정상 참조 후보 504장, 시험 359장); 최종 확인용 30종(정상 참조 후보 215장, 시험 149장). 최종 제품은 초기 실험에 포함된 이력이 있으므로 완전히 독립된 외부 데이터라고 해석하지 않습니다.
- 두 모드 모두 최종 세 목표를 동시에 달성하지 못했습니다. E4는 정상 오탐을 줄였지만 결함 누락이 늘었습니다. AUROC/AP 개선은 고정 임계값에서 재현율 개선을 보장하지 않습니다.
- 두 번째 후보가 실제 결함 위치를 뜻하지 않고 다른 부위나 중복 상자로 나타날 수 있습니다. 새 제품·각도·조명에서 성능 유지가 보장되지 않습니다. 현장 품질 검사 인증이나 안전 판정을 대신하지 않습니다.
- 원본 사진 재현 검증과 최종 평가는 완료했습니다. 별도 자체 사진의 GPU/CPU CLI와 신규 환경 설치: 삼다수 1종 새 환경 완료, 에비앙 기존 환경 완료. 삼다수 E3는 결함 2장 탐지 및 정상 1장 오탐, E4는 정상 1장 정답 및 결함 2장 누락. 에비앙은 E3/E4 각각 3장 정답. 소량 기능 검증이며 새로운 정확도 지표로 쓰지 않습니다. 기존 환경 삼다수 CPU E3 실행 중 비정상 종료 1회가 있었으며 새 환경에서는 완료했습니다.

### 자체 촬영 두 제품 비교

| 제품 | 실제 상태 | E3 판정 | E4 판정 |
|---|---|---|---|
| 삼다수 무라벨 | 정상 | 이상(오탐) | 정상 |
| 삼다수 무라벨 | 일부 열림 | 이상 | 정상(미탐) |
| 삼다수 무라벨 | 완전 열림 | 이상 | 정상(미탐) |
| 에비앙 330 mL | 정상 | 정상 | 정상 |
| 에비앙 330 mL | 일부 열림 | 이상 | 이상 |
| 에비앙 330 mL | 완전 열림 | 이상 | 이상 |

| 삼다수 정상 사진 — E3 오탐 | 에비앙 정상 사진 — E3 정답 |
|---|---|
| <img src="examples/DEMO001/detections/normal_01.jpg" alt="삼다수 정상 사진의 검출 후보" width="220"> | <img src="examples/DEMO002/detections/normal_01.jpg" alt="에비앙 정상 사진의 검출 후보" width="220"> |
| 두 번째 후보 0.128571, 이상 판정 | 두 번째 후보 0.066493, 정상 판정 |

위 그림은 기존 GPU E3 실행에서 생성된 실제 검출 후보 그림이며, 상자는 후보 검출 위치이지 실제 결함 영역을 뜻하지 않습니다. [두 제품의 전체 예시](examples/README.md)에서 일부·완전 열림 사례도 확인할 수 있습니다.

삼다수의 정상 참조 평균(GPU)은 0.131848입니다. E4에서는 후보 점수가 약 0.166848 이상이어야 이상으로 판정됩니다. 실제 검사 사진 세 장 모두 이 기준 미만이었으며, 정상 참조 사진 4장 중 ref_01.webp의 점수는 0.172393으로 두 열림 사진(0.163810, 0.131489)보다 높았습니다. 두 번째 후보 점수만으로 병뚜껑 상태를 안정적으로 구분하기 어려운 사례입니다. 에비앙에서는 두 모드 모두 세 장을 올바르게 판정했습니다. 고정된 임계값은 변경하지 않았습니다.

검사는 총 6장의 서로 다른 사진을 사용했고 GPU/CPU 및 E3/E4의 24건은 같은 사진을 반복 처리한 기능 확인 기록입니다. 별도의 정확도 평가로 해석하지 않습니다.

[연구 방법](docs/methodology.md) · [실험 결과와 범위](docs/experiment_results.md)

## 7. 팀 기여

| 팀원 | 담당 업무 |
|---|---|
| 김** | CLIP 기반 이상 탐지 모델 설계 및 구현; 프롬프트 엔지니어링 및 모델 성능 개선 실험; 실험 결과 비교·분석 및 재현성 검증; 소스코드 공동 작성 및 실험 환경 구성 |
| 안** | 이상 탐지 모델 조사 및 구현; 모델별 실험 설계 및 파라미터 설정; 모델 추론 실험 및 성능 평가; 소스코드 공동 작성 및 결과 검증 |
| 박** | 데이터셋 수집·구성 및 전처리; 자체 촬영 데이터 준비 및 관리; 실험 결과 정리 및 시각화; 소스코드 공동 작성 |

## 8. 모델·데이터 출처 및 사용 조건

- OWLv2 (Google, 모델 라이선스: Apache-2.0): https://huggingface.co/google/owlv2-base-patch16-ensemble
- 고정 revision: https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d
- OWLv2 논문: https://arxiv.org/abs/2306.09683
- PKU-GoodsAD: https://github.com/jianzhang96/GoodsAD (공식 README의 다운로드 링크 및 사용 조건 참조)
- GoodsAD 논문: https://arxiv.org/abs/2307.04956

OWLv2 모델의 Apache-2.0과 자체 개발 코드의 라이선스는 별개입니다. 모델·데이터셋은 직접 재배포하지 않으며, 외부 라이브러리·모델·데이터셋은 각 출처의 이용 조건을 따릅니다. 자체 개발 소스코드는 [MIT 라이선스](LICENSE)를 적용합니다. 자체 촬영 예시 사진 및 검출 결과는 연구 사례로 공개하며 코드 라이선스의 적용 대상에 포함하지 않습니다. 외부 모델·데이터셋과 관련 권리는 각 권리자에게 있습니다.
