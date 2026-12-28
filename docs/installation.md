# 설치 문제 해결

Windows Python 3.10.22에서 새 가상환경 설치를 확인했습니다. 기존 시도에서 패키지 다운로드 시간 초과가 발생하여 pip를 새 환경 안에서만 업데이트하고, wheel 다운로드와 설치를 분리했습니다. 실제 성공 시 pip 26.3.1, SciPy 1.15.3(기존 연구 환경과 같은 버전)을 사용했습니다. 모델/판정 코드와 requirements.txt의 버전은 변경하지 않았습니다. 설치는 인터넷 및 충분한 여유 디스크가 필요합니다.

아래 명령은 저장소 루트에서 CMD 또는 Anaconda Prompt에 한 줄씩 입력합니다. 앞서 README의 새 venv 생성·활성화까지 완료한 상태이며, 기존 연구 환경에 설치하지 마세요.

```cmd
python -m pip install --upgrade pip --timeout 180 --retries 10
>download_constraints.txt echo scipy==1.15.3
type download_constraints.txt
mkdir wheelhouse
python -m pip download --dest wheelhouse --only-binary=:all: --no-deps --timeout 180 --retries 10 scipy==1.15.3
python -m pip download --dest wheelhouse --find-links wheelhouse --only-binary=:all: --no-deps --extra-index-url https://download.pytorch.org/whl/cu126 --timeout 180 --retries 10 torch==2.14.1+cu126 torchvision==0.29.1+cu126
python -m pip download --dest wheelhouse --find-links wheelhouse --only-binary=:all: --timeout 180 --retries 10 -r requirements.txt -c download_constraints.txt
python -m pip install --no-index --find-links wheelhouse --only-binary=:all: -r requirements.txt -c download_constraints.txt
python -m pip check
```

다운로드가 실패하면 실패한 다운로드 명령을 다시 시도합니다. 완전히 내려받은 wheel 파일은 재사용할 수 있습니다. 설치 후 README의 고정 revision으로 등록 및 검사합니다. 가상환경, wheelhouse, 모델 캐시를 저장소에 올리지 않습니다. 위 명령은 성공한 자동 검증 절차를 사용자가 따라 할 수 있게 정리한 것이며 다른 플랫폼의 설치는 검증하지 않았습니다.

2026-12-28 Windows CMD에서 제약 파일 작성과 `type download_constraints.txt`의 출력(`scipy==1.15.3`)을 확인했습니다. 기존에 설치해 둔 새 가상환경으로 CPU E3 단독 예시도 정상 실행했습니다.
