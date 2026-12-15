# Vevo2 / SoulX 실험 엔진 (Windows 11 + WSL2)

기존 앱/API와 호환되는 서버의 선택적 실험 모드입니다. 기존 main 브랜치는 변경하지 않습니다. 모델과 실제 음원의 실행 및 청취 검증은 아직 이루어지지 않았습니다. GPU 없이 실행되는 경로를 우선하지만, CPU 메모리/속도 및 상위 프로젝트의 패키지 호환성은 미검증입니다. 가수 음성의 편집 권한이 있는 음원만 사용하세요.

## 기존 작업과 분리하여 시작

WSL Ubuntu에서:

```bash
cd ~
git clone -b experimental-vevo2-soulx https://github.com/KKomaSub/Change-lyrics.git Change-lyrics-experimental
cd Change-lyrics-experimental
mkdir -p .runtime/experimental-models
```

## Vevo2 설치 (우선 시도할 엔진)

공식 안내: https://github.com/open-mmlab/Amphion/tree/main/models/svc/vevo2

공식 Python 3.10 환경을 별도로 준비하세요. 아래는 conda가 설치된 경우의 예시입니다.

```bash
base="$PWD/.runtime/experimental-models"
git clone https://github.com/open-mmlab/Amphion.git "$base/Amphion"
conda create -y -p "$base/vevo2-env" python=3.10 pip
"$base/vevo2-env/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
"$base/vevo2-env/bin/python" -m pip install -r "$base/Amphion/models/svc/vevo2/requirements.txt" accelerate safetensors transformers librosa huggingface_hub ipython pyyaml scipy einops soundfile omegaconf
bash start-experimental.sh vevo2
```

이 설치 목록은 상위 모델의 의존성에 맞춰 추가 조정해야 할 수 있습니다. 첫 합성에서 Vevo2와 Whisper 모델을 다운로드합니다. 한국어 가창 품질은 확인되지 않았습니다.

## SoulX-Singer 설치 (별도 환경)

공식 안내: https://github.com/Soul-AILab/SoulX-Singer

공식 Python 3.10 환경에서 README의 의존성 설치 및 모델 다운로드를 완료하세요. 특히 requirements의 CUDA 관련 패키지와 Torch 버전은 CPU 환경에서 충돌할 수 있으므로 상위 프로젝트의 CPU 호환 여부를 확인해야 합니다. 로컬 환경 설치가 끝났다면 다음처럼 지정합니다.

```bash
export LYRIC_SOULX_DIR=/absolute/path/to/SoulX-Singer
export LYRIC_SOULX_PYTHON=/absolute/path/to/soulx-env/bin/python
export LYRIC_DIFFSINGER_GUIDES=/absolute/path/to/rendered-guides
bash start-experimental.sh soulx
```

SoulX는 텍스트가 아닌 **새 가사를 이미 부른 가이드 보컬**을 입력으로 받습니다. OpenUtau + 한국어 지원 DiffSinger 모델에서 원곡의 음정 및 박자에 맞춰 구간별 보컬을 WAV로 렌더링하고, 분석 결과의 구간 번호대로 0001.wav, 0002.wav ... 저장하세요. 자동 악보 생성 및 DiffSinger 렌더링은 아직 구현되지 않았습니다. 기존 가이드를 실험적으로 재사용하려면 LYRIC_EXPERIMENTAL_LEGACY_GUIDE=1을 지정할 수 있지만, 기존 발음 문제를 해결했다는 뜻은 아닙니다.

두 엔진의 환경이 준비되면 `bash start-experimental.sh auto`로 비교할 수 있습니다.

## 검증과 결과

- 변경 구간당 엔진별 최대 2회 생성. 수정 가사 인식, 원곡 대비 음정, 유성 프레임, 길이, 최종 믹스에서 가사 인식 검사.
- 가창 모델을 거치지 않는 반주 혼합 경로를 재사용합니다.
- 음정 허용 중앙값 100 cents, 유성 프레임 커버리지 75%, 길이 오차 10%는 임시 기준이며 실제 청취 품질을 보장하지 않습니다. 별도의 화자 유사도 자동 순위는 아직 없습니다.
- 검증 실패 구간은 기존 앱 규칙에 따라 원본 유지 및 실패 표시. 전부 실패한 경우에도 성공한 개사곡으로 간주하지 마세요.
- 구간별 보고서: .runtime/jobs/<job-id>/experimental/<segment>/report.json 및 engine.log. healthz의 experimental_configured_engines는 경로 설정만 확인하며 모델 실행 성공을 보장하지 않습니다.
- 원본 파일을 외부 추론 API로 보내지 않습니다. 모델 설치에는 인터넷이 필요합니다.

기존 서버가 실행 중이면 먼저 종료한 후 새 서버를 시작하세요. 이 브랜치는 모델 동작, 한국어 전체 곡 개사 성공, Windows 실행 파일 제작이 확인된 출시 버전이 아닙니다.
