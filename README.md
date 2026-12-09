# Lyric Edit 서버

안드로이드 앱 버전 0.1과 호환되는 음원 분석 및 가사 편집 서버입니다. 앱에 한국어 가사를 입력하면 서버가 ACE-Step 1.5로 보컬을 생성합니다. 수정한 구간에 생성된 보컬을 합치고, 수정하지 않은 구간은 원본 신호에서 가져옵니다. 원곡을 업로드하면 Demucs로 보컬을 분리합니다. 보컬과 반주가 따로 있다면 분리를 건너뜁니다. 가사를 비워 제출한 구간은 보컬을 줄입니다.

[Cloudflare 접속 상태](https://lyric-edit.ijunu3343.workers.dev/healthz)에서 `origin_connected`와 `singing_editor_installed`가 모두 `true`이면 앱을 연결할 수 있습니다.

## PC에서 무료로 실행

GPU나 유료 API 키 없이 CPU로 실행합니다. 첫 실행에는 모델 약 2.6 GB, 인식·분리 모델과 Python 패키지의 추가 다운로드가 필요합니다. 곡 길이와 PC에 따라 처리 시간이 달라집니다. 짧은 음원과 한 줄 편집으로 먼저 확인할 수 있습니다.

Ubuntu 또는 Debian 계열 Linux에서 다음을 실행합니다. Windows에서 WSL2를 사용할 때는 Ubuntu 창을 열어 Linux 홈 폴더에서 실행합니다. Python 3.13 이상이 기본인 경우 시작 스크립트가 서버 전용 Python 3.12를 프로젝트 안에 설치합니다.

```bash
cd ~
sudo apt-get update
sudo apt-get install git curl ffmpeg g++ python3-venv
git clone https://github.com/KKomaSub/Change-lyrics.git
cd Change-lyrics
bash start-cpu.sh
```

서버가 실행되면 `http://127.0.0.1:8765/healthz`에서 상태를 확인합니다. `singing_editor_installed`가 `true`이면 실행 파일과 모델 파일을 찾은 상태입니다. 액세스 키는 `.runtime/access-key`에 저장됩니다.

### 한국어 가사가 잘 수정되지 않을 때

`bash start-cpu.sh --guided-korean`으로 발음 보정 모드를 켤 수 있습니다. 새 모델은 첫 실행 때 약 520 MB를 받습니다. 새 가사의 발음과 자음·모음 타이밍을 살리면서 원곡의 음정과 참조 음색을 적용합니다. 한글 가사와 한국어 줄을 영어로 바꾼 가사를 처리하며, 새 가사의 언어로 발음을 검사합니다. 가사가 일부만 인식되면 기존 합성 방식의 결과도 검사해 새 가사에 더 가까운 쪽을 사용합니다. 반주보다 작은 수정 보컬은 최대 4 dB까지 올립니다. 반주와 보컬의 음량이 비슷하면 수정 보컬의 발음 대역을 최대 2 dB 더 살립니다. 원곡의 창법과 구간 안의 가사 배치는 달라질 수 있습니다.

영어에서 `to do`처럼 짧은 단어가 붙고 한글과 영어의 음절 수가 맞는 구절은 원곡 보컬의 음절 시작점을 분석해 영어 단어가 들어오는 박자를 맞춥니다. 박자에 맞춰 늘어나는 시간은 주로 모음에 배분하고 원곡 보컬의 음량 변화를 일부 반영합니다. 원곡과 새 가사의 음정이 겹치는 모음에서는 원래 보컬의 울림을 새 모음에 적용합니다. 자음에는 새 가사의 발음을 사용합니다. 변환 전후 보컬의 주파수 대역별 에너지를 원곡과 비교해 가까워진 후보를 먼저 검사합니다. 이 결과를 반주와 합쳐 검사하고, 가사가 불명확하면 다른 합성 후보도 비교합니다. 최종 WAV의 피크는 합친 뒤 조정합니다.

### 원곡 가수의 목소리로 다시 부르기

기존 서버를 멈춘 뒤 프로젝트 폴더에서 `bash start-cpu.sh --singer`를 실행합니다. 첫 실행에는 기존 발음 모델에 더해 약 2.31 GB를 받습니다. 무료 CPU 모드이며 이후 음원 처리는 PC에서 실행됩니다. 서버 상태 응답에서 `singer_conversion_enabled`를 확인할 수 있습니다.

이 모드는 새 가사와 박자가 들어간 보컬을 만든 뒤 Seed-VC의 44.1 kHz 노래 모델로 음색을 다시 합성합니다. 수정할 구간의 보컬과 음색이 가까운 주변 구절을 함께 참조하며, 입력 보컬의 음정과 길이를 따릅니다. 음량 보정까지 적용한 보컬에서 두 음성 모델(CAMPPlus, Resemblyzer)이 모두 원곡과 더 가까워졌다고 측정한 후보를 대상으로 최종 반주 믹스와 단독 보컬의 가사를 검사합니다. 통과하면 결과에 **가수 음색 변환**이 표시됩니다. 변환이나 검사가 실패한 구간은 원곡을 유지합니다. 음절 수가 맞는 한국어 구절을 영어로 바꿀 때는 영어 문장을 통째로 발음한 가이드를 원곡 박자에 맞춥니다. 이 가이드로 변환한 버전이 검사를 통과하면 사용합니다. 모음에 두 목소리가 겹치는 현상을 줄이기 위해 변환된 파형의 위상을 유지하면서 발음에 필요한 주파수 대역을 보정합니다. 음절의 강약은 원곡 보컬을 참고하며, 가사와 음색 검사를 통과한 보컬을 사용합니다. CPU 처리 시간은 구절 길이와 장비에 따라 달라집니다.

### 휴대전화에서 접속

- 같은 신뢰 가능한 Wi-Fi에서 테스트하려면 `LYRIC_LISTEN_HOST=0.0.0.0 bash start-cpu.sh`로 실행하고 앱에 `http://PC의내부IP:8765`와 액세스 키를 입력합니다. 이 방식의 HTTP 요청은 암호화되지 않습니다.
- [Cloudflare Tunnel 목록](https://dash.cloudflare.com/?to=/:account/tunnels)에서 `lyric-edit-pc`의 터널 토큰(`eyJ…`)을 복사합니다. 서버를 실행한 Ubuntu 창을 열어두고 같은 Ubuntu의 새 터미널에서 `bash connect-cloudflare.sh`를 실행합니다. 프롬프트가 나오면 터널 토큰을 붙여넣습니다.
- 앱의 **서버 주소**에 `https://lyric-edit.ijunu3343.workers.dev`를 입력합니다. **서버 액세스 키**에는 `cat ~/Change-lyrics/.runtime/access-key`로 확인한 PC의 키를 입력합니다. 서버와 터널을 실행하는 두 창을 열어두면 휴대전화에서 계속 연결할 수 있습니다.

## 처리 범위

- 파일당 100 MB, 음원당 10분, 한 번에 한 작업을 처리합니다. 분석과 생성의 완료율은 작업 단계와 구간 수를 기준으로 표시합니다.
- 결과는 44.1 kHz 스테레오 WAV입니다. 재합성한 구간은 음색, 발음, 멜로디가 원본과 달라질 수 있습니다. 원곡 파일에서 보컬을 분리하는 경우 분리 오차도 영향을 줍니다.
- 합친 음량이 WAV의 최대치를 넘으면 신호 전체를 같은 비율로 줄여 피크가 잘리지 않도록 합니다. 적용할 때 결과 화면에 조정량을 표시합니다.
- 새 보컬을 가사 인식 모델로 검사합니다. 첫 합성이 불명확하면 주변 가사와 보컬을 참고해 한 번 더 합성합니다. 두 결과에서 모두 수정 가사를 확인하기 어려우면 해당 구간을 원본으로 유지하고 결과 화면에 구간 번호를 표시합니다. 인식 결과와 실제 청취 품질은 차이가 날 수 있습니다.
- 멜로디와 음색의 참조 구간이 같으면 오디오 인코딩을 한 번만 실행합니다. 합성 중에는 가사 검사 모델을 메모리에 함께 올리지 않습니다. 합성기가 첫 시도에서 종료되면 더 작은 오디오 단위로 재시도하고, 최근 합성 오류 로그를 해당 작업 폴더의 `synthesis-error.log`에 남깁니다.
- 업로드 및 결과 파일은 실행 PC의 `.runtime/jobs` 아래에 남습니다. 보관할 필요가 없는 작업은 앱과 서버에서 해당 작업을 종료한 뒤 해당 폴더에서 삭제할 수 있습니다.
- 앱 0.1에 표시된 합성 언어 안내는 이전 서버 기준입니다. 이 서버는 한글 입력을 처리합니다.

## 배포 구성

| 경로 | 기능 |
| --- | --- |
| `worker/index.mjs` | Cloudflare HTTPS 주소, 인증 헤더 및 스트리밍 음원 전달 |
| `server/main.py` | 앱 호환 작업 API, 백그라운드 분석, 보컬 교체 |
| `server/synthesis.py` | CPU에서 한국어 보컬 합성 호출 |
| `start-cpu.sh` | 모델 검증, 런타임 설치, 서버 시작 |
| `connect-cloudflare.sh` | 실행 중인 서버를 Cloudflare Tunnel에 연결 |

[ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) · [acestep.cpp](https://github.com/ai-joe-git/acestep.cpp) · [양자화 모델](https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF)

[Supertonic 3](https://huggingface.co/Supertone/supertonic-3) · [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) · [WORLD](https://github.com/mmorise/World) · [Seed-VC](https://github.com/Plachtaa/seed-vc)
