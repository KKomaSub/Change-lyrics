# Lyric Edit 서버

안드로이드 앱 버전 0.1과 호환되는 음원 분석 및 가사 편집 서버입니다. 앱에 한국어 가사를 입력하면 서버가 ACE-Step 1.5로 보컬을 생성합니다. 수정한 구간에 생성된 보컬을 합치고, 수정하지 않은 구간은 원본 신호에서 가져옵니다. 원곡을 업로드하면 Demucs로 보컬을 분리합니다. 보컬과 반주가 따로 있다면 분리를 건너뜁니다. 가사를 비워 제출한 구간은 보컬을 줄입니다.

[Cloudflare 접속 상태](https://lyric-edit.ijunu3343.workers.dev/healthz)에서 `origin_configured`가 `false`이면, HTTPS 주소는 열려 있고 음원 처리 PC 연결은 대기 중입니다.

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

### 휴대전화에서 접속

- 같은 신뢰 가능한 Wi-Fi에서 테스트하려면 `LYRIC_LISTEN_HOST=0.0.0.0 bash start-cpu.sh`로 실행하고 앱에 `http://PC의내부IP:8765`와 액세스 키를 입력합니다. 이 방식의 HTTP 요청은 암호화되지 않습니다.
- Cloudflare HTTPS 주소를 사용하려면 실행 PC의 `127.0.0.1:8765`를 Cloudflare Tunnel로 연결합니다. Worker의 비밀 변수 `ORIGIN_URL`에 HTTPS 원본 주소를, `LYRIC_KEY`에 실행 PC와 같은 키를 설정합니다. 앱에는 `https://lyric-edit.ijunu3343.workers.dev`와 액세스 키를 입력합니다. Worker가 보컬을 합성하는 동안에도 PC는 켜져 있어야 합니다.

## 처리 범위

- 파일당 100 MB, 음원당 10분, 한 번에 한 작업을 처리합니다. 분석과 생성의 완료율은 작업 단계와 구간 수를 기준으로 표시합니다.
- 결과는 44.1 kHz 스테레오 WAV입니다. 재합성한 구간은 음색, 발음, 멜로디가 원본과 달라질 수 있습니다. 원곡 파일에서 보컬을 분리하는 경우 분리 오차도 영향을 줍니다.
- 업로드 및 결과 파일은 실행 PC의 `.runtime/jobs` 아래에 남습니다. 보관할 필요가 없는 작업은 앱과 서버에서 해당 작업을 종료한 뒤 해당 폴더에서 삭제할 수 있습니다.
- 앱 0.1에 표시된 합성 언어 안내는 이전 서버 기준입니다. 이 서버는 한글 입력을 처리합니다.

## 배포 구성

| 경로 | 기능 |
| --- | --- |
| `worker/index.mjs` | Cloudflare HTTPS 주소, 액세스 키 검사, 스트리밍 업로드 및 WAV 전달 |
| `server/main.py` | 앱 호환 작업 API, 백그라운드 분석, 보컬 교체 |
| `server/synthesis.py` | CPU에서 한국어 보컬 합성 호출 |
| `start-cpu.sh` | 모델 검증, 런타임 설치, 서버 시작 |

[ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) · [acestep.cpp](https://github.com/ai-joe-git/acestep.cpp) · [양자화 모델](https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF)
