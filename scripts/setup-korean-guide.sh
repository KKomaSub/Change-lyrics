#!/usr/bin/env bash
set -euo pipefail

python="$1"
assets="$2"
openvoice_ref=74a1d147b17a8c3092dd5430504bd83ef6c7eb23

dependencies="$("$python" -c 'import sys; print(sys.prefix)')/.lyric-guide-v3"
if [[ ! -f "$dependencies" ]]; then
    "$python" -m pip install -r server/requirements.txt -r server/requirements-guide.txt
    touch "$dependencies"
fi

if [[ -f "$assets/.ready-v1" ]]; then
    exit 0
fi

mkdir -p "$assets"
echo "한국어 발음 모드 모델을 준비합니다(최초 한 번, 약 520 MB)."

if [[ ! -d "$assets/openvoice-src/.git" ]]; then
    git init "$assets/openvoice-src"
    git -C "$assets/openvoice-src" remote add origin https://github.com/myshell-ai/OpenVoice.git
fi
git -C "$assets/openvoice-src" fetch --depth 1 origin "$openvoice_ref"
git -C "$assets/openvoice-src" checkout --detach "$openvoice_ref"

HF_HUB_DISABLE_XET=1 "$python" - "$assets" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

root = Path(sys.argv[1])
snapshot_download(
    "Supertone/supertonic-3",
    revision="3cadd1ee6394adea1bd021217a0e650ede09a323",
    allow_patterns=["onnx/*", "voice_styles/F1.json", "voice_styles/M1.json"],
    local_dir=root / "supertonic",
)
snapshot_download(
    "myshell-ai/OpenVoiceV2",
    revision="f36e7edfe1684461a8343844af60babc2efbb727",
    allow_patterns=["converter/config.json", "converter/checkpoint.pth"],
    local_dir=root / "openvoice-model",
)
PY
touch "$assets/.ready-v1"
