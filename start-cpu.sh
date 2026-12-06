#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$PWD"
runtime="$root/.runtime"
cpp="$runtime/acestep"
cpp_commit=5884412eef20b40296ab3fd8f20de70b083be00c
model_revision=666ac70204440867d8c01ba4b119cc79c95b370a

for binary in git curl ffmpeg g++ python3 sha256sum; do
    if ! command -v "$binary" >/dev/null; then
        echo "필요한 프로그램: $binary" >&2
        exit 1
    fi
done

mkdir -p "$runtime/models"
if [[ ! -f "$runtime/.dependencies-ready" ]]; then
    python3 -m venv "$runtime/venv"
    "$runtime/venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchaudio==2.7.1
    "$runtime/venv/bin/pip" install -r server/requirements.txt cmake ninja
    touch "$runtime/.dependencies-ready"
fi
if [[ ! -d "$cpp/.git" ]]; then
    git init "$cpp"
    git -C "$cpp" remote add origin https://github.com/ai-joe-git/acestep.cpp.git
fi
if [[ ! -x "$cpp/build/ace-synth" ]]; then
    git -C "$cpp" fetch --depth 1 origin "$cpp_commit"
    git -C "$cpp" checkout --detach FETCH_HEAD
    git -C "$cpp" submodule update --init --depth 1
    "$runtime/venv/bin/cmake" -S "$cpp" -B "$cpp/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_MAKE_PROGRAM=$runtime/venv/bin/ninja"
    "$runtime/venv/bin/cmake" --build "$cpp/build" --target ace-synth --parallel 2
fi

while read -r checksum name; do
    model="$runtime/models/$name"
    if [[ ! -f "$model" ]]; then
        curl -fL --retry 2 -C - -o "$model.part" \
            "https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/resolve/$model_revision/$name?download=true"
        echo "$checksum  $model.part" | sha256sum --check --status
        mv -- "$model.part" "$model"
    fi
    echo "$checksum  $model" | sha256sum --check --status
done < models/SHA256SUMS

if [[ -z "${LYRIC_KEY:-}" ]]; then
    if [[ ! -s "$runtime/access-key" ]]; then
        (umask 077; "$runtime/venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$runtime/access-key")
    fi
    export LYRIC_KEY
    LYRIC_KEY="$(cat "$runtime/access-key")"
    printf '앱 액세스 키는 %s 에 저장되어 있습니다.\n' "$runtime/access-key"
fi
export ACE_SYNTH="$cpp/build/ace-synth"
export ACE_MODELS="$runtime/models"
export LYRIC_DEVICE=cpu
export LYRIC_DATA="${LYRIC_DATA:-$runtime/jobs}"
export HF_HOME="${HF_HOME:-$runtime/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$runtime/torch}"
cd server
exec "$runtime/venv/bin/python" -m uvicorn main:app \
    --host "${LYRIC_LISTEN_HOST:-127.0.0.1}" --port "${LYRIC_PORT:-8765}" --workers 1
