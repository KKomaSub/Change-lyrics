#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$PWD"
runtime="$root/.runtime"
cpp="$runtime/acestep"
cpp_commit=5884412eef20b40296ab3fd8f20de70b083be00c
cpp_patch="$root/patches/ace-reuse-identical-input.patch"
cpp_stamp="$cpp/build/.lyric-edit-patch"
model_revision=666ac70204440867d8c01ba4b119cc79c95b370a

for binary in git curl ffmpeg g++ python3 sha256sum; do
    if ! command -v "$binary" >/dev/null; then
        echo "필요한 프로그램: $binary" >&2
        exit 1
    fi
done

compatible_python() {
    "$1" -c 'import sys; raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))'
}

mkdir -p "$runtime/models"
venv="$runtime/venv"
if [[ -x "$venv/bin/python" ]] && ! compatible_python "$venv/bin/python"; then
    venv="$runtime/venv-py312"
fi

if [[ ! -x "$venv/bin/python" ]]; then
    if compatible_python python3; then
        python3 -m venv "$venv"
    else
        echo "Lyric Edit에 필요한 Python 3.12를 준비합니다."
        bootstrap="$runtime/python-bootstrap"
        if [[ ! -x "$bootstrap/bin/uv" ]]; then
            python3 -m venv "$bootstrap"
            "$bootstrap/bin/python" -m pip install "uv>=0.11,<1"
        fi
        UV_PYTHON_INSTALL_DIR="$runtime/python" "$bootstrap/bin/uv" venv \
            --managed-python --python 3.12 --seed "$venv"
    fi
fi

if [[ ! -f "$venv/.dependencies-ready" ]]; then
    if ! "$venv/bin/python" -m pip --version >/dev/null 2>&1; then
        "$venv/bin/python" -m ensurepip --upgrade
    fi
    "$venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchaudio==2.7.1
    "$venv/bin/python" -m pip install -r server/requirements.txt cmake ninja
    touch "$venv/.dependencies-ready"
fi
if [[ -n "${LYRIC_EXPERIMENTAL_ENGINE:-}" ]]; then
    if ! "$venv/bin/python" -c 'import pyworld' >/dev/null 2>&1; then
        "$venv/bin/python" -m pip install "pyworld==0.3.5"
    fi
fi
if [[ ! -d "$cpp/.git" ]]; then
    git init "$cpp"
    git -C "$cpp" remote add origin https://github.com/ai-joe-git/acestep.cpp.git
fi
patch_id="$(sha256sum < "$cpp_patch")"
if [[ ! -x "$cpp/build/ace-synth" || ! -f "$cpp_stamp" || "$(cat "$cpp_stamp")" != "$patch_id" ]]; then
    if [[ "$(git -C "$cpp" rev-parse --verify HEAD 2>/dev/null)" != "$cpp_commit" ]]; then
        git -C "$cpp" fetch --depth 1 origin "$cpp_commit"
        git -C "$cpp" checkout --detach "$cpp_commit"
    fi
    git -C "$cpp" submodule update --init --depth 1
    if git -C "$cpp" apply --check "$cpp_patch" 2>/dev/null; then
        git -C "$cpp" apply "$cpp_patch"
    elif ! git -C "$cpp" apply --reverse --check "$cpp_patch"; then
        echo "합성기에 Lyric Edit 속도 패치를 적용하지 못했습니다." >&2
        exit 1
    fi
    "$venv/bin/cmake" -S "$cpp" -B "$cpp/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_MAKE_PROGRAM=$venv/bin/ninja"
    "$venv/bin/cmake" --build "$cpp/build" --target ace-synth --parallel 2
    printf '%s\n' "$patch_id" > "$cpp_stamp"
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
        (umask 077; "$venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$runtime/access-key")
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
if [[ "${1:-}" == "--guided-korean" || "${1:-}" == "--singer" ]]; then
    export LYRIC_GUIDE_MODEL_DIR="$runtime/guided-korean"
    bash scripts/setup-korean-guide.sh "$venv/bin/python" "$LYRIC_GUIDE_MODEL_DIR"
    echo "한국어 발음 보정 모드로 시작합니다."
fi
if [[ "${1:-}" == "--singer" ]]; then
    export LYRIC_SINGER_MODEL_DIR="$runtime/singer"
    bash scripts/setup-singer.sh "$venv/bin/python" "$LYRIC_SINGER_MODEL_DIR"
    echo "원곡 가수 음색 변환 모드로 시작합니다."
fi
cd server
exec "$venv/bin/python" -m uvicorn main:app \
    --host "${LYRIC_LISTEN_HOST:-127.0.0.1}" --port "${LYRIC_PORT:-8765}" --workers 1
