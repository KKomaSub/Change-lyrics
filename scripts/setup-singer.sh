#!/usr/bin/env bash
set -euo pipefail
python="$1"
assets="$2"
src="$assets/seed-vc"
revision=51383efd921027683c89e5348211d93ff12ac2a8
patch_file="$PWD/patches/seed-singing-cpu.patch"
mkdir -p "$assets"
stamp="$("$python" -c 'import sys;print(sys.prefix)')/.seed-singing-cpu-v2"
if [[ ! -f "$stamp" ]]; then
    "$python" -m pip install "transformers==4.46.3" "huggingface-hub>=0.28,<1" "munch==4.0.0" "matplotlib>=3.8,<3.11" "numpy<2"
    # Use the maintained binary WebRTC VAD wheels on the supported Python versions.
    "$python" -m pip install "webrtcvad-wheels==2.0.14"
    "$python" -m pip install --no-deps "Resemblyzer==0.1.4"
    touch "$stamp"
fi
if [[ ! -d "$src/.git" ]]; then
    git init "$src"
    git -C "$src" remote add origin https://github.com/Plachtaa/seed-vc.git
fi
if [[ "$(git -C "$src" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]]; then
    git -C "$src" fetch --depth 1 origin "$revision"
    git -C "$src" checkout --detach "$revision"
fi
if ! git -C "$src" apply --reverse --check "$patch_file" 2>/dev/null; then
    git -C "$src" apply "$patch_file"
fi
while read -r repo commit name digest; do
    folder="$assets/${repo#*/}"
    mkdir -p "$folder"
    file="$folder/$name"
    if [[ -f "$file" ]] && echo "$digest  $file" | sha256sum --check --status; then
        continue
    fi
    url="https://huggingface.co/$repo/resolve/$commit/$name?download=true"
    curl -fL --retry 2 -C - -o "$file.part" "$url"
    if ! echo "$digest  $file.part" | sha256sum --check --status; then
        curl -fL --retry 2 -o "$file.part" "$url"
        echo "$digest  $file.part" | sha256sum --check --status
    fi
    mv "$file.part" "$file"
done < models/singer-downloads.txt
