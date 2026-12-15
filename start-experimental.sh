#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export LYRIC_EXPERIMENTAL_ENGINE="${1:-auto}"
case "$LYRIC_EXPERIMENTAL_ENGINE" in auto|vevo2|soulx) ;; *) echo "Usage: bash start-experimental.sh [auto|vevo2|soulx]" >&2; exit 2;; esac
base="$PWD/.runtime/experimental-models"
export LYRIC_VEVO2_DIR="${LYRIC_VEVO2_DIR:-$base/Amphion}"
export LYRIC_VEVO2_PYTHON="${LYRIC_VEVO2_PYTHON:-$base/vevo2-env/bin/python}"
export LYRIC_SOULX_DIR="${LYRIC_SOULX_DIR:-$base/SoulX-Singer}"
export LYRIC_SOULX_PYTHON="${LYRIC_SOULX_PYTHON:-$base/soulx-env/bin/python}"
found=0
if [[ "$LYRIC_EXPERIMENTAL_ENGINE" != soulx && -f "$LYRIC_VEVO2_DIR/models/svc/vevo2/infer_vevo2_ar.py" && -x "$LYRIC_VEVO2_PYTHON" ]]; then found=1; fi
if [[ "$LYRIC_EXPERIMENTAL_ENGINE" != vevo2 && -f "$LYRIC_SOULX_DIR/cli/inference_svc.py" && -x "$LYRIC_SOULX_PYTHON" ]]; then found=1; fi
if [[ "$found" == 0 ]]; then
    echo "모델 환경이 없습니다. EXPERIMENTAL.md 설치 안내를 확인하세요." >&2
    exit 1
fi
# Force CPU for the experimental subprocesses even on a machine with CUDA.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:--1}"
if [[ "${LYRIC_EXPERIMENTAL_LEGACY_GUIDE:-0}" == 1 ]]; then
    exec bash start-cpu.sh --guided-korean
fi
exec bash start-cpu.sh
