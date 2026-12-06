"""Native CPU singing editor for the locally installed ACE-Step 1.5 models."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from difflib import SequenceMatcher

import numpy as np

MODEL_FILES = (
    "acestep-v15-turbo-Q4_K_M.gguf",
    "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "vae-BF16.gguf",
)
HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff]")


def find_editor():
    executable = shutil.which(os.getenv("ACE_SYNTH", "ace-synth"))
    models = Path(os.getenv("ACE_MODELS", "models")).resolve()
    if executable and all((models / name).is_file() for name in MODEL_FILES):
        return Path(executable).resolve(), models
    return None


def comparable_lyrics(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def matches_edit(heard, wanted, original):
    heard, wanted, original = map(comparable_lyrics, (heard, wanted, original))
    if not heard or not wanted:
        return False
    match = SequenceMatcher(None, heard, wanted, autojunk=False).ratio()
    original_match = SequenceMatcher(None, heard, original, autojunk=False).ratio()
    return match >= 0.65 and match > original_match


def active_level(audio, sample_rate):
    frame = sample_rate // 20
    length = len(audio) // frame * frame
    if not length:
        return float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    frames = audio[:length].reshape(-1, frame * audio.shape[1])
    return float(np.quantile(np.sqrt(np.mean(frames ** 2, axis=1)), 0.8))


def edit_vocals(editor, reference, work_dir, lyrics, language, *, source=None, window=None, retry=False):
    executable, models = editor
    request = work_dir / "edit.json"
    params = {
        "task_type": "repaint" if window else "cover-nofsq",
        "caption": "Solo a cappella sung vocals, clear diction, dry close-miked unaccompanied voice",
        "lyrics": "[Verse]\n" + lyrics,
        "vocal_language": "ko" if HANGUL.search(lyrics) else language or "unknown",
        "synth_model": MODEL_FILES[0],
        "audio_cover_strength": 0.55 if not retry else 0.35,
        "inference_steps": 8 if not retry else 12,
        "guidance_scale": 1.0,
        "shift": 3.0,
        "peak_clip": 0,
        "output_format": "wav32",
    }
    if window:
        params["repainting_start"], params["repainting_end"] = window
    request.write_text(json.dumps(params, ensure_ascii=False), encoding="utf-8")
    with (work_dir / "ace.log").open("wb") as log:
        result = subprocess.run([
            str(executable), "--models", str(models),
            "--src-audio", str(source or reference), "--ref-audio", str(reference),
            "--request", str(request),
        ], cwd=work_dir, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    output = work_dir / "edit0.wav"
    if result.returncode or not output.is_file():
        raise RuntimeError("보컬 합성에 실패했습니다. 모델 설치 상태와 PC 메모리를 확인하세요.")
    return output
