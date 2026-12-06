"""Native CPU singing editor for the locally installed ACE-Step 1.5 models."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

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


def edit_vocals(editor, reference, work_dir, lyrics, language):
    executable, models = editor
    request = work_dir / "edit.json"
    request.write_text(json.dumps({
        "task_type": "cover-nofsq",
        "caption": "Solo a cappella singing, same singer and melody as the reference, dry vocals only, no instruments",
        "lyrics": "[Verse]\n" + lyrics,
        "vocal_language": "ko" if HANGUL.search(lyrics) else language or "unknown",
        "synth_model": MODEL_FILES[0],
        "audio_cover_strength": 0.4,
        "inference_steps": 8,
        "guidance_scale": 1.0,
        "shift": 1.0,
        "output_format": "wav16",
    }, ensure_ascii=False), encoding="utf-8")
    with (work_dir / "ace.log").open("wb") as log:
        result = subprocess.run([
            str(executable), "--models", str(models),
            "--src-audio", str(reference), "--ref-audio", str(reference),
            "--request", str(request),
        ], cwd=work_dir, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    output = work_dir / "edit0.wav"
    if result.returncode or not output.is_file():
        raise RuntimeError("보컬 합성에 실패했습니다. 모델 설치 상태와 PC 메모리를 확인하세요.")
    return output
