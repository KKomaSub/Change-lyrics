"""Native CPU singing editor for the locally installed ACE-Step 1.5 models."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
from difflib import SequenceMatcher

import numpy as np

MODEL_FILES = (
    "acestep-v15-turbo-Q4_K_M.gguf",
    "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "vae-BF16.gguf",
)
HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff]")

class SynthesisFailure(RuntimeError):
    def __init__(self, message, log_path):
        super().__init__(message)
        self.log_path = log_path


def find_editor():
    executable = shutil.which(os.getenv("ACE_SYNTH", "ace-synth"))
    models = Path(os.getenv("ACE_MODELS", "models")).resolve()
    if executable and all((models / name).is_file() for name in MODEL_FILES):
        return Path(executable).resolve(), models
    return None


def comparable_lyrics(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def lyric_language(text, fallback):
    normalized = unicodedata.normalize("NFKC", text)
    if HANGUL.search(normalized):
        return "ko"
    if fallback == "ko":
        letters = [c for c in normalized if c.isalpha()]
        if letters and all(c.isascii() for c in letters):
            return "en"
    return fallback


def edit_match_score(heard, wanted, original):
    heard, wanted, original = map(comparable_lyrics, (heard, wanted, original))
    if not heard or not wanted:
        return 0.0
    match = SequenceMatcher(None, heard, wanted, autojunk=False).ratio()
    original_match = SequenceMatcher(None, heard, original, autojunk=False).ratio()
    return match if match >= 0.65 and match > original_match else 0.0


def active_level(audio, sample_rate):
    frame = sample_rate // 20
    length = len(audio) // frame * frame
    if not length:
        return float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    frames = audio[:length].reshape(-1, frame * audio.shape[1])
    return float(np.quantile(np.sqrt(np.mean(frames ** 2, axis=1)), 0.8))


def load_transcriber(device):
    from faster_whisper import WhisperModel
    return WhisperModel(
        os.getenv("WHISPER_MODEL", "small" if device == "cpu" else "large-v3"),
        device=device, compute_type="float16" if device == "cuda" else "int8",
        cpu_threads=min(4, os.cpu_count() or 1) if device == "cpu" else 0,
    )


def recognize_candidate(path, language, device):
    # The verifier process releases its model and buffers before the next
    # synthesis attempt starts.
    transcript = path.with_suffix(".txt")
    subprocess.run([
        sys.executable, str(Path(__file__).resolve()), str(path), language or "", device,
        str(transcript),
    ], check=True, stdin=subprocess.DEVNULL, timeout=900)
    return transcript.read_text(encoding="utf-8")


def edit_vocals(editor, reference, work_dir, lyrics, language, *,
                source=None, window=None, retry=False, compact=False):
    executable, models = editor
    request = work_dir / "edit.json"
    params = {
        "task_type": "repaint" if window else "cover-nofsq",
        "caption": "Solo a cappella sung vocals, clear diction, dry close-miked unaccompanied voice",
        "lyrics": "[Verse]\n" + lyrics,
        "vocal_language": language or "unknown",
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
    args = [
        str(executable), "--models", str(models),
        "--src-audio", str(source or reference), "--ref-audio", str(reference),
        "--request", str(request),
    ]
    if compact:
        args.extend(("--vae-chunk", "256"))
    log_path = work_dir / "ace.log"
    with log_path.open("wb") as log:
        try:
            result = subprocess.run(args, cwd=work_dir, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        except subprocess.TimeoutExpired as exc:
            raise SynthesisFailure("보컬 합성 제한 시간을 초과했습니다.", log_path) from exc
        except OSError as exc:
            log.write(str(exc).encode("utf-8", errors="replace"))
            raise SynthesisFailure(f"합성기를 시작하지 못했습니다(시스템 오류 {exc.errno}).", log_path) from exc

    output = work_dir / "edit0.wav"
    if result.returncode in (-9, 137):
        raise SynthesisFailure(f"합성기가 강제 종료됐습니다(코드 {result.returncode}). 메모리 부족 가능성이 있습니다.",
                               log_path)
    if result.returncode:
        raise SynthesisFailure(f"합성기가 오류로 종료됐습니다(코드 {result.returncode}).", log_path)
    if not output.is_file() or not output.stat().st_size:
        raise SynthesisFailure("합성기가 WAV 파일을 만들지 않았습니다.", log_path)
    return output


if __name__ == "__main__":
    audio_file, language, device, text_file = sys.argv[1:]
    recognizer = load_transcriber(device)
    heard, _ = recognizer.transcribe(audio_file, language=language or None, beam_size=5,
                                     vad_filter=False, condition_on_previous_text=False)
    Path(text_file).write_text("".join(part.text for part in heard), encoding="utf-8")
