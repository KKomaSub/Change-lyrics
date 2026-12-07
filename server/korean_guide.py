"""Generate pronunciation and adapt it to a local vocal reference."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

RATE = 24000
HOP = 5.0
FRAME = int(RATE * HOP / 1000)
GUIDE_SEED = 414


def f0_track(audio, world):
    f0, times = world.dio(audio, RATE, f0_floor=65, f0_ceil=850, frame_period=HOP)
    return world.stonemask(audio, f0, times, RATE)


def speech_guide(text, style, models, speed, language="ko"):
    from supertonic import TTS
    engine = TTS(model_dir=models, auto_download=False, intra_op_num_threads=2, inter_op_num_threads=1)
    voice = engine.get_voice_style(style)
    signal, _ = engine.synthesize(text, voice_style=voice, lang=language, speed=speed)
    return np.asarray(signal).ravel(), engine.sample_rate


def convert_timbre(guide, reference, model_dir):
    import librosa
    import torch
    from openvoice.mel_processing import spectrogram_torch
    from openvoice.models import SynthesizerTrn

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(GUIDE_SEED)
    settings = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    data = settings["data"]
    rate = data["sampling_rate"]
    args = [data["filter_length"], rate, data["hop_length"], data["win_length"]]
    model = SynthesizerTrn(len(settings.get("symbols", [])), args[0] // 2 + 1,
                           n_speakers=data["n_speakers"], **settings["model"]).eval()
    weights = torch.load(model_dir / "checkpoint.pth", map_location="cpu", weights_only=True)["model"]
    status = model.load_state_dict(weights, strict=False)
    if status.missing_keys or status.unexpected_keys:
        raise ValueError("음색 모델과 체크포인트가 일치하지 않습니다.")
    del weights

    def spectrogram(samples):
        samples = librosa.resample(samples, orig_sr=RATE, target_sr=rate)
        return spectrogram_torch(torch.tensor(samples, dtype=torch.float32)[None], *args, center=False)

    with torch.inference_mode():
        guide_spec = spectrogram(guide)
        source_voice = model.ref_enc(guide_spec.transpose(1, 2)).unsqueeze(-1)
        target_voice = model.ref_enc(spectrogram(reference).transpose(1, 2)).unsqueeze(-1)
        converted = model.voice_conversion(
            guide_spec, torch.tensor([guide_spec.size(-1)]),
            sid_src=source_voice, sid_tgt=target_voice, tau=0.3,
        )[0][0, 0].cpu().numpy().astype(np.float64)
    return librosa.resample(converted, orig_sr=rate, target_sr=RATE)


def analyze_guide(guide, world):
    guide = np.ascontiguousarray(guide, dtype=np.float64)
    energy = np.flatnonzero(abs(guide) > max(np.max(abs(guide)) * 0.018, 1e-6))
    if not len(energy):
        raise ValueError("가사 발음 음원을 생성하지 못했습니다.")
    guide = guide[max(0, energy[0] - 3 * FRAME):energy[-1] + 10 * FRAME]
    f0 = f0_track(guide, world)
    times = np.arange(len(f0)) * HOP / 1000
    spectrum = world.cheaptrick(guide, f0, times, RATE, f0_floor=65)
    aperiodic = world.d4c(guide, f0, times, RATE, fft_size=(spectrum.shape[1] - 1) * 2)
    return f0, spectrum, aperiodic


def pronunciation_frames(speech, timbre, color_weight):
    pitch, spectrum, aperiodic = speech
    _, color, _ = timbre
    indexes = np.rint(np.linspace(0, len(color) - 1, len(spectrum))).astype(int)
    aligned = color[indexes]
    color_energy = np.maximum(aligned.mean(axis=1, keepdims=True), 1e-9)
    aligned *= spectrum.mean(axis=1, keepdims=True) / color_energy
    # Borrow the reference tone without overwriting the guide's vowel and
    # consonant timing or its aperiodic excitation.
    envelope = np.exp((1 - color_weight) * np.log(np.maximum(spectrum, 1e-12))
                      + color_weight * np.log(np.maximum(aligned, 1e-12)))
    return pitch, envelope, aperiodic


def follow_melody(analysis, original_pitch, length, world):
    f0, spectrum, aperiodic = analysis
    if not np.any(f0 > 0):
        raise ValueError("생성한 음원에서 모음 구간을 찾지 못했습니다.")

    notes = np.flatnonzero(original_pitch > 0)
    start = max(0, int(notes[0]) - 8)
    finish = min(len(original_pitch), int(notes[-1]) + 17)
    frames = finish - start
    voiced = f0 > 0
    consonant_stretch = min(1.0, frames / len(f0))
    vowel_stretch = (frames - np.sum(~voiced) * consonant_stretch) / np.sum(voiced)
    clock = np.cumsum(np.r_[0.0, np.where(voiced, vowel_stretch, consonant_stretch)])
    index = np.interp(np.arange(frames) + 0.5, clock, np.arange(len(clock))) - 0.5
    index = np.clip(index, 0, len(f0) - 1)
    lower = index.astype(int)
    upper = np.minimum(lower + 1, len(f0) - 1)
    blend = (index - lower)[:, None]
    output_pitch = np.interp(np.arange(start, finish), notes, original_pitch[notes])
    output_pitch[~voiced[np.round(index).astype(int)]] = 0
    out = world.synthesize(
        np.ascontiguousarray(output_pitch),
        np.ascontiguousarray(spectrum[lower] * (1 - blend) + spectrum[upper] * blend),
        np.ascontiguousarray(aperiodic[lower] * (1 - blend) + aperiodic[upper] * blend),
        RATE, frame_period=HOP,
    )
    result = np.zeros(length, dtype=np.float64)
    count = min(len(out), length - start * FRAME)
    if count > 0:
        result[start * FRAME:start * FRAME + count] = out[:count]
    return result


def generate(reference_file, output_file, text, asset_dir, speed=1.05, language="ko"):
    import librosa
    import pyworld

    np.random.seed(GUIDE_SEED)
    reference, _ = librosa.load(reference_file, sr=RATE, mono=True, dtype=np.float64)
    original_pitch = f0_track(reference, pyworld)
    notes = original_pitch[original_pitch > 0]
    if len(notes) < 16:
        raise ValueError("원본 보컬의 음정을 충분히 찾을 수 없습니다.")
    style = "F1" if np.median(notes) >= 175 else "M1"
    guide, guide_rate = speech_guide(text, style, asset_dir / "supertonic", speed, language)
    if guide_rate != RATE:
        guide = librosa.resample(guide, orig_sr=guide_rate, target_sr=RATE)
    converted = convert_timbre(guide, reference, asset_dir / "openvoice-model" / "converter")
    speech = analyze_guide(guide, pyworld)
    timbre = analyze_guide(converted, pyworld)
    # Use the speech guide's articulation for both languages. English gets
    # more of the converted spectral color while retaining its speech timing.
    weight = .75 if language == "en" else .50
    clear_frames = pronunciation_frames(speech, timbre, weight) if np.any(speech[0] > 0) else timbre
    result = follow_melody(clear_frames, original_pitch, len(reference), pyworld)
    sf.write(output_file, result, RATE, subtype="FLOAT")
    if clear_frames is not timbre and np.any(timbre[0] > 0):
        standard = follow_melody(timbre, original_pitch, len(reference), pyworld)
        sf.write(output_file.with_stem(output_file.stem + "-standard"), standard, RATE, subtype="FLOAT")


if __name__ == "__main__":
    reference, output, text_file, assets = map(Path, sys.argv[1:5])
    sys.path.insert(0, str(assets / "openvoice-src"))
    generate(reference, output, text_file.read_text(encoding="utf-8"), assets, language=sys.argv[5])
