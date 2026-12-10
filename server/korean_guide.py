"""Generate pronunciation and adapt it to a local vocal reference."""
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
import soundfile as sf

RATE = 24000
HOP = 5.0
FRAME = int(RATE * HOP / 1000)
GUIDE_SEED = 414
CONNECTED_GUIDE_SPEED = .73
SHORT_INFINITIVE = re.compile(r"\bto[ \t]+(be|do|go|get|let|put|run|say|see|set|sit|try|use)\b", re.I)


def f0_track(audio, world):
    f0, times = world.dio(audio, RATE, f0_floor=65, f0_ceil=850, frame_period=HOP)
    return world.stonemask(audio, f0, times, RATE)


def english_parts(text):
    separate = []
    paired = []

    def append_text(part):
        part = part.strip()
        if not part:
            return
        if separate and not any(c.isalnum() for c in part):
            separate[-1] += part
            paired[-1] += part
        else:
            separate.append(part)
            paired.append(part)

    end = 0
    for match in SHORT_INFINITIVE.finditer(text):
        append_text(text[end:match.start()])
        separate.extend((text[match.start():match.start(1)].strip(), match[1]))
        paired.append(match[0])
        end = match.end()
    append_text(text[end:])
    return separate, paired


def speech_guides(text, style, models, speed, language):
    from onnxruntime import disable_telemetry_events
    from supertonic import TTS
    import librosa

    disable_telemetry_events()
    engine = TTS(model_dir=models, auto_download=False, intra_op_num_threads=2, inter_op_num_threads=1)
    voice = engine.get_voice_style(style)
    if language == "ko":
        if not engine.is_multilingual:
            raise ValueError("한국어를 지원하는 Supertonic 모델이 필요합니다.")
        # Keep Hangul and the model's native Korean pronunciation rules.
        text = unicodedata.normalize("NFKC", text)
        korean = []
        for pace in (speed, min(speed, .82)):
            np.random.seed(GUIDE_SEED)
            signal, _ = engine.synthesize(text, voice_style=voice, lang="ko", speed=pace)
            korean.append(librosa.resample(np.asarray(signal).ravel().astype(np.float64),
                                           orig_sr=engine.sample_rate, target_sr=RATE))
        return korean
    separate, paired = english_parts(text) if language == "en" else ([text], [text])
    if len(separate) == 1:
        signal, _ = engine.synthesize(text, voice_style=voice, lang=language, speed=speed)
        return [librosa.resample(np.asarray(signal).ravel(), orig_sr=engine.sample_rate, target_sr=RATE)]

    np.random.seed(GUIDE_SEED)
    signal, _ = engine.synthesize(text, voice_style=voice, lang=language,
                                  speed=min(speed, CONNECTED_GUIDE_SPEED))
    connected = librosa.resample(np.asarray(signal).ravel().astype(np.float64),
                                 orig_sr=engine.sample_rate, target_sr=RATE)
    cache = {}
    guides = []
    for parts in (separate, paired):
        chunks = []
        for part in parts:
            if part not in cache:
                np.random.seed(GUIDE_SEED)
                signal, _ = engine.synthesize(part, voice_style=voice, lang=language, speed=speed)
                wave = librosa.resample(np.asarray(signal).ravel().astype(np.float64),
                                        orig_sr=engine.sample_rate, target_sr=RATE)
                active_samples = np.flatnonzero(np.abs(wave) > np.max(np.abs(wave)) * .012)
                if not len(active_samples):
                    raise ValueError("영어 구절의 발음 음원을 생성하지 못했습니다.")
                start = max(0, active_samples[0] - FRAME)
                stop = active_samples[-1] + 2 * FRAME
                cache[part] = np.pad(wave[start:stop], (0, round(.027 * RATE)))
            chunks.append(cache[part])
        guides.append(np.concatenate(chunks))
    guides.append(connected)
    return guides


def convert_timbres(guides, reference, model_dir):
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

    converted_guides = []
    with torch.inference_mode():
        target_voice = model.ref_enc(spectrogram(reference).transpose(1, 2)).unsqueeze(-1)
        noise_state = torch.get_rng_state()
        for guide in guides:
            guide_spec = spectrogram(guide)
            source_voice = model.ref_enc(guide_spec.transpose(1, 2)).unsqueeze(-1)
            torch.set_rng_state(noise_state)
            converted = model.voice_conversion(
                guide_spec, torch.tensor([guide_spec.size(-1)]),
                sid_src=source_voice, sid_tgt=target_voice, tau=0.3,
            )[0][0, 0].cpu().numpy().astype(np.float64)
            converted_guides.append(librosa.resample(converted, orig_sr=rate, target_sr=RATE))
    return converted_guides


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


def melody_span(original_pitch):
    notes = np.flatnonzero(original_pitch > 0)
    return notes, max(0, int(notes[0]) - 8), min(len(original_pitch), int(notes[-1]) + 17)


def trim_waveform_guide(guide):
    active = np.flatnonzero(abs(guide) > max(np.max(abs(guide)) * .012, 1e-6))
    if len(active):
        return np.ascontiguousarray(guide[max(0, active[0] - 5 * FRAME):active[-1] + 10 * FRAME],
                                    dtype=np.float64)
    return None


def waveform_melody(guide, original_pitch, length, world, preserve_consonants, anchors=None,
                    articulate_words=False, *, native_korean=False):
    from parselmouth import Sound
    from parselmouth.praat import call
    from scipy.ndimage import binary_closing, gaussian_filter1d

    guide = trim_waveform_guide(guide)
    if guide is None:
        return None
    manipulation = call(Sound(guide, RATE), "To Manipulation", .01, 65., 850.)
    pitch = call(manipulation, "Extract pitch tier")
    if not call(pitch, "Get number of points"):
        return None
    duration = call(manipulation, "Extract duration tier")

    notes, start, finish = melody_span(original_pitch)
    frame_duration = HOP / 1000
    target = (finish - start) * frame_duration
    f0 = f0_track(guide, world)
    source_time = np.linspace(0, len(guide) / RATE, len(f0))
    ratio = target / source_time[-1]
    stretch = np.full_like(source_time, ratio)
    if preserve_consonants and ratio > 1:
        voiced = gaussian_filter1d(binary_closing(f0 > 0, iterations=2).astype(float), 1.6)
        voiced_duration = np.trapz(voiced, source_time)
        if voiced_duration > 0:
            unvoiced = (1 + ratio) / 2
            stretch = unvoiced + voiced * (target - unvoiced * source_time[-1]) / voiced_duration

    # Express the reference melody in the guide's clock before PSOLA stretches it.
    steps = np.diff(source_time) * (stretch[1:] + stretch[:-1]) / 2
    new_time = np.r_[0., np.cumsum(steps)]
    if anchors is not None:
        from scipy.interpolate import PchipInterpolator

        guide_onsets, song_onsets = anchors
        source = np.r_[0., guide_onsets, source_time[-1]]
        destination = np.r_[0., song_onsets - start * frame_duration, target]
        gaps = np.diff(source)
        lengths = np.diff(destination)
        if np.any(gaps < .035) or np.any(lengths < .10):
            return None
        local_rates = lengths / gaps
        if np.any(local_rates < .3) or np.any(local_rates > 9):
            return None
        new_time = PchipInterpolator(source, destination)(source_time)
        if articulate_words:
            from rhythm import articulate_timing
            new_time = articulate_timing(source_time, f0 > 0, source, destination, new_time,
                                         native_korean=native_korean)
        stretch = np.maximum(.25, np.gradient(new_time, source_time))
    target_pitch = np.interp(start + new_time / frame_duration, notes, original_pitch[notes])
    call(pitch, "Remove points between", 0, source_time[-1])
    for time, frequency, factor in zip(source_time, target_pitch, stretch):
        call(pitch, "Add point", time, frequency)
        call(duration, "Add point", time, factor)
    call([pitch, manipulation], "Replace pitch tier")
    call([duration, manipulation], "Replace duration tier")

    samples = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    offset = start * FRAME
    count = min(length - offset, len(samples), round(target * RATE))
    output = np.zeros(length, dtype=np.float64)
    output[offset:offset + count] = samples[:count]
    return output


def follow_melody(analysis, original_pitch, length, world):
    f0, spectrum, aperiodic = analysis
    if not np.any(f0 > 0):
        raise ValueError("생성한 음원에서 모음 구간을 찾지 못했습니다.")

    notes, start, finish = melody_span(original_pitch)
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


KOREAN_TAKES = ("native-consonants", "native-timed", "native-wave", "native-spectrum")


def native_korean_takes(guides, reference, notes, output, original, wanted, world):
    from rhythm import rhythm_anchors
    from synthesis import HANGUL, load_transcriber

    original, wanted = (unicodedata.normalize("NFKC", text) for text in (original, wanted))
    aligner = load_transcriber("cpu") if HANGUL.search(original) else None
    length = len(reference)
    for number, guide in enumerate(guides):
        trimmed = trim_waveform_guide(guide)
        if trimmed is None:
            continue
        if aligner is not None:
            anchors = rhythm_anchors(reference, trimmed, original, wanted, RATE, FRAME, "ko", model=aligner)
            if anchors is not None:
                native = waveform_melody(guide, notes, length, world, True, anchors=anchors,
                                         articulate_words=True, native_korean=True)
                if native is not None:
                    sf.write(output.with_stem(f"{output.stem}-native-consonants-{number}"), native, RATE,
                             subtype="FLOAT")
                timed = waveform_melody(guide, notes, length, world, True, anchors=anchors,
                                        articulate_words=True)
                if timed is not None:
                    sf.write(output.with_stem(f"{output.stem}-native-timed-{number}"), timed, RATE,
                             subtype="FLOAT")
        waveform = waveform_melody(guide, notes, length, world, True)
        if waveform is not None:
            sf.write(output.with_stem(f"{output.stem}-native-wave-{number}"), waveform, RATE, subtype="FLOAT")
        analysis = analyze_guide(guide, world)
        if np.any(analysis[0] > 0):
            spectrum = follow_melody(analysis, notes, length, world)
            sf.write(output.with_stem(f"{output.stem}-native-spectrum-{number}"), spectrum, RATE,
                     subtype="FLOAT")


def generate(reference_file, output_file, text, asset_dir, speed=1.05, language="ko", original_text=""):
    import librosa
    import pyworld

    np.random.seed(GUIDE_SEED)
    channels, _ = librosa.load(reference_file, sr=RATE, mono=False, dtype=np.float64)
    channels = np.atleast_2d(channels).T
    reference = np.ascontiguousarray(channels.mean(axis=1))
    original_pitch = f0_track(reference, pyworld)
    notes = original_pitch[original_pitch > 0]
    if len(notes) < 16:
        raise ValueError("원본 보컬의 음정을 충분히 찾을 수 없습니다.")
    style = "F1" if np.median(notes) >= 175 else "M1"
    guides = speech_guides(text, style, asset_dir / "supertonic", speed, language)
    if language == "ko":
        native_korean_takes(guides, reference, original_pitch, output_file, original_text, text, pyworld)
        return
    colors = convert_timbres(guides, reference, asset_dir / "openvoice-model" / "converter")
    outputs = [output_file, output_file.with_stem(output_file.stem + "-paired")]
    waveform_outputs = [path.with_stem(path.stem + "-wave") for path in outputs]
    waveform_outputs.append(output_file.with_stem(output_file.stem + "-connected"))
    timed_guide = None
    if len(guides) > 1:
        if original_text:
            from rhythm import rhythm_anchors

            try:
                # Seed-VC can perform the timbre conversion directly. Start
                # from one connected utterance without a first conversion.
                if os.getenv("LYRIC_SINGER_MODEL_DIR"):
                    connected = trim_waveform_guide(guides[-1])
                    source_anchors = (rhythm_anchors(reference, connected, original_text, text, RATE, FRAME)
                                      if connected is not None else None)
                    if source_anchors is not None:
                        phrase = waveform_melody(guides[-1], original_pitch, len(reference), pyworld,
                                                 preserve_consonants=True, anchors=source_anchors,
                                                 articulate_words=True)
                        if phrase is not None:
                            path = output_file.with_stem(output_file.stem + "-continuous")
                            sf.write(path, phrase, RATE, subtype="FLOAT")
                spoken_guide = trim_waveform_guide(colors[-1])
                anchors = (rhythm_anchors(reference, spoken_guide, original_text, text, RATE, FRAME)
                           if spoken_guide is not None else None)
                if anchors is not None:
                    articulated = waveform_melody(colors[-1], original_pitch, len(reference), pyworld,
                                                   preserve_consonants=False, anchors=anchors,
                                                   articulate_words=True)
                    if articulated is not None:
                        timed_guide = articulated
                        path = output_file.with_stem(output_file.stem + "-rhythm-clear")
                        sf.write(path, articulated, RATE, subtype="FLOAT")
                    waveform = waveform_melody(colors[-1], original_pitch, len(reference), pyworld,
                                               preserve_consonants=False, anchors=anchors)
                    if waveform is not None:
                        path = output_file.with_stem(output_file.stem + "-rhythm")
                        sf.write(path, waveform, RATE, subtype="FLOAT")
            except (ImportError, RuntimeError, ValueError) as exc:
                print(f"원곡 박자 분석 실패: {exc}", file=sys.stderr, flush=True)
        for index, (color, path) in enumerate(zip(colors, waveform_outputs)):
            try:
                waveform = waveform_melody(color, original_pitch, len(reference), pyworld,
                                           preserve_consonants=index == 0)
                if waveform is not None:
                    if index == len(colors) - 1 and timed_guide is None:
                        timed_guide = waveform
                    sf.write(path, waveform, RATE, subtype="FLOAT")
            except (ImportError, RuntimeError, ValueError) as exc:
                print(f"보컬 파형 합성 실패: {exc}", file=sys.stderr, flush=True)
    weight = .75 if language == "en" else .50
    for guide, color, path in zip(guides, colors, outputs):
        speech = analyze_guide(guide, pyworld)
        timbre = analyze_guide(color, pyworld)
        clear_frames = pronunciation_frames(speech, timbre, weight) if np.any(speech[0] > 0) else timbre
        result = follow_melody(clear_frames, original_pitch, len(reference), pyworld)
        sf.write(path, result, RATE, subtype="FLOAT")
        if timed_guide is None:
            timed_guide = result
        if len(guides) == 1 and clear_frames is not timbre and np.any(timbre[0] > 0):
            standard = follow_melody(timbre, original_pitch, len(reference), pyworld)
            sf.write(path.with_stem(path.stem + "-standard"), standard, RATE, subtype="FLOAT")

    if timed_guide is not None:
        from singer import singer_vowels

        try:
            recorded = singer_vowels(timed_guide, channels, original_pitch, pyworld)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            print(f"원곡 음색 분석 실패: {exc}", file=sys.stderr, flush=True)
            return
        if recorded is not None:
            sf.write(output_file.with_stem(output_file.stem + "-singer"), recorded, RATE, subtype="FLOAT")


if __name__ == "__main__":
    reference, output, text_file, assets = map(Path, sys.argv[1:5])
    sys.path.insert(0, str(assets / "openvoice-src"))
    original = Path(sys.argv[6]).read_text(encoding="utf-8") if len(sys.argv) > 6 else ""
    generate(reference, output, text_file.read_text(encoding="utf-8"), assets, language=sys.argv[5],
             original_text=original)
