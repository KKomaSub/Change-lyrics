"""Convert a timed vocal take using only locally installed CPU models."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def convert(assets, guide, reference, output):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
                      CUDA_VISIBLE_DEVICES="", DO_NOT_TRACK="1")
    import torch

    torch.manual_seed(414)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    sys.path.insert(0, str(assets / "seed-vc"))
    import inference

    inference.main(SimpleNamespace(
        source=str(guide), target=str(reference), output=str(output.parent), result=str(output),
        assets=str(assets), checkpoint=str(assets / "Seed-VC" /
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"),
        config=str(assets / "seed-vc/configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"),
        f0_condition=True, auto_f0_adjust=False, semi_tone_shift=0, fp16=False,
        length_adjust=1.0, inference_cfg_rate=.7, diffusion_steps=30,
    ))


def process_line(assets, work):
    import json
    import numpy as np
    import soundfile as sf
    import torch
    from singer_reference import FinalVoiceCheck, SingerReference, singer_boundaries

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    matcher = SingerReference(assets)
    reference, rate = sf.read(work / "reference.wav", dtype="float32", always_2d=True)
    guide, _ = sf.read(work / "guide.wav", dtype="float32", always_2d=True)
    context = []
    for name in ("before", "after"):
        path = work / (name + ".wav")
        audio = sf.read(path, dtype="float32", always_2d=True)[0] if path.exists() else reference[:0]
        context.append(audio)
    profiles = FinalVoiceCheck(assets, reference, guide, rate)
    boundaries = singer_boundaries(reference, rate, profiles.profiles)
    (work / "singer-boundaries.json").write_text(json.dumps(boundaries))
    if boundaries:
        signal = convert_turns(assets, work, guide, reference, rate, boundaries)
    else:
        def same_singer(chunk):
            scores = profiles.scores(chunk)
            return scores is not None and scores[1] >= .78

        prompt = matcher.prompt(reference, *context, rate, matches=same_singer)
        sf.write(work / "prompt.wav", prompt, rate, subtype="FLOAT")
        signal = converted_take(assets, work / "guide.wav", work / "prompt.wav",
                                work / "converted.wav", len(guide))
    sf.write(work / "converted.wav", signal, rate, subtype="FLOAT")
    voice = matcher.embedding(reference[:15 * rate], rate)
    baseline = matcher.embedding(guide[:15 * rate], rate)
    ranked = []
    if voice is not None and baseline is not None:
        threshold = float(voice @ baseline)
        for name, take in vocal_takes(signal, guide, rate, work):
            profile = matcher.embedding(take[:15 * rate], rate)
            if profile is not None and (boundaries or float(voice @ profile) > threshold):
                sf.write(work / name, take, rate, subtype="FLOAT")
                ranked.append((float(voice @ profile), name))
    ranked.sort(reverse=True)
    (work / "takes.json").write_text(json.dumps([name for _, name in ranked]))


def converted_take(assets, guide, reference, output, length):
    import numpy as np
    import soundfile as sf

    convert(assets, guide, reference, output)
    signal, _ = sf.read(output, dtype="float32", always_2d=True)
    if abs(len(signal) - length) > 1024:
        raise ValueError("변환된 보컬과 원곡의 길이가 다릅니다.")
    return np.pad(signal[:length], ((0, max(0, length - len(signal))), (0, 0)))


def convert_turns(assets, work, guide, reference, rate, boundaries):
    import numpy as np
    import soundfile as sf

    length = len(guide)
    output = np.zeros((length, 1), dtype="float32")
    fade = round(.03 * rate)
    points = [0, *boundaries, length]
    guide_path = work / "turn-guide.wav"
    reference_path = work / "turn-reference.wav"
    for start, stop in zip(points, points[1:]):
        left, right = max(0, start - fade), min(length, stop + fade)
        sf.write(guide_path, guide[left:right], rate, subtype="FLOAT")
        sf.write(reference_path, reference[start:stop], rate, subtype="FLOAT")
        turn = converted_take(assets, guide_path, reference_path, work / "turn-converted.wav", right - left)
        if left:
            turn[:2 * fade] *= np.linspace(0, 1, 2 * fade)[:, None]
        if right < length:
            turn[-2 * fade:] *= np.linspace(1, 0, 2 * fade)[:, None]
        output[left:right] += turn
    return output


def unclear_word_span(work, length, rate):
    """Locate the words whose transcription changed during voice conversion."""
    from difflib import SequenceMatcher
    import numpy as np
    from synthesis import comparable_lyrics, load_transcriber

    language = (work / "language.txt").read_text().strip() or None
    model = load_transcriber("cpu")

    def words(filename):
        result, _ = model.transcribe(str(work / filename), language=language, beam_size=5,
                                     word_timestamps=True, vad_filter=False, condition_on_previous_text=False)
        return [w for segment in result for w in segment.words if comparable_lyrics(w.word)]

    guide_words = words("guide.wav")
    converted_words = words("converted.wav")
    if not guide_words or not converted_words:
        return None
    matcher = SequenceMatcher(None, [comparable_lyrics(w.word) for w in guide_words],
                              [comparable_lyrics(w.word) for w in converted_words], autojunk=False)
    spans = [(i, j) for tag, i, j, _, _ in matcher.get_opcodes() if tag != "equal"]
    if not spans:
        return None
    times = np.arange(length) / rate
    mask = np.zeros(length)
    for i, j in spans:
        left = guide_words[min(i, len(guide_words) - 1)].start - .15
        last_word = min(len(guide_words) - 1, max(i, j - 1))
        right = guide_words[last_word].end + .12
        weight = np.minimum((times - left) / .08, (right - times) / .08)
        mask = np.maximum(mask, np.clip(weight, 0, 1))
    return mask[:, None]


def spectral_diction(signal, guide, rate):
    """Transfer upper-band detail while keeping the converted voice's phase."""
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from scipy.signal import istft, stft

    # Equalize spectral envelopes without summing two differently pitched
    # waveforms during vowels. Smooth over neighboring bins and frames to
    # avoid boosting individual harmonics and gaps in the model's spectrum.
    window = min(2048, len(signal))
    overlap = window * 3 // 4
    frequencies, _, converted = stft(signal[:, 0], fs=rate, nperseg=window, noverlap=overlap)
    _, _, articulation = stft(guide.mean(axis=1), fs=rate, nperseg=window, noverlap=overlap)
    converted_power = gaussian_filter(abs(converted) ** 2, (3, 1.3))
    guide_power = gaussian_filter(abs(articulation) ** 2, (3, 1.3))
    ratio = .5 * np.log((guide_power + 1e-8) / (converted_power + 1e-8))
    band = (1 - np.exp(-(frequencies / 800) ** 4)) * np.exp(-(frequencies / 11000) ** 3)
    shaped = converted * np.exp(band[:, None] * np.clip(ratio, -1.8, 1.8))
    _, audio = istft(shaped, fs=rate, nperseg=window, noverlap=overlap)
    return audio[:len(signal), None].astype('float32')


def vocal_takes(signal, guide, rate, work):
    from scipy.signal import butter, sosfiltfilt
    from synthesis import active_level

    yield "neural.wav", signal
    guide = guide * (active_level(signal, rate) / max(active_level(guide, rate), 1e-8))
    # Keep the new singer's lower harmonics. Restore diction from the timed
    # guide only in upper bands, with extra emphasis on any mistranscribed words.
    yield "spectral-diction.wav", spectral_diction(signal, guide, rate)
    span = unclear_word_span(work, len(guide), rate)
    if span is not None:
        high = butter(3, 700, btype="highpass", fs=rate, output="sos")
        detail = sosfiltfilt(high, guide - signal, axis=0)
        yield "word-detail.wav", (signal + (.35 + .65 * span) * detail).astype("float32")
    for cutoff in (1600, 900):
        high = butter(3, cutoff, btype="highpass", fs=rate, output="sos")
        detail = sosfiltfilt(high, guide - signal, axis=0).astype("float32")
        for amount in (.65, 1.):
            yield f"articulation-{cutoff}-{amount}.wav", signal + amount * detail


if __name__ == "__main__":
    process_line(*(Path(arg).resolve() for arg in sys.argv[1:]))
