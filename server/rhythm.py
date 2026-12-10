"""Find vocal onsets for matching a short English line to a Korean reference."""
import re

import numpy as np


def english_word_offsets(text):
    import cmudict

    words = re.findall(r"[a-z]+(?:['’][a-z]+)*", text.lower())
    dictionary = cmudict.dict()
    offsets = [0]
    for word in words:
        pronunciations = dictionary.get(word.replace("’", "'"))
        if not pronunciations:
            return None
        counts = {sum(phone[-1].isdigit() for phone in phones) for phones in pronunciations}
        if len(counts) != 1 or not min(counts):
            return None
        offsets.append(offsets[-1] + counts.pop())
    return offsets


def aligned_starts(model, samples, sample_rate, text, language):
    from math import gcd
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    from scipy.signal import resample_poly

    target_rate = model.feature_extractor.sampling_rate
    divisor = gcd(sample_rate, target_rate)
    audio = resample_poly(samples, target_rate // divisor, sample_rate // divisor).astype(np.float32)
    features = pad_or_trim(model.feature_extractor(audio))
    encoded = model.encode(features)
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual,
                          task="transcribe", language=language)
    tokens = tokenizer.encode(" " + text)
    frames = round(len(audio) / model.feature_extractor.hop_length)
    aligned = model.find_alignment(tokenizer, [tokens], encoded, frames)
    return np.asarray([item["start"] for item in aligned[0]], dtype=np.float64)


def acoustic_onsets(samples, sample_rate, hop):
    import librosa
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    spectrum = np.abs(librosa.stft(samples, n_fft=512, win_length=480, hop_length=hop))
    level = np.sqrt(np.mean(spectrum ** 2, axis=0))
    log_level = np.log(np.maximum(level, max(np.quantile(level, .1), 1e-5)))
    rise = np.maximum(0, np.gradient(gaussian_filter1d(log_level, 2.4)))
    flux = librosa.onset.onset_strength(y=samples, sr=sample_rate, hop_length=hop,
                                       n_fft=768, lag=2, max_size=3)
    flux = gaussian_filter1d(flux, 1.5)
    salience = .55 * rise / max(rise.max(), 1e-5) + .45 * flux / max(flux.max(), 1e-5)
    peaks, _ = find_peaks(salience, distance=round(.11 * sample_rate / hop), prominence=.065)
    return peaks * hop / sample_rate, salience[peaks]


def snap_onsets(rough, peaks, salience):
    """Refine rough syllable positions without assigning the same peak twice."""
    if len(peaks) < len(rough):
        return None
    centers = rough + .10
    windows = (peaks[None, :] >= centers[:, None] - .22) & (peaks[None, :] <= centers[:, None] + .28)
    scores = np.where(windows, salience[None, :] - 1.65 * np.abs(peaks[None, :] - centers[:, None]),
                      -np.inf)
    parent = np.full(scores.shape, -1, dtype=int)
    for i in range(1, len(rough)):
        for j, time in enumerate(peaks):
            earlier = np.flatnonzero(peaks <= time - .13)
            if len(earlier):
                best = earlier[np.argmax(scores[i - 1, earlier])]
                scores[i, j] += scores[i - 1, best]
                parent[i, j] = best
            else:
                scores[i, j] = -np.inf

    j = int(np.argmax(scores[-1]))
    if not np.isfinite(scores[-1, j]):
        return None
    selected = np.empty(len(rough))
    for i in reversed(range(len(rough))):
        selected[i] = peaks[j]
        j = parent[i, j]
    return selected


def rhythm_anchors(reference, guide, original, wanted, sample_rate, hop, language="en", *, model=None):
    from synthesis import load_transcriber

    syllables = re.findall(r"[가-힣]", original)
    if len(syllables) < 3 or sum(c.isalnum() for c in original) != len(syllables):
        return None
    if max(len(reference), len(guide)) > 29 * sample_rate:
        return None
    if language == "ko":
        target_syllables = re.findall(r"[가-힣]", wanted)
        if len(target_syllables) != len(syllables) or sum(c.isalnum() for c in wanted) != len(target_syllables):
            return None
        guide_text = " ".join(target_syllables)
        offsets = list(range(len(syllables) + 1))
    else:
        guide_text = wanted
        offsets = english_word_offsets(wanted)
        if not offsets or len(offsets) < 4 or offsets[-1] != len(syllables):
            return None

    if model is None:
        model = load_transcriber("cpu")
    original_starts = aligned_starts(model, reference, sample_rate, " ".join(syllables), "ko")
    guide_starts = aligned_starts(model, guide, sample_rate, guide_text, language)
    if len(original_starts) != len(syllables) or len(guide_starts) != len(offsets) - 1:
        return None
    if np.any(np.diff(original_starts) < .05) or np.any(np.diff(guide_starts) < .035):
        return None

    peaks, salience = acoustic_onsets(reference, sample_rate, hop)
    tuned = snap_onsets(original_starts[1:], peaks, salience)
    if tuned is None:
        return None
    target = tuned[np.asarray(offsets[1:-1]) - 1]
    return guide_starts[1:], target


def articulate_timing(seconds, voiced, source, destination, smooth_mapping, *, native_korean=False):
    """Give held vowels more of each beat while keeping the word anchors."""
    from scipy.integrate import cumulative_trapezoid
    from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter1d

    voiced = binary_closing(voiced, iterations=1)
    distance = distance_transform_edt(np.r_[False, voiced, False])[1:-1]
    vowel = gaussian_filter1d(np.clip((distance - 1) / 3, 0, 1), 1.4)
    mapping = np.empty_like(seconds)
    consonant_limit, smooth_share = (1.18, .17) if native_korean else (1.3, .30)

    for left, right, entry, exit in zip(source[:-1], source[1:], destination[:-1], destination[1:]):
        inside = (seconds >= left) & (seconds <= right)
        ticks = np.r_[left, seconds[(seconds > left) & (seconds < right)], right]
        core = np.interp(ticks, seconds, vowel)
        area = cumulative_trapezoid(core, ticks, initial=0)
        ratio = (exit - entry) / (right - left)
        base = min(ratio, consonant_limit)
        if area[-1] < .012:
            mapped = entry + ratio * (ticks - left)
        else:
            remaining = exit - entry - base * (right - left)
            mapped = entry + base * (ticks - left) + remaining * area / area[-1]
        mapping[inside] = np.interp(seconds[inside], ticks, mapped)
    return smooth_share * smooth_mapping + (1 - smooth_share) * mapping
