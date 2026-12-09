"""Reduce excess roughness in sustained pitched vowels."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, resample_poly, stft


def fundamental(audio, rate):
    import pyworld
    from math import gcd

    divisor = gcd(rate, 16000)
    mono = resample_poly(audio.mean(axis=1), 16000 // divisor, rate // divisor).astype('float64')
    notes, times = pyworld.dio(mono, 16000, f0_floor=65, f0_ceil=850, frame_period=5)
    return pyworld.stonemask(mono, notes, times, 16000), times


def smooth_vowel_cycles(vocal, guide, reference, rate):
    """Average adjacent pitch periods within shared, voiced notes."""
    if len(vocal) < rate // 4:
        return vocal
    pitch, times = fundamental(vocal, rate)
    reference_pitch, _ = fundamental(reference, rate)
    guide_pitch, _ = fundamental(guide, rate)
    pitch_ratio = np.maximum(pitch, 1) / np.maximum(reference_pitch, 1)
    voiced = (pitch > 65) & (reference_pitch > 65) & (guide_pitch > 65)
    voiced &= abs(np.log2(pitch_ratio)) < .22
    if not voiced.any():
        return vocal

    samples = np.arange(len(vocal))
    phase = np.cumsum(np.interp(samples / rate, times, np.maximum(pitch, 70))) / rate
    # Fade in on sustained vowels and keep stops and breaths outside the average.
    envelope = np.clip(1.8 * gaussian_filter1d(voiced.astype(float), 2) - .8, 0, 1)
    wet = np.interp(samples / rate, times, envelope)
    total = vocal.astype('float64')
    weights = np.ones(len(vocal))
    for periods in (-2, -1, 1, 2):
        shifted_phase = phase + periods
        shifted = np.interp(shifted_phase, phase, samples)
        valid = (shifted_phase >= phase[0]) & (shifted_phase <= phase[-1])
        weight = np.interp(shifted, samples, wet) * valid / (1 + .45 * abs(periods))
        aligned = np.column_stack([np.interp(shifted, samples, channel) for channel in vocal.T])
        total += weight[:, None] * aligned
        weights += weight
    periodic = total / weights[:, None]
    return (vocal + .92 * wet[:, None] * (periodic - vocal)).astype(vocal.dtype)


def clear_vowels(vocal, guide, reference, rate):
    if len(vocal) < rate // 4:
        return vocal
    window = min(round(3072 * rate / 44100), len(vocal))
    overlap = window * 3 // 4
    frequencies, times, spectrum = stft(vocal.T, fs=rate, nperseg=window, noverlap=overlap)

    def notes_at_frames(audio):
        notes, ticks = fundamental(audio, rate)
        return np.interp(times, ticks, notes)

    pitch = notes_at_frames(vocal)
    expected_note = notes_at_frames(reference)
    ratio = np.maximum(pitch, 1) / np.maximum(expected_note, 1)
    voiced = (pitch > 70) & (notes_at_frames(guide) > 70) & (expected_note > 70)
    voiced &= abs(np.log2(ratio)) < .18
    stability = np.clip(1 - abs(np.gradient(np.log(np.maximum(pitch, 70)))) * 24, 0, 1)
    wet = np.clip(1.4 * gaussian_filter1d(voiced.astype(float), 1.5) - .4, 0, 1) * stability
    # Smooth attenuation between harmonics of stable notes. Guide consonants,
    # note transitions, and the air band above the main vowel are left alone.
    hz = frequencies[:, None]
    f0 = np.maximum(pitch, 70)[None, :]
    distance = abs((hz + f0 / 2) % f0 - f0 / 2)
    width = 1.35 * rate / window + .004 * hz
    rejection = (1 - np.exp(-.5 * (distance / width) ** 4))
    rejection *= (1 - np.exp(-(hz / 290) ** 4)) * np.exp(-(hz / 6400) ** 3)
    _, audio = istft(spectrum * (1 - .72 * rejection * wet), fs=rate, nperseg=window, noverlap=overlap)
    return audio.T[:len(vocal)].astype(vocal.dtype)

def match_vowel_color(vocal, guide, reference, rate):
    """Match broad vowel resonance to the original singer's recording."""
    if len(vocal) < rate // 2:
        return vocal
    window = min(round(4096 * rate / 44100), len(vocal))
    overlap = window * 3 // 4
    frequencies, times, spectrum = stft(vocal.T, fs=rate, nperseg=window, noverlap=overlap)
    pitch, ticks = fundamental(vocal, rate)
    original_pitch, _ = fundamental(reference, rate)
    guide_pitch, _ = fundamental(guide, rate)
    interval = np.maximum(pitch, 1) / np.maximum(original_pitch, 1)
    voiced = (pitch > 65) & (original_pitch > 65) & (guide_pitch > 65)
    voiced &= abs(np.log2(interval)) < .22
    wet = np.interp(times, ticks, np.clip(1.65 * gaussian_filter1d(voiced.astype(float), 2) - .65, 0, 1))
    stable = wet > .75
    if np.count_nonzero(stable) < 5:
        return vocal

    _, _, recorded = stft(reference.T, fs=rate, nperseg=window, noverlap=overlap)
    width = 150 * window / rate

    def level(audio):
        power = np.mean(abs(audio[:, :, stable]) ** 2, axis=0)
        return gaussian_filter1d(.5 * np.log(power + 1e-8), width, axis=0)

    tilt = np.median(level(recorded) - level(spectrum), axis=1)
    body = (frequencies >= 250) & (frequencies <= 1000)
    tilt -= tilt[body].mean()
    band = (1 - np.exp(-(frequencies / 280) ** 4)) * np.exp(-(frequencies / 7600) ** 4)
    # Avoid boosting the noisy edge of a vowel as its tone is brought closer.
    gain = np.exp(np.clip(tilt, -.55, .10) * band)
    shaped = spectrum * (1 + wet[None, :] * (gain[:, None] - 1))
    _, audio = istft(shaped, fs=rate, nperseg=window, noverlap=overlap)
    matched = audio.T[:len(vocal)].astype(vocal.dtype)
    return smooth_vowel_cycles(matched, guide, reference, rate)


def restore_vowels(vocal, guide, reference, rate):
    """Rebuild stable vowels from the median waveform across adjacent periods."""
    from scipy.ndimage import median_filter

    if len(vocal) < rate // 3:
        return vocal
    pitch, ticks = fundamental(vocal, rate)
    reference_pitch, _ = fundamental(reference, rate)
    guide_pitch, _ = fundamental(guide, rate)
    ratio = np.maximum(1, pitch) / np.maximum(1, reference_pitch)
    voiced = (pitch > 70) & (guide_pitch > 70) & (reference_pitch > 70)
    voiced &= abs(np.log2(ratio)) < .22
    if np.count_nonzero(voiced) < 10:
        return vocal

    times = np.arange(len(vocal)) / rate
    phases = np.cumsum(np.interp(times, ticks, np.maximum(70., pitch))) / rate
    wet = np.clip(1.55 * gaussian_filter1d(voiced.astype(float), 2) - .55, 0, 1)
    wet = np.interp(times, ticks, wet)[:, None]

    # Put each period on one phase grid. Outlier periods affect the median
    # much less than a mean, which would spread isolated crackle into the note.
    points_per_period = 128
    grid = np.arange((int(phases[-1]) + 1) * points_per_period) / points_per_period
    periods = np.column_stack([np.interp(grid, phases, channel) for channel in vocal.T])
    periods = periods.reshape(-1, points_per_period, vocal.shape[1])
    typical = median_filter(periods, size=(7, 1, 1), mode='nearest')
    smooth = gaussian_filter1d(typical, 1, axis=0).reshape(-1, vocal.shape[1])
    restored = np.column_stack([np.interp(phases, grid, channel) for channel in smooth.T])

    level = np.sqrt(gaussian_filter1d(np.mean(vocal ** 2, axis=1), .012 * rate))
    rebuilt = np.sqrt(gaussian_filter1d(np.mean(restored ** 2, axis=1), .012 * rate))
    restored *= np.clip(level / np.maximum(rebuilt, 1e-5), .6, 1.45)[:, None]
    return (vocal + .95 * wet * (restored - vocal)).astype(vocal.dtype)


def recorded_vowel_excitation(vocal, guide, reference, rate):
    """Use the recorded singer's waveform to carry the edited vowel resonances."""
    import pyworld

    if len(vocal) < rate // 3:
        return vocal
    original = reference
    reference = restore_vowels(original, original, original, rate)
    reference = smooth_vowel_cycles(reference, original, original, rate)
    original_pitch, ticks = fundamental(reference, rate)
    guide_pitch, _ = fundamental(guide, rate)
    converted_pitch, _ = fundamental(vocal, rate)
    original_note = np.maximum(1, original_pitch)
    voiced = (original_pitch > 65) & (guide_pitch > 65) & (converted_pitch > 65)
    voiced &= abs(np.log2(original_note / np.maximum(1, guide_pitch))) < .20
    voiced &= abs(np.log2(original_note / np.maximum(1, converted_pitch))) < .22
    if np.count_nonzero(voiced) < 20:
        return vocal

    fft = pyworld.get_cheaptrick_fft_size(rate, f0_floor=65)
    window = min(round(.047 * rate), len(vocal), fft)
    overlap = window - rate // 200
    frequencies, times, source = stft(reference.T, rate, nperseg=window, noverlap=overlap, nfft=fft)
    _, _, target = stft(vocal.T, rate, nperseg=window, noverlap=overlap, nfft=fft)

    def envelope(wave, pitch):
        mono = np.ascontiguousarray(wave.mean(axis=1), dtype='float64')
        power = pyworld.cheaptrick(mono, pitch, ticks, rate, fft_size=fft, f0_floor=65)
        return .5 * np.log(np.maximum(power.T, 1e-12))

    old_formants = envelope(reference, original_pitch)
    new_formants = envelope(vocal, converted_pitch)

    def median_color(formants):
        frames = formants[:, voiced]
        return np.median(frames - np.mean(frames[2:90], axis=0), axis=1)

    color = gaussian_filter1d(median_color(old_formants) - median_color(new_formants), 8)
    formant_gain = .9 * (new_formants - old_formants) + .6 * np.clip(color, -1.5, 1.5)[:, None]
    interpolated = np.stack([np.interp(times, ticks, row) for row in formant_gain])
    adapted = source * np.exp(np.clip(interpolated, -3, 3))
    old_level = np.sqrt(np.mean(abs(adapted) ** 2, axis=(0, 1)))
    new_level = np.sqrt(np.mean(abs(target) ** 2, axis=(0, 1)))
    level = np.clip(new_level / np.maximum(old_level, 1e-8), .05, 8)
    adapted *= gaussian_filter1d(level, 2)

    # Fade at word boundaries. Inside a steady vowel only the recorded
    # excitation carries the formants, apart from the highest air band.
    wet = np.clip(1.6 * gaussian_filter1d(voiced.astype(float), 2) - .6, 0, 1)
    weights = np.exp(-(frequencies / 14000) ** 4)[:, None] * np.interp(times, ticks, wet)
    restored = target + (adapted - target) * weights
    _, audio = istft(restored, rate, nperseg=window, noverlap=overlap, nfft=fft)
    matched = audio.T[:len(vocal)].astype(vocal.dtype)
    return restore_vowels(matched, guide, original, rate)


def tame_consonant_noise(vocal, guide, rate):
    """Reduce short treble excess with the pronunciation guide as a ceiling."""
    from scipy.ndimage import maximum_filter1d

    if len(vocal) < rate // 5:
        return vocal
    window = min(2048, len(vocal))
    overlap = window * 3 // 4
    frequencies, _, actual = stft(vocal.T, rate, nperseg=window, noverlap=overlap)
    _, _, expected = stft(guide.mean(axis=1), rate, nperseg=window, noverlap=overlap)
    top = (frequencies >= 5800) & (frequencies < 19000)
    body = (frequencies >= 200) & (frequencies < 5800)

    def ratio(power):
        upper = gaussian_filter1d(np.sum(power[top], axis=0), 1.2)
        lower = gaussian_filter1d(np.sum(power[body], axis=0), 1.2)
        return upper / np.maximum(lower, 1e-8)

    measured = ratio(np.mean(abs(actual) ** 2, axis=0))
    target = maximum_filter1d(np.minimum(.24, ratio(abs(expected) ** 2)), 5)
    # Allow the guide's actual consonant noise and nearby timing variation.
    ceiling = (.012 + target) * 10 ** (2 / 10)
    gain = np.sqrt(np.clip(ceiling / np.maximum(measured, 1e-8), .18 ** 2, 1))
    gain = gaussian_filter1d(gain, 1.1)
    shelf = np.clip((frequencies - 4400) / 2700, 0, 1)
    _, audio = istft(actual * (1 - shelf[:, None] * (1 - gain)), rate, nperseg=window, noverlap=overlap)
    return audio.T[:len(vocal)].astype(vocal.dtype)
