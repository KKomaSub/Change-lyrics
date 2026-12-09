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
