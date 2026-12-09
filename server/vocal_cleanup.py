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
