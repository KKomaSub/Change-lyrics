"""Reconstruct voiced singing and transfer the verified vocal's spectral color."""
from math import gcd

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import istft, resample_poly, stft

from synthesis import active_level
from vocal_cleanup import fundamental, tame_consonant_noise


def reconstruct_vowels(guide, reference, rate):
    import pyworld

    if len(guide) < rate // 3:
        return None
    guide_pitch, times = fundamental(guide, rate)
    original_pitch, _ = fundamental(reference, rate)
    voiced = guide_pitch > 65
    shared = voiced & (original_pitch > 65)
    shared &= abs(np.log2(np.maximum(original_pitch, 1) / np.maximum(guide_pitch, 1))) < .21
    if np.count_nonzero(shared) < 20:
        return None

    sample_rate = 24000
    factor = gcd(rate, sample_rate)
    up, down = sample_rate // factor, rate // factor
    pronunciation = resample_poly(guide.mean(axis=1), up, down).astype('float64')
    recording = resample_poly(reference.mean(axis=1), up, down).astype('float64')

    # Use the recording's note trajectory where both tracks sing the same note.
    pitch = guide_pitch.copy()
    pitch[shared] = original_pitch[shared]
    indexes = np.arange(len(pitch))
    smooth = np.interp(indexes, indexes[voiced], pitch[voiced])
    pitch[voiced] = np.exp(gaussian_filter1d(np.log(smooth), .75))[voiced]

    fft = pyworld.get_cheaptrick_fft_size(sample_rate, f0_floor=65)
    new = pyworld.cheaptrick(pronunciation, guide_pitch, times, sample_rate, fft_size=fft, f0_floor=65)
    old = pyworld.cheaptrick(recording, original_pitch, times, sample_rate, fft_size=fft, f0_floor=65)
    new = np.log(np.maximum(new, 1e-11))
    old = np.log(np.maximum(old, 1e-11))

    def color(spectrum):
        frames = spectrum[shared]
        return np.median(frames - frames[:, 4:45].mean(axis=1, keepdims=True), axis=0)

    tone = gaussian_filter1d(color(old) - color(new), 6)
    spectrum = .91 * new + .09 * old + .55 * np.clip(tone, -2.5, 2.5)
    spectrum = np.exp(gaussian_filter(spectrum, (.85, .5)))
    noise = pyworld.d4c(recording, original_pitch, times, sample_rate, fft_size=fft)
    noise = np.clip(.025 * noise + .008, .004, .15)
    synth = pyworld.synthesize(pitch, spectrum, noise, sample_rate, frame_period=5)
    length = len(pronunciation)
    synth = np.pad(synth[:length], (0, max(0, length - len(synth))))

    def level(audio):
        return np.sqrt(gaussian_filter1d(audio ** 2, .013 * sample_rate) + 1e-8)

    target = np.sqrt(level(pronunciation) * level(recording))
    synth *= np.clip(target / level(synth), .06, 6)
    wet = np.clip(1.6 * gaussian_filter1d(voiced.astype(float), 1.35) - .6, 0, 1)
    blend = np.interp(np.arange(length) / sample_rate, times, wet)
    # The pronunciation track supplies the unvoiced consonants.
    synth = pronunciation + blend * (synth - pronunciation)
    output = resample_poly(synth, down, up)
    output = np.pad(output[:len(guide)], (0, max(0, len(guide) - len(output))))
    return np.repeat(output[:, None], reference.shape[1], axis=1).astype('float32')


def transfer_color(vocal, tone, guide, rate):
    """Move the harmonic spectral envelope without borrowing the noisy waveform."""
    window = min(2048, len(vocal))
    overlap = window - rate // 100
    frequencies, times, clean = stft(vocal.T, rate, nperseg=window, noverlap=overlap)
    _, _, reference = stft(tone.T, rate, nperseg=window, noverlap=overlap)

    def envelope(spectrum):
        return np.sqrt(gaussian_filter(np.mean(abs(spectrum) ** 2, axis=0), (3, 1.8)) + 1e-7)

    gain = np.clip(np.log(envelope(reference) / envelope(clean)), -1.5, 1.5)
    band = (1 - np.exp(-(frequencies / 450) ** 4)) * np.exp(-(frequencies / 5800) ** 8)
    pitch, ticks = fundamental(guide, rate)
    voiced = np.interp(times, ticks, gaussian_filter1d((pitch > 65).astype(float), 2))
    shaped = clean * np.exp(.4 * gain * band[:, None] * voiced[None, :])
    _, audio = istft(shaped, rate, nperseg=window, noverlap=overlap)
    return audio.T[:len(vocal)].astype(vocal.dtype)


def rebuild_clean_vocal(guide, reference, verified, rate):
    reconstructed = reconstruct_vowels(guide, reference, rate)
    if reconstructed is None:
        return verified
    reconstructed = tame_consonant_noise(reconstructed, guide, rate)
    reference_level = active_level(reference, rate)
    gain = reference_level / max(active_level(reconstructed, rate), 1e-6)
    colored = transfer_color(reconstructed * gain, verified, guide, rate)
    desired = max(reference_level, active_level(verified, rate))
    return colored * (desired / max(active_level(colored, rate), 1e-6))


def match_phrase_dynamics(vocal, guide, reference, rate):
    """Follow the original singer's dynamics and taper excess vowel attacks."""
    if len(vocal) < rate // 3:
        return vocal
    hop = rate // 200
    frames = np.arange(0, len(vocal), hop)
    sizes = np.diff(np.r_[frames, len(vocal)])

    def levels(audio):
        power = np.mean(audio ** 2, axis=1)
        energy = np.add.reduceat(power, frames) / sizes
        fast = 10 * np.log10(np.maximum(gaussian_filter1d(energy, 2.3), 1e-7))
        slow = 10 * np.log10(np.maximum(gaussian_filter1d(energy, 9), 1e-7))
        return fast - slow, slow - np.quantile(slow, .8)

    attacks, body = levels(vocal)
    original_attacks, original_body = levels(reference)

    original_pitch, times = fundamental(reference, rate)
    vocal_pitch, _ = fundamental(vocal, rate)
    guide_pitch, _ = fundamental(guide, rate)
    voiced = (vocal_pitch > 70) & (guide_pitch > 70)

    def voiced_weight(mask):
        return np.interp(frames / rate, times, gaussian_filter1d(mask.astype(float), 2.5))

    shared = voiced_weight(voiced & (original_pitch > 70))
    gain_db = np.clip(.72 * (original_body - body), -3, 2.3) * shared
    excess = np.clip(attacks - np.maximum(0, original_attacks) - .7, 0, 3.4)
    gain_db -= excess * voiced_weight(voiced)
    gain_db = np.interp(np.arange(len(vocal)), frames, gaussian_filter1d(gain_db, 2.6))
    return (vocal * 10 ** (gain_db[:, None] / 20)).astype(vocal.dtype)
