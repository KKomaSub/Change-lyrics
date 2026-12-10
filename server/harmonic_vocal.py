"""Reconstruct voiced singing and transfer the verified vocal's spectral color."""
from math import gcd

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft

from synthesis import active_level
from vocal_cleanup import fundamental, tame_consonant_noise


def expressive_pitch(guide, reference, shared):
    """Keep the recording's bends while tapering unreliable pitch estimates."""
    voiced = guide > 65
    frames = np.arange(len(guide))
    log_guide = np.interp(frames, frames[voiced], np.log(guide[voiced]))
    residual = np.log(np.maximum(reference, 1)) - log_guide
    neighborhood = median_filter(np.where(shared, residual, 0), size=5)
    reliable = shared & (abs(residual - neighborhood) < np.log(2) * .115)
    isolated = np.flatnonzero(reliable[:-2] & ~reliable[1:-1] & reliable[2:]) + 1
    residual[isolated] = .5 * (residual[isolated - 1] + residual[isolated + 1])
    reliable[isolated] = True
    coverage = gaussian_filter1d(reliable.astype(float), 1.7)
    correction = gaussian_filter1d(np.where(reliable, residual, 0), 1.05)
    correction *= np.clip(coverage * 1.25, 0., 1.)
    contour = gaussian_filter1d(median_filter(log_guide, size=3), .8) + correction
    return np.where(voiced, np.exp(contour), 0.)


def align_rebuilt_edges(synthetic, guide, blend, pitch, times, rate):
    """Match phase only at joins where the blend introduces a pitch jump."""
    edges = np.flatnonzero(np.diff(blend >= .5)) + 1
    if not len(edges):
        return synthetic
    preview = guide + blend * (synthetic - guide)
    measured, ticks = fundamental(preview[:, None], rate)
    intended = np.interp(ticks, times, pitch)
    voiced = (measured[1:] > 65) & (measured[:-1] > 65) & (intended[1:] > 65) & (intended[:-1] > 65)
    intended_steps = 1200 * np.diff(np.log2(np.maximum(intended, 65)))
    measured_steps = 1200 * np.diff(np.log2(np.maximum(measured, 65)))
    unstable = voiced & (abs(measured_steps - intended_steps) > 150) & (abs(intended_steps) < 80)
    if not unstable.any():
        return synthetic

    faults = ticks[1:][unstable]
    shifts = np.zeros(len(guide))
    low_guide = gaussian_filter1d(guide, .0002 * rate)
    low_synthetic = gaussian_filter1d(synthetic, .0002 * rate)
    radius = round(.025 * rate)
    for edge in edges:
        if not np.any(abs(faults - edge / rate) < .017):
            continue
        rising = blend[edge] > blend[edge - 1]
        center = edge + round(.005 * rate) * (1 if rising else -1)
        note = np.interp(center / rate, times, pitch)
        if note < 65:
            continue
        period = round(rate / note)
        half = max(2, period // 2)
        left, right = center - 2 * period, center + 2 * period
        if left - half < 0 or right + half > len(guide):
            continue
        target = low_guide[left:right]
        target_level = np.linalg.norm(target)
        if target_level < .008 * np.sqrt(len(target)):
            continue
        template = low_synthetic[left - half:right + half]
        windows = np.lib.stride_tricks.sliding_window_view(template, len(target))
        affinity = (windows @ target) / np.maximum(np.linalg.norm(windows, axis=1) * target_level, 1e-7)
        best = int(np.argmax(affinity))
        if affinity[half] > .22 or affinity[best] < .55 or affinity[best] - affinity[half] < .43:
            continue
        neighborhood = slice(max(0, edge - radius), min(len(synthetic), edge + radius + 1))
        distance = (np.arange(neighborhood.start, neighborhood.stop) - edge) / radius
        shifts[neighborhood] += (best - half) * np.cos(np.pi * .5 * distance) ** 2

    if not shifts.any():
        return synthetic
    clock = np.arange(len(synthetic))
    aligned = np.interp(clock + shifts, clock, synthetic)
    blended = guide + blend * (aligned - guide)
    # Matching phase changes the crossover's loudness. Smooth that change
    # locally and keep the unmixed consonants at their original level.
    before = np.sqrt(gaussian_filter1d(preview ** 2, .013 * rate) + 1e-7)
    after = np.sqrt(gaussian_filter1d(blended ** 2, .0035 * rate) + 1e-7)
    gain = np.clip(before / after, .62, 1.18)
    mask = gaussian_filter1d((abs(shifts) > .15).astype(float), .0035 * rate)
    return aligned + (gain - 1.) * mask * blended / np.maximum(.25, blend)


def reconstruct_vowels(guide, reference, rate, *, expressive=False, align_edges=False):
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
    if expressive:
        pitch = expressive_pitch(guide_pitch, original_pitch, shared)

    fft = pyworld.get_cheaptrick_fft_size(sample_rate, f0_floor=65)
    new = pyworld.cheaptrick(pronunciation, guide_pitch, times, sample_rate, fft_size=fft, f0_floor=65)
    old = pyworld.cheaptrick(recording, original_pitch, times, sample_rate, fft_size=fft, f0_floor=65)
    new = np.log(np.maximum(new, 1e-11))
    old = np.log(np.maximum(old, 1e-11))

    def color(spectrum):
        frames = spectrum[shared]
        return np.median(frames - frames[:, 4:45].mean(axis=1, keepdims=True), axis=0)

    tone = gaussian_filter1d(color(old) - color(new), 6)
    reference_weight = .09
    if expressive:
        reference_weight = (.07 * gaussian_filter1d(shared.astype(float), 4))[:, None]
    spectrum = new + reference_weight * (old - new) + .55 * np.clip(tone, -2.5, 2.5)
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
    if align_edges:
        synth = align_rebuilt_edges(synth, pronunciation, blend, pitch, times, sample_rate)
    synth = pronunciation + blend * (synth - pronunciation)
    output = resample_poly(synth, down, up)
    output = np.pad(output[:len(guide)], (0, max(0, len(guide) - len(output))))
    return np.repeat(output[:, None], reference.shape[1], axis=1).astype('float32')


def transfer_color(vocal, tone, guide, rate, *, strength=.4):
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
    shaped = clean * np.exp(strength * gain * band[:, None] * voiced[None, :])
    _, audio = istft(shaped, rate, nperseg=window, noverlap=overlap)
    return audio.T[:len(vocal)].astype(vocal.dtype)


def match_diction_level(vocal, reference, rate):
    """Compensate when stretching native speech thins its pronunciation band."""
    band = butter(2, (1050, 5100), btype='bandpass', fs=rate, output='sos')
    detail = sosfiltfilt(band, vocal, axis=0)
    target = active_level(sosfiltfilt(band, reference, axis=0), rate)
    current = active_level(detail, rate)
    boost = np.clip(.8 * target / max(current, 1e-6), 1., 10 ** (11 / 20))
    return (vocal + (boost - 1.) * detail).astype(vocal.dtype)


def rebuild_clean_vocal(guide, reference, verified, rate, *, color_strength=.4, expressive=False,
                        align_edges=False):
    reconstructed = reconstruct_vowels(guide, reference, rate, expressive=expressive, align_edges=align_edges)
    if reconstructed is None:
        return verified
    reconstructed = tame_consonant_noise(reconstructed, guide, rate)
    reference_level = active_level(reference, rate)
    gain = reference_level / max(active_level(reconstructed, rate), 1e-6)
    colored = transfer_color(reconstructed * gain, verified, guide, rate, strength=color_strength)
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


def restore_vowel_projection(vocal, guide, reference, rate, *, expressive=False):
    """Recover voiced resonance in the recording's presence band."""
    if len(vocal) < rate // 3:
        return vocal
    window = min(3072, len(vocal))
    overlap = window - rate // 100
    frequencies, frames, edited = stft(vocal.T, rate, nperseg=window, noverlap=overlap)
    _, _, recorded = stft(reference.T, rate, nperseg=window, noverlap=overlap)
    pitch, times = fundamental(vocal, rate)
    original_pitch, _ = fundamental(reference, rate)
    guide_pitch, _ = fundamental(guide, rate)
    shared = (pitch > 70) & (original_pitch > 70) & (guide_pitch > 70)
    shared &= abs(np.log2(np.maximum(pitch, 1) / np.maximum(original_pitch, 1))) < .20
    weight = np.clip(1.5 * gaussian_filter1d(shared.astype(float), 2) - .5, 0, 1)
    weight = np.interp(frames, times, weight)
    stable = weight > .72
    if not np.any(stable):
        return vocal

    def color(spectrum):
        power = np.mean(abs(spectrum) ** 2, axis=0)
        db = 10 * np.log10(np.maximum(power, 1e-9))
        db = gaussian_filter(db, (170 * window / rate, 2.1 if expressive else 0))
        body = (frequencies >= 360) & (frequencies < 1000)
        centered = db - db[body].mean(axis=0)
        median = np.median(centered[:, stable], axis=1, keepdims=True)
        return median, centered - median

    old_color, old_variation = color(recorded)
    new_color, new_variation = color(edited)
    correction = np.clip(.78 * (old_color - new_color), -1.3, 4.2)
    presence = (1 - np.exp(-(frequencies / 1850) ** 4)) * np.exp(-(frequencies / 4350) ** 8)
    box = 1.6 * np.exp(-2 * np.log(np.maximum(frequencies, 1) / 1040) ** 2)
    correction = correction * presence[:, None] - box[:, None]
    if expressive:
        movement = np.clip(.36 * (old_variation - new_variation), -2.1, 2.1)
        resonance = (1 - np.exp(-(frequencies / 580) ** 4)) * np.exp(-(frequencies / 4100) ** 8)
        correction = correction + movement * resonance[:, None]

    # Restore energy close to the harmonics of the shared note. Leave the
    # sibilance band and the spaces between harmonics out of the boost.
    f0 = np.maximum(70, np.interp(frames, times, pitch))[None, :]
    hz = frequencies[:, None]
    distance = abs((hz + .5 * f0) % f0 - .5 * f0)
    harmonic = np.exp(-.5 * (distance / (23 + .007 * hz)) ** 4)
    gain = 10 ** (correction * weight[None, :] * harmonic / 20)
    _, out = istft(edited * gain, rate, nperseg=window, noverlap=overlap)
    focused = out.T[:len(vocal)].astype(vocal.dtype)
    return focused * (active_level(vocal, rate) / max(active_level(focused, rate), 1e-6))
