"""Carry the recorded singer's excitation into the vowels of a timed guide."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from korean_guide import FRAME, RATE, f0_track


def transfer_block(guide, reference, pitch, world):
    import librosa

    mono = np.ascontiguousarray(reference.mean(axis=1))
    guide_pitch = f0_track(guide, world)
    common = (pitch > 0) & (guide_pitch > 0)
    # Only transfer voiced sounds where the singer and the guide share a note.
    common &= np.abs(np.log2(np.maximum(pitch, 1) / np.maximum(guide_pitch, 1))) < .18
    if common.sum() < max(20, .25 * np.count_nonzero(guide_pitch)):
        return None
    times = np.arange(len(pitch)) * FRAME / RATE

    def envelope(audio, frequency):
        power = world.cheaptrick(audio, frequency, times, RATE, f0_floor=65)
        return .5 * np.log(np.maximum(power, 1e-13))

    source = envelope(mono, pitch)
    target = envelope(guide, guide_pitch)
    fft = 2 * (source.shape[1] - 1)
    window = round(.04 * RATE)

    def spectrum(x):
        return librosa.stft(x, n_fft=fft, hop_length=FRAME, win_length=window).T

    def color(log_spectrum):
        voiced = log_spectrum[common]
        level = voiced[:, 1:80].mean(axis=1, keepdims=True)
        return np.median(voiced - level, axis=0)

    # Remove the original vowel's resonances, then apply the new vowel envelope
    # and the singer's average spectral tilt to the original excitation.
    tilt = gaussian_filter1d(color(source) - color(target), 8)
    gain = np.exp(np.clip(target + .85 * np.clip(tilt, -2., 2.) - source, -5., 5.))
    dry = spectrum(guide)
    reference_spectrum = spectrum(mono)
    carrier = reference_spectrum * gain
    level = np.linalg.norm(dry, axis=1) / np.maximum(np.linalg.norm(carrier, axis=1), 1e-7)
    wet = .97 * gaussian_filter1d(common.astype(float), 2)
    gain *= (np.clip(level, 0., 15.) * np.sqrt(wet))[:, None]
    blend = dry * np.sqrt(1 - wet)[:, None]
    # Compare broad-band harmonic energy independently of the WORLD envelopes.
    # If the change moves the vocal farther from the recording, keep the guide.
    edges = np.unique(np.rint(np.geomspace(150, 7600, 20) * fft / RATE).astype(int))

    def band_profile(frames):
        energy = np.add.reduceat(abs(frames[common]) ** 2, edges, axis=1)[:, :-1]
        log_energy = np.log(np.maximum(energy, 1e-10))
        return np.median(log_energy - log_energy.mean(axis=1, keepdims=True), axis=0)

    target_profile = band_profile(reference_spectrum)
    before = np.linalg.norm(band_profile(dry) - target_profile)
    after = np.linalg.norm(band_profile(reference_spectrum * gain + blend) - target_profile)
    if after >= before:
        return None

    channels = []
    for channel in reference.T:
        transformed = spectrum(channel) * gain + blend
        channels.append(librosa.istft(transformed.T, n_fft=fft, hop_length=FRAME,
                                      win_length=window, length=len(guide)))
    rendered = np.column_stack(channels)
    # Blending in the guide can cancel part of the mid signal and exaggerate
    # the stereo difference. Keep the refiltered side signal behind the lead.
    mid = rendered.mean(axis=1, keepdims=True)
    return mid + .5 * (rendered - mid)


def singer_vowels(guide, reference, pitch, world):
    """Process bounded windows with context, keeping unvoiced edits intact."""
    if len(guide) < RATE // 5:
        return None
    result = np.repeat(guide[:, None], reference.shape[1], axis=1)
    changed = False
    block = 6 * RATE
    context = RATE // 2
    for start in range(0, len(guide), block):
        stop = min(start + block, len(guide))
        left, right = max(0, start - context), min(len(guide), stop + context)
        count = 1 + (right - left) // FRAME
        rendered = transfer_block(guide[left:right], reference[left:right],
                                  pitch[left // FRAME:left // FRAME + count], world)
        if rendered is None:
            continue
        # Crossfade estimates in the overlap so a change in local color cannot click.
        weight = np.ones(right - left)
        overlap = min(len(weight), 2 * context)
        ramp = np.arange(overlap) / (2 * context)
        if left:
            weight[:overlap] = ramp
        if stop < len(guide):
            taper_start = stop - context - left
            weight[taper_start:] = 1 - np.arange(len(weight) - taper_start) / (2 * context)
        result[left:right] += (rendered - guide[left:right, None]) * weight[:, None]
        changed = True
    return result if changed else None
