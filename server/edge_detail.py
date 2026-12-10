"""Local refinements for an already timed, single-singer vocal."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, stft

from vocal_cleanup import fundamental


def vary_held_vowel(vocal, rate, natural_start, start, finish):
    """Carry changes observed in the same vowel into its sustained tail."""
    if start - natural_start < .044 or finish - start < .16:
        return vocal
    hz, ticks, source = stft(vocal.T, rate, nperseg=1024, noverlap=804)
    natural = np.flatnonzero((ticks >= natural_start + .008) & (ticks < start - .011))
    center = (ticks > start + .06) & (ticks < finish - .06)
    if len(natural) < 5 or not center.any():
        return vocal
    power = gaussian_filter1d(np.mean(abs(source) ** 2, axis=0), 2.0, axis=0)
    power /= np.maximum(power.sum(axis=0), 1e-8)
    held = np.median(power[:, center], axis=1)
    first, last = [np.mean(power[:, frames], axis=1) for frames in np.array_split(natural, 2)]
    progress = np.clip((ticks - start) / (finish - start), 0., 1.)
    change = .5 - .5 * np.cos(np.pi * np.clip((progress - .16) / .78, 0., 1.))
    desired = last[:, None] + (first - last)[:, None] * change[None, :]
    ratio = (desired + 3e-5) / (held[:, None] + 3e-5)
    support = np.clip(np.minimum((hz - 330) / 420, (8300 - hz) / 1850), 0., 1.)
    shaped = source * np.exp(np.clip(.30 * np.log(ratio), -.28, .28) * support[:, None])
    energy = np.sum(abs(source) ** 2, axis=(0, 1))
    altered_energy = np.sum(abs(shaped) ** 2, axis=(0, 1))
    shaped *= np.sqrt(np.maximum(energy, 1e-10) / np.maximum(altered_energy, 1e-10))
    _, waveform = istft(shaped, rate, nperseg=1024, noverlap=804)
    time = np.arange(len(vocal)) / rate
    enter = np.sin(.5 * np.pi * np.clip((time - start) / .09, 0., 1.)) ** 2
    leave = np.sin(.5 * np.pi * np.clip((finish - time) / .03, 0., 1.)) ** 2
    # Preserve the original envelope shape with a bounded drift derived from
    # the last vowel itself, and leave either side of the extension intact.
    level = np.mean(abs(source[:, :, natural]) ** 2, axis=(0, 1))
    early, late = np.array_split(level, 2)
    drift = np.clip(.2 * np.log(np.maximum(early.mean(), 1e-9) / max(late.mean(), 1e-9)), -.075, .075)
    local = (waveform.T[:len(vocal)] * np.exp(drift * np.interp(time, ticks, change))[:, None])
    return (vocal + (enter * leave)[:, None] * (local - vocal)).astype(vocal.dtype)


def soften_opening_attack(vocal, guide, rate):
    """Taper isolated excess attack energy relative to the same first vowel."""
    if len(vocal) < round(.45 * rate):
        return vocal
    wanted, ticks = fundamental(guide, rate)
    starts = np.flatnonzero((wanted[:-5] > 65) & (wanted[5:] > 65))
    if not len(starts) or not .025 <= ticks[starts[0]] <= .19:
        return vocal
    start = ticks[starts[0]]
    perceived, _ = fundamental(vocal, rate)
    same = (ticks >= start) & (ticks < start + .035) & (perceived > 65) & (wanted > 65)
    if np.count_nonzero(same) < 4 or abs(np.median(np.log2(perceived[same] / wanted[same]))) > .1:
        return vocal
    time = np.arange(len(vocal)) / rate - start
    body = (.060 <= time) & (time <= .18)

    def power(audio):
        energy = np.mean(audio ** 2, axis=1)
        relative = gaussian_filter1d(energy, rate * .002) / max(np.mean(energy[body]), 1e-8)
        return 10 * np.log10(np.maximum(relative, 1e-5))

    enter = np.clip((time + .018) / .009, 0, 1)
    leave = np.clip((.045 - time) / .025, 0, 1)
    wet = np.sin(.5 * np.pi * enter) ** 2 * np.sin(.5 * np.pi * leave) ** 2
    attenuation = np.clip(.64 * (power(vocal) - power(guide) - 1.6), 0, 4.2)
    shaped = gaussian_filter1d(wet * attenuation, rate * .0018)
    shaped[wet == 0] = 0
    return (vocal * 10 ** (-shaped[:, None] / 20)).astype(vocal.dtype)
