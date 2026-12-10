"""Repairs on the already timed vocal, within a single singer's turn."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.signal import istft, stft

from vocal_cleanup import fundamental


def ends_in_open_hangul(text):
    last = next((letter for letter in reversed(text) if letter.isalnum()), '')
    return bool(last and '가' <= last <= '힣' and (ord(last) - ord('가')) % 28 == 0)


def sustain_final_vowel(vocal, guide, reference, rate, *, varied=False, cycle_overlap=False):
    """Hold the existing final vowel until its matching recorded note ends."""
    if len(vocal) < rate // 2:
        return vocal, len(vocal)
    pitch, ticks = fundamental(vocal, rate)
    target, _ = fundamental(reference, rate)
    guide_pitch, _ = fundamental(guide, rate)
    jointly_voiced = (pitch > 65) & (guide_pitch > 65)
    runs = np.flatnonzero(np.diff(np.r_[False, jointly_voiced, False])).reshape(-1, 2)
    if not len(runs):
        return vocal, len(vocal)
    start, stop = runs[-1]
    if stop - start < 11 or stop - 1 < .60 * len(ticks):
        return vocal, len(vocal)
    note = np.median(pitch[start:stop])
    same_note = (target > 65) & (abs(np.log2(np.maximum(target, 65) / note)) < .11)
    if np.count_nonzero(same_note[stop - 6:stop]) < 5:
        return vocal, len(vocal)
    # Repair isolated missing estimates inside the note but stop at a rest
    # or a different note. A later note can be the next singer's entrance.
    same_note[1:-1] |= same_note[:-2] & same_note[2:]
    following = np.flatnonzero(~same_note[stop:])
    end = stop + following[0] if len(following) else len(ticks) - 1
    if not .12 <= ticks[end] - ticks[stop - 1] <= .85:
        return vocal, len(vocal)

    join_time = ticks[stop - 5]
    begin, finish = round(join_time * rate), min(len(vocal), round(ticks[end] * rate))
    release = vocal[min(len(vocal), round((ticks[stop - 1] + .045) * rate)):finish]
    prior = vocal[round(ticks[start + 3] * rate):begin]
    level = np.sqrt(np.mean(prior ** 2, axis=0))
    if not np.any(level > .005):
        return vocal, len(vocal)
    if release.size and np.max(abs(release)) > .075 * max(level):
        # Do not cover a breath, consonant or later voiced entrance.
        return vocal, len(vocal)

    first = round(ticks[start + 1] * rate)
    samples = np.arange(first, begin + 1)
    clock = np.cumsum(np.interp(samples / rate, ticks, pitch)) / rate
    relative = clock - clock[-1]
    periods = min(5, int(-relative[0]))
    if periods < 3:
        return vocal, len(vocal)
    grid = np.linspace(-1, 0, 129)
    template = np.stack([
        np.mean([np.interp(grid - period, relative, channel[samples]) for period in range(periods)], axis=0)
        for channel in vocal.T
    ], axis=1)
    # The extension uses the last sung vowel's cycle shape and the
    # recording's instantaneous pitch, including the measured vibrato.
    template[-1] = template[0] = .5 * (template[0] + template[-1])
    hz = np.interp(np.arange(begin, finish) / rate, ticks[same_note], target[same_note])
    blend_note = np.minimum(1., np.arange(len(hz)) / (.025 * rate))
    hz = pitch[stop - 5] + blend_note * (hz - pitch[stop - 5])
    target_clock = np.r_[0., np.cumsum(hz[:-1]) / rate]
    phase = target_clock % 1
    held = np.stack([np.interp(phase, grid + 1, channel) for channel in template.T], axis=1)
    template_level = np.maximum(np.sqrt(np.mean(template ** 2, axis=0)), 1e-6)
    held *= np.clip(level / template_level, .6, 1.8)

    reference_level = np.sqrt(gaussian_filter1d(np.mean(reference ** 2, axis=1), .025 * rate))
    contour = np.clip(reference_level[begin:finish] / max(reference_level[begin], .01), .30, 1.35)
    clock = np.arange(finish - begin) / rate
    entry = np.sin(.5 * np.pi * np.minimum(clock / .024, 1.)) ** 2
    exit = np.sin(.5 * np.pi * np.minimum((len(clock) / rate - clock) / .050, 1.)) ** 2
    def add_hold(extension):
        output = vocal.copy()
        output[begin:finish] += entry[:, None] * (
            extension * contour[:, None] * exit[:, None] - vocal[begin:finish])
        if varied:
            from edge_detail import vary_held_vowel
            output = vary_held_vowel(output, rate, ticks[start], begin / rate, finish / rate)
        return output

    result = add_hold(held)
    if cycle_overlap:
        extended = overlap_vowel_cycles(target_clock, relative, vocal[samples], held)
        if extended is not held:
            alternative = add_hold(extended)
            baseline_pitch, _ = fundamental(result, rate)
            alternate_pitch, _ = fundamental(alternative, rate)
            span = slice(stop - 1, end + 1)
            baseline, alternate = baseline_pitch[span], alternate_pitch[span]
            voiced = baseline > 65
            if voiced.any() and np.array_equal(voiced, alternate > 65):
                cents = np.abs(1200 * np.log2(alternate[voiced] / baseline[voiced]))
                if np.percentile(cents, 95) < 12:
                    result = alternative

    # The selected edit can include the beginning of the next note.
    # Finish the mix fade in the intervening rest if that note is distinct.
    limit = len(vocal)
    next_notes = np.flatnonzero(target[end:] > 65)
    if len(next_notes):
        following = end + next_notes[0]
        rest = ticks[following] - ticks[end]
        if .034 <= rest <= .20 and following + 7 <= len(target):
            entrance = target[following:following + 7]
            if np.all(entrance > 65) and abs(np.log2(np.median(entrance) / note)) > .19:
                limit = min(limit, round((ticks[following] - .005) * rate))
    return result, limit


def overlap_vowel_cycles(clock, source_clock, source, template):
    """Blend contiguous six-period grains on the established F0 clock."""
    starts = np.arange(int(np.ceil(source_clock[0])) + 1, -5, 2, dtype=int)
    if len(starts) < 5 or clock[-1] < 32:
        return template
    mono = source.mean(axis=1)
    grid = 3 + np.arange(96) / 96
    anchor = np.interp(grid, clock, template.mean(axis=1))
    shifts = np.linspace(-.21, .21, 45)
    aligned = []
    for start in np.r_[starts[::-1], starts[1:-1]]:
        alternatives = np.interp(start + grid + shifts[:, None], source_clock, mono)
        agreement = (alternatives @ anchor) / np.maximum(
            np.linalg.norm(alternatives, axis=1) * np.linalg.norm(anchor), 1e-9)
        best = int(np.argmax(agreement))
        if agreement[best] < .8:
            return template
        aligned.append(start + shifts[best])

    summed = np.zeros_like(template)
    weights = np.zeros(len(template))
    for i, start in enumerate(np.arange(-3, clock[-1], 3)):
        left, right = np.searchsorted(clock, (start, start + 6))
        phase = clock[left:right] - start
        weight = np.sin(np.pi * phase / 6) ** 2
        grain = np.column_stack([np.interp(phase + aligned[i % len(aligned)], source_clock, channel)
                                 for channel in source.T])
        summed[left:right] += weight[:, None] * grain
        weights[left:right] += weight

    joined = summed / np.maximum(weights[:, None], 1e-8)
    scale = np.clip(np.sqrt(np.mean(template ** 2) / max(np.mean(joined ** 2), 1e-12)), .86, 1.18)
    variation = scale * joined - template
    # Keep the existing average cycle's color, carrying only differences
    # between successive source cycles into the established pitch track.
    cycle_grid = np.arange(128) / 128
    settled_cycles = np.arange(26, int(clock[-1]) - 1)[:, None] + cycle_grid
    mean_cycle = np.column_stack([np.mean(np.interp(settled_cycles, clock, channel), axis=0)
                                  for channel in variation.T])
    average = np.column_stack([np.interp(clock % 1, cycle_grid, channel, period=1)
                               for channel in mean_cycle.T])
    amount = .40 * np.sin(.5 * np.pi * np.clip(clock / 26, 0, 1)) ** 2
    return template + amount[:, None] * (variation - average)


def retain_vowel_resonance(vocal, guide, rate):
    """Bring stable resonances toward the same edited vowel in its guide."""
    if len(vocal) < rate // 4:
        return vocal
    pitch, ticks = fundamental(vocal, rate)
    wanted, _ = fundamental(guide, rate)
    same = (pitch > 65) & (wanted > 65)
    same &= abs(np.log2(np.maximum(pitch, 65) / np.maximum(wanted, 65))) < .095
    distance = distance_transform_edt(np.r_[False, same, False])[1:-1]
    weight = np.clip((distance - 4) / 5, 0, 1)
    if not weight.any():
        return vocal

    window = min(3072, len(vocal))
    overlap = window - rate // 100
    hz, times, source = stft(vocal.T, rate, nperseg=window, noverlap=overlap)
    _, _, target = stft(guide.T, rate, nperseg=window, noverlap=overlap)

    def envelope(spectrum):
        band = (hz > 350) & (hz < 4800)
        power = gaussian_filter(np.mean(abs(spectrum) ** 2, axis=0), (210 * window / rate, 1.8))
        return np.log(np.maximum(power / np.maximum(power[band].mean(axis=0), 1e-9), 1e-5))

    focus = (hz >= 1300) & (hz < 2500)
    if not focus.any():
        return vocal
    shape = np.clip(.32 * (envelope(target) - envelope(source)), -.22, .27)
    region = np.clip(np.minimum((hz - 1300) / 140, (2500 - hz) / 180), 0, 1)
    strength = np.interp(times, ticks, weight)
    adjusted = source * np.exp(shape * region[:, None] * strength)
    dry_energy = np.sum(abs(source[:, focus]) ** 2, axis=(0, 1))
    wet_energy = np.sum(abs(adjusted[:, focus]) ** 2, axis=(0, 1))
    normalized = np.sqrt(np.maximum(dry_energy, 1e-12) / np.maximum(wet_energy, 1e-12))
    adjusted *= 1 + region[:, None] * (normalized - 1)
    _, result = istft(adjusted, rate, nperseg=window, noverlap=overlap)
    stable = np.interp(np.arange(len(vocal)) / rate, ticks, weight)
    return (vocal + stable[:, None] * (result.T[:len(vocal)] - vocal)).astype(vocal.dtype)
