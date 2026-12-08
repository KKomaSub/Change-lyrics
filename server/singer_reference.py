"""Identify nearby solo-vocal material for the edited singer's reference."""
from pathlib import Path
import sys

import numpy as np
import torch
import torchaudio


class SingerReference:
    def __init__(self, assets):
        sys.path.insert(0, str(Path(assets) / "seed-vc"))
        from modules.campplus.DTDNN import CAMPPlus
        self.encoder = CAMPPlus(feat_dim=80, embedding_size=192).eval()
        weights = torch.load(Path(assets) / 'campplus/campplus_cn_common.bin',
                             map_location='cpu', weights_only=True)
        self.encoder.load_state_dict(weights)

    @torch.inference_mode()
    def embedding(self, audio, rate):
        mono = torch.as_tensor(audio, dtype=torch.float32).mean(dim=1)[None, :]
        if mono.shape[-1] < rate // 4 or torch.mean(mono ** 2) < 1e-9:
            return None
        signal = torchaudio.functional.resample(mono, rate, 16000)
        fb = torchaudio.compliance.kaldi.fbank(signal, num_mel_bins=80, dither=0,
                                               sample_frequency=16000)
        style = self.encoder((fb - fb.mean(dim=0))[None])
        return torch.nn.functional.normalize(style, dim=1)[0]

    def prompt(self, target, before, after, rate):
        ref = target[:rate * 15]
        voice = self.embedding(ref, rate)
        if voice is None or len(ref) >= 12 * rate:
            return ref
        options = []
        for section in (before, after):
            for chunk in np.array_split(section, max(1, round(len(section) / (rate * 4)))):
                if len(chunk) < 2 * rate:
                    continue
                style = self.embedding(chunk, rate)
                if style is not None:
                    score = float(voice @ style)
                    if score >= .65:
                        options.append((score, chunk))
        options.sort(key=lambda item: item[0], reverse=True)
        return np.concatenate([ref, *(wave for _, wave in options[:2])])[:15 * rate]


class FinalVoiceCheck:
    """Check the actual leveled take against the guide with two speaker encoders."""

    def __init__(self, assets, reference, guide, rate):
        from resemblyzer import VoiceEncoder

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.rate = rate
        self.camp = SingerReference(assets)
        self.lstm = VoiceEncoder('cpu', verbose=False)
        self.reference = self.profiles(reference)
        self.minimum = self.scores(guide)

    def profiles(self, wave):
        import librosa

        clip = wave[:self.rate * 15]
        encoded = self.camp.embedding(clip, self.rate)
        if encoded is None:
            return None
        mono = librosa.resample(clip.mean(axis=1), orig_sr=self.rate, target_sr=16000)
        mono = mono.astype('float32')
        mono *= .08 / max(float(np.sqrt(np.mean(mono ** 2))), 1e-7)
        return encoded, self.lstm.embed_utterance(mono)

    def scores(self, wave):
        profiles = self.profiles(wave)
        if self.reference is None or profiles is None:
            return None
        return tuple(float(a @ b) for a, b in zip(self.reference, profiles))

    def improves(self, wave):
        scores = self.scores(wave)
        return self.minimum is not None and scores is not None and all(
            score > base for score, base in zip(scores, self.minimum))
