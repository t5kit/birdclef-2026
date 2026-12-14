"""Segment features. numpy-only so they run anywhere, including the offline Kaggle notebook."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Triangular mel filters (HTK scale), shape (n_mels, n_fft // 2 + 1)."""
    fmax = min(fmax, sr / 2)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    hz = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, center, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(center - lo, 1e-9)
        down = (hi - freqs) / max(hi - center, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0.0, None)
    return fb


class MelStats:
    """Log-mel spectrogram -> per-band mean, std and max over time."""

    def __init__(
        self,
        sample_rate: int,
        n_fft: int = 1024,
        hop_length: int = 320,
        n_mels: int = 64,
        fmin: float = 50.0,
        fmax: float = 14000.0,
    ) -> None:
        self.n_fft, self.hop_length, self.n_mels = n_fft, hop_length, n_mels
        self.window = np.hanning(n_fft).astype(np.float32)
        self.fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)

    @property
    def dim(self) -> int:
        return 3 * self.n_mels

    def logmel(self, segments: np.ndarray) -> np.ndarray:
        """(n, samples) -> (n, frames, n_mels)."""
        segments = np.asarray(segments, dtype=np.float32)
        if segments.shape[-1] < self.n_fft:
            pad = self.n_fft - segments.shape[-1]
            segments = np.pad(segments, ((0, 0), (0, pad)))
        frames = np.lib.stride_tricks.sliding_window_view(segments, self.n_fft, axis=-1)
        frames = frames[:, :: self.hop_length, :] * self.window
        power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
        return np.log(power @ self.fb.T + 1e-6).astype(np.float32)

    def __call__(self, segments: np.ndarray) -> np.ndarray:
        """(n, samples) -> (n, 3 * n_mels)."""
        mel = self.logmel(segments)
        return np.concatenate([mel.mean(axis=1), mel.std(axis=1), mel.max(axis=1)], axis=1)


FEATURES = {"melstats": MelStats}


def build_extractor(features_cfg: dict[str, Any], sample_rate: int):
    params = {
        k: v
        for k, v in features_cfg.items()
        if k in {"n_fft", "hop_length", "n_mels", "fmin", "fmax"}
    }
    name = features_cfg["name"]
    if name not in FEATURES:
        raise ValueError(f"unknown features {name!r} (known: {sorted(FEATURES)})")
    return FEATURES[name](sample_rate, **params)


def cache_name(features_cfg: dict[str, Any], audio_cfg: dict[str, Any]) -> str:
    """Feature-cache file name that changes whenever a setting that affects it changes."""
    key = json.dumps({"features": features_cfg, "audio": audio_cfg}, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    return f"features_{features_cfg['name']}_{digest}.npz"
