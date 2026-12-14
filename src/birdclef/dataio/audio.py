"""Audio reading and 5-second segmentation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """Read an audio file as mono float32 at `sample_rate`."""
    wave, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if file_sr != sample_rate:
        g = math.gcd(int(file_sr), int(sample_rate))
        wave = resample_poly(wave, sample_rate // g, file_sr // g).astype(np.float32)
    return wave


def split_segments(
    wave: np.ndarray, sample_rate: int, segment_sec: float, max_segments: int | None = None
) -> np.ndarray:
    """Cut into consecutive segments of `segment_sec` (the last one zero-padded).

    Returns (n_segments, segment_len); at least one segment, even for empty audio.
    """
    seg_len = int(round(segment_sec * sample_rate))
    n = max(1, math.ceil(len(wave) / seg_len))
    if max_segments is not None:
        n = min(n, max_segments)
    out = np.zeros((n, seg_len), dtype=np.float32)
    for i in range(n):
        chunk = wave[i * seg_len : (i + 1) * seg_len]
        out[i, : len(chunk)] = chunk
    return out


def crop(wave: np.ndarray, sample_rate: int, start_sec: float, end_sec: float) -> np.ndarray:
    """Crop [start_sec, end_sec), zero-padded if the audio is shorter."""
    start, end = int(round(start_sec * sample_rate)), int(round(end_sec * sample_rate))
    out = np.zeros(end - start, dtype=np.float32)
    chunk = wave[start:end]
    out[: len(chunk)] = chunk
    return out
