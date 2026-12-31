"""Segment features.

melstats is numpy-only, so it runs anywhere. perch runs Google's Perch v2 model and needs
ONNX Runtime (`uv sync --extra perch`) and the ONNX export of the model.
Extractors map (n, samples) -> (n, dim). Those with `in_main_process = True` hold a large
model: the caller reads audio in worker processes and runs the model once, in batches.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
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


# Scientific names that differ between the competition taxonomy and Perch's labels.
PERCH_SYNONYMS = {"lysapsus limellum": "pseudis limellum"}


def perch_target_index(perch_names: list[str], target_names: list[str]) -> np.ndarray:
    """Column of each target species in Perch's label list, or -1 if Perch lacks it."""
    lookup = {str(n).strip().lower(): i for i, n in enumerate(perch_names)}
    out = []
    for name in target_names:
        key = str(name).strip().lower()
        out.append(lookup.get(PERCH_SYNONYMS.get(key, key), -1))
    return np.array(out, dtype=int)


class PerchV2:
    """Perch v2 (Google, Apache 2.0): 1536-d embedding, then logits of the target species.

    Output columns: [0, 1536) the embedding; [1536, 1536 + n_targets) Perch's logit for each
    target species in submission order, 0 where Perch does not know the species
    (`self.known` marks the ones it does). Input: 5 s at 32 kHz, as is (no normalization).

    Runs the ONNX export (justinchuby/Perch-onnx, Apache 2.0) with ONNX Runtime: it matches
    the TensorFlow SavedModel to ~1e-5 and is 2-3x faster on CPU. `model_dir` holds
    perch_v2.onnx and labels.csv (from the Kaggle model's assets). With `target_col` (Perch's
    column of each target species, -1 if unknown) labels.csv is not needed.
    """

    in_main_process = True
    embedding_dim = 1536

    def __init__(
        self,
        sample_rate: int,
        *,
        model_dir: str | Path,
        target_names: list[str] | None = None,
        target_col: np.ndarray | None = None,
        batch_size: int = 32,
        threads: int = 0,
    ) -> None:
        if sample_rate != 32000:
            raise ValueError("Perch v2 expects 32 kHz audio")
        import onnxruntime as ort  # optional dependency

        model_dir = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 = all cores
        self._session = ort.InferenceSession(
            str(model_dir / "perch_v2.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        if target_col is None:
            perch_names = (model_dir / "labels.csv").read_text().splitlines()[1:]
            target_col = perch_target_index(perch_names, target_names or [])
        self.target_col = np.asarray(target_col, dtype=int)
        self.known = self.target_col >= 0
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return self.embedding_dim + len(self.target_col)

    def __call__(self, segments: np.ndarray) -> np.ndarray:
        segments = np.asarray(segments, dtype=np.float32)
        out = np.zeros((len(segments), self.dim), dtype=np.float32)
        cols = np.where(self.known)[0]
        for i in range(0, len(segments), self.batch_size):
            emb, logits = self._session.run(
                ["embedding", "label"], {"inputs": segments[i : i + self.batch_size]}
            )
            out[i : i + self.batch_size, : self.embedding_dim] = emb
            out[i : i + self.batch_size, self.embedding_dim + cols] = logits[
                :, self.target_col[cols]
            ]
        return out


class DistilledCNN:
    """The CNN distilled from Perch v2 (birdclef.cnn): pooled features, then its own logits.

    Output columns: [0, embedding_dim) the backbone's pooled features; then one logit per
    species in submission order (all species, trained on train_audio labels and Perch's soft
    labels of the soundscapes). Input: 5 s at 32 kHz, as is. Runs cnn.onnx with ONNX Runtime.
    """

    in_main_process = True

    def __init__(
        self,
        sample_rate: int,
        *,
        model_dir: str | Path,
        embedding_dim: int = 1280,
        batch_size: int = 32,
        threads: int = 0,
    ) -> None:
        if sample_rate != 32000:
            raise ValueError("the CNN expects 32 kHz audio")
        import onnxruntime as ort  # optional dependency

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(Path(model_dir) / "cnn.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.embedding_dim, self.batch_size = embedding_dim, batch_size

    def __call__(self, segments: np.ndarray) -> np.ndarray:
        segments = np.asarray(segments, dtype=np.float32)
        parts = []
        for i in range(0, len(segments), self.batch_size):
            emb, logits = self._session.run(
                ["embedding", "logits"], {"inputs": segments[i : i + self.batch_size]}
            )
            if emb.shape[1] != self.embedding_dim:
                raise ValueError(
                    f"cnn.onnx gives {emb.shape[1]} features, config says {self.embedding_dim}"
                )
            parts.append(np.concatenate([emb, logits], axis=1))
        return np.concatenate(parts).astype(np.float32)


FEATURES = {"melstats": MelStats, "perch": PerchV2, "cnn": DistilledCNN}

# Settings passed from the features config to each extractor (the rest are for the caller).
_PARAMS = {
    "melstats": {"n_fft", "hop_length", "n_mels", "fmin", "fmax"},
    "perch": {"batch_size", "threads"},
    "cnn": {"embedding_dim", "batch_size", "threads"},
}


def build_extractor(features_cfg: dict[str, Any], sample_rate: int, **context: Any):
    """`context` carries what depends on where it runs, e.g. model_dir and target_names."""
    name = features_cfg["name"]
    if name not in FEATURES:
        raise ValueError(f"unknown features {name!r} (known: {sorted(FEATURES)})")
    params = {k: v for k, v in features_cfg.items() if k in _PARAMS[name]}
    return FEATURES[name](sample_rate, **params, **context)


def extractor_dim(features_cfg: dict[str, Any], n_species: int) -> int:
    """Output width without loading a model."""
    if features_cfg["name"] == "perch":
        return PerchV2.embedding_dim + n_species
    if features_cfg["name"] == "cnn":
        return int(features_cfg.get("embedding_dim", 1280)) + n_species
    return 3 * int(features_cfg.get("n_mels", 64))


def runs_in_main_process(features_cfg: dict[str, Any]) -> bool:
    return bool(getattr(FEATURES[features_cfg["name"]], "in_main_process", False))


def batched(extract, items, min_rows: int = 64):
    """Run `extract` over (key, segments) pairs in batches that span items.

    Yields (key, features) in input order; a key's features are None if its segments are.
    """
    buf: list = []

    def flush():
        ready = [(k, s) for k, s in buf if s is not None]
        feats = extract(np.concatenate([s for _, s in ready])) if ready else None
        pos = 0
        for k, s in buf:
            if s is None:
                yield k, None
            else:
                yield k, feats[pos : pos + len(s)]
                pos += len(s)
        buf.clear()

    rows = 0
    for key, segs in items:
        buf.append((key, segs))
        rows += 0 if segs is None else len(segs)
        if rows >= min_rows:
            yield from flush()
            rows = 0
    if buf:
        yield from flush()


def cache_name(features_cfg: dict[str, Any], audio_cfg: dict[str, Any]) -> str:
    """Feature-cache file name that changes whenever a setting that affects it changes."""
    key = json.dumps({"features": features_cfg, "audio": audio_cfg}, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    return f"features_{features_cfg['name']}_{digest}.npz"
