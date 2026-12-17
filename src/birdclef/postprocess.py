"""Post-processing of per-window probabilities within one soundscape file (CPU, numpy only).

Config (`postprocess:` in an experiment yaml; all optional, 0 = off):

- `smooth: a`: each window's logit becomes (1 - a) * own + a * mean of its direct neighbours
  (windows whose end times are one segment apart).
- `file_max: b`: then (logit + b * file max logit) / (1 + b), per species. A species heard
  clearly somewhere in the file is likely present in its quieter windows too.

Both steps are weighted means of logits, so values never grow and float32 probabilities do
not saturate to 0 / 1.
"""

from __future__ import annotations

import numpy as np

from birdclef.models.melstats_logreg import _logit, _sigmoid


def postprocess_file(
    probs: np.ndarray,
    ends: np.ndarray,
    *,
    segment_sec: float,
    smooth: float = 0.0,
    file_max: float = 0.0,
) -> np.ndarray:
    """Probabilities (windows x species) of one file, windows in any order."""
    if not smooth and not file_max:
        return probs
    order = np.argsort(ends, kind="stable")
    z = _logit(probs[order])
    e = np.asarray(ends, dtype=np.float64)[order]
    if smooth:
        out = z.copy()
        for i in range(len(z)):
            nb = [
                j
                for j in (i - 1, i + 1)
                if 0 <= j < len(z) and abs(abs(e[j] - e[i]) - segment_sec) < 1e-3
            ]
            if nb:
                out[i] = (1 - smooth) * z[i] + smooth * z[nb].mean(axis=0)
        z_s = out
    else:
        z_s = z
    if file_max:
        z_s = (z_s + file_max * z.max(axis=0)) / (1.0 + file_max)
    result = np.empty_like(probs, dtype=np.float32)
    result[order] = _sigmoid(z_s)
    return result


def postprocess(
    probs: np.ndarray, files: np.ndarray, ends: np.ndarray, cfg: dict | None, segment_sec: float
) -> np.ndarray:
    """Apply postprocess_file to every file in a block of rows."""
    if not cfg or not any(cfg.values()):
        return probs
    out = np.empty_like(probs, dtype=np.float32)
    for f in np.unique(files):
        idx = np.where(files == f)[0]
        out[idx] = postprocess_file(probs[idx], ends[idx], segment_sec=segment_sec, **cfg)
    return out
