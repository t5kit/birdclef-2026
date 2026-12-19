"""Site and hour priors from the labeled soundscapes, added in logit space (numpy only).

Soundscape names carry the recording site and start time, e.g.
BC2026_Train_0001_S05_20250227_010002.ogg (site S05, 01:00:02); test names follow the same
pattern. For each site and each hour, the share of labeled 5 s windows where a species is
present, shrunk towards the overall share:

    p(key) = (positives(key) + shrink * p_all) / (windows(key) + shrink)

and each window's logit gets  hour * (logit p(hour) - logit p_all)
                             + site * (logit p(site) - logit p_all).

A site or hour that the labeled data never saw adds nothing.

Config (`priors:` in an experiment yaml): `hour: b_h`, `site: b_s`, `shrink: m`.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from birdclef.models.melstats_logreg import _logit, _sigmoid

_NAME = re.compile(r"_(S\d+)_(\d{8})_(\d{2})\d{4}")


def site_hour(name: str) -> tuple[str, int] | None:
    """('S05', 1) from a soundscape file name or stem; None if the name has no site / time."""
    m = _NAME.search(Path(name).name)
    return (m.group(1), int(m.group(3))) if m else None


def fit_priors(files: np.ndarray, Y: np.ndarray, shrink: float) -> dict[str, np.ndarray]:
    """Prior tables from labeled windows (files: one name per window; Y: windows x species)."""
    Y = (np.asarray(Y) > 0.5).astype(np.float64)
    p_all = np.clip(Y.mean(axis=0), 1e-5, 1 - 1e-5)
    keys = [site_hour(str(f)) for f in files]
    out: dict[str, np.ndarray] = {"prior_all": p_all}
    for kind, pos in (("site", 0), ("hour", 1)):
        values = np.array([k[pos] if k else None for k in keys], dtype=object)
        names = sorted({v for v in values if v is not None})
        table = np.zeros((len(names), Y.shape[1]))
        for i, name in enumerate(names):
            sel = values == name
            table[i] = (Y[sel].sum(axis=0) + shrink * p_all) / (sel.sum() + shrink)
        out[f"prior_{kind}_keys"] = np.array([str(n) for n in names])
        out[f"prior_{kind}"] = np.clip(table, 1e-5, 1 - 1e-5)
    return out


def prior_delta(name: str, tables: dict[str, np.ndarray], cfg: dict) -> np.ndarray:
    """Logit shift (species,) for one file."""
    delta = np.zeros(len(tables["prior_all"]))
    key = site_hour(name)
    if key is None:
        return delta
    base = _logit(tables["prior_all"])
    for kind, value in (("site", key[0]), ("hour", str(key[1]))):
        weight = float(cfg.get(kind, 0.0))
        names = tables[f"prior_{kind}_keys"].tolist()
        if weight and value in names:
            delta += weight * (_logit(tables[f"prior_{kind}"][names.index(value)]) - base)
    return delta


def apply_priors(
    probs: np.ndarray, files: np.ndarray, tables: dict[str, np.ndarray], cfg: dict
) -> np.ndarray:
    """Probabilities (windows x species) with the prior shift of each window's file."""
    out = np.empty_like(probs, dtype=np.float32)
    for f in np.unique(files):
        idx = np.where(files == f)[0]
        z = _logit(probs[idx]) + prior_delta(str(f), tables, cfg)
        out[idx] = _sigmoid(z)
    return out
