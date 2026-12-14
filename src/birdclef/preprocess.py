"""Turn audio into a feature cache (one .npz per feature setting).

Two sources:
  - train_audio: focal recordings (xeno-canto / iNaturalist), a few 5-second crops per file
  - train_soundscapes: expert-labeled 5-second segments (used for validation, and training)
"""

from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from birdclef.config import Config
from birdclef.dataio.audio import crop, read_audio, split_segments
from birdclef.dataio.tables import load_soundscape_labels, load_train_meta, multi_hot, species_list
from birdclef.features import build_extractor, cache_name

_WORKER: dict = {}


def _init_worker(features_cfg: dict, sample_rate: int, segment_sec: int) -> None:
    _WORKER["extract"] = build_extractor(features_cfg, sample_rate)
    _WORKER["sr"], _WORKER["seg"] = sample_rate, segment_sec
    _WORKER["max_crops"] = int(features_cfg.get("max_crops_per_file", 1))


def _audio_job(path: str) -> np.ndarray | None:
    try:
        wave = read_audio(path, _WORKER["sr"])
        segs = split_segments(wave, _WORKER["sr"], _WORKER["seg"], _WORKER["max_crops"])
        return _WORKER["extract"](segs)
    except Exception as e:  # noqa: BLE001: one broken file must not stop the whole run
        print(f"[preprocess] failed: {Path(path).name}: {e}")
        return None


def _soundscape_job(args: tuple[str, list[tuple[float, float]]]) -> np.ndarray | None:
    path, spans = args
    try:
        wave = read_audio(path, _WORKER["sr"])
        segs = np.stack([crop(wave, _WORKER["sr"], s, e) for s, e in spans])
        return _WORKER["extract"](segs)
    except Exception as e:  # noqa: BLE001
        print(f"[preprocess] failed: {Path(path).name}: {e}")
        return None


def feature_cache_path(cfg: Config) -> Path:
    return cfg.processed_root / cache_name(cfg["features"], cfg["audio"])


def run_preprocess(
    cfg: Config, *, limit: int | None = None, n_jobs: int = 1, overwrite: bool = False
) -> Path:
    out = feature_cache_path(cfg)
    if out.exists() and not overwrite:
        print(f"[preprocess] cache exists, skipping: {out}")
        return out
    t0 = time.time()
    species = species_list(cfg)
    index = {s: i for i, s in enumerate(species)}
    use_secondary = bool(cfg["features"].get("use_secondary_labels", True))

    meta = load_train_meta(cfg)
    meta = meta[meta["primary_label"].isin(index)]
    if limit:
        meta = meta.head(limit)
    audio_dir = cfg.data_path("train_audio_dir")
    audio_paths = [str(audio_dir / f) for f in meta["filename"]]

    labels = load_soundscape_labels(cfg)
    scape_dir = cfg.data_path("train_soundscapes_dir")
    scape_groups = list(labels.groupby("filename", sort=True))
    if limit:
        scape_groups = scape_groups[:limit]
    scape_jobs = [
        (str(scape_dir / name), list(zip(g["start_sec"], g["end_sec"], strict=True)))
        for name, g in scape_groups
    ]

    init = (cfg["features"], cfg.sample_rate, cfg.segment_sec)
    if n_jobs > 1:
        with Pool(n_jobs, initializer=_init_worker, initargs=init) as pool:
            audio_feats = pool.map(_audio_job, audio_paths, chunksize=8)
            scape_feats = pool.map(_soundscape_job, scape_jobs, chunksize=1)
    else:
        _init_worker(*init)
        audio_feats = [_audio_job(p) for p in audio_paths]
        scape_feats = [_soundscape_job(j) for j in scape_jobs]

    dim = build_extractor(cfg["features"], cfg.sample_rate).dim
    X_audio, Y_audio, audio_file = [], [], []
    for (_, row), feats in zip(meta.iterrows(), audio_feats, strict=True):
        if feats is None:
            continue
        labels_row = [row["primary_label"], *(row["secondary_labels"] if use_secondary else [])]
        y = multi_hot(labels_row, index)
        X_audio.append(feats)
        Y_audio.append(np.repeat(y[None], len(feats), axis=0))
        audio_file += [row["filename"]] * len(feats)

    X_scape, Y_scape, scape_file, scape_end = [], [], [], []
    for (name, g), feats in zip(scape_groups, scape_feats, strict=True):
        if feats is None:
            continue
        X_scape.append(feats)
        Y_scape.append(np.stack([multi_hot(ls, index) for ls in g["labels"]]))
        scape_file += [name] * len(g)
        scape_end += g["end_sec"].tolist()

    def stack(parts: list[np.ndarray], width: int) -> np.ndarray:
        return np.concatenate(parts) if parts else np.zeros((0, width), dtype=np.float32)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        species=np.array(species),
        X_audio=stack(X_audio, dim),
        Y_audio=stack(Y_audio, len(species)),
        audio_file=np.array(audio_file),
        X_scape=stack(X_scape, dim),
        Y_scape=stack(Y_scape, len(species)),
        scape_file=np.array(scape_file),
        scape_end=np.array(scape_end, dtype=np.float32),
    )
    n_fail = sum(f is None for f in audio_feats) + sum(f is None for f in scape_feats)
    print(
        f"[preprocess] {len(audio_file)} audio crops, {len(scape_file)} soundscape segments, "
        f"{n_fail} failed files, {time.time() - t0:.0f}s -> {out}"
    )
    return out
