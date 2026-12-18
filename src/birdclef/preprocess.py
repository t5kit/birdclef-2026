"""Turn audio into a feature cache (one .npz per feature setting).

Two sources:
  - train_audio: focal recordings (xeno-canto / iNaturalist), a few 5-second crops per file
  - train_soundscapes: expert-labeled 5-second segments (used for validation, and training)

`--soundscapes` instead caches every 5-second window of every train_soundscapes file
(labeled or not) in a second file, for models that look at a whole file at once.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from birdclef.config import Config
from birdclef.dataio.audio import crop, read_audio, split_segments
from birdclef.dataio.tables import load_soundscape_labels, load_train_meta, multi_hot, species_list
from birdclef.features import (
    batched,
    build_extractor,
    cache_name,
    extractor_dim,
    runs_in_main_process,
)

_WORKER: dict = {}
CHUNK = 256  # files per round trip to the workers (bounds memory for raw audio)


def extractor_context(cfg: Config) -> dict:
    """Settings an extractor needs that depend on where it runs."""
    if cfg["features"]["name"] == "cnn":
        return {"model_dir": cfg.cnn_model_dir}
    if cfg["features"]["name"] != "perch":
        return {}
    tax = pd.read_csv(cfg.data_path("taxonomy_csv"))
    sci = dict(zip(tax["primary_label"].astype(str), tax["scientific_name"], strict=True))
    return {
        "model_dir": cfg.perch_model_dir,
        "target_names": [sci.get(s, "") for s in species_list(cfg)],
    }


def _init_worker(
    features_cfg: dict, sample_rate: int, segment_sec: int, read_only: bool = False
) -> None:
    """Workers read audio; with `read_only` (a big model) the caller extracts features."""
    _WORKER["extract"] = None if read_only else build_extractor(features_cfg, sample_rate)
    _WORKER["sr"], _WORKER["seg"] = sample_rate, segment_sec
    _WORKER["max_crops"] = int(features_cfg.get("max_crops_per_file", 1))


def _finish(segs: np.ndarray) -> np.ndarray:
    return segs if _WORKER["extract"] is None else _WORKER["extract"](segs)


def _audio_job(path: str) -> np.ndarray | None:
    try:
        wave = read_audio(path, _WORKER["sr"])
        segs = split_segments(wave, _WORKER["sr"], _WORKER["seg"], _WORKER["max_crops"])
        return _finish(segs)
    # One broken file must not stop the whole run.
    except Exception as e:  # noqa: BLE001
        print(f"[preprocess] failed: {Path(path).name}: {e}")
        return None


def _soundscape_job(args: tuple[str, list[tuple[float, float]]]) -> np.ndarray | None:
    path, spans = args
    try:
        wave = read_audio(path, _WORKER["sr"])
        segs = np.stack([crop(wave, _WORKER["sr"], s, e) for s, e in spans])
        return _finish(segs)
    except Exception as e:  # noqa: BLE001
        print(f"[preprocess] failed: {Path(path).name}: {e}")
        return None


def full_file_job(path: str) -> np.ndarray | None:
    """All 5-second segments of a soundscape (features, or raw audio for a big model)."""
    try:
        wave = read_audio(path, _WORKER["sr"])
        return _finish(split_segments(wave, _WORKER["sr"], _WORKER["seg"]))
    except Exception as e:  # noqa: BLE001
        print(f"[preprocess] failed: {Path(path).name}: {e}")
        return None


def _chunked_map(pool, func, jobs: list) -> Iterator:
    """pool.map in chunks, keeping one chunk in flight while the caller works on the last."""
    chunks = [jobs[i : i + CHUNK] for i in range(0, len(jobs), CHUNK)]
    pending = pool.map_async(func, chunks[0], chunksize=4) if chunks else None
    for i in range(len(chunks)):
        done = pending.get()
        if i + 1 < len(chunks):
            pending = pool.map_async(func, chunks[i + 1], chunksize=4)
        yield from done


def map_files(func, jobs: list, init: tuple, n_jobs: int, model=None, label: str = "") -> list:
    """Run `func` over `jobs` (audio reading in workers); apply `model` in this process."""
    t0, out = time.time(), []
    if n_jobs > 1:
        pool = Pool(n_jobs, initializer=_init_worker, initargs=init)
        results = _chunked_map(pool, func, jobs)
    else:
        pool = None
        _init_worker(*init)
        results = (func(j) for j in jobs)
    try:
        if model is not None:
            results = (f for _, f in batched(model, enumerate(results)))
        for i, feats in enumerate(results, 1):
            out.append(feats)
            if label and (i % 2000 == 0 or i == len(jobs)):
                rate = (time.time() - t0) / i
                print(
                    f"[preprocess] {label}: {i}/{len(jobs)} files, "
                    f"eta {rate * (len(jobs) - i) / 60:.0f} min",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def feature_cache_path(cfg: Config) -> Path:
    return cfg.processed_root / cache_name(cfg["features"], cfg["audio"])


def soundscape_cache_path(cfg: Config) -> Path:
    path = feature_cache_path(cfg)
    return path.with_name(path.stem + "_soundscapes.npz")


def run_preprocess_soundscapes(
    cfg: Config, *, limit: int | None = None, n_jobs: int = 1, overwrite: bool = False
) -> Path:
    """Every window of every train_soundscapes file -> X (files, windows, dim) as float16."""
    out = soundscape_cache_path(cfg)
    if out.exists() and not overwrite:
        print(f"[preprocess] cache exists, skipping: {out}")
        return out
    t0 = time.time()
    paths = sorted(str(p) for p in cfg.data_path("train_soundscapes_dir").glob("*.ogg"))
    if limit:
        paths = paths[:limit]
    read_only = runs_in_main_process(cfg["features"])
    init = (cfg["features"], cfg.sample_rate, cfg.segment_sec, read_only)
    model = None
    if read_only:
        model = build_extractor(cfg["features"], cfg.sample_rate, **extractor_context(cfg))
    feats = map_files(full_file_job, paths, init, n_jobs, model, "all soundscapes")
    n_win = max((len(f) for f in feats if f is not None), default=0)
    dim = extractor_dim(cfg["features"], len(species_list(cfg)))
    X = np.zeros((len(paths), n_win, dim), dtype=np.float16)
    n_valid = np.zeros(len(paths), dtype=np.int16)
    for i, f in enumerate(feats):
        if f is not None:
            X[i, : len(f)] = f[:n_win]
            n_valid[i] = min(len(f), n_win)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X, n_valid=n_valid, files=np.array([Path(p).name for p in paths]))
    n_fail = sum(f is None for f in feats)
    print(
        f"[preprocess] {len(paths)} soundscapes x {n_win} windows, {n_fail} failed files, "
        f"{time.time() - t0:.0f}s -> {out}"
    )
    return out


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

    read_only = runs_in_main_process(cfg["features"])
    init = (cfg["features"], cfg.sample_rate, cfg.segment_sec, read_only)
    model = None
    if read_only:
        model = build_extractor(cfg["features"], cfg.sample_rate, **extractor_context(cfg))
    # Soundscapes first: they are few, and a mistake shows up early.
    scape_feats = map_files(_soundscape_job, scape_jobs, init, n_jobs, model, "soundscapes")
    audio_feats = map_files(_audio_job, audio_paths, init, n_jobs, model, "train_audio")

    dim = extractor_dim(cfg["features"], len(species))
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
