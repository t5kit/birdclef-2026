"""Inference on a folder of soundscapes -> submission.csv.

Runs on CPU only (the competition disables GPU submissions; the limit is 90 minutes).
row_id is "<soundscape stem>_<segment end in seconds>", e.g. BC2026_Test_0001_S05_20250227_010002_20.
"""

from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from birdclef.config import Config
from birdclef.dataio.audio import read_audio, split_segments
from birdclef.features import build_extractor

_WORKER: dict = {}


def _init_worker(features_cfg: dict, sample_rate: int, segment_sec: int) -> None:
    _WORKER["extract"] = build_extractor(features_cfg, sample_rate)
    _WORKER["sr"], _WORKER["seg"] = sample_rate, segment_sec


def _featurize(path: str) -> tuple[list[str], np.ndarray]:
    wave = read_audio(path, _WORKER["sr"])
    segs = split_segments(wave, _WORKER["sr"], _WORKER["seg"])
    stem = Path(path).stem
    row_ids = [f"{stem}_{(i + 1) * _WORKER['seg']}" for i in range(len(segs))]
    return row_ids, _WORKER["extract"](segs)


def run_predict(
    cfg: Config,
    *,
    input_dir: Path | None = None,
    output: Path | None = None,
    model_path: Path | None = None,
    n_jobs: int = 1,
) -> Path:
    t0 = time.time()
    model_path = model_path or cfg.experiment_dir / "model.joblib"
    bundle = joblib.load(model_path)
    species: list[str] = bundle["species"]
    input_dir = input_dir or cfg.data_path("test_soundscapes_dir")
    output = output or cfg.experiment_dir / "submission.csv"
    files = sorted(str(p) for p in Path(input_dir).glob("*.ogg"))

    rows, preds = [], []
    if files:
        sr, seg = int(bundle["audio"]["sample_rate"]), int(bundle["audio"]["segment_sec"])
        init = (bundle["features"], sr, seg)
        if n_jobs > 1:
            with Pool(n_jobs, initializer=_init_worker, initargs=init) as pool:
                results = list(pool.imap(_featurize, files, chunksize=4))
        else:
            _init_worker(*init)
            results = [_featurize(f) for f in files]
        for row_ids, feats in results:
            rows += row_ids
            preds.append(bundle["model"].predict_proba(feats))
    probs = np.concatenate(preds) if preds else np.zeros((0, len(species)), dtype=np.float32)

    sub = pd.DataFrame(probs, columns=species)
    sub.insert(0, "row_id", rows)
    # Follow the column order of sample_submission when it is available.
    sample = cfg.data_path("sample_submission")
    if sample.exists():
        cols = pd.read_csv(sample, nrows=0).columns.tolist()
        for c in cols:
            if c not in sub.columns:
                sub[c] = 0.0
        sub = sub[cols]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output, index=False)
    print(f"[predict] {len(files)} files, {len(sub)} rows, {time.time() - t0:.0f}s -> {output}")
    return output
