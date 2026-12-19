"""Inference on a folder of soundscapes -> submission.csv.

Runs on CPU only (the competition disables GPU submissions; the limit is 90 minutes).
row_id is "<soundscape stem>_<segment end in seconds>", e.g. BC2026_Test_0001_S05_20250227_010002_20.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from birdclef.config import Config
from birdclef.dataio.audio import read_audio, split_segments
from birdclef.features import build_extractor, runs_in_main_process
from birdclef.models.melstats_logreg import PortableLogReg, _logit, _sigmoid
from birdclef.postprocess import postprocess_file
from birdclef.preprocess import _WORKER, extractor_context, map_files
from birdclef.priors import prior_delta


def _featurize(path: str) -> np.ndarray:
    """All 5-second segments of a soundscape (features, or raw audio for a big model)."""
    wave = read_audio(path, _WORKER["sr"])
    segs = split_segments(wave, _WORKER["sr"], _WORKER["seg"])
    return segs if _WORKER["extract"] is None else _WORKER["extract"](segs)


def load_model(path: Path) -> dict:
    """model.joblib (pickled bundle) or model.npz (portable: arrays + JSON metadata)."""
    if path.suffix != ".npz":
        return joblib.load(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta"}
    tables = {k: v for k, v in arrays.items() if k.startswith("prior_")}
    model = PortableLogReg({k: v for k, v in arrays.items() if not k.startswith("prior_")})
    return {**meta, "model": model, "prior_tables": tables}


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
    bundle = load_model(Path(model_path))
    species: list[str] = bundle["species"]
    input_dir = input_dir or cfg.data_path("test_soundscapes_dir")
    output = output or cfg.experiment_dir / "submission.csv"
    files = sorted(str(p) for p in Path(input_dir).glob("*.ogg"))

    rows, preds = [], []
    if files:
        sr, seg = int(bundle["audio"]["sample_rate"]), int(bundle["audio"]["segment_sec"])
        features_cfg = bundle["features"]
        read_only = runs_in_main_process(features_cfg)
        init = (features_cfg, sr, seg, read_only)
        model = None
        if read_only:
            model = build_extractor(features_cfg, sr, **extractor_context(cfg))
        for path, feats in zip(
            files, map_files(_featurize, files, init, n_jobs, model), strict=True
        ):
            stem = Path(path).stem
            ends = np.arange(1, len(feats) + 1) * seg
            rows += [f"{stem}_{e}" for e in ends]
            probs = bundle["model"].predict_proba(feats)
            pp = bundle.get("postprocess")
            if pp:
                probs = postprocess_file(probs, ends, segment_sec=seg, **pp)
            pri = bundle.get("priors")
            if pri:
                z = _logit(probs) + prior_delta(stem, bundle["prior_tables"], pri)
                probs = _sigmoid(z).astype(np.float32)
            preds.append(probs)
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
