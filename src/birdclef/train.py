"""Cross-validation on the labeled soundscapes, then a final fit on everything.

Per fold: train = all train_audio crops + labeled soundscape segments of the other folds,
validation = labeled soundscape segments of this fold.
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from birdclef.config import Config
from birdclef.evaluation import macro_auc_skip_empty
from birdclef.models import build_model
from birdclef.preprocess import feature_cache_path
from birdclef.tracking import log_result


def load_features(cfg: Config) -> dict[str, np.ndarray]:
    path = feature_cache_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `birdclef preprocess --exp ...` first")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def segment_folds(cfg: Config, scape_file: np.ndarray) -> np.ndarray:
    if not cfg.folds_csv.exists():
        raise FileNotFoundError(f"{cfg.folds_csv} not found; run `birdclef split` first")
    folds = pd.read_csv(cfg.folds_csv)
    lookup = dict(zip(folds["filename"], folds["fold"], strict=True))
    return np.array([lookup.get(f, -1) for f in scape_file], dtype=int)


def run_cv(cfg: Config, *, log: bool = True) -> float | None:
    t0 = time.time()
    d = load_features(cfg)
    species = d["species"].tolist()
    fold_of = segment_folds(cfg, d["scape_file"])
    fold_ids = sorted(f for f in set(fold_of.tolist()) if f >= 0)

    oof = np.full(d["Y_scape"].shape, np.nan, dtype=np.float32)
    fold_scores = []
    for k in fold_ids:
        tr, va = fold_of != k, fold_of == k
        X = np.concatenate([d["X_audio"], d["X_scape"][tr]])
        Y = np.concatenate([d["Y_audio"], d["Y_scape"][tr]])
        model = build_model(cfg).fit(X, Y)
        oof[va] = model.predict_proba(d["X_scape"][va])
        score = macro_auc_skip_empty(d["Y_scape"][va], oof[va])
        fold_scores.append(score)
        print(f"[train] fold {k}: {score:.4f} ({va.sum()} segments)")

    scored = fold_of >= 0
    cv = macro_auc_skip_empty(d["Y_scape"][scored], oof[scored]) if fold_ids else None
    print(f"[train] CV ({cfg['metric']['name']}): {cv}")

    final = build_model(cfg).fit(
        np.concatenate([d["X_audio"], d["X_scape"]]), np.concatenate([d["Y_audio"], d["Y_scape"]])
    )
    out_dir = cfg.experiment_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": final, "species": species, "features": cfg["features"], "audio": cfg["audio"]},
        out_dir / "model.joblib",
    )
    np.savez_compressed(out_dir / "oof.npz", oof=oof, fold=fold_of, scape_file=d["scape_file"])
    print(f"[train] model -> {out_dir / 'model.joblib'}")

    if log:
        log_result(
            experiment=cfg.experiment_name,
            cv_score=cv,
            fold_scores=fold_scores,
            config={k: cfg.get(k) for k in ("features", "model")},
            runtime_sec=round(time.time() - t0, 1),
        )
    return cv
