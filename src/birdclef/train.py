"""Cross-validation on the labeled soundscapes, then a final fit on everything.

Per fold: train = all train_audio crops + labeled soundscape segments of the other folds,
validation = labeled soundscape segments of this fold, post-processed per file as in predict.
This runs for two fold assignments:
the site folds (folds.csv, whose pooled score is `cv_score`) and the species-coverage folds
(folds_species.csv). See experiments/strategy.md for how to read them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from birdclef.config import Config
from birdclef.evaluation import macro_auc_skip_empty
from birdclef.models import build_model
from birdclef.postprocess import postprocess
from birdclef.preprocess import feature_cache_path
from birdclef.priors import apply_priors, fit_priors
from birdclef.tracking import log_result


def load_features(cfg: Config) -> dict[str, np.ndarray]:
    path = feature_cache_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `birdclef preprocess --exp ...` first")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def segment_folds(folds_csv: Path, scape_file: np.ndarray) -> np.ndarray:
    if not folds_csv.exists():
        raise FileNotFoundError(f"{folds_csv} not found; run `birdclef split` first")
    folds = pd.read_csv(folds_csv)
    lookup = dict(zip(folds["filename"], folds["fold"], strict=True))
    return np.array([lookup.get(f, -1) for f in scape_file], dtype=int)


def trainable_species(d: dict[str, np.ndarray], fold_of: np.ndarray) -> np.ndarray:
    """Species with a training positive in every fold where they appear in validation.

    A species that only occurs in the held-out fold (and has no train_audio) can only get a
    constant prediction there, which drags the pooled AUC below 0.5 for reasons that have
    nothing to do with the model. Scores restricted to these species avoid that.
    """
    audio_pos = d["Y_audio"].sum(axis=0) > 0
    ok = np.ones(d["Y_scape"].shape[1], dtype=bool)
    for k in sorted(set(fold_of.tolist()) - {-1}):
        va, tr = fold_of == k, (fold_of != k) & (fold_of >= 0)
        in_val = d["Y_scape"][va].sum(axis=0) > 0
        in_train = audio_pos | (d["Y_scape"][tr].sum(axis=0) > 0)
        ok &= ~in_val | in_train
    return ok


def row_weights(cfg: Config, n_audio: int, n_scape: int) -> np.ndarray | None:
    """Training row weights: 1 for train_audio crops, `train.scape_weight` for soundscape rows."""
    w = (cfg.get("train") or {}).get("scape_weight", 1.0)
    if w == 1.0:
        return None
    return np.concatenate([np.ones(n_audio), np.full(n_scape, float(w))])


def cross_validate(cfg: Config, d: dict[str, np.ndarray], fold_of: np.ndarray, tag: str) -> dict:
    """Out-of-fold predictions and scores for one fold assignment."""
    fold_ids = sorted(f for f in set(fold_of.tolist()) if f >= 0)
    oof = np.full(d["Y_scape"].shape, np.nan, dtype=np.float32)
    fold_scores = []
    for k in fold_ids:
        tr, va = (fold_of != k) & (fold_of >= 0), fold_of == k
        X = np.concatenate([d["X_audio"], d["X_scape"][tr]])
        Y = np.concatenate([d["Y_audio"], d["Y_scape"][tr]])
        w = row_weights(cfg, len(d["X_audio"]), int(tr.sum()))
        model = build_model(cfg).fit(X, Y, sample_weight=w)
        oof[va] = postprocess(
            model.predict_proba(d["X_scape"][va]),
            d["scape_file"][va],
            d["scape_end"][va],
            cfg.get("postprocess"),
            cfg["audio"]["segment_sec"],
        )
        pri = cfg.get("priors")
        if pri:  # tables from the training folds' labeled windows only
            tables = fit_priors(d["scape_file"][tr], d["Y_scape"][tr], float(pri["shrink"]))
            oof[va] = apply_priors(oof[va], d["scape_file"][va], tables, pri)
        score = macro_auc_skip_empty(d["Y_scape"][va], oof[va])
        fold_scores.append(score)
        print(f"[train] {tag} fold {k}: {score:.4f} ({va.sum()} segments)")

    scored = fold_of >= 0
    y, p = d["Y_scape"][scored], oof[scored]
    pooled = macro_auc_skip_empty(y, p) if fold_ids else None
    keep = trainable_species(d, fold_of) & (y.sum(axis=0) > 0)
    trainable = macro_auc_skip_empty(y[:, keep], p[:, keep]) if keep.any() else None
    result = {
        "pooled": pooled,
        "trainable": trainable,
        "n_trainable": int(keep.sum()),
        "n_scored": int((y.sum(axis=0) > 0).sum()),
        "fold_mean": float(np.mean(fold_scores)) if fold_scores else None,
        "fold_scores": fold_scores,
    }
    print(
        f"[train] {tag} CV pooled {pooled} | trainable species "
        f"{result['n_trainable']}/{result['n_scored']}: {trainable}"
    )
    return {"scores": result, "oof": oof}


def fit_final(cfg: Config, d: dict[str, np.ndarray] | None = None) -> Path:
    """Fit on all train_audio crops and all labeled soundscape segments; save model.joblib."""
    d = load_features(cfg) if d is None else d
    final = build_model(cfg).fit(
        np.concatenate([d["X_audio"], d["X_scape"]]),
        np.concatenate([d["Y_audio"], d["Y_scape"]]),
        sample_weight=row_weights(cfg, len(d["X_audio"]), len(d["X_scape"])),
    )
    out = cfg.experiment_dir / "model.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final,
        "species": d["species"].tolist(),
        "features": cfg["features"],
        "audio": cfg["audio"],
        "postprocess": cfg.get("postprocess") or {},
        "priors": cfg.get("priors") or {},
        "prior_tables": (
            fit_priors(d["scape_file"], d["Y_scape"], float(cfg["priors"]["shrink"]))
            if cfg.get("priors")
            else {}
        ),
    }
    joblib.dump(bundle, out)
    print(f"[train] model -> {out}")
    if hasattr(final, "to_arrays"):
        arrays = {**final.to_arrays(), **bundle["prior_tables"]}
        portable = save_portable(out.with_suffix(".npz"), arrays, bundle)
        print(f"[train] portable model (numpy only) -> {portable}")
    return out


def save_portable(path: Path, arrays: dict[str, np.ndarray], bundle: dict) -> Path:
    """Model as plain arrays + JSON metadata: loads with any numpy, no pickle."""
    meta = {k: bundle[k] for k in ("species", "features", "audio", "postprocess", "priors")}
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def run_cv(cfg: Config, *, log: bool = True) -> float | None:
    """CV on the site folds (cv_score, the main yardstick) and on the species folds."""
    t0 = time.time()
    d = load_features(cfg)
    out_dir = cfg.experiment_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    schemes = {"site": cfg.folds_csv, "species": cfg.species_folds_csv}
    scores = {}
    for tag, folds_csv in schemes.items():
        fold_of = segment_folds(folds_csv, d["scape_file"])
        res = cross_validate(cfg, d, fold_of, tag)
        scores[tag] = res["scores"]
        name = "oof.npz" if tag == "site" else f"oof_{tag}.npz"
        np.savez_compressed(
            out_dir / name, oof=res["oof"], fold=fold_of, scape_file=d["scape_file"]
        )
    cv = scores["site"]["pooled"]
    print(f"[train] CV ({cfg['metric']['name']}, site folds): {cv}")

    fit_final(cfg, d)

    if log:
        log_result(
            experiment=cfg.experiment_name,
            cv_score=cv,
            fold_scores=scores["site"]["fold_scores"],
            scores=scores,
            config={
                k: cfg.get(k)
                for k in ("features", "model", "train", "postprocess", "priors")
                if cfg.get(k)
            },
            runtime_sec=round(time.time() - t0, 1),
        )
    return cv
