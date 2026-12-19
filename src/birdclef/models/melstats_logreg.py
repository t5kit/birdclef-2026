"""One logistic regression per species on standardized features (baseline)."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _fit_one(X: np.ndarray, y: np.ndarray, C: float, max_iter: int, w: np.ndarray | None):
    model = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced")
    return model.fit(X, y, sample_weight=w)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-30, 1 - 1e-7)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def add_logits(
    z: np.ndarray, X: np.ndarray, logit_columns, weight: float, known: np.ndarray
) -> np.ndarray:
    """Weighted mean of z and a feature block of per-species logits (weights 1 and `weight`).

    Species the block does not cover keep z / (1 + weight). Dividing by (1 + weight) changes no
    ranking, but keeps the result small enough that float32 probabilities do not saturate to
    exactly 0 or 1 (ties there cost AUC).
    """
    lo, hi = (int(c) for c in logit_columns)
    extra = np.asarray(X[:, lo:hi], dtype=np.float64)
    return (z + weight * np.where(known, extra, 0.0)) / (1.0 + weight)


class MelStatsLogReg:
    """One logistic regression per species, optionally blended with given logits.

    - `columns: [start, stop]` uses only that slice of the features (e.g. Perch's embedding).
    - `logit_columns: [start, stop]` + `logit_weight: w` blends the model's logit with those
      columns (one per species, e.g. Perch's own logits): (z + w * column) / (1 + w).
      Species whose column is zero in all training rows (not covered) keep their ranking.
    """

    def __init__(
        self,
        C: float = 0.5,
        max_iter: int = 500,
        n_jobs: int = 1,
        columns: list[int] | None = None,
        logit_columns: list[int] | None = None,
        logit_weight: float = 0.0,
    ) -> None:
        self.C, self.max_iter, self.n_jobs = C, max_iter, n_jobs
        self.columns = columns
        self.logit_columns, self.logit_weight = logit_columns, logit_weight

    def _select(self, X: np.ndarray) -> np.ndarray:
        return X if self.columns is None else X[:, self.columns[0] : self.columns[1]]

    def fit(
        self, X: np.ndarray, Y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> MelStatsLogReg:
        X_full, X = X, self._select(X)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        Yb = (np.asarray(Y) > 0.5).astype(int)
        pos = Yb.sum(axis=0)
        fittable = [j for j in range(Yb.shape[1]) if 0 < pos[j] < len(Yb)]
        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one)(Xs, Yb[:, j], self.C, self.max_iter, sample_weight) for j in fittable
        )
        self.models_ = dict(zip(fittable, fitted, strict=True))
        # Species never (or always) seen in training get a constant prior.
        self.prior_ = Yb.mean(axis=0).astype(np.float32)
        if self.logit_columns is not None:
            lo, hi = self.logit_columns
            self.known_ = np.abs(X_full[:, lo:hi]).max(axis=0) > 0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(self._select(X))
        out = np.tile(self.prior_, (len(Xs), 1))
        for j, model in self.models_.items():
            out[:, j] = model.predict_proba(Xs)[:, 1]
        if self.logit_columns is None or not self.logit_weight:
            return out
        z = add_logits(_logit(out), X, self.logit_columns, self.logit_weight, self.known_)
        return _sigmoid(z).astype(np.float32)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Plain arrays that PortableLogReg needs (no scikit-learn objects)."""
        n_species, dim = len(self.prior_), len(self.scaler_.mean_)
        W = np.zeros((n_species, dim), dtype=np.float64)
        b = np.zeros(n_species, dtype=np.float64)
        for j, model in self.models_.items():
            W[j], b[j] = model.coef_[0], model.intercept_[0]
        fitted = np.zeros(n_species, dtype=bool)
        fitted[list(self.models_)] = True
        cols = np.array(self.columns if self.columns is not None else [0, dim], dtype=np.int64)
        blend = {}
        if self.logit_columns is not None and self.logit_weight:
            blend = {
                "logit_columns": np.array(self.logit_columns, dtype=np.int64),
                "logit_weight": np.array(self.logit_weight, dtype=np.float64),
                "known": self.known_,
            }
        return {
            **blend,
            "mean": self.scaler_.mean_,
            "scale": self.scaler_.scale_,
            "W": W,
            "b": b,
            "fitted": fitted,
            "prior": self.prior_,
            "columns": cols,
        }


class PortableLogReg:
    """numpy-only predictor built from MelStatsLogReg.to_arrays().

    Lets a model trained with one scikit-learn version run where another one is installed
    (e.g. the Kaggle notebook).
    """

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.a = {k: np.asarray(v) for k, v in arrays.items()}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        a = self.a
        lo, hi = (int(c) for c in a["columns"])
        Xs = (np.asarray(X, dtype=np.float64)[:, lo:hi] - a["mean"]) / a["scale"]
        z = Xs @ a["W"].T + a["b"]
        # Exact sigmoid, as scikit-learn's predict_proba (no +-50 clip): the logit blend below
        # reads these probabilities back, so a clip here would change rankings.
        with np.errstate(over="ignore"):
            out = 1.0 / (1.0 + np.exp(-z))
        out[:, ~a["fitted"]] = a["prior"][~a["fitted"]]
        if "logit_columns" in a:
            # Same steps as MelStatsLogReg: float32 probabilities, back to logits, blend.
            z = add_logits(
                _logit(out.astype(np.float32)),
                X,
                a["logit_columns"],
                float(a["logit_weight"]),
                a["known"],
            )
            out = _sigmoid(z)
        return out.astype(np.float32)
