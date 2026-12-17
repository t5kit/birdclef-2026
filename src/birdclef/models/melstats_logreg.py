"""One logistic regression per species on standardized features (baseline)."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _fit_one(X: np.ndarray, y: np.ndarray, C: float, max_iter: int):
    return LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced").fit(X, y)


class MelStatsLogReg:
    """`columns: [start, stop]` uses only that slice of the features (e.g. Perch's embedding)."""

    def __init__(
        self,
        C: float = 0.5,
        max_iter: int = 500,
        n_jobs: int = 1,
        columns: list[int] | None = None,
    ) -> None:
        self.C, self.max_iter, self.n_jobs = C, max_iter, n_jobs
        self.columns = columns

    def _select(self, X: np.ndarray) -> np.ndarray:
        return X if self.columns is None else X[:, self.columns[0] : self.columns[1]]

    def fit(self, X: np.ndarray, Y: np.ndarray) -> MelStatsLogReg:
        X = self._select(X)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        Yb = (np.asarray(Y) > 0.5).astype(int)
        pos = Yb.sum(axis=0)
        fittable = [j for j in range(Yb.shape[1]) if 0 < pos[j] < len(Yb)]
        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one)(Xs, Yb[:, j], self.C, self.max_iter) for j in fittable
        )
        self.models_ = dict(zip(fittable, fitted, strict=True))
        # Species never (or always) seen in training get a constant prior.
        self.prior_ = Yb.mean(axis=0).astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(self._select(X))
        out = np.tile(self.prior_, (len(Xs), 1))
        for j, model in self.models_.items():
            out[:, j] = model.predict_proba(Xs)[:, 1]
        return out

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
        return {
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
        out = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        out[:, ~a["fitted"]] = a["prior"][~a["fitted"]]
        return out.astype(np.float32)
