"""One logistic regression per species on standardized features (baseline)."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _fit_one(X: np.ndarray, y: np.ndarray, C: float, max_iter: int):
    return LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced").fit(X, y)


class MelStatsLogReg:
    def __init__(self, C: float = 0.5, max_iter: int = 500, n_jobs: int = 1) -> None:
        self.C, self.max_iter, self.n_jobs = C, max_iter, n_jobs

    def fit(self, X: np.ndarray, Y: np.ndarray) -> MelStatsLogReg:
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
        Xs = self.scaler_.transform(X)
        out = np.tile(self.prior_, (len(Xs), 1))
        for j, model in self.models_.items():
            out[:, j] = model.predict_proba(Xs)[:, 1]
        return out
