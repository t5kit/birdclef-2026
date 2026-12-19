"""Pseudo-labels: unlabeled train_soundscapes windows labeled by a teacher model.

The teacher's probabilities become hard labels (p > threshold) with a confidence weight
`weight * |2p - 1|`, so a clear call counts fully and an unsure one barely counts. The rows join
the training set like any other row.

Screening (CPU; a Kaggle CPU notebook keeps the local machine free):

  python -m birdclef.pseudo --data <dir> --windows 30000 --weights 1,3 --hours 10

<dir> holds the Perch feature cache (features_perch_*.npz without the _soundscapes suffix),
the whole-soundscape cache (*_soundscapes.npz), folds.csv, folds_species.csv and
teacher_<scheme>_<fold>.npy: the exp004 model fit without that fold, applied to every
unlabeled soundscape (files x 12 x species, post-processed probabilities). A teacher never
saw the labels of the fold it is scored on. Only the species the CV scores are fit (fast).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def pseudo_rows(
    X: np.ndarray,
    n_valid: np.ndarray,
    P: np.ndarray,
    n_rows: int,
    *,
    weight: float,
    threshold: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `n_rows` real windows: features, hard labels, per-species weights.

    X: (files, windows, dim); n_valid: real windows per file; P: (files, windows, species).
    """
    real = np.arange(X.shape[1])[None, :] < np.asarray(n_valid)[:, None]
    fi, wi = np.nonzero(real)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(fi), size=min(n_rows, len(fi)), replace=False)
    fi, wi = fi[pick], wi[pick]
    p = P[fi, wi].astype(np.float32)
    return X[fi, wi].astype(np.float32), (p > threshold).astype(np.int8), weight * np.abs(2 * p - 1)


def _screen(args) -> None:
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from birdclef.config import load_config
    from birdclef.evaluation import macro_auc_skip_empty
    from birdclef.models.melstats_logreg import _sigmoid
    from birdclef.postprocess import postprocess
    from birdclef.train import segment_folds, trainable_species

    t0 = time.time()
    deadline = t0 + args.hours * 3600
    root = Path(args.data)
    npz = sorted(p for p in root.rglob("features_perch_*.npz") if "_soundscapes" not in p.name)
    scape_npz = sorted(root.rglob("features_perch_*_soundscapes.npz"))
    d = dict(np.load(npz[0]))
    sc = np.load(scape_npz[0])
    SX, SN, SF = sc["X"], sc["n_valid"], sc["files"]
    labeled = set(d["scape_file"].tolist())
    unl = np.array([f not in labeled for f in SF])
    SXu, SNu = SX[unl], SN[unl]
    print(f"labeled windows {len(d['scape_file'])}, unlabeled files {unl.sum()}", flush=True)

    cfg = load_config("exp004", paths="kaggle")
    cols = np.where(d["Y_scape"].sum(0) > 0)[0]
    known = np.abs(d["X_audio"][:, 1536:]).max(0) > 0
    D = 1536
    weights = [float(w) for w in args.weights.split(",")]
    results = []

    def fit_one(Xs, y, w):
        m = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
        return m.fit(Xs, y, sample_weight=w)

    for pw in weights:
        for scheme in ("site", "species"):
            csv = next(root.rglob("folds.csv" if scheme == "site" else "folds_species.csv"))
            fo = segment_folds(csv, d["scape_file"])
            Z = np.zeros(d["Y_scape"].shape, np.float32)
            for k in range(5):
                if time.time() > deadline:
                    print("time budget reached; stopping", flush=True)
                    (Path(args.out) / "pseudo_results.json").write_text(json.dumps(results))
                    return
                tr, va = (fo != k) & (fo >= 0), fo == k
                T = np.load(next(root.rglob(f"teacher_{scheme}_{k}.npy")))
                Xp, Yp, Wp = pseudo_rows(SXu[..., :D], SNu, T, args.windows, weight=pw, seed=k)
                X = np.concatenate([d["X_audio"][:, :D], d["X_scape"][tr][:, :D], Xp]).astype(
                    np.float32
                )
                Y = np.concatenate(
                    [(d["Y_audio"] > 0.5), (d["Y_scape"][tr] > 0.5), Yp.astype(bool)]
                ).astype(np.int8)
                base_w = np.concatenate([np.ones(len(d["X_audio"])), np.full(tr.sum(), 10.0)])
                scaler = StandardScaler().fit(X)
                Xs = scaler.transform(X).astype(np.float32)
                Xv = scaler.transform(d["X_scape"][va][:, :D]).astype(np.float32)
                fit = [j for j in cols if 0 < Y[:, j].sum() < len(Y)]
                ms = Parallel(n_jobs=args.jobs)(
                    delayed(fit_one)(Xs, Y[:, j], np.concatenate([base_w, Wp[:, j]])) for j in fit
                )
                for j, m in zip(fit, ms, strict=True):
                    Z[va, j] = m.decision_function(Xv)
                print(
                    f"w={pw} {scheme} fold {k}: {len(Xp)} pseudo rows, "
                    f"{(time.time() - t0) / 60:.0f} min",
                    flush=True,
                )
            z = (Z + 8 * np.where(known, d["X_scape"][:, 1536:], 0)) / 9
            p = postprocess(
                _sigmoid(z).astype(np.float32),
                d["scape_file"],
                d["scape_end"],
                cfg["postprocess"],
                5,
            )
            s = fo >= 0
            y = d["Y_scape"][s]
            keep = trainable_species(d, fo) & (y.sum(0) > 0)
            score = macro_auc_skip_empty(y[:, keep], p[s][:, keep])
            results.append({"weight": pw, "scheme": scheme, "trainable": score})
            print(json.dumps(results[-1]), flush=True)
            np.save(Path(args.out) / f"pseudo_raw_w{pw}_{scheme}.npy", Z)
    (Path(args.out) / "pseudo_results.json").write_text(json.dumps(results, indent=1))
    print(f"done in {(time.time() - t0) / 3600:.2f} h", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--windows", type=int, default=30000, help="pseudo-labeled windows per fold")
    ap.add_argument("--weights", default="1,3", help="pseudo-row weights to screen")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--hours", type=float, default=10.0, help="time budget")
    _screen(ap.parse_args())


if __name__ == "__main__":
    main()
