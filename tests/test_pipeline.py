"""End to end on the fake competition: split -> preprocess -> train -> predict."""

import json

import numpy as np
import pandas as pd

from birdclef.cli import main
from birdclef.features import MelStats


def test_melstats_shape():
    extract = MelStats(32000, n_mels=32)
    feats = extract(np.random.default_rng(0).standard_normal((3, 32000 * 5)).astype(np.float32))
    assert feats.shape == (3, extract.dim) == (3, 96)
    assert np.isfinite(feats).all()


def test_end_to_end(fake_env):
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", "exp000"]) == 0
    assert main(["train", "--exp", "exp000"]) == 0

    record = json.loads((fake_env / "experiments" / "results.jsonl").read_text().splitlines()[-1])
    assert record["experiment"] == "exp000_melstats_logreg"
    assert record["cv_score"] > 0.8  # pure tones are easy; a broken pipeline would be ~0.5
    assert record["cv_score"] == record["scores"]["site"]["pooled"]
    species = record["scores"]["species"]
    assert species["trainable"] > 0.8
    assert 0 < species["n_trainable"] <= species["n_scored"]
    assert (fake_env / "processed" / "folds_species.csv").exists()
    assert (fake_env / "outputs" / "exp000_melstats_logreg" / "oof_species.npz").exists()

    assert main(["predict", "--exp", "exp000"]) == 0
    sub = pd.read_csv(fake_env / "outputs" / "exp000_melstats_logreg" / "submission.csv")
    sample = pd.read_csv(fake_env / "raw" / "sample_submission.csv")
    assert list(sub.columns) == list(sample.columns)
    assert len(sub) == 4  # 2 test files x 10 s / 5 s
    assert sub["row_id"].iloc[1] == "BC2026_Test_0000_S05_20250227_010002_10"
    assert sub.iloc[:, 1:].to_numpy().min() >= 0.0

    assert main(["results"]) == 0


def test_split_is_frozen(fake_env, capsys):
    assert main(["split"]) == 0
    assert main(["split"]) == 0
    assert "frozen" in capsys.readouterr().out


def test_train_no_cv_needs_no_folds(fake_env):
    assert main(["preprocess", "--exp", "exp000"]) == 0
    assert main(["train", "--exp", "exp000", "--no-cv"]) == 0
    assert (fake_env / "outputs" / "exp000_melstats_logreg" / "model.joblib").exists()
    assert not (fake_env / "processed" / "folds.csv").exists()
    assert not (fake_env / "experiments" / "results.jsonl").exists()
