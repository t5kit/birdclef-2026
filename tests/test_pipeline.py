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


class FakeBigModel:
    """Stands in for Perch: runs in the main process and needs context from the config."""

    in_main_process = True

    def __init__(self, sample_rate, *, model_dir, target_names, batch_size=8):
        assert len(target_names) > 0
        self.inner = MelStats(sample_rate, n_mels=16)
        self.calls = []

    @property
    def dim(self):
        return self.inner.dim

    def __call__(self, segments):
        self.calls.append(len(segments))
        return self.inner(segments)


def test_in_main_process_extractor(fake_env, monkeypatch):
    """A big-model extractor gets raw audio from the workers and sees batches across files."""
    from birdclef import features, preprocess

    made = []

    def build(features_cfg, sample_rate, **context):
        made.append(FakeBigModel(sample_rate, **context))
        return made[-1]

    monkeypatch.setitem(features.FEATURES, "fake", FakeBigModel)
    monkeypatch.setattr(preprocess, "build_extractor", build)
    monkeypatch.setattr(features, "extractor_dim", lambda cfg, n: 48)
    monkeypatch.setattr(preprocess, "extractor_dim", lambda cfg, n: 48)
    exp = fake_env / "exp_fake.yaml"
    exp.write_text(
        "experiment: {name: fake}\n"
        "features: {name: fake, max_crops_per_file: 2}\n"
        "model: {type: logreg, params: {C: 0.5, max_iter: 200}}\n"
    )
    monkeypatch.setattr(
        preprocess, "extractor_context", lambda cfg: {"model_dir": fake_env, "target_names": ["a"]}
    )
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", str(exp), "--n-jobs", "2"]) == 0
    assert len(made) == 1 and max(made[0].calls) > 2  # batched across files
    assert main(["train", "--exp", str(exp)]) == 0
    record = json.loads((fake_env / "experiments" / "results.jsonl").read_text().splitlines()[-1])
    assert record["scores"]["species"]["trainable"] > 0.8


def test_perch_target_index():
    from birdclef.features import perch_target_index

    perch = ["Abavorana luctuosa", "Pseudis limellum", "Turdus merula"]
    idx = perch_target_index(perch, ["turdus merula", "Lysapsus limellum", "Nobody here"])
    assert idx.tolist() == [2, 1, -1]


def test_batched_keeps_order_and_failures():
    from birdclef.features import batched

    calls = []

    def extract(x):
        calls.append(len(x))
        return x * 10

    items = [(0, np.ones((2, 1))), (1, None), (2, np.full((3, 1), 2.0)), (3, np.zeros((1, 1)))]
    out = list(batched(extract, items, min_rows=4))
    assert [k for k, _ in out] == [0, 1, 2, 3]
    assert out[1][1] is None
    assert out[2][1].ravel().tolist() == [20, 20, 20]
    assert calls == [5, 1]


def test_portable_model_matches(fake_env):
    """model.npz (numpy only) predicts the same as model.joblib."""
    assert main(["preprocess", "--exp", "exp000"]) == 0
    assert main(["train", "--exp", "exp000", "--no-cv"]) == 0
    out = fake_env / "outputs" / "exp000_melstats_logreg"
    assert (out / "model.npz").exists()
    assert main(["predict", "--exp", "exp000", "--output", str(out / "a.csv")]) == 0
    model = str(out / "model.npz")
    assert (
        main(["predict", "--exp", "exp000", "--model", model, "--output", str(out / "b.csv")]) == 0
    )
    a, b = pd.read_csv(out / "a.csv"), pd.read_csv(out / "b.csv")
    assert (a["row_id"] == b["row_id"]).all()
    np.testing.assert_allclose(a.iloc[:, 1:].to_numpy(), b.iloc[:, 1:].to_numpy(), atol=1e-5)


def test_logit_blend_and_portable_copy():
    """logit_weight adds given logits for covered species; PortableLogReg does the same."""
    from birdclef.models.melstats_logreg import MelStatsLogReg, PortableLogReg

    rng = np.random.default_rng(0)
    n, n_species = 300, 3
    Y = (rng.random((n, n_species)) < 0.3).astype(np.float32)
    emb = rng.normal(size=(n, 5)) + Y[:, :1]
    logits = np.where(Y > 0, 3.0, -3.0) + rng.normal(size=(n, n_species))
    logits[:, 2] = 0.0  # species 2 is not covered by the logits
    X = np.concatenate([emb, logits], axis=1)

    plain = MelStatsLogReg(columns=[0, 5]).fit(X, Y)
    blend = MelStatsLogReg(columns=[0, 5], logit_columns=[5, 8], logit_weight=2.0).fit(X, Y)
    assert blend.known_.tolist() == [True, True, False]
    p_plain, p_blend = plain.predict_proba(X), blend.predict_proba(X)
    # Not covered: same ranking as without the blend.
    assert (
        np.argsort(p_blend[:, 2], kind="stable") == np.argsort(p_plain[:, 2], kind="stable")
    ).all()
    assert not np.allclose(p_blend[:, 1], p_plain[:, 1])
    np.testing.assert_allclose(
        PortableLogReg(blend.to_arrays()).predict_proba(X), p_blend, atol=1e-5
    )


def test_postprocess_file():
    from birdclef.postprocess import postprocess_file

    p = np.array([[0.9, 0.1], [0.2, 0.1], [0.1, 0.1]], dtype=np.float32)
    ends = np.array([15.0, 5.0, 10.0])  # out of order on purpose
    assert postprocess_file(p, ends, segment_sec=5) is p  # nothing configured
    out = postprocess_file(p, ends, segment_sec=5, smooth=0.2, file_max=0.5)
    assert out.shape == p.shape and out.dtype == np.float32
    # The window at 10 s sits next to the strong one at 15 s and moves up the most.
    assert out[2, 0] > p[2, 0] and out[2, 0] - p[2, 0] > out[1, 0] - p[1, 0]
    np.testing.assert_allclose(out[:, 1], 0.1, atol=1e-6)  # a constant species stays put
    assert out.max() <= p.max() + 1e-6  # weighted means only: no saturation


def test_row_weights():
    from birdclef.train import row_weights

    class Cfg(dict):
        pass

    assert row_weights(Cfg(), 3, 2) is None
    w = row_weights(Cfg(train={"scape_weight": 10}), 3, 2)
    assert w.tolist() == [1, 1, 1, 10, 10]


def test_priors_parse_fit_apply():
    from birdclef.priors import apply_priors, fit_priors, prior_delta, site_hour

    assert site_hour("BC2026_Train_0001_S05_20250227_010002.ogg") == ("S05", 1)
    assert site_hour("BC2026_Test_0001_S05_20250227_230002") == ("S05", 23)
    assert site_hour("soundscape_1.ogg") is None
    files = np.array(["a_S01_20250101_010000.ogg"] * 4 + ["b_S02_20250101_010000.ogg"] * 4)
    Y = np.zeros((8, 2))
    Y[:4, 0] = 1  # species 0 only at S01
    t = fit_priors(files, Y, shrink=1.0)
    cfg = {"site": 1.0, "hour": 0.0}
    assert prior_delta("x_S01_20250101_010000", t, cfg)[0] > 0
    assert prior_delta("x_S02_20250101_010000", t, cfg)[0] < 0
    assert not prior_delta("x_S99_20250101_010000", t, cfg).any()  # unseen site: no shift
    assert not prior_delta("no_site.ogg", t, cfg).any()
    p = np.full((8, 2), 0.5, dtype=np.float32)
    out = apply_priors(p, files, t, cfg)
    assert (out[:4, 0] > 0.5).all() and (out[4:, 0] < 0.5).all()


def test_pseudo_rows_and_screen(tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from birdclef.pseudo import _screen, pseudo_rows

    rng = np.random.default_rng(0)
    n_sp, dim = 3, 1536 + 3
    X = rng.normal(size=(4, 12, dim)).astype(np.float16)
    P = rng.random((4, 12, n_sp)).astype(np.float16)
    Xp, Yp, Wp = pseudo_rows(X, np.array([12, 12, 5, 0]), P, 20, weight=2.0)
    assert Xp.shape == (20, dim) and Yp.shape == (20, n_sp) and (Wp <= 2.0).all()
    assert len(pseudo_rows(X, np.array([1, 1, 1, 0]), P, 20, weight=1.0)[0]) == 3

    # A tiny end-to-end screen: 10 labeled files (2 per fold) + 6 unlabeled files.
    lab = [f"L{i}_S01_20250101_010000.ogg" for i in range(10)]
    scape_file = np.repeat(lab, 4)
    Ya = (rng.random((60, n_sp)) < 0.3).astype(np.float32)
    Ys = (rng.random((40, n_sp)) < 0.3).astype(np.float32)
    np.savez(
        tmp_path / "features_perch_x.npz",
        X_audio=rng.normal(size=(60, dim)).astype(np.float32),
        Y_audio=Ya,
        X_scape=rng.normal(size=(40, dim)).astype(np.float32),
        Y_scape=Ys,
        scape_file=scape_file,
        scape_end=np.tile(np.arange(5.0, 25.0, 5.0), 10).astype(np.float32),
        species=np.array(["a", "b", "c"]),
        audio_file=np.array(["x.ogg"] * 60),
    )
    files = np.array(lab + [f"U{i}_S01_20250101_010000.ogg" for i in range(6)])
    np.savez(
        tmp_path / "features_perch_x_soundscapes.npz",
        X=rng.normal(size=(16, 12, dim)).astype(np.float16),
        n_valid=np.full(16, 12, np.int16),
        files=files,
    )
    folds = pd.DataFrame({"filename": lab, "fold": np.repeat(np.arange(5), 2)})
    folds.to_csv(tmp_path / "folds.csv", index=False)
    folds.to_csv(tmp_path / "folds_species.csv", index=False)
    for scheme in ("site", "species"):
        for k in range(5):
            np.save(tmp_path / f"teacher_{scheme}_{k}.npy", rng.random((6, 12, n_sp)))
    out = tmp_path / "out"
    out.mkdir()
    args = SimpleNamespace(
        data=str(tmp_path), out=str(out), windows=30, weights="1", jobs=1, hours=1.0
    )
    _screen(args)
    res = __import__("json").loads((out / "pseudo_results.json").read_text())
    assert [r["scheme"] for r in res] == ["site", "species"]
