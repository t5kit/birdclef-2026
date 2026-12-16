import pandas as pd
import pytest

from birdclef.dataio.tables import parse_label_list, parse_soundscape_name, to_seconds
from birdclef.evaluation import (
    check_file_folds,
    check_no_group_leak,
    make_folds,
    make_species_folds,
)


def test_parse_soundscape_name():
    info = parse_soundscape_name("BC2026_Test_0001_S05_20250227_010002.ogg")
    assert info == {
        "stem": "BC2026_Test_0001_S05_20250227_010002",
        "site": "S05",
        "date": "20250227",
        "time": "010002",
    }
    assert parse_soundscape_name("odd_name.ogg")["site"] == "unknown"


@pytest.mark.parametrize(
    "value,expected", [(5, 5.0), ("5", 5.0), ("00:00:05", 5.0), ("00:01:00", 60.0)]
)
def test_to_seconds(value, expected):
    assert to_seconds(value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [("[]", []), ("['a', 'b']", ["a", "b"]), ("a;b", ["a", "b"]), (float("nan"), []), ("", [])],
)
def test_parse_label_list(value, expected):
    assert parse_label_list(value) == expected


def test_folds_group_sites():
    names = [f"BC2026_Train_{i:04d}_S0{i % 6}_20250301_000000.ogg" for i in range(30)]
    folds = make_folds(names, n_splits=5)
    check_no_group_leak(folds)
    assert folds["fold"].nunique() == 5
    assert (folds.groupby("site")["fold"].nunique() == 1).all()


def test_folds_fall_back_to_files_when_few_sites():
    names = [f"BC2026_Train_{i:04d}_S01_20250301_000000.ogg" for i in range(6)]
    folds = make_folds(names, n_splits=5)
    assert folds["fold"].nunique() == 5
    check_no_group_leak(folds)


def test_load_soundscape_labels_real_format(fake_env):
    """Duplicate rows collapse to one segment; unlabeled segments are not invented."""
    from fakes import PARTLY_LABELED_FILE, SPECIES

    from birdclef.config import load_config
    from birdclef.dataio.tables import load_soundscape_labels, multi_hot, species_list

    cfg = load_config()
    labels = load_soundscape_labels(cfg)
    raw = pd.read_csv(cfg.data_path("soundscape_labels_csv"))

    assert len(raw) == 2 * len(labels)  # every segment is on two identical rows
    assert not labels.duplicated(["filename", "start_sec", "end_sec"]).any()

    per_file = labels.groupby("filename").size().sort_index()
    assert per_file.iloc[PARTLY_LABELED_FILE] == 2
    assert (per_file.drop(per_file.index[PARTLY_LABELED_FILE]) == 4).all()

    # Digits-only labels stay strings and map onto submission columns.
    species = species_list(cfg)
    assert species == list(SPECIES)
    index = {s: i for i, s in enumerate(species)}
    tokens = {t for ls in labels["labels"] for t in ls}
    assert tokens <= set(species)
    assert multi_hot(["1491113"], index)[index["1491113"]] == 1.0


def _segments(files: dict[str, list[list[str]]]) -> pd.DataFrame:
    rows = [(f, ls) for f, segs in files.items() for ls in segs]
    return pd.DataFrame(rows, columns=["filename", "labels"])


def test_species_folds_spread_each_species():
    # Species "a" is in 5 files at one site: site folds would put all of them in one fold.
    files = {f"BC2026_Train_{i:04d}_S22_20250301_000000.ogg": [["a"], ["a", "b"]] for i in range(5)}
    files.update(
        {f"BC2026_Train_{i:04d}_S0{i}_20250301_000000.ogg": [["b"], ["c"]] for i in range(5, 8)}
    )
    files["BC2026_Train_0009_S09_20250301_000000.ogg"] = [["only_here"]]
    labels = _segments(files)

    folds = make_species_folds(labels, n_splits=5)
    check_file_folds(folds)
    assert sorted(folds["filename"]) == sorted(files)
    assert folds["fold"].nunique() == 5
    seg = labels.merge(folds, on="filename").explode("labels")
    spread = seg.groupby("labels")["fold"].nunique()
    assert spread["a"] == 5 and spread["b"] >= 2 and spread["c"] >= 2
    # Deterministic: the same input always gives the same folds.
    pd.testing.assert_frame_equal(folds, make_species_folds(labels, n_splits=5))


def test_check_file_folds_rejects_duplicates():
    folds = pd.DataFrame({"filename": ["x.ogg", "x.ogg"], "site": ["S01", "S01"], "fold": [0, 1]})
    with pytest.raises(ValueError):
        check_file_folds(folds)
