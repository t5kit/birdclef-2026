import pytest

from birdclef.dataio.tables import parse_label_list, parse_soundscape_name, to_seconds
from birdclef.evaluation import check_no_group_leak, make_folds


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
