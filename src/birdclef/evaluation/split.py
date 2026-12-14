"""CV split (FROZEN: this is the yardstick for every score; do not change it).

Validation uses the expert-labeled train_soundscapes (the same kind of recordings as the
hidden test set). Files are grouped by recording site. If there are fewer sites than folds,
files are grouped individually instead.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold

from birdclef.dataio.tables import parse_soundscape_name


def make_folds(filenames: list[str], *, n_splits: int, group_by: str = "site") -> pd.DataFrame:
    """Labeled soundscape file names -> table with columns filename, site, fold."""
    names = sorted(set(filenames))
    df = pd.DataFrame({"filename": names})
    df["site"] = [parse_soundscape_name(n)["site"] for n in names]
    groups = df["site"] if group_by == "site" else df["filename"]
    if groups.nunique() < n_splits:
        groups = df["filename"]
    n_splits = min(n_splits, groups.nunique())
    if n_splits < 2:
        raise ValueError("need at least 2 labeled soundscape files to build folds")
    df["fold"] = -1
    for fold, (_, va) in enumerate(GroupKFold(n_splits=n_splits).split(df, groups=groups)):
        df.loc[df.index[va], "fold"] = fold
    return df


def check_no_group_leak(folds: pd.DataFrame) -> None:
    """Every file must be in exactly one fold; every site in one fold when grouping by site."""
    if folds["filename"].duplicated().any():
        raise ValueError("a file appears in more than one row of the folds table")
    n_sites, n_folds = folds["site"].nunique(), folds["fold"].nunique()
    if n_sites >= n_folds:
        per_site = folds.groupby("site")["fold"].nunique()
        leaked = per_site[per_site > 1]
        if len(leaked):
            raise ValueError(f"sites split across folds: {list(leaked.index)[:5]}")
