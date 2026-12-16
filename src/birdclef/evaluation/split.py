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


# --- Second yardstick: species-coverage folds (added 2026-12-16, approved by the maintainer) ---
#
# Why: test soundscapes come from mostly the same sites as train_soundscapes (only dates and
# times differ), and some species have training examples only in the labeled soundscapes.
# Grouping by site therefore removes such species from training whenever their site is held
# out, which says more about the split than about the model. These folds group by file (so
# neighbouring 5-second windows of one recording never span train and validation) and spread
# each species' files over as many folds as possible, so most species keep training examples
# in every fold. Species found in a single file can still never be validated with a trained
# model; train.py reports a score restricted to "trainable" species for that reason.


def make_species_folds(labels: pd.DataFrame, *, n_splits: int) -> pd.DataFrame:
    """Segment labels (columns filename, labels) -> table with columns filename, site, fold.

    Deterministic greedy assignment: files holding the rarest species are placed first, each
    into the fold that already holds the fewest of its species, ties broken by the smaller
    fold (in segments), then by fold number.
    """
    per_file = labels.groupby("filename")["labels"].agg(
        lambda ls: sorted({x for seg in ls for x in seg})
    )
    seg_count = labels.groupby("filename").size()
    names = sorted(per_file.index)
    n_splits = min(n_splits, len(names))
    if n_splits < 2:
        raise ValueError("need at least 2 labeled soundscape files to build folds")

    files_with: dict[str, int] = {}
    for species in per_file:
        for s in species:
            files_with[s] = files_with.get(s, 0) + 1

    def rarity(name: str) -> tuple:
        counts = [files_with[s] for s in per_file[name]] or [len(names) + 1]
        return (min(counts), -len(per_file[name]), name)

    held: list[dict[str, int]] = [{} for _ in range(n_splits)]
    size = [0] * n_splits
    fold_of: dict[str, int] = {}
    for name in sorted(names, key=rarity):
        species = per_file[name]
        k = min(
            range(n_splits),
            key=lambda j: (sum(held[j].get(s, 0) for s in species), size[j], j),
        )
        fold_of[name] = k
        size[k] += int(seg_count[name])
        for s in species:
            held[k][s] = held[k].get(s, 0) + 1

    df = pd.DataFrame({"filename": names})
    df["site"] = [parse_soundscape_name(n)["site"] for n in names]
    df["fold"] = [fold_of[n] for n in names]
    return df


def check_file_folds(folds: pd.DataFrame) -> None:
    """Every file must be in exactly one fold (sites may span folds by design)."""
    if folds["filename"].duplicated().any():
        raise ValueError("a file appears in more than one row of the folds table")
    if (folds["fold"] < 0).any():
        raise ValueError("a file was not assigned to a fold")
