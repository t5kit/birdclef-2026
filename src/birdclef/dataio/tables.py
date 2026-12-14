"""CSV files: train.csv, taxonomy.csv, sample_submission.csv, train_soundscapes_labels.csv."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from birdclef.config import Config


def parse_soundscape_name(name: str) -> dict[str, str | None]:
    """BC2026_Test_0001_S05_20250227_010002.ogg -> stem, site (S05), date, time.

    Unknown parts are returned as None ("unknown" for the site) instead of failing.
    """
    stem = Path(name).stem
    parts = stem.split("_")
    site = next((p for p in parts if re.fullmatch(r"S\d+", p)), "unknown")
    date = next((p for p in parts if re.fullmatch(r"\d{8}", p)), None)
    time = next((p for p in parts if re.fullmatch(r"\d{6}", p)), None)
    return {"stem": stem, "site": site, "date": date, "time": time}


def to_seconds(value) -> float:
    """5, "5", "5.0" or "00:00:05" -> 5.0"""
    if isinstance(value, int | float | np.integer | np.floating):
        return float(value)
    text = str(value).strip()
    if ":" in text:
        total = 0.0
        for part in text.split(":"):
            total = total * 60 + float(part)
        return total
    return float(text)


def parse_label_list(value) -> list[str]:
    """secondary_labels may look like "['a', 'b']", "a;b", "a b" or be empty."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text == "[]":
        return []
    if text.startswith("["):
        try:
            return [str(v) for v in ast.literal_eval(text)]
        except (ValueError, SyntaxError):
            text = text.strip("[]")
    return [t for t in re.split(r"[;,\s]+", text.replace("'", "")) if t]


def species_list(cfg: Config) -> list[str]:
    """Species in submission column order (sample_submission if present, else taxonomy)."""
    sample = cfg.data_path("sample_submission")
    if sample.exists():
        cols = pd.read_csv(sample, nrows=0).columns
        return [str(c) for c in cols if c != "row_id"]
    tax = pd.read_csv(cfg.data_path("taxonomy_csv"))
    return tax["primary_label"].astype(str).tolist()


def load_train_meta(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_path("train_csv"))
    df["primary_label"] = df["primary_label"].astype(str)
    if "secondary_labels" in df.columns:
        df["secondary_labels"] = df["secondary_labels"].map(parse_label_list)
    else:
        df["secondary_labels"] = [[] for _ in range(len(df))]
    return df


def load_soundscape_labels(cfg: Config) -> pd.DataFrame:
    """One row per labeled 5-second segment: filename, start_sec, end_sec, labels (list)."""
    path = cfg.data_path("soundscape_labels_csv")
    if not path.exists():
        return pd.DataFrame(columns=["filename", "start_sec", "end_sec", "labels"])
    df = pd.read_csv(path)
    df["start_sec"] = df["start"].map(to_seconds)
    df["end_sec"] = df["end"].map(to_seconds)
    df["labels"] = df["primary_label"].map(parse_label_list)
    # The same segment may appear on several rows; take the union of its labels.
    df = (
        df.groupby(["filename", "start_sec", "end_sec"], as_index=False)["labels"]
        .agg(lambda ls: sorted({x for labels in ls for x in labels}))
        .sort_values(["filename", "start_sec"])
        .reset_index(drop=True)
    )
    return df


def multi_hot(labels: list[str], index: dict[str, int]) -> np.ndarray:
    """Labels -> 0/1 vector over the species index (unknown labels are ignored)."""
    vec = np.zeros(len(index), dtype=np.float32)
    for label in labels:
        j = index.get(label)
        if j is not None:
            vec[j] = 1.0
    return vec
