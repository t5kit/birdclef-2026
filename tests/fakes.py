"""A tiny fake competition folder with the same layout and file formats as the real one.

Every species is a pure tone at its own frequency plus noise, so a working pipeline must
score well on it. No real competition data is involved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 32000
# Label styles seen in the real taxonomy: letters+digits, digits only, digits+letters+digits.
SPECIES = {"grhowl1": 700.0, "rufhor2": 2200.0, "1491113": 5200.0, "47158son16": 9000.0}
PARTLY_LABELED_FILE = 5


def _tone(freqs: list[float], seconds: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    wave = 0.05 * rng.standard_normal(len(t))
    for f in freqs:
        wave += 0.3 * np.sin(2 * np.pi * f * t)
    return wave.astype(np.float32)


def _write(path: Path, wave: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, SR, format="OGG", subtype="VORBIS")


def make_fake_competition(root: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    names = list(SPECIES)

    pd.DataFrame(
        {
            "primary_label": names,
            "class_name": ["Aves", "Aves", "Amphibia", "Insecta"],
        }
    ).to_csv(root / "taxonomy.csv", index=False)

    rows = []
    for sp, freq in SPECIES.items():
        for i in range(4):
            fname = f"{sp}/XC{i:04d}.ogg"
            _write(root / "train_audio" / fname, _tone([freq], 7.0, rng))
            rows.append(
                {
                    "primary_label": sp,
                    "secondary_labels": "[]",
                    "filename": fname,
                    "collection": "XC",
                    "rating": 4.0,
                    "latitude": -16.5,
                    "longitude": -56.7,
                    "author": "unknown",
                }
            )
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)

    # Labeled soundscapes: 6 files at 3 sites, 4 segments of 5 s each. Like the real file,
    # every labeled segment appears on two identical rows, and one file is only partly
    # labeled (its last two segments have no rows at all).
    label_rows = []
    for i in range(6):
        site = f"S0{i % 3 + 1}"
        name = f"BC2026_Train_{i:04d}_{site}_20250301_0{i}0000.ogg"
        segments = []
        for s in range(4):
            present = [n for n in names if rng.random() < 0.4] or [names[s % len(names)]]
            segments.append(_tone([SPECIES[n] for n in present], 5.0, rng))
            if i == PARTLY_LABELED_FILE and s >= 2:
                continue
            label_rows.append(
                {
                    "filename": name,
                    "start": f"00:00:{s * 5:02d}",
                    "end": f"00:00:{s * 5 + 5:02d}",
                    "primary_label": ";".join(present),
                }
            )
        _write(root / "train_soundscapes" / name, np.concatenate(segments))
    pd.DataFrame(label_rows * 2).to_csv(root / "train_soundscapes_labels.csv", index=False)

    for i in range(2):
        name = f"BC2026_Test_{i:04d}_S05_20250227_010002.ogg"
        _write(root / "test_soundscapes" / name, _tone([SPECIES[names[i]]], 10.0, rng))

    pd.DataFrame(columns=["row_id", *names]).to_csv(root / "sample_submission.csv", index=False)
    return root
