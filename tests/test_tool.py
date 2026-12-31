"""birdclef-predict on synthetic audio, with a tiny fake model (no Perch, no real data)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from birdclef import tool

SPECIES = ["sp_a", "sp_b", "sp_c"]


def fake_tool(calibration=None) -> dict:
    arrays = {
        "columns": np.array([0, 2]),
        "mean": np.zeros(2),
        "scale": np.ones(2),
        "W": np.array([[40.0, 0.0], [0.0, 40.0], [-40.0, 0.0]]),
        "b": np.array([-2.0, -2.0, 1.0]),
        "fitted": np.ones(3, dtype=bool),
        "prior": np.zeros(3),
    }
    return {
        "species": SPECIES,
        "scientific": ["Alpha a", "Beta b", "Gamma c"],
        "common": ["A", "B", "C"],
        "taxon_class": ["Aves", "Amphibia", "Insecta"],
        "postprocess": {"smooth": 0.2, "file_max": 0.5},
        "calibration": calibration,
        "model": tool.PortableLogReg(arrays),
    }


def fake_extract(segs: np.ndarray) -> np.ndarray:
    assert segs.shape[1] == tool.SEGMENT_SEC * tool.SAMPLE_RATE
    return np.stack([np.abs(segs).mean(axis=1), segs.std(axis=1)], axis=1)


def tone(seconds: float, sr: int, channels: int = 1) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    wave = 0.3 * np.sin(2 * np.pi * 3000 * t) * (np.sin(2 * np.pi * 0.1 * t) > 0)
    return np.repeat(wave[:, None], channels, axis=1).astype(np.float32)


def run(files, t=None, **kw) -> list[dict]:
    out = io.StringIO()
    stats = tool.write_predictions(files, t or fake_tool(), fake_extract, out, **kw)
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    return rows, stats


def test_lengths_rates_and_channels(tmp_path):
    short = tmp_path / "short.wav"
    sf.write(short, tone(7, 44100, channels=2), 44100)  # stereo, 44.1 kHz, 7 s
    rows, stats = run([short], fmt="wide")
    assert stats == {"files": 1, "skipped": 0, "windows": 2, "rows": 2}
    assert [(r["start_sec"], r["end_sec"]) for r in rows] == [("0.00", "5.00"), ("5.00", "7.00")]
    assert list(rows[0]) == ["file", "start_sec", "end_sec", *SPECIES]

    long = tmp_path / "long.flac"
    sf.write(long, tone(130, 32000), 32000)  # read in 60 s chunks: 12 + 12 + 2 windows
    rows, stats = run([long], fmt="wide")
    assert stats["windows"] == 26 and rows[-1]["end_sec"] == "130.00"
    assert rows[12]["start_sec"] == "60.00"


def test_formats_and_unreadable_files(tmp_path):
    wave = tone(12, 32000)
    sf.write(tmp_path / "a.ogg", wave, 32000)
    sf.write(tmp_path / "b.wav", wave, 48000)
    (tmp_path / "broken.wav").write_bytes(b"not audio at all")
    (tmp_path / "notes.txt").write_text("ignored")
    sub = tmp_path / "sub"
    sub.mkdir()
    sf.write(sub / "c.flac", wave, 22050)
    files = tool.find_audio([str(tmp_path)])
    assert [f.name for f in files] == ["a.ogg", "b.wav", "broken.wav", "c.flac"]
    rows, stats = run(files, fmt="wide", root=tmp_path)
    assert stats["files"] == 3 and stats["skipped"] == 1
    assert {r["file"] for r in rows} == {"a.ogg", "b.wav", "sub/c.flac"}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_m4a_through_ffmpeg(tmp_path):
    src = tmp_path / "x.wav"
    sf.write(src, tone(11, 32000), 32000)
    m4a = tmp_path / "x.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), str(m4a)], check=True)
    rows, stats = run([m4a], fmt="wide")
    assert stats["files"] == 1 and stats["windows"] == 3


def test_long_format_filters_and_calibration(tmp_path):
    f = tmp_path / "x.wav"
    sf.write(f, tone(20, 32000), 32000)
    rows, _ = run([f], top_k=1, min_prob=0.0)
    assert len(rows) == 4 and list(rows[0]) == tool.LONG_COLUMNS
    assert all(r["scientific_name"] in {"Alpha a", "Beta b", "Gamma c"} for r in rows)
    all_rows, _ = run([f], top_k=0, min_prob=0.0)
    assert len(all_rows) == 12
    probs = [float(r["probability"]) for r in all_rows]
    rows, _ = run([f], top_k=0, min_prob=0.5)
    assert len(rows) == sum(p >= 0.5 for p in probs)
    # Calibration keeps the order within each window and lowers the numbers here.
    cal, _ = run([f], t=fake_tool(calibration=[0.5, -2.0]), top_k=0, min_prob=0.0)
    assert [r["species_code"] for r in cal] == [r["species_code"] for r in all_rows]
    assert max(float(r["probability"]) for r in cal) < max(probs)


def test_fit_calibration_recovers_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, size=(4000, 3))
    y = rng.random(z.shape) < 1 / (1 + np.exp(-(0.5 * z - 2)))
    oof = 1 / (1 + np.exp(-z))
    oof[:10] = np.nan  # windows without out-of-fold output are ignored
    a, b = tool.fit_calibration(oof, y)
    assert abs(a - 0.5) < 0.05 and abs(b + 2) < 0.1


def test_load_tool_model_round_trip(tmp_path):
    t = fake_tool()
    meta = {"tool_format": tool.TOOL_FORMAT, "species": SPECIES, "postprocess": {}}
    path = tmp_path / "m.npz"
    np.savez(
        path,
        meta=np.array(json.dumps(meta)),
        scientific=np.array(t["scientific"]),
        common=np.array(t["common"]),
        taxon_class=np.array(t["taxon_class"]),
        perch_index=np.array([3, -1, 7]),
        **t["model"].a,
    )
    loaded = tool.load_tool_model(path)
    assert loaded["scientific"] == t["scientific"] and loaded["perch_index"].tolist() == [3, -1, 7]
    x = np.random.default_rng(1).random((5, 2))
    assert np.allclose(loaded["model"].predict_proba(x), t["model"].predict_proba(x))
    np.savez(tmp_path / "other.npz", meta=np.array(json.dumps({})))
    with pytest.raises(SystemExit):
        tool.load_tool_model(tmp_path / "other.npz")


def test_download_checks_sha256(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"perch" * 1000)
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    dest = tmp_path / "cache" / "perch_v2.onnx"
    assert tool.download(src.as_uri(), dest, good).read_bytes() == src.read_bytes()
    with pytest.raises(SystemExit):
        tool.download(src.as_uri(), tmp_path / "bad.onnx", "0" * 64)
    assert not (tmp_path / "bad.onnx").exists()


def test_model_path_downloads_release(tmp_path, monkeypatch):
    src = tmp_path / "release.npz"
    src.write_bytes(b"model bytes")
    monkeypatch.chdir(tmp_path)  # no outputs/tool/ here
    monkeypatch.setenv("BIRDCLEF_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(tool, "MODEL_URL", src.as_uri())
    monkeypatch.setattr(tool, "MODEL_SHA256", hashlib.sha256(b"model bytes").hexdigest())
    got = tool.model_path()
    assert got == tmp_path / "home" / tool.MODEL_NAME and got.read_bytes() == b"model bytes"
    assert tool.model_path("given.npz").name == "given.npz"
