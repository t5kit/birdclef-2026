"""birdclef-predict: audio files or folders -> species probabilities every 5 seconds (CSV).

  birdclef-predict recording.wav -o predictions.csv
  birdclef-predict recordings/ -o predictions.csv --min-prob 0.3 --top-k 3

For recordings from the Brazilian Pantanal: the model knows 234 species (birds, amphibians,
insects, mammals, a reptile) and was tuned on soundscapes from there. Sounds of other species
will be reported as one of these 234.

How it works: audio is read in 1-minute chunks (the length the model was tuned on), mixed to
mono and resampled to 32 kHz. Each 5-second window goes through Perch v2 (Google, Apache
2.0; ONNX Runtime, CPU), then a logistic regression per species blended with Perch's own
logits, then smoothing between neighbouring windows of the same minute.

Files, downloaded on first use into BIRDCLEF_HOME (default ~/.cache/birdclef) and checked by
SHA-256: the tool model (this repository's GitHub release, CC BY-NC-SA 4.0, non-commercial
use only; or `--model`, an .npz made by `birdclef export-tool`) and Perch v2 (perch_v2.onnx).
Formats: anything libsndfile reads (WAV, FLAC, OGG/Opus, MP3, AIFF, ...); other formats
(M4A, AAC, ...) through ffmpeg when it is installed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from birdclef.models.melstats_logreg import PortableLogReg, _logit, _sigmoid
from birdclef.postprocess import postprocess_file

SAMPLE_RATE = 32000
SEGMENT_SEC = 5
CHUNK_SEC = 60
TOOL_FORMAT = 1

# Perch v2 as ONNX (Apache 2.0, https://huggingface.co/justinchuby/Perch-onnx), pinned.
PERCH_URL = (
    "https://huggingface.co/justinchuby/Perch-onnx/resolve/"
    "da88bf8c37c0b3068fc706fe509f633b9fbd28c1/perch_v2.onnx"
)
PERCH_SHA256 = "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f"

AUDIO_EXTENSIONS = {
    ".wav", ".wave", ".flac", ".ogg", ".oga", ".opus", ".mp3", ".aif", ".aiff", ".caf",
    ".m4a", ".mp4", ".aac", ".wma", ".webm",
}  # fmt: skip
LONG_COLUMNS = [
    "file", "start_sec", "end_sec", "species_code", "scientific_name", "common_name",
    "class", "probability",
]  # fmt: skip


def log(msg: str) -> None:
    print(f"[birdclef-predict] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- model files


def home() -> Path:
    return Path(os.environ.get("BIRDCLEF_HOME", Path.home() / ".cache" / "birdclef"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha256: str) -> Path:
    """Download to dest (via a .part file) and check its SHA-256. Skips a valid existing file."""
    if dest.exists() and sha256(dest) == expected_sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}\n  -> {dest}")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            pct = int(100 * done / total) if total else -1
            if pct // 10 != shown // 10:
                shown = pct
                log(f"  {done / 1e6:.0f} MB" + (f" ({pct}%)" if total else ""))
    got = sha256(part)
    if got != expected_sha256:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {url}: got {got}")
    part.replace(dest)
    return dest


def perch_path(explicit: str | None = None) -> Path:
    """perch_v2.onnx: --perch, then BIRDCLEF_HOME, else download it there (about 410 MB)."""
    if explicit:
        p = Path(explicit)
        return p / "perch_v2.onnx" if p.is_dir() else p
    return download(PERCH_URL, home() / "perch_v2.onnx", PERCH_SHA256)


MODEL_NAME = "birdclef_pantanal.npz"
# The tool model (CC BY-NC-SA 4.0, non-commercial use only), attached to a GitHub release.
MODEL_URL = f"https://github.com/t5kit/birdclef-2026/releases/download/model-v1/{MODEL_NAME}"
MODEL_SHA256 = "b8e23943b073e631286ad3880eafcfb385cf29b5008ff66ebfe338acbe113521"


def model_path(explicit: str | None = None) -> Path:
    """The tool model: --model, else outputs/tool/ (made here by export-tool), else the
    released one, downloaded once into BIRDCLEF_HOME."""
    if explicit:
        return Path(explicit)
    local = Path("outputs") / "tool" / MODEL_NAME
    if local.exists():
        return local
    if not (home() / MODEL_NAME).exists():
        log(
            "model weights: CC BY-NC-SA 4.0, non-commercial use only (trained on BirdCLEF+ 2026 data)"
        )
    return download(MODEL_URL, home() / MODEL_NAME, MODEL_SHA256)


def load_tool_model(path: str | Path) -> dict:
    """The tool model: logistic regression arrays, species table, Perch columns, settings."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta"}
    if meta.get("tool_format") != TOOL_FORMAT:
        raise SystemExit(f"{path} is not a tool model (make one with `birdclef export-tool`)")
    names = {k: [str(x) for x in arrays.pop(k)] for k in ("scientific", "common", "taxon_class")}
    perch_index = arrays.pop("perch_index")
    return {
        **meta,
        **names,
        "perch_index": perch_index,
        "model": PortableLogReg(arrays),
    }


def fit_calibration(oof: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """One (a, b) for all species: p -> sigmoid(a * logit(p) + b), fit on out-of-fold output.

    The competition metric only needs rankings, so the raw outputs are far too high as
    probabilities (class-balanced training). This keeps every ranking and makes the numbers
    mean what they say on soundscapes from sites the model has not seen.
    """
    from sklearn.linear_model import LogisticRegression

    ok = ~np.isnan(oof).any(axis=1)
    p = np.clip(oof[ok].astype(np.float64), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6).fit(z, Y[ok].astype(int).reshape(-1))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def export_tool_model(cfg, src: Path, out: Path) -> Path:
    """model.npz of an experiment -> tool model: + species names, Perch columns, calibration.

    Site / hour priors are left out: they are counts from the labeled soundscapes and only
    apply to the competition's recording sites. The calibration is fit on the experiment's
    site-fold out-of-fold predictions (oof.npz, from `birdclef train`).
    """
    import pandas as pd

    from birdclef.features import perch_target_index
    from birdclef.train import load_features

    with np.load(src, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta" and not k.startswith("prior_")}
    if meta["features"]["name"] != "perch":
        raise SystemExit("export-tool needs a model on Perch v2 features")
    tax = pd.read_csv(cfg.data_path("taxonomy_csv"))
    tax["primary_label"] = tax["primary_label"].astype(str)
    tax = tax.set_index("primary_label").loc[meta["species"]]
    perch_names = (cfg.perch_model_dir / "labels.csv").read_text().splitlines()[1:]
    perch_index = perch_target_index(perch_names, tax["scientific_name"].tolist())
    if not np.array_equal(perch_index >= 0, arrays["known"]):
        raise SystemExit("Perch's species list does not match the one the model was trained with")
    oof = np.load(src.parent / "oof.npz")["oof"]
    a, b = fit_calibration(oof, load_features(cfg)["Y_scape"])
    out_meta = {
        "tool_format": TOOL_FORMAT,
        "calibration": [a, b],
        "species": meta["species"],
        "audio": meta["audio"],
        "postprocess": meta.get("postprocess") or {},
        "source": cfg["experiment"]["name"],
        "license": "CC BY-NC-SA 4.0 (trained on BirdCLEF+ 2026 data; non-commercial use only)",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        meta=np.array(json.dumps(out_meta)),
        scientific=np.array(tax["scientific_name"].astype(str).tolist()),
        common=np.array(tax["common_name"].astype(str).tolist()),
        taxon_class=np.array(tax["class_name"].astype(str).tolist()),
        perch_index=perch_index,
        **arrays,
    )
    return out


# --------------------------------------------------------------------------- audio


def find_audio(inputs: list[str]) -> list[Path]:
    """Files as given, plus audio files found (recursively) in the given folders."""
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found = sorted(
                q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in AUDIO_EXTENSIONS
            )
            if not found:
                log(f"no audio files in {p}")
            files += found
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    return files


def _to_target_rate(wave: np.ndarray, file_sr: int) -> np.ndarray:
    if file_sr == SAMPLE_RATE:
        return wave.astype(np.float32, copy=False)
    g = math.gcd(int(file_sr), SAMPLE_RATE)
    return resample_poly(wave, SAMPLE_RATE // g, int(file_sr) // g).astype(np.float32)


def _chunks_soundfile(path: Path, chunk_sec: int) -> Iterator[np.ndarray]:
    with sf.SoundFile(str(path)) as f:
        if f.samplerate < 2 * 12000:
            log(
                f"{path.name}: sample rate {f.samplerate} Hz; sounds above "
                f"{f.samplerate // 2} Hz are missing (many insects and some birds)"
            )
        frames = chunk_sec * f.samplerate
        while True:
            block = f.read(frames, dtype="float32", always_2d=True)
            if not len(block):
                return
            yield _to_target_rate(block.mean(axis=1), f.samplerate)


def _chunks_ffmpeg(path: Path, chunk_sec: int) -> Iterator[np.ndarray]:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        size = chunk_sec * SAMPLE_RATE * 4
        while data := proc.stdout.read(size):
            yield np.frombuffer(data[: len(data) // 4 * 4], dtype=np.float32)
        err = proc.stderr.read().decode(errors="replace").strip()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg could not read {path.name}: {err[-300:]}")


def audio_chunks(path: Path, chunk_sec: int = CHUNK_SEC) -> Iterator[np.ndarray]:
    """Mono float32 chunks at 32 kHz, `chunk_sec` long (the last one shorter)."""
    try:
        sf.info(str(path))
    except sf.LibsndfileError:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                f"cannot read {path.name}: not a format libsndfile reads "
                "(WAV, FLAC, OGG, MP3, ...); install ffmpeg for other formats"
            ) from None
        yield from _chunks_ffmpeg(path, chunk_sec)
        return
    yield from _chunks_soundfile(path, chunk_sec)


def windows(chunk: np.ndarray) -> np.ndarray:
    """5-second windows of a chunk; the last one zero-padded."""
    seg = SEGMENT_SEC * SAMPLE_RATE
    n = max(1, math.ceil(len(chunk) / seg))
    out = np.zeros((n, seg), dtype=np.float32)
    for i in range(n):
        part = chunk[i * seg : (i + 1) * seg]
        out[i, : len(part)] = part
    return out


# --------------------------------------------------------------------------- prediction


def predict_file(
    path: Path, tool: dict, extract: Callable[[np.ndarray], np.ndarray], chunk_sec: int = CHUNK_SEC
) -> Iterator[tuple[float, float, np.ndarray]]:
    """(start_sec, end_sec, probabilities over tool["species"]) for each 5-second window."""
    offset = 0.0
    for chunk in audio_chunks(path, chunk_sec):
        if not len(chunk):
            continue
        segs = windows(chunk)
        probs = tool["model"].predict_proba(extract(segs))
        ends = np.arange(1, len(segs) + 1) * SEGMENT_SEC
        if tool["postprocess"]:
            probs = postprocess_file(probs, ends, segment_sec=SEGMENT_SEC, **tool["postprocess"])
        if tool.get("calibration"):
            a, b = tool["calibration"]
            probs = _sigmoid(a * _logit(probs) + b).astype(np.float32)
        duration = len(chunk) / SAMPLE_RATE
        for i, p in enumerate(probs):
            start = i * SEGMENT_SEC
            yield offset + start, offset + min(start + SEGMENT_SEC, duration), p
        offset += duration


def write_predictions(
    files: list[Path],
    tool: dict,
    extract: Callable[[np.ndarray], np.ndarray],
    out,
    *,
    fmt: str = "long",
    min_prob: float = 0.0,
    top_k: int = 0,
    chunk_sec: int = CHUNK_SEC,
    root: Path | None = None,
) -> dict:
    """Write CSV rows to the open file `out`; returns counts. Unreadable files are skipped."""
    species = tool["species"]
    w = csv.writer(out)
    w.writerow(LONG_COLUMNS if fmt == "long" else ["file", "start_sec", "end_sec", *species])
    stats = {"files": 0, "skipped": 0, "windows": 0, "rows": 0}
    for path in files:
        name = str(path.relative_to(root)) if root and path.is_relative_to(root) else path.name
        try:
            for start, end, p in predict_file(path, tool, extract, chunk_sec):
                stats["windows"] += 1
                if fmt == "wide":
                    w.writerow([name, f"{start:.2f}", f"{end:.2f}", *(f"{x:.5f}" for x in p)])
                    stats["rows"] += 1
                    continue
                order = np.argsort(-p, kind="stable")
                if top_k:
                    order = order[:top_k]
                for j in order:
                    if p[j] < min_prob:
                        break
                    w.writerow(
                        [
                            name, f"{start:.2f}", f"{end:.2f}", species[j], tool["scientific"][j],
                            tool["common"][j], tool["taxon_class"][j], f"{p[j]:.4f}",
                        ]
                    )  # fmt: skip
                    stats["rows"] += 1
            stats["files"] += 1
        except (RuntimeError, sf.LibsndfileError) as e:
            log(f"skipped {path}: {e}")
            stats["skipped"] += 1
    return stats


def build_perch(tool: dict, onnx_path: Path, threads: int):
    from birdclef.features import PerchV2

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        raise SystemExit(
            "onnxruntime is missing: install with `pip install onnxruntime` "
            "(or `uv sync --extra perch`)"
        ) from None
    if onnx_path.name != "perch_v2.onnx":
        raise SystemExit("--perch: the file must be named perch_v2.onnx")
    return PerchV2(
        SAMPLE_RATE, model_dir=onnx_path.parent, target_col=tool["perch_index"], threads=threads
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="birdclef-predict",
        description="Species probabilities every 5 seconds for Pantanal recordings (CSV).",
        epilog="Model weights: CC BY-NC-SA 4.0, non-commercial use only. Perch v2: Apache 2.0.",
    )
    p.add_argument("inputs", nargs="*", help="audio files and/or folders (searched recursively)")
    p.add_argument("-o", "--output", help="CSV path (default: standard output)")
    p.add_argument(
        "--model",
        help=f"tool model .npz (default: outputs/tool/{MODEL_NAME}, else download the release)",
    )
    p.add_argument("--perch", help="perch_v2.onnx or its folder (default: download on first use)")
    p.add_argument(
        "--min-prob",
        type=float,
        default=0.1,
        help="long format: only rows with at least this probability (default 0.1)",
    )
    p.add_argument(
        "--top-k", type=int, default=5, help="long format: at most K species per window (0 = all)"
    )
    p.add_argument(
        "--format",
        choices=["long", "wide"],
        default="long",
        help="long: one row per window and species; wide: one column per species",
    )
    p.add_argument("--threads", type=int, default=0, help="CPU threads for Perch (0 = all)")
    p.add_argument(
        "--download-only", action="store_true", help="fetch Perch v2 and the model, then exit"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    onnx_path = perch_path(a.perch)
    if a.download_only:
        log(f"ready: {onnx_path}, {model_path(a.model)}")
        return 0
    if not a.inputs:
        build_parser().error("give at least one audio file or folder")
    files = find_audio(a.inputs)
    tool = load_tool_model(model_path(a.model))
    if not files:
        raise SystemExit("no audio files to process")
    root = Path(a.inputs[0]) if len(a.inputs) == 1 and Path(a.inputs[0]).is_dir() else None
    perch = build_perch(tool, onnx_path, a.threads)
    t0 = time.time()
    out = open(a.output, "w", newline="") if a.output else sys.stdout
    try:
        stats = write_predictions(
            files, tool, perch, out, fmt=a.format, min_prob=a.min_prob, top_k=a.top_k, root=root
        )
    finally:
        if a.output:
            out.close()
    audio_min = stats["windows"] * SEGMENT_SEC / 60
    log(
        f"{stats['files']} files ({stats['skipped']} skipped), about {audio_min:.1f} min of audio, "
        f"{stats['rows']} rows, {time.time() - t0:.0f} s" + (f" -> {a.output}" if a.output else "")
    )
    return 1 if stats["skipped"] and not stats["files"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
