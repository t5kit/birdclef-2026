"""Perch v2 targets for distillation: run on a GPU (Kaggle), output stays on Kaggle.

  python -m birdclef.cnn.perch_targets --paths kaggle --out /kaggle/working/targets

Writes train_audio.npz and soundscapes.npz, each with
  files (n_files,), file_idx / start_sec (n_windows,), embedding (n_windows, 1536) float16,
  logits (n_windows, n_species) float16 (0 where Perch lacks the species), known (n_species,)
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from birdclef.config import load_config
from birdclef.dataio.audio import read_audio
from birdclef.dataio.tables import load_train_meta, species_list
from birdclef.features import perch_target_index

SR, SEG = 32000, 160000


def windows_of(args: tuple[str, int]) -> tuple[np.ndarray, np.ndarray] | None:
    """Consecutive 5 s windows (last one zero-padded); evenly spaced if more than max_windows."""
    path, max_windows = args
    try:
        wave = read_audio(path, SR)
    except Exception as e:  # noqa: BLE001
        print(f"failed: {Path(path).name}: {e}", flush=True)
        return None
    n = max(1, -(-len(wave) // SEG))
    starts = np.arange(n)
    if n > max_windows:
        starts = np.unique(np.linspace(0, n - 1, max_windows).round().astype(int))
    out = np.zeros((len(starts), SEG), dtype=np.float32)
    for i, s in enumerate(starts):
        chunk = wave[s * SEG : (s + 1) * SEG]
        out[i, : len(chunk)] = chunk
    return out, starts * 5.0


def bounded_imap(pool, func, jobs: list, chunk: int = 128):
    """pool.imap with at most two chunks in flight.

    Plain imap queues every result: when decoding outpaces the GPU, the raw audio of
    thousands of files piles up in memory (7.7 MB per soundscape) until the process is killed.
    """
    chunks = [jobs[i : i + chunk] for i in range(0, len(jobs), chunk)]
    pending = pool.map_async(func, chunks[0], chunksize=4) if chunks else None
    for i in range(len(chunks)):
        done = pending.get()
        if i + 1 < len(chunks):
            pending = pool.map_async(func, chunks[i + 1], chunksize=4)
        yield from done
        del done


def find_perch(root: Path) -> Path:
    for pb in sorted(root.rglob("saved_model.pb")):
        if "perch_v2" in str(pb) and "cpu" not in str(pb):
            return pb.parent
    raise FileNotFoundError("Perch v2 (GPU) SavedModel not found under /kaggle/input")


def run(
    paths: list[str],
    max_windows: int,
    f,
    target_col: np.ndarray,
    out: Path,
    batch: int,
    deadline: float = float("inf"),
):
    """Stops taking new files at `deadline` (time.time()) and saves what it has."""
    known = target_col >= 0
    cols = np.where(known)[0]
    file_idx, starts, embs, logits = [], [], [], []
    buf_x, buf_meta = [], []
    t0 = time.time()

    def flush():
        x = np.concatenate(buf_x)
        for i in range(0, len(x), batch):
            xb = x[i : i + batch]
            m = len(xb)
            if m < batch:  # one fixed input shape: every new shape costs an XLA compile
                xb = np.concatenate([xb, np.zeros((batch - m, xb.shape[1]), xb.dtype)])
            o = f(inputs=xb)
            embs.append(o["embedding"].numpy()[:m].astype(np.float16))
            lg = np.zeros((m, len(target_col)), dtype=np.float16)
            lg[:, cols] = o["label"].numpy()[:m, target_col[cols]]
            logits.append(lg)
        for fi, st in buf_meta:
            file_idx.append(np.full(len(st), fi, dtype=np.int32))
            starts.append(st.astype(np.float32))
        buf_x.clear()
        buf_meta.clear()

    done = 0
    with Pool(4) as pool:
        jobs = [(p, max_windows) for p in paths]
        for k, res in enumerate(bounded_imap(pool, windows_of, jobs), 1):
            done = k
            if res is not None:
                buf_x.append(res[0])
                buf_meta.append((k - 1, res[1]))
            if sum(len(x) for x in buf_x) >= 1024:
                flush()
            if k % 500 == 0:
                n = sum(len(s) for s in starts)
                dt = time.time() - t0
                print(
                    f"{out.name}: {k}/{len(paths)} files, {n} windows, {dt:.0f}s "
                    f"({n / max(dt, 1e-9):.0f} windows/s)",
                    flush=True,
                )
            if time.time() > deadline:
                print(f"{out.name}: time budget reached after {k} files; saving them", flush=True)
                pool.terminate()
                break
    if buf_x:
        flush()
    if not starts:
        print(f"{out.name}: no windows, not saved", flush=True)
        return
    np.savez(
        out,
        files=np.array([Path(p).name for p in paths[:done]]),
        file_idx=np.concatenate(file_idx),
        start_sec=np.concatenate(starts),
        embedding=np.concatenate(embs),
        logits=np.concatenate(logits),
        known=known,
    )
    n = sum(len(s) for s in starts)
    print(f"{out}: {done} files, {n} windows, {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="kaggle")
    ap.add_argument("--out", default="/kaggle/working/targets")
    ap.add_argument("--max-windows", type=int, default=24, help="per train_audio file")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, help="first N files of each source (quick checks)")
    ap.add_argument(
        "--sources",
        default="soundscapes,train_audio",
        help="which targets to make (comma-separated)",
    )
    ap.add_argument(
        "--hours",
        type=float,
        default=float("inf"),
        help="time budget: stop taking new files after this and save what is done",
    )
    args = ap.parse_args()

    import tensorflow as tf  # Kaggle's image has it

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    cfg = load_config("exp004", paths=args.paths)
    model_dir = find_perch(Path("/kaggle/input") if args.paths == "kaggle" else cfg.data_root)
    f = tf.saved_model.load(str(model_dir)).signatures["serving_default"]
    labels = next(model_dir.rglob("labels.csv"))
    perch_names = labels.read_text().splitlines()[1:]
    tax = pd.read_csv(cfg.data_path("taxonomy_csv"))
    sci = dict(zip(tax["primary_label"].astype(str), tax["scientific_name"], strict=True))
    target_col = perch_target_index(perch_names, [sci.get(s, "") for s in species_list(cfg)])
    print(f"model {model_dir.name} | targets known to Perch: {(target_col >= 0).sum()}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scapes = sorted(str(p) for p in cfg.data_path("train_soundscapes_dir").glob("*.ogg"))
    meta = load_train_meta(cfg)
    audio_dir = cfg.data_path("train_audio_dir")
    audio = [str(audio_dir / fn) for fn in meta["filename"]]
    if args.limit:
        scapes, audio = scapes[: args.limit], audio[: args.limit]
    deadline = time.time() + args.hours * 3600
    sources = args.sources.split(",")
    if "soundscapes" in sources:
        run(scapes, 12, f, target_col, out / "soundscapes.npz", args.batch, deadline)
    if "train_audio" in sources:
        run(audio, args.max_windows, f, target_col, out / "train_audio.npz", args.batch, deadline)


if __name__ == "__main__":
    main()
