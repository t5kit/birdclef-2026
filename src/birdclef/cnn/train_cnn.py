"""Train the distilled CNN on a GPU (Kaggle) and export it to ONNX.

  python -m birdclef.cnn.train_cnn --targets <dir with perch_targets output> --out /kaggle/working/cnn

Training windows: every window of perch_targets (all train_soundscapes, and train_audio if
targets were made for it); without train_audio targets, `--audio-crops` random 5 s crops per
train_audio file (a new random position each time a crop is drawn).
Losses per window:
  - 1 - cosine(embed head, Perch embedding)               (windows with Perch targets)
  - BCE(perch head, sigmoid(Perch logits)) on the species Perch knows  (same)
  - BCE(cls head, labels) for train_audio windows (primary + secondary labels of the file);
    for soundscape windows, BCE(cls head, sigmoid(Perch logits)) on the species Perch knows.
The learning rate follows the clock (warm-up, then cosine to zero over `--hours`), so the
schedule finishes inside the time budget whatever the speed turns out to be.
Labeled soundscape labels are never used, so the usual CV on them stays clean.
Writes cnn.onnx (raw 5 s audio in; `embedding` and `logits` out), a checkpoint per epoch
and train_log.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from birdclef.cnn.model import DistilledCNN, Exported
from birdclef.config import load_config
from birdclef.dataio.audio import crop, read_audio
from birdclef.dataio.tables import load_train_meta, multi_hot, species_list

SR, SEG = 32000, 160000


def load_window(path: str, start_sec: float) -> np.ndarray:
    """5 s from `start_sec` (< 0: a random position), zero-padded; seeks, no full decode."""
    try:
        with sf.SoundFile(path) as f:
            if f.samplerate == SR:
                if start_sec < 0:
                    start = np.random.randint(0, max(f.frames - SEG, 0) + 1)
                else:
                    start = int(start_sec * SR)
                f.seek(min(start, max(f.frames - 1, 0)))
                x = f.read(SEG, dtype="float32", always_2d=True).mean(axis=1)
                out = np.zeros(SEG, dtype=np.float32)
                out[: len(x)] = x
                return out
        wave = read_audio(path, SR)
        if start_sec < 0:
            start_sec = np.random.uniform(0, max(len(wave) / SR - 5, 0))
        return crop(wave, SR, start_sec, start_sec + 5)
    except Exception:  # noqa: BLE001 - a broken file gives silence, not a crash
        return np.zeros(SEG, dtype=np.float32)


class Windows(Dataset):
    def __init__(self, paths, start_sec, emb, perch, labels, is_audio, has_target, gain=True):
        self.paths, self.start_sec = paths, start_sec
        self.emb, self.perch, self.labels, self.is_audio = emb, perch, labels, is_audio
        self.has_target = has_target
        self.gain = gain

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        x = load_window(self.paths[i], float(self.start_sec[i]))
        if self.gain:
            x = x * np.float32(10 ** np.random.uniform(-0.3, 0.3))
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.emb[i].astype(np.float32)),
            torch.from_numpy(self.perch[i].astype(np.float32)),
            torch.from_numpy(self.labels[i]),
            torch.tensor(float(self.is_audio[i])),
            torch.tensor(float(self.has_target[i])),
        )


def build_windows(cfg, targets: Path, audio_crops: int = 4):
    species = species_list(cfg)
    index = {s: i for i, s in enumerate(species)}
    meta = load_train_meta(cfg)
    audio_dir = cfg.data_path("train_audio_dir")
    scape_dir = cfg.data_path("train_soundscapes_dir")
    s = np.load(targets / "soundscapes.npz")
    if (targets / "train_audio.npz").exists():
        a = dict(np.load(targets / "train_audio.npz"))
        a_has = np.ones(len(a["file_idx"]), bool)
    else:  # labels only: random crops, no Perch targets
        idx = np.repeat(np.arange(len(meta)), audio_crops).astype(np.int32)
        a = {
            "file_idx": idx,
            "start_sec": np.full(len(idx), -1.0, np.float32),
            "embedding": np.zeros((len(idx), s["embedding"].shape[1]), np.float16),
            "logits": np.zeros((len(idx), s["logits"].shape[1]), np.float16),
        }
        a_has = np.zeros(len(idx), bool)
    known = s["known"]
    # train_audio.npz file_idx counts rows of train.csv (all of them, in order).
    a_paths = [str(audio_dir / fn) for fn in meta["filename"]]
    a_labels = np.stack(
        [multi_hot([r.primary_label, *r.secondary_labels], index) for r in meta.itertuples()]
    )
    s_files = [str(scape_dir / fn) for fn in s["files"]]
    paths = [a_paths[i] for i in a["file_idx"]] + [s_files[i] for i in s["file_idx"]]
    n_a, n_s = len(a["file_idx"]), len(s["file_idx"])
    labels = np.concatenate(
        [a_labels[a["file_idx"]], np.zeros((n_s, len(species)), dtype=np.float32)]
    )
    return dict(
        paths=paths,
        start_sec=np.concatenate([a["start_sec"], s["start_sec"]]),
        emb=np.concatenate([a["embedding"], s["embedding"]]),
        perch=np.concatenate([a["logits"], s["logits"]]),
        labels=labels,
        is_audio=np.r_[np.ones(n_a, bool), np.zeros(n_s, bool)],
        has_target=np.r_[a_has, np.ones(n_s, bool)],
        known=known,
        n_species=len(species),
    )


def _available_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            info = dict(line.split(":", 1) for line in f)
        return int(info["MemAvailable"].split()[0]) / 2**20
    except (OSError, KeyError, ValueError):
        return None  # not Linux


def memory_note() -> str:
    gb = _available_gb()
    return "mem n/a" if gb is None else f"mem available {gb:.1f} GB"


def low_memory(min_gb: float = 2.0) -> bool:
    gb = _available_gb()
    return gb is not None and gb < min_gb


def losses(out, emb, perch, labels, is_audio, has_target, known):
    h = has_target
    n_h = h.sum().clamp(min=1)
    cos_each = 1 - nn.functional.cosine_similarity(out["embed"].float(), emb, dim=-1)
    cos = (cos_each * h).sum() / n_h
    soft = torch.sigmoid(perch)
    bce = nn.functional.binary_cross_entropy_with_logits
    k = known[None].float()
    hk = h[:, None] * k
    distill = (bce(out["perch"].float(), soft, reduction="none") * hk).sum() / (k.sum() * n_h)
    a = is_audio[:, None]
    cls_target = a * labels + (1 - a) * soft
    cls_mask = a + (1 - a) * k  # soundscapes: only species Perch knows
    cls = (bce(out["cls"].float(), cls_target, reduction="none") * cls_mask).sum() / (
        cls_mask.sum()
    )
    return cos, distill, cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="kaggle")
    ap.add_argument("--targets", default="auto", help="folder of perch_targets output")
    ap.add_argument("--out", default="/kaggle/working/cnn")
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=1000, help="upper bound; --hours decides")
    ap.add_argument("--windows-per-epoch", type=int, default=130_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=4.0, help="training time budget")
    ap.add_argument(
        "--audio-crops",
        type=int,
        default=4,
        help="random crops per train_audio file when it has no Perch targets",
    )
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("exp004", paths=args.paths)
    targets = Path(args.targets)
    if args.targets == "auto":  # the perch-targets notebook's output, mounted as input
        from birdclef.config import find_files

        targets = find_files(Path("/kaggle/input"), "soundscapes.npz")[0].parent
    print(f"targets: {targets}", flush=True)
    w = build_windows(cfg, targets, args.audio_crops)
    n = len(w["paths"])
    rng = np.random.default_rng(0)
    hold = rng.random(n) < 0.01  # a small held-out set to watch the distillation loss
    print(
        f"{n} windows ({w['is_audio'].sum()} train_audio, {w['has_target'].sum()} with Perch "
        f"targets), {hold.sum()} held out",
        flush=True,
    )

    def subset(mask, gain):
        idx = np.where(mask)[0]
        return Windows(
            [w["paths"][i] for i in idx],
            w["start_sec"][idx],
            w["emb"][idx],
            w["perch"][idx],
            w["labels"][idx],
            w["is_audio"][idx],
            w["has_target"][idx],
            gain=gain,
        )

    train_ds, val_ds = subset(~hold, True), subset(hold, False)
    model = DistilledCNN(args.backbone, w["n_species"]).to(dev)
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    known = torch.from_numpy(w["known"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = args.windows_per_epoch // args.batch
    t_train = time.time()
    budget = args.hours * 3600 - (t_train - t0)  # setup time counts against the budget

    def clock_lr() -> float:
        """Warm-up over the first 5% of the budget, then cosine to zero at the end."""
        frac = (time.time() - t_train) / budget
        if frac < 0.05:
            return args.lr * max(frac / 0.05, 0.01)
        return args.lr * 0.5 * (1 + np.cos(np.pi * min((frac - 0.05) / 0.95, 1.0)))

    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    out_of_time = False
    # One loader for the whole run (persistent workers): new workers every epoch made the
    # first full run grow in memory until it was killed. A new random subset each epoch.
    sampler = torch.utils.data.RandomSampler(
        train_ds, replacement=False, num_samples=steps_per_epoch * args.batch
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=128,
        num_workers=min(args.workers, 2),
        persistent_workers=args.workers > 0,
    )
    bad_steps = 0
    for epoch in range(args.epochs):
        if out_of_time:
            break
        net.train()
        te, sums = time.time(), np.zeros(3)
        for step, (x, emb, perch, labels, is_audio, has_t) in enumerate(loader):
            if time.time() - t_train > budget:
                print(f"time budget reached in epoch {epoch} at step {step}", flush=True)
                out_of_time = True
                break
            for g in opt.param_groups:
                g["lr"] = clock_lr()
            x, emb, perch = x.to(dev), emb.to(dev), perch.to(dev)
            labels, is_audio, has_t = labels.to(dev), is_audio.to(dev), has_t.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = net(x)
            parts = losses(out, emb, perch, labels, is_audio, has_t, known)
            loss = parts[0] + 0.5 * parts[1] + parts[2]
            # Fail fast instead of spending the GPU budget on a broken run.
            bad_steps = 0 if torch.isfinite(loss) else bad_steps + 1
            if bad_steps >= 20:
                raise SystemExit(
                    f"loss not finite for 20 steps in a row (epoch {epoch}, step {step}); stopping"
                )
            if step % 100 == 0 and low_memory():
                print(
                    f"memory low ({memory_note()}); stopping training to save and export",
                    flush=True,
                )
                out_of_time = True
                break
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sums += [p.item() for p in parts]
            if step % 500 == 0:
                print(
                    f"epoch {epoch} step {step}/{steps_per_epoch} "
                    f"loss {loss.item():.4f} lr {clock_lr():.2e} {time.time() - te:.0f}s "
                    f"| {memory_note()}",
                    flush=True,
                )
        net.eval()
        vs, vn = np.zeros(3), 0
        with torch.no_grad():
            for x, *rest in val_loader:
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    out = net(x.to(dev))
                parts = losses(out, *[r.to(dev) for r in rest], known)
                vs += np.array([p.item() for p in parts]) * len(x)
                vn += len(x)
        rec = {
            "epoch": epoch,
            "train": (sums / max(step + 1, 1)).round(4).tolist(),
            "val": (vs / max(vn, 1)).round(4).tolist(),
            "minutes": round((time.time() - te) / 60, 1),
        }
        log.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out_dir / "model.pt")
        (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))

    export(model.cpu().eval(), out_dir / "cnn.onnx")
    meta = {"backbone": args.backbone, "n_species": w["n_species"], "epochs_done": len(log)}
    (out_dir / "cnn_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {(time.time() - t0) / 3600:.2f} h", flush=True)


def export(model: DistilledCNN, path: Path) -> None:
    wrapper = Exported(model).eval()
    x = torch.zeros(2, SEG)
    torch.onnx.export(
        wrapper,
        (x,),
        str(path),
        input_names=["inputs"],
        output_names=["embedding", "logits"],
        dynamic_axes={"inputs": {0: "batch"}, "embedding": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"exported {path} ({path.stat().st_size / 2**20:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
