"""Train the distilled CNN on a GPU (Kaggle) and export it to ONNX.

  python -m birdclef.cnn.train_cnn --targets <dir with perch_targets output> --out /kaggle/working/cnn

Training windows: every window of perch_targets (train_audio and all train_soundscapes).
Losses per window:
  - 1 - cosine(embed head, Perch embedding)
  - BCE(perch head, sigmoid(Perch logits)) on the species Perch knows
  - BCE(cls head, labels) for train_audio windows (primary + secondary labels of the file);
    for soundscape windows, BCE(cls head, sigmoid(Perch logits)) on the species Perch knows.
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
    """5 s from `start_sec`, zero-padded; seeks instead of decoding the whole file."""
    try:
        with sf.SoundFile(path) as f:
            if f.samplerate == SR:
                f.seek(min(int(start_sec * SR), max(f.frames - 1, 0)))
                x = f.read(SEG, dtype="float32", always_2d=True).mean(axis=1)
                out = np.zeros(SEG, dtype=np.float32)
                out[: len(x)] = x
                return out
        return crop(read_audio(path, SR), SR, start_sec, start_sec + 5)
    except Exception:  # noqa: BLE001 - a broken file gives silence, not a crash
        return np.zeros(SEG, dtype=np.float32)


class Windows(Dataset):
    def __init__(self, paths, start_sec, emb, perch, labels, is_audio, gain=True):
        self.paths, self.start_sec = paths, start_sec
        self.emb, self.perch, self.labels, self.is_audio = emb, perch, labels, is_audio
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
        )


def build_windows(cfg, targets: Path):
    species = species_list(cfg)
    index = {s: i for i, s in enumerate(species)}
    meta = load_train_meta(cfg)
    audio_dir = cfg.data_path("train_audio_dir")
    scape_dir = cfg.data_path("train_soundscapes_dir")
    a = np.load(targets / "train_audio.npz")
    s = np.load(targets / "soundscapes.npz")
    known = a["known"]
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
        known=known,
        n_species=len(species),
    )


def losses(out, emb, perch, labels, is_audio, known):
    cos = 1 - nn.functional.cosine_similarity(out["embed"].float(), emb, dim=-1).mean()
    soft = torch.sigmoid(perch)
    bce = nn.functional.binary_cross_entropy_with_logits
    k = known[None].float()
    distill = (bce(out["perch"].float(), soft, reduction="none") * k).sum() / (k.sum() * len(perch))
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
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--windows-per-epoch", type=int, default=130_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=4.0, help="stop starting epochs after this")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("exp004", paths=args.paths)
    targets = Path(args.targets)
    if args.targets == "auto":  # the perch-targets notebook's output, mounted as input
        from birdclef.config import find_files

        targets = find_files(Path("/kaggle/input"), "train_audio.npz")[0].parent
    print(f"targets: {targets}", flush=True)
    w = build_windows(cfg, targets)
    n = len(w["paths"])
    rng = np.random.default_rng(0)
    hold = rng.random(n) < 0.01  # a small held-out set to watch the distillation loss
    print(f"{n} windows ({w['is_audio'].sum()} train_audio), {hold.sum()} held out", flush=True)

    def subset(mask, gain):
        idx = np.where(mask)[0]
        return Windows(
            [w["paths"][i] for i in idx],
            w["start_sec"][idx],
            w["emb"][idx],
            w["perch"][idx],
            w["labels"][idx],
            w["is_audio"][idx],
            gain=gain,
        )

    train_ds, val_ds = subset(~hold, True), subset(hold, False)
    model = DistilledCNN(args.backbone, w["n_species"]).to(dev)
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    known = torch.from_numpy(w["known"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = args.windows_per_epoch // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    for epoch in range(args.epochs):
        if (time.time() - t0) / 3600 > args.hours:
            print(f"time budget reached after {epoch} epochs", flush=True)
            break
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
            persistent_workers=False,
        )
        net.train()
        te, sums = time.time(), np.zeros(3)
        for step, (x, emb, perch, labels, is_audio) in enumerate(loader):
            x, emb, perch = x.to(dev), emb.to(dev), perch.to(dev)
            labels, is_audio = labels.to(dev), is_audio.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = net(x)
            parts = losses(out, emb, perch, labels, is_audio, known)
            loss = parts[0] + 0.5 * parts[1] + parts[2]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += [p.item() for p in parts]
            if step % 500 == 0:
                print(
                    f"epoch {epoch} step {step}/{steps_per_epoch} "
                    f"loss {loss.item():.4f} {time.time() - te:.0f}s",
                    flush=True,
                )
        net.eval()
        vs, vn = np.zeros(3), 0
        with torch.no_grad():
            for x, emb, perch, labels, is_audio in DataLoader(
                val_ds, batch_size=128, num_workers=args.workers
            ):
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    out = net(x.to(dev))
                parts = losses(
                    out, emb.to(dev), perch.to(dev), labels.to(dev), is_audio.to(dev), known
                )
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
