"""Command line: birdclef <command>

  birdclef download [--all]             fetch competition data (CSVs only by default)
  birdclef split [--force]              build and freeze the CV folds (folds.csv, folds_species.csv)
  birdclef preprocess --exp <yaml>      audio -> feature cache
  birdclef train --exp <yaml> [--no-cv] cross-validate, log the result, fit the final model
  birdclef predict --exp <yaml>         soundscapes folder -> submission.csv
  birdclef results                      list logged experiments
  birdclef export-tool --exp <yaml>     model.npz -> tool model for `birdclef-predict`

Common option: --paths kaggle (default: local). --exp / --paths accept short names or file paths.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from birdclef.config import load_config

CSV_FILES = ("train_csv", "taxonomy_csv", "sample_submission", "soundscape_labels_csv")


def cmd_download(args: argparse.Namespace) -> int:
    import importlib.util

    if importlib.util.find_spec("kaggle") is None:
        print("The kaggle package is required: `uv sync` (dev) or `pip install kaggle six`")
        return 1
    cfg = load_config(paths=args.paths)
    comp = cfg["competition"]
    out = cfg.data_root
    out.mkdir(parents=True, exist_ok=True)
    base = [
        sys.executable,
        "-m",
        "kaggle",
        "competitions",
        "download",
        "-c",
        comp["kaggle_slug"],
        "-p",
        str(out),
    ]
    if args.all:
        print(f"Downloading the full dataset (large): {out}")
        cmds = [base]
    else:
        cmds = [[*base, "-f", comp[k]] for k in CSV_FILES]
    for cmd in cmds:
        if subprocess.run(cmd, check=False).returncode != 0:
            print(
                "Download failed. Join the competition, accept its rules and check ~/.kaggle/kaggle.json"
            )
            return 1
    for z in out.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
        print(f"Extracted {z.name} (zip kept)")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    """Build each fold file that does not exist yet; existing ones are frozen."""
    import pandas as pd

    from birdclef.dataio.tables import load_soundscape_labels
    from birdclef.evaluation import (
        check_file_folds,
        check_no_group_leak,
        make_folds,
        make_species_folds,
    )

    cfg = load_config(paths=args.paths)
    cv = cfg["cv"]
    labels = load_soundscape_labels(cfg)

    def by_site() -> pd.DataFrame:
        folds = make_folds(
            labels["filename"].tolist(), n_splits=cv["n_splits"], group_by=cv["group_by"]
        )
        check_no_group_leak(folds)
        return folds

    def by_species() -> pd.DataFrame:
        folds = make_species_folds(labels, n_splits=cv["n_splits"])
        check_file_folds(folds)
        return folds

    for path, build in ((cfg.folds_csv, by_site), (cfg.species_folds_csv, by_species)):
        if path.exists() and not args.force:
            print(f"Already exists (frozen): {path}")
            continue
        folds = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        folds.to_csv(path, index=False)
        print(f"Created {path}")
        seg = labels.merge(folds, on="filename")
        print(
            seg.groupby("fold")
            .agg(
                files=("filename", "nunique"),
                sites=("site", "nunique"),
                segments=("filename", "size"),
            )
            .to_string()
        )
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    from birdclef.preprocess import run_preprocess, run_preprocess_soundscapes

    cfg = load_config(args.exp, paths=args.paths)
    run = run_preprocess_soundscapes if args.soundscapes else run_preprocess
    run(cfg, limit=args.limit, n_jobs=args.n_jobs, overwrite=args.overwrite)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from birdclef.train import fit_final, run_cv

    cfg = load_config(args.exp, paths=args.paths)
    if args.no_cv:
        fit_final(cfg)  # no folds needed, nothing logged (e.g. building a model on Kaggle)
    else:
        run_cv(cfg, log=not args.no_log)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from birdclef.predict import run_predict

    cfg = load_config(args.exp, paths=args.paths)
    run_predict(
        cfg,
        input_dir=Path(args.input) if args.input else None,
        output=Path(args.output) if args.output else None,
        model_path=Path(args.model) if args.model else None,
        n_jobs=args.n_jobs,
    )
    return 0


def cmd_export_tool(args: argparse.Namespace) -> int:
    from birdclef.tool import export_tool_model

    cfg = load_config(args.exp, paths=args.paths)
    src = Path(args.model) if args.model else cfg.experiment_dir / "model.npz"
    out = Path(args.output) if args.output else cfg.output_root / "tool" / "birdclef_pantanal.npz"
    print(f"[export-tool] {export_tool_model(cfg, src, out)}")
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    from birdclef.tracking import load_results

    rows = load_results()
    if not rows:
        print("No results yet (experiments/results.jsonl)")
        return 0

    def fmt(value) -> str:
        return "  -   " if value is None else f"{value:.4f}"

    print("CV = site folds, pooled. SP = species folds, trainable species only.")
    for r in rows:
        sp = ((r.get("scores") or {}).get("species") or {}).get("trainable")
        print(
            f"{r['timestamp']}  {r['experiment']:<36} {r['status']:<10} "
            f"CV {fmt(r['cv_score'])}  SP {fmt(sp)}  {r.get('git_commit') or ''}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="birdclef", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, *, exp: bool = False):
        p = sub.add_parser(name)
        p.add_argument("--paths", default="local", help="paths config: local / kaggle / a file")
        if exp:
            p.add_argument("--exp", required=True, help="experiment config (short name or file)")
        p.set_defaults(func=fn)
        return p

    add("download", cmd_download).add_argument(
        "--all", action="store_true", help="include audio (large)"
    )
    add("split", cmd_split).add_argument(
        "--force", action="store_true", help="rebuild folds (avoid)"
    )
    p = add("preprocess", cmd_preprocess, exp=True)
    p.add_argument("--limit", type=int, help="only the first N files (quick checks)")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--soundscapes",
        action="store_true",
        help="cache every window of every train_soundscapes file (for whole-file models)",
    )
    p = add("train", cmd_train, exp=True)
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--no-cv", action="store_true", help="only fit and save the final model")
    p = add("predict", cmd_predict, exp=True)
    p.add_argument("--input", help="folder of .ogg soundscapes (default: test_soundscapes)")
    p.add_argument("--output", help="submission path (default: outputs/<exp>/submission.csv)")
    p.add_argument("--model", help="model.joblib path (default: outputs/<exp>/model.joblib)")
    p.add_argument("--n-jobs", type=int, default=1)
    add("results", cmd_results)
    p = add("export-tool", cmd_export_tool, exp=True)
    p.add_argument("--model", help="model.npz (default: outputs/<exp>/model.npz)")
    p.add_argument("--output", help="default: outputs/tool/birdclef_pantanal.npz")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
