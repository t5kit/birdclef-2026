"""Command line: birdclef <command>

  birdclef download [--all]             fetch competition data (CSVs only by default)
  birdclef split [--force]              build and freeze the CV folds (folds.csv); run once
  birdclef preprocess --exp <yaml>      audio -> feature cache
  birdclef train --exp <yaml>           cross-validate, log the result, fit the final model
  birdclef predict --exp <yaml>         soundscapes folder -> submission.csv
  birdclef results                      list logged experiments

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
    from birdclef.dataio.tables import load_soundscape_labels
    from birdclef.evaluation import check_no_group_leak, make_folds

    cfg = load_config(paths=args.paths)
    if cfg.folds_csv.exists() and not args.force:
        print(f"Already exists (frozen): {cfg.folds_csv}")
        return 0
    labels = load_soundscape_labels(cfg)
    cv = cfg["cv"]
    folds = make_folds(
        labels["filename"].tolist(), n_splits=cv["n_splits"], group_by=cv["group_by"]
    )
    check_no_group_leak(folds)
    cfg.folds_csv.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(cfg.folds_csv, index=False)
    print(f"Created {cfg.folds_csv}")
    seg = labels.merge(folds, on="filename")
    print(
        seg.groupby("fold")
        .agg(files=("filename", "nunique"), segments=("filename", "size"))
        .to_string()
    )
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    from birdclef.preprocess import run_preprocess

    cfg = load_config(args.exp, paths=args.paths)
    run_preprocess(cfg, limit=args.limit, n_jobs=args.n_jobs, overwrite=args.overwrite)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from birdclef.train import run_cv

    cfg = load_config(args.exp, paths=args.paths)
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


def cmd_results(args: argparse.Namespace) -> int:
    from birdclef.tracking import load_results

    rows = load_results()
    if not rows:
        print("No results yet (experiments/results.jsonl)")
        return 0
    for r in rows:
        cv = "-" if r["cv_score"] is None else f"{r['cv_score']:.4f}"
        print(
            f"{r['timestamp']}  {r['experiment']:<36} {r['status']:<10} CV {cv}  {r.get('git_commit') or ''}"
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
    add("train", cmd_train, exp=True).add_argument("--no-log", action="store_true")
    p = add("predict", cmd_predict, exp=True)
    p.add_argument("--input", help="folder of .ogg soundscapes (default: test_soundscapes)")
    p.add_argument("--output", help="submission path (default: outputs/<exp>/submission.csv)")
    p.add_argument("--model", help="model.joblib path (default: outputs/<exp>/model.joblib)")
    p.add_argument("--n-jobs", type=int, default=1)
    add("results", cmd_results)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
