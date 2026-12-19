# CLAUDE.md

A pip-installable solution pipeline for BirdCLEF+ 2026 (Kaggle, finished).
Goal: publish a solution as open source that anyone can reproduce with one command per step.
This repository is public: everything committed must be safe to show to the world, in English.

## Rules (always)

1. **Do not change `src/birdclef/evaluation/`.** The metric and the CV split are the yardstick
   for every score. If you think a change is needed, propose it with a reason instead.
2. **Do not rebuild `folds.csv`** (never run `birdclef split --force`).
3. **Never commit or send out competition data.** No audio, no CSV contents, no feature caches,
   no OOF predictions. Do not paste audio or table contents into an LLM or the web. Allowed:
   metadata (counts, sizes, label distributions), scores and error logs.
   "Send out" means git, LLMs and the web. Your own private Kaggle datasets and notebook
   outputs are not "out": feature caches and OOF predictions may go there for Kaggle jobs.
4. **Never commit secrets or personal details** (`kaggle.json`, API keys, tokens, account names,
   local absolute paths).
5. **Ask before using GPU time or submitting to Kaggle** (free GPU quota is limited).
6. If CV suddenly jumps, suspect a leak: log it with `status="suspicious"` and report it.
7. Inference must stay CPU-only and well under 90 minutes for ~600 one-minute files.

## Layout

- `src/birdclef/`: the package
  - `cli.py` (`birdclef` command), `config.py` (layered config loading)
  - `dataio/`: CSV and audio reading (no data stored here)
  - `features.py`: numpy-only features; register new ones in `FEATURES`
  - `models/`: models selected by `model.type`; register new ones in `MODELS`
  - `preprocess.py`, `train.py` (CV), `predict.py`, `tracking.py` (results log)
  - `evaluation/`: FROZEN (metric, CV split)
- `configs/`: `base.yaml` (competition-wide), `paths/` (where it runs), `exp/` (per experiment)
- `experiments/`: `results.jsonl` (run log), `strategy.md` (plan and decisions)
- `data/`: data location (ignored by git)

## How to run experiments

- Add `configs/exp/expNNN_<short_description>.yaml` and run `birdclef train --exp expNNN`
- Change one thing per experiment. Commit per experiment and record what worked in strategy.md
- Never hard-code data paths; use `configs/paths/*.yaml` or `BIRDCLEF_*` environment variables

## Common commands

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
uv run birdclef download --all
uv run birdclef split                 # once, by a human
uv run birdclef preprocess --exp exp000 --n-jobs 4
uv run birdclef train --exp exp000
uv run birdclef predict --exp exp000
uv run birdclef results
```
