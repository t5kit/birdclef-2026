# birdclef-2026

A reproducible, pip-installable solution pipeline for
[BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) on Kaggle:
identify which species (birds, amphibians, mammals, reptiles, insects) are calling in
1-minute soundscapes recorded in the Brazilian Pantanal, for every 5-second segment.

Each step is one command, every experiment is a YAML file, and every run is logged.

> This repository was created in connection with participation in the Kaggle competition
> BirdCLEF+ 2026. It is not affiliated with or endorsed by the organizers.

## Data

**No competition data is included, and none may be committed.** The data is licensed
CC BY-NC-SA 4.0 and the competition rules prohibit redistributing it to non-participants.

To get it, join the competition on Kaggle, accept its rules, set up the Kaggle API
(`~/.kaggle/kaggle.json`) and run `birdclef download` (CSVs only) or `birdclef download --all`
(includes the audio; large). Files go to `data/raw/` by default.

## Setup

```bash
uv sync                  # or: pip install -e .
uv run pytest            # runs end to end on a tiny synthetic dataset; no real data needed
```

## Usage

```bash
uv run birdclef download --all
uv run birdclef split                              # build and freeze CV folds (once)
uv run birdclef preprocess --exp exp000 --n-jobs 4 # audio -> feature cache
uv run birdclef train --exp exp000                 # CV + final model; appends to experiments/results.jsonl
uv run birdclef predict --exp exp000               # -> outputs/<exp>/submission.csv
uv run birdclef results                            # list logged experiments
```

`--exp` and `--paths` accept short names (`exp000`, `kaggle`) or file paths.
Paths can also be set with `BIRDCLEF_DATA_ROOT`, `BIRDCLEF_PROCESSED_ROOT`, `BIRDCLEF_OUTPUT_ROOT`.

## Validation

The hidden test set consists of passive acoustic monitoring soundscapes, while most training
audio consists of focal recordings from xeno-canto and iNaturalist. Validation therefore uses
the expert-labeled `train_soundscapes`, split by recording site so a site never appears in
both training and validation. `train_audio` is always used for training.

The metric is the competition's macro-averaged ROC-AUC that skips species without positive
labels (`src/birdclef/evaluation/metric.py`).

## Layout

```
configs/
  base.yaml            competition-wide settings (files, audio, metric, CV)
  paths/               where it runs (local / kaggle)
  exp/                 one file per experiment
src/birdclef/
  cli.py               `birdclef` command
  dataio/              CSV and audio reading
  features.py          numpy-only log-mel features
  models/              model registry (`model.type`)
  preprocess.py        audio -> feature cache
  train.py             cross-validation and final fit
  predict.py           soundscapes -> submission.csv (CPU only)
  evaluation/          metric and CV split (frozen)
experiments/
  results.jsonl        one line per run
  strategy.md          plan, decisions, what worked and what did not
notebooks/README.md    how the offline Kaggle submission notebook is built
tests/                 synthetic data + end-to-end tests
```

## Baseline

`exp000_melstats_logreg`: per-band mean / std / max of a log-mel spectrogram (192 features)
and one logistic regression per species. It is a pipeline check, not a competitive model.

## Perch v2 features (exp001 and later)

[Perch 2.0](https://arxiv.org/abs/2508.04665) is Google's bioacoustic model (Apache 2.0).
We run its ONNX export with ONNX Runtime on CPU; it matches the TensorFlow model to about
1e-5 and is 2-3x faster. One-time setup:

```bash
uv sync --extra perch
mkdir -p data/models/perch_v2_onnx
# The ONNX export (Apache 2.0), pinned to a revision:
curl -L -o data/models/perch_v2_onnx/perch_v2.onnx \
  https://huggingface.co/justinchuby/Perch-onnx/resolve/da88bf8c37c0b3068fc706fe509f633b9fbd28c1/perch_v2.onnx
# labels.csv from the assets of the official Kaggle model:
uv run kaggle models instances versions download \
  google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1 -p /tmp/perch --untar
cp /tmp/perch/assets/labels.csv data/models/perch_v2_onnx/
```

The feature cache holds the 1536-d embedding and Perch's logits for the target species it
knows (204 of 234). Computing it for all training audio takes about 80 minutes on a 12-core
laptop CPU.

## License

Code: [Apache-2.0](LICENSE). The competition data is not covered by this license.

## Acknowledgements

Competition hosted by the Cornell Lab of Ornithology and partners on Kaggle. Training audio
comes from [xeno-canto](https://xeno-canto.org) and [iNaturalist](https://www.inaturalist.org)
contributors.
