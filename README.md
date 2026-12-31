![birdclef-2026: a reproducible solution pipeline for BirdCLEF+ 2026](docs/images/banner.svg)

# birdclef-2026

A reproducible, pip-installable solution pipeline for
[BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) on Kaggle:
identify which species (birds, amphibians, mammals, reptiles, insects) are calling in
1-minute soundscapes recorded in the Brazilian Pantanal, for every 5-second segment.

Each step is one command, every experiment is a YAML file, and every run is logged.

**Best result: `exp006`**, public LB 0.92696 / private LB 0.92483 (late submission). It uses
Perch v2 embeddings and logits, one logistic regression per species, temporal smoothing and
site / hour-of-day priors. Training runs on a laptop CPU; inference is a CPU-only Kaggle
notebook (about 47 minutes for 600 files). See [Reproduce the best submission](#reproduce-the-best-submission-exp006).

To identify species in your own recordings, see [Use it as a tool](#use-it-as-a-tool).

![How exp006 predicts: soundscape, Perch v2, logistic regression, smoothing, site and hour priors, submission](docs/images/pipeline.svg)

> This repository was created in connection with participation in the Kaggle competition
> BirdCLEF+ 2026. It is not affiliated with or endorsed by the organizers.

## Use it as a tool

`birdclef-predict` takes audio files or folders and writes, for every 5 seconds, the species
that are likely calling and their probability. It runs on a normal laptop CPU (about one
second per minute of audio on a 12-core laptop).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t5kit/birdclef-2026/blob/main/notebooks/try_birdclef_predict.ipynb)
Try it without installing anything: upload recordings in Colab and download the CSV.

```bash
# Python 3.11+. Installs the `birdclef-predict` command.
uv tool install "birdclef-2026[perch] @ git+https://github.com/t5kit/birdclef-2026"
# or: pip install "birdclef-2026[perch] @ git+https://github.com/t5kit/birdclef-2026"

birdclef-predict recording.wav -o predictions.csv
birdclef-predict recordings/ -o predictions.csv          # folders are searched recursively
```

On first use it downloads Perch v2 (about 410 MB) and the model weights (1.6 MB) into
`~/.cache/birdclef` (change with `BIRDCLEF_HOME`) and checks both by SHA-256.

The output has one row per 5-second window and species:

| file | start_sec | end_sec | species_code | scientific_name | common_name | class | probability |
|---|---|---|---|---|---|---|---|
| recording.wav | 0.00 | 5.00 | … | … | … | Aves | 0.23 |

- **Formats**: WAV, FLAC, OGG/Opus, MP3, AIFF and more; M4A, AAC and others when
  [ffmpeg](https://ffmpeg.org) is installed. Any length, sample rate and number of channels
  (mixed to mono and resampled to 32 kHz; recordings below 24 kHz miss high sounds).
- **Options**: `--min-prob` (default 0.1) and `--top-k` (default 5 per window) choose which
  rows to keep; `--format wide` writes one column per species instead; `--threads` limits
  CPU use.
- **Reading the probabilities**: they are calibrated on recording sites the model has not
  seen. In that test, 0.2 or more was right about 77% of the time and 0.1 or more about
  half of the time. Check a sample of your own recordings before relying on a threshold.

### What it can and cannot do

It knows **234 species of the Brazilian Pantanal**: 162 birds, 35 amphibians, 28 insects,
8 mammals and 1 reptile, tuned on soundscapes recorded there. Any other sound will be reported
as one of these 234, so for recordings from elsewhere a global model is the better choice.
28 of the species have no focal recordings in the training data, only soundscape labels, and
are detected less reliably.

| | this tool | [BirdNET](https://github.com/birdnet-team/BirdNET-Analyzer) | [Perch v2](https://www.kaggle.com/models/google/bird-vocalization-classifier) |
|---|---|---|---|
| Species | 234, Pantanal only | about 6,500 worldwide, mostly birds | about 15,000 taxa worldwide |
| Non-birds | 72 species (frogs, insects, mammals) | few | many |
| Output | probabilities calibrated on Pantanal soundscapes | confidence scores | uncalibrated scores |
| Weights license | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | Apache 2.0 |

### Licenses

- Code: Apache-2.0.
- Model weights ([release `model-v1`](https://github.com/t5kit/birdclef-2026/releases/tag/model-v1)):
  **CC BY-NC-SA 4.0, non-commercial use only**, because they were trained on the BirdCLEF+
  2026 data. They contain no audio, labels or site statistics.
- Perch v2: Apache-2.0, by Google; the ONNX export is downloaded from
  [justinchuby/Perch-onnx](https://huggingface.co/justinchuby/Perch-onnx).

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
  postprocess.py       temporal smoothing and file-level max
  priors.py            site / hour-of-day priors from soundscape file names
  predict.py           soundscapes -> submission.csv (CPU only)
  tool.py              `birdclef-predict`: any audio -> species every 5 s (CSV)
  pseudo.py            pseudo-label screening (tried, not used)
  cnn/                 Perch-distilled CNN on GPU (tried, not used)
  evaluation/          metric and CV split (frozen)
experiments/
  results.jsonl        one line per run
  strategy.md          plan, decisions, what worked and what did not
notebooks/README.md    how the offline Kaggle submission notebook is built
notebooks/try_birdclef_predict.ipynb  Colab demo of `birdclef-predict`
scripts/kaggle_job.py  run the package as private Kaggle notebooks; submit
scripts/make_readme_images.py  draws docs/images/ (no competition data)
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

## Results

Two cross-validation yardsticks on the labeled soundscapes (`train_audio` is always in
training): **site folds** hold out whole recording sites, **species folds** are stratified by
species. Scores are ROC-AUC over the species that have training data in each fold
("trainable"); see `experiments/strategy.md` for the exact definitions.

| exp | change (one per experiment) | site CV | species CV | public LB | private LB |
|---|---|---|---|---|---|
| exp000 | log-mel statistics + logistic regression | 0.478 | 0.740 | 0.715 | 0.705 |
| exp001 | Perch v2 embeddings + logistic regression | 0.604 | 0.854 | 0.841 | 0.836 |
| exp002 | + Perch's own logits blended in (weight 8) | 0.648 | 0.889 | 0.898 | 0.903 |
| exp003 | + temporal smoothing and file-level max | 0.658 | 0.904 | 0.912 | 0.922 |
| exp004 | + labeled soundscape windows weighted 10x | 0.675 | 0.918 | 0.920 | 0.923 |
| exp006 | + site / hour-of-day priors | 0.678 | 0.947 | **0.927** | **0.925** |

![Leaderboard scores from exp000 to exp006: public 0.715 to 0.927, private 0.705 to 0.925](docs/images/results.svg)

The site CV column is pooled over all species; the species CV column is trainable species.

Tried and dropped (details and numbers in `experiments/strategy.md`): an MLP head, other
linear heads (ridge, regularization sweep), a whole-file model, half-shifted windows at
prediction time, a CNN distilled from Perch on a Kaggle GPU (exp005), and pseudo-labels on the
unlabeled soundscapes.

## Reproduce the best submission (exp006)

You need: the competition joined and its rules accepted, the Kaggle API set up, and
[uv](https://docs.astral.sh/uv/). Everything below runs on CPU.

1. Install and get the data and Perch v2 (see [Perch v2 features](#perch-v2-features-exp001-and-later)):

   ```bash
   uv sync --extra perch
   uv run birdclef download --all
   uv run birdclef split            # once; the folds are then frozen
   ```

2. Compute the Perch feature cache (about 80 minutes on a 12-core laptop), then run CV and
   fit the final model (`outputs/exp006_site_hour_priors/model.npz`):

   ```bash
   uv run birdclef preprocess --exp exp006 --n-jobs 6
   uv run birdclef train --exp exp006
   ```

3. Create two private Kaggle datasets once (the submission notebook has no internet):
   - `birdclef-perch-v2-onnx`: `perch_v2.onnx` and `labels.csv` from step 1.
   - `birdclef-wheels`: onnxruntime and its dependencies for Kaggle's Python (3.13, Linux):

     ```bash
     pip download onnxruntime==1.32.0 --only-binary=:all: --python-version 3.13 \
       --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 -d wheels/
     ```

   Create each with `kaggle datasets init -p <folder>`, set the slug above in
   `dataset-metadata.json`, then `kaggle datasets create -p <folder>` (private by default).

4. Upload the model and build the submission notebook. Its first run, while the notebook is
   not being scored, times 20 files and extrapolates to 600:

   ```bash
   uv run python scripts/kaggle_job.py upload-model exp006
   uv run python scripts/kaggle_job.py push submit-exp006
   uv run python scripts/kaggle_job.py status submit-exp006    # wait for COMPLETE
   uv run python scripts/kaggle_job.py output submit-exp006    # check job.log
   uv run python scripts/kaggle_job.py submit submit-exp006 --yes
   ```

More on the notebooks in `notebooks/README.md`.

## License

Code: [Apache-2.0](LICENSE). The competition data is not covered by this license.

## Acknowledgements

Competition hosted by the Cornell Lab of Ornithology and partners on Kaggle. Training audio
comes from [xeno-canto](https://xeno-canto.org) and [iNaturalist](https://www.inaturalist.org)
contributors.
