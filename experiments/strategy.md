# Strategy notes: BirdCLEF+ 2026

Plan, decisions, and what worked / did not. Keep it free of data contents (counts and scores only).

## The task in short

- Predict, for every 5-second segment of 1-minute soundscapes from the Brazilian Pantanal,
  the probability that each of 234 species is calling (birds, amphibians, mammals, reptiles,
  insects; many insects are "sonotypes" rather than named species).
- Metric: macro-averaged ROC-AUC, skipping species without positive labels.
- Training data: focal recordings (`train_audio`, xeno-canto / iNaturalist) plus
  `train_soundscapes`, some of which carry expert segment labels.
  Some test species may only have examples in the labeled soundscapes.
- Submission: offline Kaggle notebook, CPU only, 90 minutes.

## Decisions

- Validation = labeled `train_soundscapes`, grouped by recording site; `train_audio` always in
  training. (Rationale: test data are soundscapes, not focal recordings.)
- Keep the frozen folds even though they are unbalanced (see "Data and folds"). Always read
  `fold_scores` next to `cv_score` when comparing experiments.
- Compute: CPU work (baseline, preprocessing for CPU models) runs locally; GPU work runs in
  Kaggle Notebooks, where the data is already mounted (`--paths kaggle`). Competition data is
  not copied to other cloud services. (Rationale: the full dataset is 16 GB / 46k files and fits
  locally; Kaggle avoids a second copy and slow small-file reads from cloud drives.)

## Data and folds (2026-12-15)

CSV formats match `dataio/tables.py`; no parser changes were needed.

- `taxonomy.csv`: 234 species (5 classes). `sample_submission.csv` has the same 234 columns
  in the same order.
- `train.csv`: 35,549 focal recordings covering 206 species; 28 species have no focal
  recordings at all.
- `train_soundscapes_labels.csv`: 1,478 rows = 739 labeled 5-second segments, each listed on
  two identical rows (loading collapses them). 66 files at 9 sites; 59 files are fully
  labeled (12 segments), 7 are only partly labeled. 75 species appear.
- Labels come in three styles: letters+digits, digits only, digits+letters+digits. Digits-only
  labels must stay strings (they do).

Folds (`birdclef split`, grouped by site, 5 folds):

| fold | files | sites | segments | species present |
|------|-------|-------|----------|-----------------|
| 0    | 40    | 1     | 477      | 29              |
| 1    | 7     | 2     | 43       | 11              |
| 2    | 7     | 2     | 84       | 23              |
| 3    | 6     | 2     | 63       | 18              |
| 4    | 6     | 2     | 72       | 29              |

One site holds 40 of the 66 files, so fold 0 has 65% of the validation segments.
How to read CV here:

- `cv_score` pools all out-of-fold predictions, so it mostly measures that one site.
- When fold 0 is held out, only about a third of the labeled soundscapes are left for training.
- Fold 1 is small (43 segments, 11 species), so its score is noisy.

## Status

- [x] Scaffold: config, CLI, metric, CV split, baseline, synthetic end-to-end tests
- [x] Download data; check that CSV columns match `configs/base.yaml` and the parsers
- [x] `birdclef split` and record the fold sizes here
- [ ] exp000 baseline end to end; first late submission to confirm the notebook works
- [ ] Read top public solutions and pick a main approach (e.g. CNN on log-mel, exported for CPU)

## Ideas backlog

- Pretrained bioacoustic embeddings (check licenses: must allow commercial use per the rules)
- Pseudo-labeling the unlabeled soundscapes
- Site/time-of-day priors from soundscape file names
