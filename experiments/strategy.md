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

## What the competition pages and forum say (checked 2026-12-16)

Sources: the competition's Data and Evaluation pages, the official metric notebook
(`metric/birdclef-roc-auc`), and public discussion threads (topic ids below, under
`kaggle.com/competitions/birdclef-2026/discussion/<id>`).

- The official metric pools all ~600 test files and averages per-species ROC-AUC over
  species with at least one positive. `evaluation/metric.py` computes the same thing.
- Data page: some species in the hidden test set have training examples only in the labeled
  `train_soundscapes`, not in `train_audio`. Test recordings come from roughly the same sites;
  only dates and times do not overlap.
- Test sites (from public leaderboard probing, #704560): almost every labeled-train site also
  appears in the test set. The largest site (40 of our 66 labeled files, i.e. our site fold 0)
  is also the largest test site, at about 36% of test files rather than 65%.
- The duplicated label rows were confirmed by the hosts and never removed (#681297).
- Labels were pooled from longer expert annotations into 5-second windows; windows without
  rows are unlabeled, not negative (#699193, #683633). We already treat them that way.
- Validation was hard for everyone. The 1st place solution averaged two splits: one holding
  out sites other than the largest one, and a greedy split that keeps at least one example of
  each species in training (#704752). The 2nd place solution found local AUC on labeled
  soundscapes correlated only weakly (about 0.2) with the leaderboard (#704399).

Conclusion: grouping by site is stricter than the real task. When a site is held out, species
seen only at that site lose all training examples, and the model can only predict a constant.
That is why exp000's pooled CV (0.478) sits below every fold score.

## Two yardsticks (decided 2026-12-16)

- `folds.csv` (site folds) stays frozen and `cv_score` is still its pooled score, so old and
  new runs remain comparable. It measures generalisation to unseen sites.
- `folds_species.csv` (species-coverage folds, `make_species_folds`): grouped by file, each
  species spread over as many folds as possible. Fold sizes are 137-164 segments. Also frozen.
- For both, `results.jsonl` gets `scores.<scheme>` with `pooled`, `fold_mean`, and
  `trainable` (pooled AUC over species that have a training example in every fold where they
  are validated). Species folds make 66 of the 75 labeled species trainable (site folds: 57).
  The other 9 occur in one file only and have no `train_audio`; no file-grouped split can
  validate them.
- Main number to compare experiments: `scores.species.trainable`; check `cv_score` and the
  site `fold_scores` for regressions on unseen sites. Expect weak leaderboard correlation.
- Known optimism: species folds group by file, not by day. 18 of 66 files have a file from
  the same site and date in another fold, while test dates never overlap train dates. If the
  species-fold score starts to look too good, a site+date grouping is the next step (needs
  another change to `evaluation/`, so propose it first).

exp000 on both yardsticks (same model, run c464265):

| scheme  | pooled | fold mean | trainable (species) |
|---------|--------|-----------|---------------------|
| site    | 0.478  | 0.625     | 0.615 (57 / 75)     |
| species | 0.662  | 0.781     | 0.740 (66 / 75)     |

## Leaderboard (late submissions)

The model is trained on Kaggle (`scripts/kaggle_job.py`, job `train-exp000`) so that the
library versions match the scoring notebook.

| date       | exp    | notebook                 | commit  | public  | private | species trainable |
|------------|--------|--------------------------|---------|---------|---------|-------------------|
| 2026-12-16 | exp000 | `submit-exp000` v1       | 97bdedb | 0.71515 | 0.70493 | 0.740             |

- exp000 scores between the site-fold and species-fold pooled CV (0.478 / 0.662), closer to
  the species folds. One point only: correlation is not known yet.
- Notebook runtime check: 20 files in 8 s, so about 4 min for 600 files; about 3 min of
  start-up goes to searching `/kaggle/input` for the model file (worth narrowing).

## Status

- [x] Scaffold: config, CLI, metric, CV split, baseline, synthetic end-to-end tests
- [x] Download data; check that CSV columns match `configs/base.yaml` and the parsers
- [x] `birdclef split` and record the fold sizes here
- [x] exp000 baseline CV (local, CPU): site CV 0.478, species-fold trainable 0.740
- [x] exp000 first late submission to confirm the notebook works: public 0.715, private 0.705
- [ ] Read top public solutions and pick a main approach (e.g. CNN on log-mel, exported for CPU)

## Ideas backlog

- Pretrained bioacoustic embeddings (check licenses: must allow commercial use per the rules)
- Pseudo-labeling the unlabeled soundscapes
- Site/time-of-day priors from soundscape file names
