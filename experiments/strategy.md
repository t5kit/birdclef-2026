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
| 2026-12-17 | exp001 | `submit-exp001` v1       | 74f13c9 | 0.84125 | 0.83585 | 0.854             |
| 2026-12-17 | exp002 | `submit-exp002` v1       | 3a9a258 | 0.89814 | 0.90323 | 0.889             |
| 2026-12-18 | exp003 | `submit-exp003` v1       | cf7f035 | 0.91216 | 0.92246 | 0.904             |
| 2026-12-18 | exp004 | `submit-exp004` v1       | 55cccbc | 0.92031 | 0.92273 | 0.918             |
| 2026-12-19 | exp006 | `submit-exp006` v1       | 916e409 | 0.92696 | 0.92483 | 0.947             |

- exp000 scores between the site-fold and species-fold pooled CV (0.478 / 0.662), closer to
  the species folds. One point only: correlation is not known yet.
- Notebook runtime check: 20 files in 8 s, so about 4 min for 600 files; about 3 min of
  start-up goes to searching `/kaggle/input` for the model file (worth narrowing).
- exp001 (model trained locally, `model.npz` from a private dataset): +0.13 private over
  exp000. Both points lie between the site-fold and species-fold pooled CV and move in the
  same direction as `scores.species.trainable`. Smoke run on Kaggle: 20 files in 64 s of
  prediction (about 3.2 s per file, about 32 min for 600 files).
- exp002: +0.067 private over exp001, a larger gain than CV suggested (+0.035 species
  trainable). Three points so far, all moving in the same direction as both CV schemes.
- exp003: +0.019 private over exp002 (CV: +0.015 species trainable). Four points, all in the
  same direction as both CV schemes; the LB gain has been at least the CV gain each time.
- exp004: public +0.008 but private flat (+0.0003), although CV rose by +0.014. The first
  time the LB gain fell short of the CV gain, in line with the mixed per-fold results: the
  soundscape weight is tuned on the same few labeled files that CV validates on. Keep it
  (no loss), but do not read more into the CV gain.
- exp006 (site / hour priors, plus the portable-sigmoid fix): public +0.007, private +0.002.
  The species-fold CV gain (+0.028) was mostly optimism, as suspected (one site dominates the
  labeled files); the hour prior, which the site folds can test, predicted +0.004. Keep it.
- Gap to the top (about 0.96 private): public Perch-embedding notebooks reached about
  0.93-0.95, so the head, the Perch logits and post-processing still have room.

## Top solutions (read 2026-12-16)

Sources: the solution write-ups in the competition forum, topic ids 704752 (1st), 704399 (2nd),
704420 (3rd), 704309 (4th), 704602 (5th), 704949 (6th), 704292 (7th), 704770 (8th),
704887 (9th), 704271 (10th), 704264 (11th), 704404 (12th), 704864 (14th), 704609, 704834.
Private LB of the winners: about 0.96. Our exp000: 0.705.

What almost every top solution shares:

- **Perch v2** (Google's bioacoustic model, Apache 2.0, on Kaggle Models as
  `google/bird-vocalization-classifier`, with a `perch_v2_cpu` variant; ONNX exports exist).
  It takes 5 s at 32 kHz and returns a 1536-d embedding plus logits for about 15k taxa.
  It is used three ways:
  1. Embeddings + a small head (linear, MLP, or a sequence model over the 12 windows of a
     file). Public notebooks built this way scored about 0.93-0.95 on their own.
  2. Native logits for the ~200 target species that Perch knows (watch for name mismatches,
     e.g. taxonomy id 1595929 is `Pseudis limellum` in Perch).
  3. As a teacher: CNNs on log-mel are trained to match Perch embeddings (cosine loss), then
     fine-tuned. This was the main gain for most gold solutions.
- **CNN SED models** on log-mel (EfficientNetV2-S, ECA-NFNet, RegNetY, SE-ResNeXt), 5 s
  windows, often starting from BirdCLEF 2025 2nd place XC-pretrained weights. Exported to
  OpenVINO or ONNX for CPU inference. Needs GPU to train.
- **Labeled soundscapes in training**: mixed into batches at a small share, sometimes with a
  reduced label weight (1st place caps the label sum at 0.5).
- **Pseudo-labels on unlabeled soundscapes**, 1-3 rounds, soft labels, power-sharpened.
  About +0.01-0.015 LB per round early on, then flat.
- **Post-processing** (cheap, CPU only): site / hour (/ month) priors from labeled
  soundscapes added in logit space with shrinkage to the global mean; temporal smoothing over
  neighbouring windows; boost towards the per-file max; genus smoothing; rank blending of
  models with different calibration. 9th place warns that priors stopped helping above
  about 0.95.
- **Validation** stayed weak for everyone. 1st place averaged a "hold out all but the
  largest site" split and a greedy species-coverage split (close to our two yardsticks).
- Extra Xeno-Canto / iNaturalist data mostly did not help, except for an Amphibia/Insecta
  specialist.

### Plan from here

1. exp001: Perch v2 embeddings as a new feature, same per-species logistic regression.
   CPU only. Expect the largest single jump.
2. exp002: add Perch native logits for the species it covers (blend or as features).
3. exp003: post-processing: site/hour priors, temporal smoothing, file-max boost.
4. Later, with GPU (ask first): a Perch-distilled CNN SED model, then pseudo-labels.

## exp001: Perch v2 embeddings + logistic regression (2026-12-17)

Change from exp000: features are the Perch v2 1536-d embedding of each 5 s window (ONNX
export, run with ONNX Runtime on CPU) instead of log-mel statistics. Same model and params.
The 204 Perch logits for the target species are stored in the same cache for exp002.

| scheme  | pooled | fold mean | trainable (species) | exp000 trainable |
|---------|--------|-----------|---------------------|------------------|
| site    | 0.604  | 0.748     | 0.782 (57 / 75)     | 0.615            |
| species | 0.763  | 0.862     | 0.854 (66 / 75)     | 0.740            |

- Every fold of both schemes improved (site folds 0.58-0.84, species folds 0.84-0.89), so the
  gain is not one lucky fold. The size of the jump matches what the top write-ups report for
  Perch embeddings. Not marked suspicious. One caveat: Perch was pretrained on public
  recordings (Xeno-Canto and others), which may overlap `train_audio`; that cannot leak the
  validation soundscapes, which are only labeled in this competition.
- Compute: feature cache for all 35,549 train files + 739 labeled soundscape windows took
  77 min locally (M2 Max, 4 workers reading audio, ONNX in the main process). TensorFlow on a
  Kaggle CPU was about 0.7-1.1 s per window (about 19 h for train audio, too slow); ONNX
  Runtime on Kaggle is about 0.23 s per window, about 27 min for 600 test files.
- Kaggle runs only inference: the model is trained locally and shipped as `model.npz` (plain
  numpy arrays + JSON meta, no sklearn pickle), so library versions cannot drift.

## exp002: blend in Perch's own logits (2026-12-17)

Change from exp001: for the 204 target species Perch knows, the output logit is
(logreg logit + 8 * Perch logit) / 9. Same feature cache, no new preprocessing.

| scheme  | pooled | fold mean | trainable (species) | exp001 trainable |
|---------|--------|-----------|---------------------|------------------|
| site    | 0.648  | 0.787     | 0.839 (57 / 75)     | 0.782            |
| species | 0.793  | 0.877     | 0.889 (66 / 75)     | 0.854            |

- Every fold of both schemes improved or stayed level (site fold 2: 0.582 -> 0.585).
- The weight was picked from {1, 2, 4, 8, 16} on exp001's out-of-fold predictions (4-16 are
  within 0.005 of each other), so these CV numbers are slightly optimistic. Perch's logits
  alone: site trainable 0.820, species trainable 0.859, below the blend.
- Lesson (first run, logged in `results.jsonl` at 0.633 / 0.871): adding 8 * logit without
  dividing gave logits up to about +-100, and the float32 probabilities saturated to exactly
  0 or 1, so many rows tied and AUC dropped. Dividing by (1 + weight) keeps the ranking and
  avoids it. The plain logreg can saturate the same way (sklearn probability stored as
  float32); worth checking with an exp that outputs a scaled logit.

## exp003: post-processing within each file (2026-12-18)

Change from exp002: `postprocess: {smooth: 0.2, file_max: 0.5}` (src/birdclef/postprocess.py),
applied the same way in CV and in predict. Both steps are weighted means of logits, so
float32 probabilities cannot saturate.

| scheme  | pooled | fold mean | trainable (species) | exp002 trainable |
|---------|--------|-----------|---------------------|------------------|
| site    | 0.658  | 0.793     | 0.853 (57 / 75)     | 0.839            |
| species | 0.807  | 0.892     | 0.904 (66 / 75)     | 0.889            |

- The file-max boost gives most of the gain (alone: site 0.852, species 0.903 trainable);
  smoothing adds about 0.001-0.006. Values were picked from a 4 x 4 grid on exp002's
  out-of-fold predictions, so the CV is slightly optimistic.
- All species folds improved. Two site folds dropped a little (fold 2: 0.585 -> 0.575,
  fold 3: 0.899 -> 0.890); the others rose (fold 0: 0.884 -> 0.900, fold 4: 0.687 -> 0.710).
- In CV, 7 of 66 labeled files have fewer than 12 labeled windows, so the file max sees fewer
  windows than at test time (always 12).

## exp004: labeled soundscape rows weighted 10x (2026-12-18)

Change from exp003: `train: {scape_weight: 10}` (sample_weight in each logistic regression;
train_audio crops stay at 1x).

| scheme  | pooled | fold mean | trainable (species) | exp003 trainable |
|---------|--------|-----------|---------------------|------------------|
| site    | 0.675  | 0.799     | 0.875 (57 / 75)     | 0.853            |
| species | 0.819  | 0.896     | 0.918 (66 / 75)     | 0.904            |

- Screened {1, 3, 10, 30} with a fast CV fitting only the 75 scored species (w=1 reproduced
  exp003 exactly). 30 was better on site folds (0.882 trainable) but worse on species folds
  (0.903), so 10. The CV is slightly optimistic.
- Pooled and trainable scores rose, but per fold it is mixed: 5 of 10 folds dropped
  (site folds 0, 3, 4 by 0.007-0.027; species folds 2, 3 by 0.003-0.029). The gain comes
  from better calibration across files more than from every file getting better.

## Tried and dropped: MLP head on Perch embeddings (2026-12-18)

Screened with a scratch script (not a pipeline experiment): scikit-learn `MLPClassifier`
(multi-label, sample_weight 10 for soundscape rows, adam, batch 256), then the same Perch
logit blend and post-processing as exp004. Scores are pooled / trainable.

| head                          | site          | species       |
|-------------------------------|---------------|---------------|
| exp004 logreg                 | 0.675 / 0.875 | 0.819 / 0.918 |
| MLP 512, 20 epochs            | 0.782 / 0.863 | 0.801 / 0.862 |
| MLP 1024, 30 epochs, alpha .01| 0.833 / 0.877 | 0.819 / 0.849 |
| MLP 512, 10 epochs            | 0.741 / 0.850 | 0.804 / 0.883 |
| 0.75 logreg + 0.25 MLP 1024   | 0.682 / 0.887 | 0.812 / 0.909 |

- The MLP's site pooled jump comes from species with no training positive in the fold: a
  shared hidden layer still ranks them (mean AUC 0.70 over 18 such species) where logreg
  gives a constant. Not a leak (validation labels are not used), but the final model sees
  soundscape positives for those species, so this should not carry over to the LB.
- On trainable species the MLP is worse, and mixing it in costs species-fold score. Not
  pursued. Public 0.93+ notebooks likely gain from modelling the 12 windows of a file
  together and from soundscape-heavy training, not from a deeper per-window head.

## Tried and dropped: whole-file model distilled from exp004 (2026-12-18)

Scratch prototype: a small network over the 12 windows of a file (input projection, two
residual 1D convolutions, plus file-level max pooling) on the Perch features of all 10,658
train_soundscapes (new `preprocess --soundscapes` cache). Targets: soft labels from an exp004
teacher refit per fold without that fold (so no validation labels leak through the teacher),
true labels for the other folds' labeled files, and optionally train_audio crops.

| variant (best Perch blend + post-processing)      | site trainable | species trainable |
|---------------------------------------------------|----------------|-------------------|
| exp004                                            | 0.875          | 0.918             |
| student, with train_audio, labeled weight 10      | 0.870          | 0.898             |
| student, no train_audio, labeled weight 30        | 0.873          | 0.884             |
| 0.5 exp004 + 0.5 student (either)                 | 0.877          | 0.919             |

- The student does not beat its teacher, and mixing adds about 0.001 (noise level). With the
  same Perch features, a student of exp004 has little new information. Dropped; the CNN path
  (different input) is more promising as a second model.

## Tried and dropped: half-shifted windows at prediction time (TTA) (2026-12-18)

Scratch screening: Perch on windows shifted by 2.5 s (centred on segment boundaries) for the
66 labeled soundscape files, scored with the exp004 fold models (refit per fold, same as CV;
with no shift it reproduces exp004 exactly). Each window's logit became
(1 - a) * own + a * mean (or max) of the two overlapping shifted windows, then post-processing.

| variant                         | site trainable | species trainable |
|---------------------------------|----------------|-------------------|
| exp004 (a = 0)                  | 0.875          | 0.918             |
| mean, a = 0.2 / 0.33 / 0.5      | 0.875 / 0.874 / 0.872 | 0.919 / 0.919 / 0.918 |
| max, a = 0.2                    | 0.876          | 0.919             |
| mean a = 0.33 with smoothing off | 0.875         | 0.918             |

- Changes stay within +-0.001 (noise), and the larger mixes hurt the site folds. The
  neighbour smoothing in post-processing already carries most of what the shifted windows add.
  Not worth nearly doubling Perch time at inference (~34 -> ~65 min for 600 files). Dropped.

## Tried and dropped: CNN distilled from Perch (exp005) (2026-12-19)

Kaggle GPU (2x T4): Perch v2 targets for all 127,896 train_soundscapes windows (~25 min),
then EfficientNet-B0 on a float32 log-mel front end (`birdclef.cnn`): heads for Perch's
embedding (cosine), Perch's logits (distillation) and species (train_audio labels with random
crops; Perch's soft labels on soundscapes). Exported to ONNX (cnn.onnx, 21 MB, ~14 ms per
window on a local CPU) and used as a feature extractor (`features: name: cnn`).

The run trained 4.9 epochs (1.2 h): host memory fell ~3.5 GB per epoch and the memory guard
stopped it before the clock schedule had annealed the learning rate. Held-out cosine loss to
Perch's embedding went 0.082 -> 0.052. On the labeled soundscapes the CNN's logits correlate
with Perch's (median per-window 0.955), so the export and features are sound; it is just a
much weaker classifier (top-1 agreement with Perch 48%).

| model (post-processed, trainable species)        | site  | species |
|--------------------------------------------------|-------|---------|
| exp004                                           | 0.875 | 0.918   |
| CNN logits alone                                 | 0.708 | 0.638   |
| logreg on CNN features (+ CNN logit blend w=2/8) | 0.580 (0.612 / 0.652) | 0.799 (0.796 / 0.748) |
| best mix: 0.8 exp004 + 0.2 CNN model             | 0.832 | 0.911   |

- Every mix with exp004 lowers both yardsticks. The gap is far too large for an ensemble to
  help, and a full 3.5 h run would not close it. Dropped; exp004 stays the final model.
- Lessons, now in the job code: keep TF input shapes fixed (an XLA compile per new batch
  shape made the first target run time out), stream job logs, bound decoded audio in flight,
  keep the STFT in float32 under float16 autocast (power above 65504 -> inf -> NaN), and
  stop on non-finite loss within 20 steps. The host-memory growth in training is not found
  yet (the audio loader alone does not grow).
- GPU used in total for this path: about 7.9 h (including about 6 h lost to the failures above).

## Tried and dropped: other linear heads and the regularization strength (2026-12-19)

Scratch screening with a fast CV that fits only the 75 species the CV scores (it reproduces
exp004 exactly at C = 0.5, w = 8): same Perch embeddings, soundscape rows x10, Perch logit
blend (weight w swept, since each head has its own logit scale), post-processing.
Trainable species, site / species folds, at the best w of each head:

| head                                   | best w | site  | species |
|----------------------------------------|--------|-------|---------|
| logistic regression, C = 0.5 (exp004)  | 8      | 0.875 | 0.918   |
| logistic regression, C = 0.05          | 4      | 0.869 | 0.918   |
| logistic regression, C = 0.1           | 8      | 0.879 | 0.919   |
| logistic regression, C = 0.2           | 8      | 0.875 | 0.921   |
| logistic regression, C = 1             | 8      | 0.877 | 0.920   |
| logistic regression, C = 2             | 16     | 0.879 | 0.917   |
| ridge regression, alpha 100-10000      | 8-16   | 0.838 | 0.899   |

- C changes the scores by at most +-0.003 (noise level). Ridge regression is clearly worse
  (no class balancing in one multi-output fit, and squared loss). L1 (liblinear) was too slow
  on 96k x 1536 and was stopped; with Perch's spread-out embedding it is not expected to help.
- Keep exp004 as it is. The head is not where the gap to the top is.
- Note for later runs: this sweep ran 12 workers of about 4.5 GB each and made the machine
  unusable. Use at most half the cores, float32 inputs and `nice`, or a Kaggle CPU notebook.

## exp006: site and hour priors (2026-12-19)

Priors from the labeled soundscapes (`src/birdclef/priors.py`): per site and per hour, the
share of labeled windows with each species, shrunk to the overall share (shrink 20), added in
logit space after post-processing: 0.25 * hour prior + 0.5 * site prior. Site and hour come
from the file name, which test files share. In CV the tables come from the training folds.

Screening on exp004 OOF (trainable species): hour prior alone 0.879 site / 0.927 species;
site prior alone 0.875 (the site folds cannot see it) / 0.946; both 0.879 / 0.947. Priors from
the exp004 fold teachers on the unlabeled soundscapes (all 23 sites) helped far less (+0.002).

- Logged as suspicious first: 40 of 66 labeled files come from one site (S22) and 18 of 66
  share site and day with a training-fold file. The leaderboard settled it: private +0.002,
  public +0.007. Real, but about a tenth of the species-fold gain.
- Found on the way: PortableLogReg clipped decision values at +-50 before the logit blend
  (scikit-learn does not), moving ~3% of entries by up to 0.2 against the CV model. Fixed in
  916e409; exp001-exp004 were submitted with the clip, so part of exp006's LB change may be
  the fix.

## Tried and dropped: pseudo-labels on the unlabeled soundscapes (2026-12-19)

Screened with `python -m birdclef.pseudo` on a Kaggle CPU notebook (4.5 h). Teachers: the
exp004 fold models, applied to 10,592 unlabeled soundscapes. Each fold adds 30,000 pseudo
rows with hard labels (p > 0.5) and confidence weights w * |2p - 1| to the exp004 training set
(logreg C=0.5, Perch blend w=8, post-processing; no priors).

| pseudo weight | site trainable | species trainable |
|---|---|---|
| none (fast-CV baseline) | 0.875 | 0.918 |
| 1 | 0.868 | 0.904 |
| 3 | 0.874 | 0.896 |

Both weights are worse on both yardsticks, so pseudo-labels are dropped. A likely reason: the
teacher is the same linear head on the same embeddings, so the pseudo rows add little new
information and reinforce its mistakes.

## Tool: `birdclef-predict` (2027-01-01)

A command that turns any audio files or folders into species probabilities every 5 seconds
(`src/birdclef/tool.py`). The tool model is exp004 (no site / hour priors: they are label
counts and only apply to the competition's sites), made with `birdclef export-tool`.

- Matches `birdclef predict` on 1-minute soundscapes (max abs difference 5e-6).
- Audio is read in 1-minute chunks, so smoothing and the file-level max see the same context
  as in training, and long recordings do not fill memory.
- The raw outputs are rankings, not probabilities: on the site-fold OOF about 45 species per
  window are above 0.5, against 4.2 true ones (class-balanced training). One global
  sigmoid(a * logit + b), fit on the site-fold OOF (a = 0.35, b = -3.76), keeps every ranking.
  After it, on held-out windows: p >= 0.1 gives 2.2 species per window at precision 0.47,
  p >= 0.2 gives 0.6 at precision 0.77. The default `--min-prob` is 0.1.
- Published: model weights on the GitHub release `model-v1` (CC BY-NC-SA 4.0, downloaded
  and checked by SHA-256 on first use), a "Use it as a tool" README section, and a Colab demo
  (`notebooks/try_birdclef_predict.ipynb`) that ran end to end on Colab.

## Status

- [x] Scaffold: config, CLI, metric, CV split, baseline, synthetic end-to-end tests
- [x] Download data; check that CSV columns match `configs/base.yaml` and the parsers
- [x] `birdclef split` and record the fold sizes here
- [x] exp000 baseline CV (local, CPU): site CV 0.478, species-fold trainable 0.740
- [x] exp000 first late submission to confirm the notebook works: public 0.715, private 0.705
- [x] Read top public solutions and pick a main approach: Perch v2 embeddings first, then a
  Perch-distilled CNN (see "Top solutions")
- [x] exp001 Perch v2 embeddings (local, CPU): site CV 0.604, species-fold trainable 0.854
- [x] exp001 late submission: public 0.841, private 0.836
- [x] exp002 Perch logit blend (local, CPU): site CV 0.648, species-fold trainable 0.889
- [x] exp002 late submission: public 0.898, private 0.903
- [x] exp003 post-processing (local, CPU): site CV 0.658, species-fold trainable 0.904
- [x] exp003 late submission: public 0.912, private 0.922
- [x] exp004 soundscape weight 10x (local, CPU): site CV 0.675, species-fold trainable 0.918
- [x] exp004 late submission: public 0.920, private 0.923 (private flat vs exp003)
- [x] exp005 CNN distilled from Perch (Kaggle GPU): dropped, weaker than exp004
- [x] exp006 site / hour priors (local, CPU): site CV 0.678, species-fold trainable 0.947
- [x] exp006 late submission: public 0.927, private 0.925 (best)
- [x] Pseudo-labels screened on a Kaggle CPU notebook: dropped
- [x] README: results table and step-by-step reproduction of exp006
- [x] `birdclef-predict` tool, release `model-v1`, Colab demo (runs end to end on Colab)

## Ideas backlog

- Pretrained bioacoustic embeddings (check licenses: must allow commercial use per the rules)
- Pseudo-labeling the unlabeled soundscapes (tried with a linear teacher: dropped)
- Check float32 probability saturation in the plain logreg (ties at 0 / 1)
- Site/time-of-day priors from soundscape file names
