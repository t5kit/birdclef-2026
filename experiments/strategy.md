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

## Status

- [x] Scaffold: config, CLI, metric, CV split, baseline, synthetic end-to-end tests
- [ ] Download data; check that CSV columns match `configs/base.yaml` and the parsers
- [ ] `birdclef split` and record the fold sizes here
- [ ] exp000 baseline end to end; first late submission to confirm the notebook works
- [ ] Read top public solutions and pick a main approach (e.g. CNN on log-mel, exported for CPU)

## Ideas backlog

- Pretrained bioacoustic embeddings (check licenses: must allow commercial use per the rules)
- Pseudo-labeling the unlabeled soundscapes
- Site/time-of-day priors from soundscape file names
