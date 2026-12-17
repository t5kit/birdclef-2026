# Submission notebook

This is a code competition: the submission is a Kaggle notebook that runs without internet,
on CPU only, within 90 minutes.

Approach (`scripts/kaggle_job.py`):

- The model is built on Kaggle, not uploaded from a local machine, so it is pickled with the
  same library versions that load it (a local scikit-learn / pandas can be newer than
  Kaggle's).
- `src/`, `configs/` and `pyproject.toml` are embedded in a generated `run.py` and unpacked on
  Kaggle. No logic lives in the notebook, so everything stays testable and diffable.
- Two private notebooks per experiment:
  - `train-<exp>`: `birdclef preprocess` + `birdclef train --no-cv` on the mounted data;
    its output (`model.joblib`) is the input of the next one.
  - `submit-<exp>`: `birdclef predict` on `test_soundscapes/`. When the notebook is not being
    scored, that folder is empty: it then times a run on 20 `train_soundscapes` files,
    extrapolates to 600 files, and writes a header-only `submission.csv`.

```bash
uv run python scripts/kaggle_job.py push train-exp000     # wait until COMPLETE
uv run python scripts/kaggle_job.py push submit-exp000
uv run python scripts/kaggle_job.py output submit-exp000  # check job.log (versions, timing)
uv run python scripts/kaggle_job.py submit submit-exp000 --yes   # after a human approves
```

### Models trained locally (exp001 and later)

Perch features are slow on Kaggle's 4 CPUs (about 0.23 s per 5-second window with ONNX
Runtime), so training happens locally and Kaggle only predicts (about 27 min for 600 files).
The model is saved as `model.npz`: plain arrays plus JSON metadata, no pickle, so it loads
with any numpy / scikit-learn version. Three private datasets are attached to the notebook:

- `birdclef-perch-v2-onnx`: `perch_v2.onnx` and `labels.csv` (see the main README)
- `birdclef-wheels`: the onnxruntime wheel and its dependencies (Kaggle's image lacks it)
- `birdclef-<exp>-model`: `model.npz`, created by `upload-model`

```bash
uv run birdclef train --exp exp001                         # CV + model.npz
uv run python scripts/kaggle_job.py upload-model exp001    # model.npz -> private dataset
uv run python scripts/kaggle_job.py push submit-exp001
```

`kaggle_jobs/` (generated notebooks, with your Kaggle user name) is git-ignored.
