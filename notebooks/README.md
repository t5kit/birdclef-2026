# Submission notebook

This is a code competition: the submission is a Kaggle notebook that runs without internet,
on CPU only, within 90 minutes.

Approach:

- Build a wheel of this package (`uv build`; the configs are bundled inside the wheel) and upload
  it, together with `outputs/<exp>/model.joblib`, as a private Kaggle Dataset.
- Keep the notebook thin: install the wheel and call the CLI. No logic lives in the notebook,
  so everything stays testable and diffable.

```python
!pip install --no-index --no-deps /kaggle/input/<your-dataset>/birdclef_2026-*.whl
!birdclef predict --paths kaggle --exp exp000 \
    --model /kaggle/input/<your-dataset>/model.joblib \
    --output /kaggle/working/submission.csv --n-jobs 4
```

Notes:

- `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml`, `joblib` and `soundfile` are available in
  the standard Kaggle image; check before relying on anything else.
- When the notebook is not being scored, `test_soundscapes/` is empty and a header-only
  submission is written.
