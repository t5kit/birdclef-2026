"""Model registry. Pick a model with `model.type` in the experiment config.

Every model implements fit(X, Y) and predict_proba(X) -> (n, n_species).
To add a model, implement it in its own module and register it in MODELS.
"""

from __future__ import annotations

from birdclef.config import Config
from birdclef.models.melstats_logreg import MelStatsLogReg

# "logreg" is the same model under a name that does not tie it to one feature set.
MODELS = {"melstats_logreg": MelStatsLogReg, "logreg": MelStatsLogReg}


def build_model(cfg: Config):
    spec = cfg["model"]
    if spec["type"] not in MODELS:
        raise ValueError(f"unknown model {spec['type']!r} (known: {sorted(MODELS)})")
    return MODELS[spec["type"]](**spec.get("params", {}))
