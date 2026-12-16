"""Metric and CV split (FROZEN). Propose changes with a reason instead of editing."""

from birdclef.evaluation.metric import macro_auc_skip_empty, per_class_auc
from birdclef.evaluation.split import (
    check_file_folds,
    check_no_group_leak,
    make_folds,
    make_species_folds,
)

__all__ = [
    "check_file_folds",
    "check_no_group_leak",
    "macro_auc_skip_empty",
    "make_folds",
    "make_species_folds",
    "per_class_auc",
]
