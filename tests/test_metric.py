import math

import numpy as np
import pytest

from birdclef.evaluation import macro_auc_skip_empty


def test_perfect_prediction_scores_one():
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    assert macro_auc_skip_empty(y, y.astype(float)) == pytest.approx(1.0)


def test_classes_without_positives_are_skipped():
    y = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    pred = np.array([[0.9, 0.9], [0.1, 0.9], [0.8, 0.9], [0.2, 0.9]])
    # Column 1 has no positives, so only column 0 (perfectly ranked) counts.
    assert macro_auc_skip_empty(y, pred) == pytest.approx(1.0)


def test_macro_average():
    y = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
    pred = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
    # Column 0 AUC = 1.0; column 1 AUC = 0.25 -> mean 0.625
    assert macro_auc_skip_empty(y, pred) == pytest.approx(0.625)


def test_nothing_to_score_is_nan():
    y = np.zeros((3, 2))
    assert math.isnan(macro_auc_skip_empty(y, np.random.rand(3, 2)))


def test_shape_mismatch():
    with pytest.raises(ValueError):
        macro_auc_skip_empty(np.zeros((3, 2)), np.zeros((3, 3)))
