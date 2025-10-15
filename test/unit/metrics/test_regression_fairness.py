# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest

from fairlearn.metrics import (
    demographic_parity_difference,
    group_mean_difference,
    group_mae_difference,
    group_mse_difference,
)


def test_classification_metric_raises_on_continuous_inputs():
    y_true = np.array([0.1, 0.2, 0.3])
    y_pred = np.array([0.2, 0.3, 0.4])
    s = np.array(["A", "B", "A"])
    with pytest.raises(ValueError):
        demographic_parity_difference(y_true, y_pred, sensitive_features=s)


def test_group_mean_difference_basic():
    y_true = np.array([0.0, 0.0, 0.0, 0.0])
    y_pred = np.array([1.0, 1.0, 2.0, 2.0])
    s = np.array(["A", "A", "B", "B"])
    # mean per group: A=1, B=2 -> difference = 1
    diff = group_mean_difference(y_true, y_pred, sensitive_features=s)
    assert np.isclose(diff, 1.0)


def test_group_loss_parity_mae_mse():
    y_true = np.array([0.0, 0.0, 1.0, 1.0])
    y_pred = np.array([0.0, 0.0, 2.0, 2.0])
    s = np.array(["A", "A", "B", "B"])
    # group A error 0, group B error 1 (both MAE and MSE use average difference)
    mae_diff = group_mae_difference(y_true, y_pred, sensitive_features=s)
    mse_diff = group_mse_difference(y_true, y_pred, sensitive_features=s)
    assert np.isclose(mae_diff, 1.0)
    assert np.isclose(mse_diff, 1.0)


