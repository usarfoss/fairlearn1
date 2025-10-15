# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest

from fairlearn.metrics import (
    MetricFrame,
    conditional_demographic_disparity,
    compute_global_prediction_stats,
    make_cdd_metric,
)


def test_compute_global_prediction_stats_binary_only():
    with pytest.raises(ValueError):
        compute_global_prediction_stats([0, 1, 2])
    stats = compute_global_prediction_stats([0, 1, 1, 0])
    assert stats["n"] == 4 and stats["pos"] == 2 and np.isclose(stats["p_pos"], 0.5)


def test_cdd_zero_when_group_rate_equals_global():
    y_pred = np.array([0, 0, 1, 1])
    stats = compute_global_prediction_stats(y_pred)
    # group with rate 0.5 equals global rate 0.5 -> CDD 0
    cdd = conditional_demographic_disparity(None, y_pred_group=np.array([0, 1]), global_stats=stats)
    assert np.isclose(cdd, 0.0)


def test_cdd_with_metricframe_partial():
    y_pred = np.array([0, 0, 1, 1])
    A = np.array(["A", "A", "B", "B"])  # both groups have 0.5 -> by_group zeros
    metric = make_cdd_metric(y_pred)
    mf = MetricFrame(metrics=metric, y_true=y_pred, y_pred=y_pred, sensitive_features=A)
    vals = mf.by_group
    assert np.allclose(list(vals.values()), 0.0)


