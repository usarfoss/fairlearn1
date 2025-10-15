# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np

from ._metric_frame import MetricFrame


def group_mean_difference(y_true, y_pred, *, sensitive_features, sample_weight=None) -> float:
    """Difference between max and min group mean predictions.

    Implements statistical parity for regression as difference in E[\hat{y}|A=a].
    """
    mf = MetricFrame(
        metrics=lambda yt, yp, **k: float(np.average(yp, weights=k.get("sample_weight"))),
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
        sample_params={"sample_weight": sample_weight},
    )
    return float(mf.difference(method="between_groups"))


def group_mae_difference(y_true, y_pred, *, sensitive_features, sample_weight=None) -> float:
    """Difference between max and min group MAE (group loss parity via MAE)."""
    def mae(yt, yp, *, sample_weight=None):
        err = np.abs(np.asarray(yt) - np.asarray(yp))
        if sample_weight is None:
            return float(err.mean())
        return float(np.average(err, weights=sample_weight))

    mf = MetricFrame(
        metrics=mae,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
        sample_params={"sample_weight": sample_weight},
    )
    return float(mf.difference(method="between_groups"))


def group_mse_difference(y_true, y_pred, *, sensitive_features, sample_weight=None) -> float:
    """Difference between max and min group MSE (group loss parity via MSE)."""
    def mse(yt, yp, *, sample_weight=None):
        err = np.asarray(yt) - np.asarray(yp)
        sq = err ** 2
        if sample_weight is None:
            return float(sq.mean())
        return float(np.average(sq, weights=sample_weight))

    mf = MetricFrame(
        metrics=mse,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
        sample_params={"sample_weight": sample_weight},
    )
    return float(mf.difference(method="between_groups"))


