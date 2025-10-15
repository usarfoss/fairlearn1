# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

from __future__ import annotations

from functools import partial
from typing import Callable, Dict

import numpy as np


def compute_global_prediction_stats(y_pred) -> Dict[str, float]:
    """Compute global stats of binary predictions.

    Returns a dict with counts and rates used by CDD.
    """
    yp = np.asarray(y_pred)
    uniques = np.unique(yp)
    if uniques.size > 2:
        raise ValueError("CDD requires binary predictions; got more than two unique values")
    n = yp.size
    pos = np.sum(yp == uniques.max())
    neg = n - pos
    return {"n": float(n), "pos": float(pos), "neg": float(neg), "p_pos": float(pos) / float(n)}


def conditional_demographic_disparity(y_true, y_pred_group, *, global_stats) -> float:
    """Conditional Demographic Disparity (CDD) for a group.

    CDD compares a group's positive prediction rate to the overall positive rate,
    normalized by the feasible range given the group's size and overall base rate.

    Returns a value in [-1, 1], where 0 indicates no disparity w.r.t. global base rate.
    Negative values indicate under-selection relative to base rate; positive indicate over-selection.
    """
    yp = np.asarray(y_pred_group)
    n_g = yp.size
    if n_g == 0:
        return 0.0
    # Identify which label is considered positive using global uniques max heuristic
    # (consistent with compute_global_prediction_stats)
    pos_label = 1 if np.any(yp == 1) else np.max(yp)
    g_pos = float(np.sum(yp == pos_label))

    p_hat = global_stats["p_pos"]  # overall positive rate
    g_rate = g_pos / float(n_g)

    # Compute feasible min/max group positive rates given overall base rate and group size
    # Following a mass-balance view: min feasible positives in group is max(0, n_g - (N_pos_complement))
    N = global_stats["n"]
    N_pos = global_stats["pos"]
    N_neg = global_stats["neg"]

    # Minimal positives assignable to the group given total positives: cannot be less than max(0, n_g - N_neg)
    g_pos_min = max(0.0, float(n_g) - N_neg)
    # Max positives assignable to the group: cannot exceed min(n_g, N_pos)
    g_pos_max = min(float(n_g), N_pos)

    # Convert to rates
    r_min = g_pos_min / float(n_g)
    r_max = g_pos_max / float(n_g)

    # Normalize disparity so that value in [-1, 1], with 0 at global base rate
    # Piecewise normalization to handle asymmetric feasible ranges
    if g_rate >= p_hat:
        denom = (r_max - p_hat) if r_max > p_hat else 1.0
        return 0.0 if denom == 0 else float((g_rate - p_hat) / denom)
    else:
        denom = (p_hat - r_min) if p_hat > r_min else 1.0
        return 0.0 if denom == 0 else float((g_rate - p_hat) / denom)


def make_cdd_metric(y_pred_global) -> Callable:
    """Factory that returns a CDD metric bound with global stats for MetricFrame.

    Usage:
        metric = make_cdd_metric(y_pred)
        mf = MetricFrame(metrics=metric, y_true=y_true, y_pred=y_pred, sensitive_features=A)
        # prefer aggregations like group_max, group_min, or by_group
    """
    stats = compute_global_prediction_stats(y_pred_global)
    return partial(conditional_demographic_disparity, global_stats=stats)


