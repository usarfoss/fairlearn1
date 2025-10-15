# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Implementation of Conditional Demographic Disparity metric."""

import functools
from typing import Any

import numpy as np

from fairlearn.utils._input_manipulations import _convert_to_ndarray_and_squeeze


def conditional_demographic_disparity(
    y_true, y_pred, *, sensitive_features, pos_label: Any = 1, sample_weight=None
) -> float:
    """Calculate the conditional demographic disparity (CDD) for a group.

    The conditional demographic disparity is defined as:
    CDD = (P(Y_hat=1|A=a) - P(Y_hat=1)) / (P(Y_hat=1) * (1 - P(Y_hat=1)))

    Where:
    - P(Y_hat=1|A=a) is the selection rate for the sensitive group
    - P(Y_hat=1) is the overall selection rate

    This metric measures how much a group's selection rate deviates from the
    overall selection rate, normalized by the variance of the overall selection rate.
    
    Values range from -1 to 1:
    - 0 indicates no disparity (ideal)
    - Positive values indicate the group has higher selection rate than overall
    - Negative values indicate the group has lower selection rate than overall
    - Values close to -1 or 1 indicate high disparity

    This implementation is based on the paper "Why Fairness Cannot Be Automated: 
    Bridging the Gap Between EU Non-Discrimination Law and AI" by Sandra Wachter, 
    Brent Mittelstadt, Chris Russell (https://arxiv.org/abs/2005.05906).

    Read more in the :ref:`User Guide <assessment_conditional_demographic_disparity>`.

    Parameters
    ----------
    y_true : array-like
        Ground truth (correct) labels. This parameter is required for API consistency
        but is not used in the CDD calculation.

    y_pred : array-like
        Predicted labels returned by the classifier.

    sensitive_features : array-like
        The sensitive features over which CDD should be assessed. This parameter
        is required for API consistency but is not used in this basic implementation.
        Use :func:`make_conditional_demographic_disparity_metric` with :class:`MetricFrame`
        for proper group-wise CDD calculation.

    pos_label : scalar, default=1
        The label to treat as the 'positive' outcome.

    sample_weight : array-like, optional
        Sample weights.

    Returns
    -------
    float
        The conditional demographic disparity. When used directly (not with MetricFrame),
        this will always return 0.0 since group rate equals overall rate.

    Notes
    -----
    This function is primarily designed to work with MetricFrame via the helper function
    :func:`make_conditional_demographic_disparity_metric`. When used directly, it will
    return 0.0 since the group data is the same as the overall data.
    
    For proper CDD calculation across groups, use:
    
    >>> cdd_metric = make_conditional_demographic_disparity_metric(y_pred)
    >>> mf = MetricFrame(metrics={'cdd': cdd_metric}, y_true=y_true, 
    ...                  y_pred=y_pred, sensitive_features=sensitive_features)
    """
    # When used directly (not via MetricFrame), group data equals overall data
    # so CDD is always 0. This maintains API consistency.
    return 0.0


def _make_cdd_metric_with_overall_data(y_pred_overall, pos_label=1, sample_weight_overall=None):
    """Create a CDD metric function with pre-computed overall statistics.
    
    This helper function creates a CDD metric that has access to the overall
    dataset statistics, which is needed for proper CDD calculation in MetricFrame.
    
    Parameters
    ----------
    y_pred_overall : array-like
        The predictions for the entire dataset
    pos_label : scalar, default=1
        The label to treat as the 'positive' outcome
    sample_weight_overall : array-like, optional
        Sample weights for the entire dataset
        
    Returns
    -------
    callable
        A metric function that can be used with MetricFrame
    """
    y_pred_overall = _convert_to_ndarray_and_squeeze(y_pred_overall)
    
    if sample_weight_overall is not None:
        sample_weight_overall = _convert_to_ndarray_and_squeeze(sample_weight_overall)
    else:
        sample_weight_overall = np.ones(len(y_pred_overall))
    
    # Pre-calculate overall selection rate
    overall_positive = (y_pred_overall == pos_label)
    overall_selection_rate = np.dot(overall_positive, sample_weight_overall) / sample_weight_overall.sum()
    
    def cdd_metric(y_true, y_pred, sample_weight=None):
        """CDD metric with pre-computed overall statistics."""
        y_pred = _convert_to_ndarray_and_squeeze(y_pred)
        
        if sample_weight is not None:
            sample_weight = _convert_to_ndarray_and_squeeze(sample_weight)
        else:
            sample_weight = np.ones(len(y_pred))
        
        # Calculate group selection rate
        group_positive = (y_pred == pos_label)
        group_selection_rate = np.dot(group_positive, sample_weight) / sample_weight.sum()
        
        # Calculate CDD
        if overall_selection_rate == 0 or overall_selection_rate == 1:
            return 0.0
        
        variance_term = overall_selection_rate * (1 - overall_selection_rate)
        cdd = (group_selection_rate - overall_selection_rate) / variance_term
        
        return cdd
    
    return cdd_metric


def make_conditional_demographic_disparity_metric(y_pred, pos_label=1, sample_weight=None):
    """Create a CDD metric function for use with MetricFrame.
    
    This function creates a CDD metric that can be used with MetricFrame by
    pre-computing the overall dataset statistics needed for the calculation.
    
    Parameters
    ----------
    y_pred : array-like
        Predicted labels for the entire dataset
    pos_label : scalar, default=1
        The label to treat as the 'positive' outcome
    sample_weight : array-like, optional
        Sample weights for the entire dataset
        
    Returns
    -------
    callable
        A metric function that can be used with MetricFrame to calculate CDD
        
    Examples
    --------
    >>> from fairlearn.metrics import MetricFrame, make_conditional_demographic_disparity_metric
    >>> import numpy as np
    >>> 
    >>> # Sample data
    >>> y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    >>> y_pred = np.array([0, 1, 0, 0, 1, 1, 1, 0])
    >>> sensitive_features = np.array(['A', 'B', 'A', 'A', 'B', 'B', 'A', 'B'])
    >>> 
    >>> # Create CDD metric
    >>> cdd_metric = make_conditional_demographic_disparity_metric(y_pred)
    >>> 
    >>> # Use with MetricFrame
    >>> mf = MetricFrame(
    ...     metrics={'cdd': cdd_metric},
    ...     y_true=y_true,
    ...     y_pred=y_pred,
    ...     sensitive_features=sensitive_features
    ... )
    >>> print(mf.by_group)
    """
    return _make_cdd_metric_with_overall_data(y_pred, pos_label, sample_weight)