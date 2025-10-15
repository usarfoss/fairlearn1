# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

from __future__ import annotations

from typing import Optional

import numpy as np


def generalized_entropy_index(values, *, alpha: float = 1.0, sample_weight: Optional[np.ndarray] = None) -> float:
    """Compute the Generalized Entropy Index (GEI) of a nonnegative distribution.

    Parameters
    ----------
    values : array-like of shape (n_samples,)
        Nonnegative values representing outcomes (e.g., predictions, probabilities, or labels).
    alpha : float, default=1.0
        Inequality aversion parameter. Common choices: 0, 1, 2. Alpha=0 and alpha=1
        are computed via continuous limits.
    sample_weight : array-like of shape (n_samples,), optional
        Optional nonnegative weights.

    Returns
    -------
    float
        The GEI value (>= 0). 0 indicates perfect equality.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if np.any(x < 0):
        raise ValueError("values must be nonnegative")

    if sample_weight is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(sample_weight, dtype=float)
        if w.shape != x.shape:
            raise ValueError("sample_weight must have the same shape as values")
        if np.any(w < 0):
            raise ValueError("sample_weight must be nonnegative")

    total_w = np.sum(w)
    if total_w <= 0:
        raise ValueError("sum of sample_weight must be positive")

    mean = np.sum(w * x) / total_w
    if mean == 0:
        # If mean is zero, then all nonnegative values must be zero -> equality
        return 0.0

    y = x / mean
    if np.isclose(alpha, 0.0):
        # GE(0): mean of log(1/y)
        with np.errstate(divide="raise"):
            try:
                term = -np.log(y)
            except FloatingPointError:
                # y can be zero if x==0 while mean>0; log(0) -> +inf, inequality +inf
                return float("inf")
        return float(np.sum(w * term) / total_w)
    elif np.isclose(alpha, 1.0):
        # GE(1): mean of y*log(y)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = y * np.log(y)
            term[~np.isfinite(term)] = 0.0  # define 0*log(0)=0
        return float(np.sum(w * term) / total_w)
    else:
        # GE(alpha) general case
        with np.errstate(over="raise"):
            try:
                term = (np.power(y, alpha) - 1.0) / (alpha * (alpha - 1.0))
            except FloatingPointError:
                return float("inf")
        return float(np.sum(w * term) / total_w)


def atkinson_index(values, *, epsilon: float = 0.5, sample_weight: Optional[np.ndarray] = None) -> float:
    """Compute the Atkinson index of a nonnegative distribution.

    Parameters
    ----------
    values : array-like of shape (n_samples,)
        Nonnegative values representing outcomes (e.g., predictions or labels).
    epsilon : float, default=0.5
        Inequality aversion parameter in [0, 1). Higher values put more weight on the lower tail.
    sample_weight : array-like of shape (n_samples,), optional
        Optional nonnegative weights.

    Returns
    -------
    float
        The Atkinson index in [0, 1). 0 indicates perfect equality.
    """
    if epsilon < 0 or epsilon >= 1:
        raise ValueError("epsilon must be in [0, 1)")

    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if np.any(x < 0):
        raise ValueError("values must be nonnegative")

    if sample_weight is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(sample_weight, dtype=float)
        if w.shape != x.shape:
            raise ValueError("sample_weight must have the same shape as values")
        if np.any(w < 0):
            raise ValueError("sample_weight must be nonnegative")

    total_w = np.sum(w)
    if total_w <= 0:
        raise ValueError("sum of sample_weight must be positive")

    mean = np.sum(w * x) / total_w
    if mean == 0:
        return 0.0

    if np.isclose(epsilon, 0.0):
        return 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        if epsilon != 1.0:
            power = 1.0 - epsilon
            term = np.power(x, power)
            term[~np.isfinite(term)] = 0.0
            eq = np.power(np.sum(w * term) / total_w, 1.0 / power)
        else:
            # epsilon -> 1 limit (geometric mean)
            term = np.log(x)
            term[~np.isfinite(term)] = -np.inf
            eq = np.exp(np.sum(w * term) / total_w)

    A = 1.0 - (eq / mean)
    return float(A)


