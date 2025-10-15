# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

from __future__ import annotations

from collections import Counter
from typing import Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Reweighing(TransformerMixin, BaseEstimator):
    """
    Reweighing preprocessing technique for fairness mitigation.

    This transformer computes weights for each sample based on the joint distribution
    of labels and a single sensitive feature, aiming to reduce bias before model training.

    Parameters
    ----------
    None

    Attributes
    ----------
    sample_weights_ : ndarray of shape (n_samples,)
        Computed weights for each sample observed during :meth:`fit`.

    Notes
    -----
    This implementation supports 1D binary or multiclass labels `y` and a single 1D
    `sensitive_features` array. Multi-column sensitive features can be composed into
    a single column externally if desired.
    """

    def fit(self, X, y, *, sensitive_features) -> "Reweighing":
        """Fit the transformer by computing per-sample weights.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Unused in computation; included for scikit-learn compatibility.
        y : array-like of shape (n_samples,)
            Target labels.
        sensitive_features : array-like of shape (n_samples,)
            Sensitive attribute used to compute reweighing weights.

        Returns
        -------
        self : Reweighing
        """
        y = np.asarray(y)
        s = np.asarray(sensitive_features)
        if y.ndim != 1 or s.ndim != 1:
            raise ValueError("y and sensitive_features must be 1-D arrays")
        if y.shape[0] != s.shape[0]:
            raise ValueError("y and sensitive_features must have the same length")

        n = y.shape[0]
        # empirical distributions
        counts_y = Counter(y)
        counts_s = Counter(s)
        counts_sy = Counter(zip(s, y))

        # compute weights w(s,y) = P(y) P(s) / P(s,y)
        # where probabilities are empirical frequencies
        weights = np.empty(n, dtype=float)
        for i in range(n):
            yi = y[i]
            si = s[i]
            p_y = counts_y[yi] / n
            p_s = counts_s[si] / n
            p_sy = counts_sy[(si, yi)] / n
            if p_sy == 0:
                # avoid division by zero; set a very large weight
                weights[i] = np.inf
            else:
                weights[i] = (p_y * p_s) / p_sy

        self.sample_weights_ = weights
        return self

    def transform(self, X) -> Tuple[object, np.ndarray]:
        """Return input X and computed sample weights from :meth:`fit`.

        Returns
        -------
        X_transformed : same as X
            This transformer does not modify features; it returns X as-is.
        sample_weight : ndarray of shape (n_samples,)
            The per-sample weights computed during :meth:`fit`.
        """
        if not hasattr(self, "sample_weights_"):
            raise AttributeError("Reweighing instance is not fitted yet. Call 'fit' first.")
        return X, self.sample_weights_


