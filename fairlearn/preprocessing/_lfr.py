# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class LearningFairRepresentations(TransformerMixin, BaseEstimator):
    r"""
    Minimal Learning Fair Representations (LFR) preprocessor [Zemel et al., 2013].

    This transformer learns a set of prototype vectors and a soft assignment of each
    sample to the prototypes by optimizing a basic reconstruction objective.
    This minimal version focuses on structure and API; fairness and prediction losses
    can be added later.

    Parameters
    ----------
    n_prototypes : int, default=4
        Number of latent prototypes.

    max_iter : int, default=100
        Maximum number of optimization iterations.

    random_state : int, RandomState, default=None
        Controls initialization for reproducibility.

    Attributes
    ----------
    prototypes_ : ndarray of shape (n_prototypes, n_features)
        Learned prototype vectors.

    """

    def __init__(self, *, n_prototypes: int = 4, max_iter: int = 100, random_state=None):
        self.n_prototypes = n_prototypes
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None, *, sensitive_features=None):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape

        # Initialize prototypes by sampling from data
        idx = rng.choice(n_samples, size=self.n_prototypes, replace=False)
        P = X[idx].copy()

        # Simple alternating minimization: soft assignments (nearest-proto) then update prototypes
        for _ in range(max(1, self.max_iter)):
            # Assign each sample to nearest prototype (hard assignment for minimal version)
            dists = ((X[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
            assign = np.argmin(dists, axis=1)
            # Update prototypes as mean of assigned points (guard against empty clusters)
            for k in range(self.n_prototypes):
                mask = assign == k
                if np.any(mask):
                    P[k] = X[mask].mean(axis=0)
                else:
                    # reinitialize empty prototype
                    P[k] = X[rng.integers(0, n_samples)]

        self.prototypes_ = P
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        check_is_fitted(self, ["prototypes_", "n_features_in_"])
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features, but %s is expecting %d features as input"
                % (X.shape[1], self.__class__.__name__, self.n_features_in_)
            )

        # Return soft assignments (here: distances normalized into a simplex)
        dists = ((X[:, None, :] - self.prototypes_[None, :, :]) ** 2).sum(axis=2)
        # Convert distances to similarities and normalize
        sims = np.exp(-dists)
        sims_sum = sims.sum(axis=1, keepdims=True)
        sims_sum[sims_sum == 0] = 1.0
        Z = sims / sims_sum
        return Z


