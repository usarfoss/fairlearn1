# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np

from fairlearn.preprocessing import OptimizedPreprocessing


def test_optimized_preprocessing_shapes():
    X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [0.0, 0.0]])
    s = np.array([0, 0, 1, 1])
    opt = OptimizedPreprocessing(fairness_weight=1.0)
    opt.fit(X, sensitive_features=s)
    X_adj = opt.transform(X, sensitive_features=s)
    assert X_adj.shape == X.shape


def test_optimized_preprocessing_group_shift():
    X = np.array([[0.0], [0.0], [2.0], [2.0]])
    s = np.array([0, 0, 1, 1])
    opt = OptimizedPreprocessing(fairness_weight=1.0)
    opt.fit(X, sensitive_features=s)
    X_adj = opt.transform(X, sensitive_features=s)
    # Group means become closer after transform
    mean0 = X_adj[s == 0].mean()
    mean1 = X_adj[s == 1].mean()
    assert np.isclose(mean0, mean1)


